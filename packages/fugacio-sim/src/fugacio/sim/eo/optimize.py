"""Optimization over an equation-oriented flowsheet.

An EO flowsheet is differentiable end to end, so a design-optimization problem
("minimize the cost / maximize the yield over these operating variables") is a
smooth program the gradient-based optimizers in `fugacio.sim.optimize` solve
directly. Two equivalent formulations are offered:

* **Nested** (``simultaneous=False``, the robust default): the decision variables
  parameterize the flowsheet, each objective evaluation solves the flowsheet to
  convergence (one Newton solve), and the optimizer descends the resulting
  reduced objective. The flowsheet solve is differentiable, so the reduced
  gradient is exact.
* **Simultaneous / full-space** (``simultaneous=True``): the decision variables
  *and* the flowsheet state are optimized together, with the flowsheet equations
  imposed as equality constraints. No inner loop converges the flowsheet;
  feasibility and optimality are reached at once, the classic equation-oriented
  optimization paradigm.

Both return the optimal decision and the converged flowsheet at that optimum.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any

import jax
import jax.numpy as jnp
from jax import Array
from jax.flatten_util import ravel_pytree

from fugacio.sim.eo.flowsheet import EOFlowsheet, EOSolution
from fugacio.sim.optimize import minimize
from fugacio.sim.stream import Stream
from fugacio.thermo.diagnostics import SolveReport

#: An objective read off the solved streams (minimized).
Objective = Callable[[Mapping[str, Stream]], Array]

#: A decision variable: ``(init, lower, upper)``.
Decision = tuple[float, float, float]


@dataclass(frozen=True)
class EOOptResult:
    """Outcome of an equation-oriented flowsheet optimization.

    Attributes:
        decision: Optimal value of each decision variable (keyed by name).
        objective: Objective value at the optimum.
        solution: The converged `EOSolution` at the optimum.
        report: Report of the optimization, or of the flowsheet at the solution if only
            that failed.
        constraint_violation: Largest scaled flowsheet-equation residual at the
            solution.
    """

    decision: dict[str, Array]
    objective: Array
    solution: EOSolution
    report: SolveReport
    constraint_violation: Array

    @property
    def converged(self) -> Array:
        """Whether the optimizer met its tolerances."""
        return self.report.converged


def _report(optimum: SolveReport, solution: SolveReport) -> SolveReport:
    """The optimizer's report, unless only the final flowsheet solve failed."""
    use = ~optimum.converged | solution.converged
    return jax.tree_util.tree_map(lambda a, b: jnp.where(use, a, b), optimum, solution)


def optimize_flowsheet_eo(
    flowsheet: EOFlowsheet,
    objective: Objective,
    decisions: Mapping[str, Decision],
    *,
    params: Mapping[str, Any] | None = None,
    simultaneous: bool = False,
    tol: float = 1e-6,
    max_iter: int = 200,
    solve_kwargs: Mapping[str, Any] | None = None,
) -> EOOptResult:
    """Optimize an EO flowsheet over named decision variables.

    Args:
        flowsheet: The `EOFlowsheet` to optimize.
        objective: Scalar objective ``objective(streams) -> ()`` to minimize,
            read off the solved streams.
        decisions: Map of parameter key -> ``(init, lower, upper)``. Each key is
            read by some block; the optimizer varies it within its bounds.
        params: Fixed parameters merged under the decisions for every solve.
        simultaneous: Use the full-space formulation (flowsheet equations as
            equality constraints) instead of the nested one.
        tol: Optimizer tolerance.
        max_iter: Optimizer outer-iteration cap.
        solve_kwargs: Extra keyword arguments forwarded to `EOFlowsheet.solve`
            (e.g., ``sweeps``, ``tol``, ``max_iter``).

    Returns:
        An `EOOptResult` with the optimal decision and the converged flowsheet.
    """
    base = dict(params or {})
    names = list(decisions)
    lower = {k: decisions[k][1] for k in names}
    upper = {k: decisions[k][2] for k in names}
    d0 = {k: jnp.asarray(decisions[k][0], dtype=float) for k in names}
    skw = dict(solve_kwargs or {})

    if simultaneous:
        return _optimize_simultaneous(
            flowsheet, objective, base, d0, lower, upper, tol, max_iter, skw
        )
    return _optimize_nested(flowsheet, objective, base, d0, lower, upper, tol, max_iter, skw)


def _optimize_nested(
    flowsheet: EOFlowsheet,
    objective: Objective,
    base: dict[str, Any],
    d0: dict[str, Array],
    lower: dict[str, float],
    upper: dict[str, float],
    tol: float,
    max_iter: int,
    solve_kwargs: dict[str, Any],
) -> EOOptResult:
    """Nested formulation: solve the flowsheet inside each objective evaluation."""
    # One concrete solve at the initial decision warms the flowsheet's seed cache,
    # so every differentiated inner solve warm-starts from a real solution instead
    # of rebuilding the (eager, slow) sequential-modular seed each iteration.
    flowsheet.solve({**base, **d0}, check_dof=False, **solve_kwargs)

    def reduced(d: dict[str, Array], _theta: Any) -> Array:
        sol = flowsheet.solve({**base, **d}, check_dof=False, **solve_kwargs)
        return objective(sol.streams)

    res = minimize(reduced, d0, bounds=(lower, upper), tol=tol, max_iter=max_iter, jit=False)
    final = flowsheet.solve({**base, **res.x}, check_dof=False, **solve_kwargs)
    return EOOptResult(
        decision=dict(res.x),
        objective=res.fun,
        solution=final,
        report=_report(res.report, final.report),
        constraint_violation=final.residual_norm,
    )


def _optimize_simultaneous(
    flowsheet: EOFlowsheet,
    objective: Objective,
    base: dict[str, Any],
    d0: dict[str, Array],
    lower: dict[str, float],
    upper: dict[str, float],
    tol: float,
    max_iter: int,
    solve_kwargs: dict[str, Any],
) -> EOOptResult:
    """Full-space formulation: flowsheet equations imposed as equality constraints."""
    ctx = flowsheet._context()
    internal = flowsheet._internal_names()
    aux_scales = flowsheet._aux_scales(ctx)
    sweeps = int(solve_kwargs.get("sweeps", 6))
    u0 = flowsheet._initial_unknowns(
        ctx, internal, aux_scales, {**base, **d0}, flowsheet.feeds, None, sweeps
    )
    x0, unravel = ravel_pytree(u0)

    start = {"u": x0, "d": d0}
    lo = {"u": None, "d": lower}
    hi = {"u": None, "d": upper}

    def _streams(x: dict[str, Any]) -> tuple[dict[str, Stream], dict[str, Any]]:
        u = unravel(x["u"])
        return flowsheet._assemble_streams(flowsheet.feeds, ctx, internal, u), u

    def obj(x: dict[str, Any], _theta: Any) -> Array:
        return objective(_streams(x)[0])

    def cons(x: dict[str, Any], _theta: Any) -> Array:
        streams, u = _streams(x)
        theta = flowsheet._theta({**base, **x["d"]}, flowsheet.feeds, ctx.package)
        return flowsheet._assemble_residual(streams, u, theta, aux_scales, ctx)

    res = minimize(obj, start, bounds=(lo, hi), eq_constraints=cons, tol=tol, max_iter=max_iter)
    final = flowsheet.solve({**base, **res.x["d"]}, check_dof=False, **solve_kwargs)
    return EOOptResult(
        decision=res.x["d"],
        objective=res.fun,
        solution=final,
        report=_report(res.report, final.report),
        constraint_violation=jnp.maximum(res.constraint_violation, final.residual_norm),
    )
