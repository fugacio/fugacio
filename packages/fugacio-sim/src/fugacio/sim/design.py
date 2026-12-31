"""Design specifications for flowsheets.

A *design spec* is the everyday inverse problem of process design: instead of
"given the reflux ratio, what purity do I get?", you ask "what reflux ratio hits
99.5 % purity?". You nominate a **manipulated** variable (a degree of freedom:
a duty, a reflux, a split fraction, a feed temperature) and a **controlled**
variable (a calculated result: a purity, a recovery, a temperature) with a
**target**, and the solver adjusts the manipulated variable until the controlled
variable meets its target. Several specs are solved simultaneously, so coupled
targets (a column's distillate *and* bottoms purity, set by reflux *and* reboiler
duty) converge together.

Because the whole engine is differentiable, a met spec is itself differentiable:
the adjusted manipulated variable (and everything computed from it) carries
exact gradients with respect to the *unmanipulated* parameters (feed, prices,
model parameters). The spec solve reuses the implicit-function-theorem root
finders in `fugacio.thermo.implicit`, so those gradients cost a single
linear solve regardless of how many iterations the spec took, and they compose
with the recycle gradients from `fugacio.sim.flowsheet.tear_solve`.

A specification holds at steady state. For controllers that act over time, such as
PID, see `fugacio.sim.control`.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, NamedTuple

import jax
import jax.numpy as jnp
from jax import Array

from fugacio.sim._design_search import solve_within
from fugacio.sim.compilation import make_room
from fugacio.sim.optimize import minimize
from fugacio.sim.stream import Stream
from fugacio.thermo._iteration import is_traced, lift_captures
from fugacio.thermo.diagnostics import (
    SolveReport,
    SolveStatus,
    nan_unless_converged,
    require_converged,
    residual_report,
    with_status,
)
from fugacio.thermo.implicit import bracketed_root_with_info

ArrayLike = Array | float

#: A flowsheet evaluation: maps a parameter mapping to the named output streams.
Simulate = Callable[[Mapping[str, Any]], dict[str, Stream]]
#: A controlled-variable measurement read off the solved streams.
Measure = Callable[[dict[str, Stream]], Array]


@dataclass(frozen=True)
class DesignSpec:
    """One design specification: adjust ``manipulated`` until ``measure`` hits ``target``.

    Attributes:
        manipulated: Key in the parameter mapping ``theta`` to adjust (the degree
            of freedom). The search starts at its current value.
        measure: Reads the controlled variable from the solved streams, e.g.,
            ``lambda s: s["distillate"].z[0]`` for a top mole fraction.
        target: Desired value of the controlled variable. The solution is
            differentiable with respect to it.
        lo: Lower bound on the manipulated variable. If the current value doesn't lead
            to the target, the search tries other values between the bounds.
        hi: Upper bound on the manipulated variable.
        name: Optional label for reporting.
    """

    manipulated: str
    measure: Measure
    target: ArrayLike
    lo: float
    hi: float
    name: str = ""


class SpecResult(NamedTuple):
    """Outcome of a design-spec solve.

    Attributes:
        theta: The parameter mapping with the manipulated variables set to their
            converged values (differentiable with respect to the unmanipulated
            entries of the input ``theta``).
        streams: The solved flowsheet streams at the converged spec.
        manipulated: The converged manipulated values, aligned with the specs.
        residual: Controlled-variable errors ``measure - target`` at the solution.
        report: Report of the solve. ``INFEASIBLE`` means that it left the bounds.
    """

    theta: dict[str, Any]
    streams: dict[str, Stream]
    manipulated: Array
    residual: Array
    report: SolveReport

    @property
    def converged(self) -> Array:
        """Whether every spec met its target within tolerance."""
        return self.report.converged


def meet_spec(
    measure: Callable[[Array, Any], Array],
    target: ArrayLike,
    u0: ArrayLike,
    theta: Any = None,
    *,
    lo: ArrayLike | None = None,
    hi: ArrayLike | None = None,
    tol: float = 1e-8,
    max_iter: int = 100,
) -> Array:
    """Find the manipulated value ``u`` such that ``measure(u, theta) == target``.

    The low-level, single-variable spec solver. When a bracket ``[lo, hi]`` is
    given it uses the robust bisection root finder (safe across the kinks an EOS
    flash produces); otherwise a damped Newton iteration. The returned ``u`` is
    differentiable by implicit differentiation with respect to ``target``,
    ``theta``, and any value that ``measure`` closes over.

    Args:
        measure: Controlled variable ``measure(u, theta) -> ()``.
        target: Desired value.
        u0: Initial guess for the manipulated variable.
        theta: Differentiable parameter pytree forwarded to ``measure``.
        lo: Lower bracket bound; when both ``lo`` and ``hi`` are given, bisection is used.
        hi: Upper bracket bound; when both ``lo`` and ``hi`` are given, bisection is used.
        tol: Width of the final bracket. Without one, the largest miss relative to the
            target (or absolute, for a target of zero).
        max_iter: Iteration cap.

    Returns:
        The manipulated value meeting the spec, differentiable in ``target`` and
        ``theta``; NaN when the search fails (no sign change on ``[lo, hi]``, or
        no convergence).
    """
    start = jnp.asarray(u0, dtype=float)
    lifted, params = lift_captures(measure, start, theta)
    joint = (params, jnp.asarray(target, dtype=float))

    def residual(u: Array, given: tuple[Any, Array]) -> Array:
        parameters, goal = given
        return lifted(u, parameters) - goal

    if lo is not None and hi is not None:
        bracketed = bracketed_root_with_info(
            residual,
            joint,
            jnp.asarray(lo, dtype=float),
            jnp.asarray(hi, dtype=float),
            tol,
            max_iter,
        )
        return nan_unless_converged(bracketed.value, bracketed.report)
    make_room()
    size = jnp.abs(jax.lax.stop_gradient(joint[1]))
    solved = solve_within(
        lambda u, th: jnp.atleast_1d(residual(u[0], th)),
        joint,
        jnp.atleast_1d(start),
        tol=tol,
        max_iter=max_iter,
        scale=jnp.atleast_1d(jnp.where(size > 0.0, size, 1.0)),
        lower=jnp.full(1, -jnp.inf),
        upper=jnp.full(1, jnp.inf),
        search=False,
    )
    return nan_unless_converged(solved.value[0], solved.report)


def solve_design(
    simulate: Simulate,
    theta: Mapping[str, Any],
    specs: Sequence[DesignSpec],
    *,
    tol: float = 1e-8,
    max_iter: int = 50,
    check: bool = True,
) -> SpecResult:
    """Adjust the manipulated variables so every design spec meets its target.

    Solves the (generally coupled) system "set each manipulated variable so its
    controlled variable equals its target" with one Newton solve over all
    the specs together, re-running ``simulate`` (recycles and all) at each step. If that
    doesn't work from the values in ``theta``, it looks for better ones between the bounds.
    The converged manipulated values (and the streams computed from them)
    are differentiable with respect to the unmanipulated entries of ``theta``, the
    targets, and any value that ``simulate`` or a measure closes over.

    Args:
        simulate: Runs the flowsheet for a parameter mapping and returns the named
            output streams, e.g., ``flowsheet.solve`` wrapped to take a mapping, or
            any ``lambda th: {...}``.
        theta: Base parameter mapping. The ``manipulated`` keys named by the specs
            are overwritten by the solver, which starts from their values here.
        specs: The design specs to satisfy simultaneously.
        tol: Largest miss, relative to each target (or absolute, for a target of zero).
        max_iter: Newton iteration cap for each start.
        check: Raise for a failed concrete solve, and return NaN values for a traced
            one. ``False`` returns the best attempt with its report.

    Returns:
        The parameters and streams that meet the specs, with a report.

    Raises:
        ConvergenceError: If no value within the bounds meets the specs.
        ValueError: If a spec has crossed bounds, or names a variable that
            ``theta`` doesn't have or that another spec already manipulates.
    """
    if not specs:
        streams = simulate(theta)
        none = jnp.zeros((0,))
        return SpecResult(dict(theta), streams, none, none, residual_report(none))

    keys = [s.manipulated for s in specs]
    if unknown := sorted(set(keys) - set(theta)):
        raise ValueError(f"design specs manipulate {unknown}, but theta only has {sorted(theta)}")
    if len(set(keys)) < len(keys):
        raise ValueError(f"each design spec needs its own manipulated variable; got {keys}")
    if any(s.lo > s.hi for s in specs):
        raise ValueError("each design spec needs lo <= hi")
    lower = jnp.array([s.lo for s in specs], dtype=float)
    upper = jnp.array([s.hi for s in specs], dtype=float)
    seeds = jnp.stack([jnp.asarray(theta[k], dtype=float).reshape(()) for k in keys])
    u0 = jnp.clip(jax.lax.stop_gradient(seeds), lower, upper)
    targets = jnp.stack([jnp.asarray(s.target, dtype=float).reshape(()) for s in specs])
    measures = tuple(s.measure for s in specs)

    def _inject(th: Mapping[str, Any], u: Array) -> dict[str, Any]:
        merged = dict(th)
        for i, k in enumerate(keys):
            merged[k] = u[i]
        return merged

    def measured(u: Array, th: Mapping[str, Any]) -> Array:
        streams = simulate(_inject(th, u))
        return jnp.array([m(streams) for m in measures])

    # The manipulated entries of theta only seed the search.
    held = {k: v for k, v in theta.items() if k not in keys}
    lifted, params = lift_captures(measured, u0, held)

    def residual(u: Array, given: tuple[Any, Array]) -> Array:
        parameters, goals = given
        return lifted(u, parameters) - goals

    sizes = jnp.abs(jax.lax.stop_gradient(targets))
    scale = jnp.where(sizes > 0.0, sizes, 1.0)
    make_room()
    solved = solve_within(
        residual,
        (params, targets),
        u0,
        tol=tol,
        max_iter=max_iter,
        scale=scale,
        lower=lower,
        upper=upper,
    )
    u_star = solved.value
    outside = ~jnp.all((u_star >= lower) & (u_star <= upper))
    report = with_status(solved.report, solved.report.converged & outside, SolveStatus.INFEASIBLE)
    if check:
        labels = tuple(s.name or f"the target of {s.manipulated}" for s in specs)
        if not is_traced(report) and not bool(report.converged):
            hint = _why_missed(
                specs, u_star, targets, solved.least + targets, solved.most + targets
            )
            require_converged(report, "design specification", labels, hint)
    streams = simulate(_inject(theta, u_star))
    res = jnp.array([m(streams) for m in measures]) - targets
    if check:
        u_star, streams, res = nan_unless_converged((u_star, streams, res), report)
    return SpecResult(_inject(theta, u_star), streams, u_star, res, report)


def _why_missed(
    specs: Sequence[DesignSpec], u: Array, targets: Array, least: Array, most: Array
) -> str:
    """What a concrete search found out about targets that it couldn't meet."""
    reasons = []
    for spec, goal, low, high in zip(
        specs, *(x.tolist() for x in (targets, least, most)), strict=True
    ):
        if low > goal or high < goal:
            label = spec.name or f"the measurement for {spec.manipulated}"
            reached = f"stayed at {low:.4g}" if low == high else f"ran from {low:.4g} to {high:.4g}"
            reasons.append(f"{label} {reached}, which doesn't include the target of {goal:.4g}")
    stuck = [
        f"{s.manipulated} at {value:g}"
        for s, value in zip(specs, u.tolist(), strict=True)
        if value in (float(s.lo), float(s.hi))
    ]
    found = []
    if reasons:
        found.append(f"Between the bounds, wherever the search looked, {'; '.join(reasons)}")
    if stuck:
        found.append(f"The search stopped at a bound: {', '.join(stuck)}")
    return ". ".join(found)


class FlowsheetOptResult(NamedTuple):
    """Outcome of a flowsheet optimization.

    Attributes:
        theta: The parameter mapping with the optimized design variables.
        streams: The solved flowsheet at the optimum.
        objective: Objective value at the optimum.
        report: Report of the optimization.
    """

    theta: dict[str, Any]
    streams: dict[str, Stream]
    objective: Array
    report: SolveReport

    @property
    def converged(self) -> Array:
        """Whether the optimizer met its tolerances."""
        return self.report.converged

    @property
    def n_iter(self) -> Array:
        """Iterations taken."""
        return self.report.iterations


def optimize_flowsheet(
    simulate: Simulate,
    objective: Callable[[dict[str, Stream], Mapping[str, Any]], Array],
    theta0: Mapping[str, Any],
    design_vars: Sequence[str],
    *,
    bounds: Mapping[str, tuple[float, float]] | None = None,
    ineq_constraints: Callable[[Mapping[str, Any]], Array] | None = None,
    method: str = "bfgs",
    tol: float = 1e-6,
    max_iter: int = 200,
) -> FlowsheetOptResult:
    """Optimize selected design variables of a flowsheet against a cost objective.

    Minimizes ``objective(simulate(theta), theta)`` over the ``design_vars`` subset
    of ``theta``, holding the rest fixed. The flowsheet (recycles and all) is
    re-solved at every objective evaluation, and gradients flow through the
    converged flowsheet by implicit differentiation. With a money objective from
    `fugacio.sim.economics` this is end-to-end design optimization.

    Args:
        simulate: Runs the flowsheet for a parameter mapping; returns named streams.
        objective: Scalar cost ``objective(streams, theta) -> ()`` to minimize.
        theta0: Base parameter mapping (seeds the design variables).
        design_vars: Keys of ``theta`` that the optimizer is free to move.
        bounds: Optional ``{var: (lo, hi)}`` box bounds on the design variables.
        ineq_constraints: Optional ``g(theta) -> (k,)`` enforced ``<= 0`` (e.g., a
            minimum-purity constraint as ``target - purity``). It doesn't receive the
            streams, so to constrain a result, run ``simulate`` inside it.
        method: Source of the Hessian, ``"bfgs"`` or ``"newton"`` (see
            `fugacio.sim.optimize.minimize`). Compiling the second derivatives of a
            flowsheet takes several times as long as those of its gradient.
        tol: Optimality tolerance.
        max_iter: Iteration cap.

    Returns:
        A `FlowsheetOptResult`.

    Raises:
        ValueError: If ``bounds`` names something that isn't in ``design_vars``.
    """
    x0 = {k: jnp.asarray(theta0[k], dtype=float) for k in design_vars}
    if stray := sorted(set(bounds or ()) - set(design_vars)):
        raise ValueError(
            f"bounds has {', '.join(map(repr, stray))}, but design_vars has only "
            f"{', '.join(map(repr, design_vars))}"
        )

    def merge(x: Mapping[str, Any]) -> dict[str, Any]:
        return {**dict(theta0), **dict(x)}

    def f(x: Mapping[str, Any], _: Any) -> Array:
        th = merge(x)
        return objective(simulate(th), th)

    box: tuple[Any, Any] | None = None
    if bounds is not None:
        lower = {k: bounds[k][0] if k in bounds else -jnp.inf for k in design_vars}
        upper = {k: bounds[k][1] if k in bounds else jnp.inf for k in design_vars}
        box = (lower, upper)

    ineq = None
    if ineq_constraints is not None:
        ineq = lambda x, _: ineq_constraints(merge(x))  # noqa: E731

    res = minimize(
        f,
        x0,
        None,
        method=method,
        bounds=box,
        ineq_constraints=ineq,
        tol=tol,
        max_iter=max_iter,
        jit=False,
    )
    theta_star = merge(res.x)
    streams = simulate(theta_star)
    return FlowsheetOptResult(
        theta=theta_star,
        streams=streams,
        objective=res.fun,
        report=res.report,
    )
