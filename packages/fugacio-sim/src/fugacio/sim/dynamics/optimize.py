"""Dynamic optimization, estimation, and controller tuning.

Because the integrator is end-to-end differentiable, the three classic
"optimization over a dynamic model" problems collapse to gradients through a
simulation composed with the existing optimizers in `fugacio.sim.optimize`:

* `optimal_control`: choose a (piecewise-constant) input trajectory to
  minimize a running-plus-terminal cost, e.g., minimum-energy or minimum-time-like
  transitions; the control is the decision variable and the simulation supplies
  exact gradients of the cost with respect to it;
* `estimate_dynamics`: fit model parameters (and optionally the initial
  state) to time-series measurements by Levenberg-Marquardt least squares through
  the integrator (dynamic data reconciliation / parameter estimation);
* `tune_pid`: descend a closed-loop performance index (IAE / ISE / ITAE)
  directly on the controller gains, exploiting the fact that the gains are a
  differentiable pytree and the whole closed loop is differentiable.

All three return the corresponding `fugacio.sim.OptimizeResult`-style
outcome and re-simulate at the solution for convenience.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, NamedTuple

import jax
import jax.numpy as jnp
from jax import Array

from fugacio.sim.control.metrics import iae, ise, itae
from fugacio.sim.dynamics.integrate import odeint, odeint_final
from fugacio.sim.optimize import OptimizeResult, least_squares, minimize

ArrayLike = Array | float


# --------------------------------------------------------------------------- #
# Optimal control
# --------------------------------------------------------------------------- #
class OptimalControlResult(NamedTuple):
    """Outcome of `optimal_control`.

    Attributes:
        u: Optimal piecewise-constant control (one value, or vector, per interval).
        cost: Optimal total cost (running integral plus terminal).
        trajectory: State trajectory under the optimal control (leading time axis).
        result: The underlying `fugacio.sim.OptimizeResult`.
    """

    u: Any
    cost: Array
    trajectory: Any
    result: OptimizeResult


def optimal_control(
    dynamics: Callable[[Array, Any, Any, Any], Any],
    y0: Any,
    ts: Array,
    u_init: Array,
    stage_cost: Callable[[Array, Any, Any, Any], Array],
    *,
    terminal_cost: Callable[[Any, Any], Array] | None = None,
    theta: Any = None,
    bounds: tuple[Any, Any] | None = None,
    method: str = "bfgs",
    integrator: str = "rk4",
    substeps: int = 2,
    max_iter: int = 100,
) -> OptimalControlResult:
    """Find the input trajectory minimizing a running-plus-terminal cost.

    The control is piecewise constant on the ``ts`` grid: ``u_init`` has one entry
    (scalar or vector) per interval. The augmented state ``(y, J)`` integrates the
    running cost ``J' = stage_cost(t, y, u, theta)`` alongside the dynamics
    ``y' = dynamics(t, y, u, theta)``, and the total ``J(t_f) + terminal_cost(y_f)``
    is minimized over the control with gradients straight through the simulation.

    Args:
        dynamics: ``dynamics(t, y, u, theta) -> dy`` (note the explicit input ``u``).
        y0: Initial state pytree.
        ts: Output/decision grid (length ``N``); the control has ``N - 1`` intervals.
        u_init: Initial control guess, shape ``(N - 1,)`` or ``(N - 1, k)``.
        stage_cost: Running cost ``stage_cost(t, y, u, theta) -> ()``.
        terminal_cost: Optional terminal cost ``terminal_cost(y_f, theta) -> ()``.
        theta: Optional fixed parameter pytree.
        bounds: Optional ``(lower, upper)`` box on the control.
        method: Source of the Hessian, ``"bfgs"`` or ``"newton"`` (see
            `fugacio.sim.optimize.minimize`).
        integrator: ODE integration scheme for the augmented state (e.g., ``"rk4"``).
        substeps: Integration substeps taken between consecutive ``ts`` points.
        max_iter: Maximum number of optimizer iterations.

    Returns:
        An `OptimalControlResult`. A failed optimization doesn't raise, so check
        that its ``result`` has ``converged``.

    Raises:
        ValueError: If ``u_init`` doesn't have one entry per interval.
    """
    ts = jnp.asarray(ts, dtype=float)
    u_init = jnp.asarray(u_init, dtype=float)
    if u_init.ndim < 1 or u_init.shape[0] != ts.shape[0] - 1:
        raise ValueError(
            f"u_init needs one entry for each of the {ts.shape[0] - 1} intervals of ts, "
            f"got shape {u_init.shape}"
        )

    start = jax.tree_util.tree_map(lambda leaf: jnp.asarray(leaf, dtype=float), y0)

    def aug_rhs(t: Array, aug: tuple[Any, Array], u_k: Array) -> tuple[Any, Array]:
        y, _j = aug
        return dynamics(t, y, u_k, theta), stage_cost(t, y, u_k, theta)

    def simulate(u: Array) -> tuple[Any, Array]:
        """States and running costs on ``ts``, integrated one control interval at a time.

        The input jumps at the interval's ends, so no step may see its neighbor's value.
        """

        def interval(aug: Any, piece: tuple[Array, Array, Array]) -> tuple[Any, Any]:
            t0, t1, u_k = piece
            end = odeint_final(aug_rhs, aug, t0, t1, u_k, method=integrator, steps=substeps)
            return end, end

        first = (start, jnp.zeros(()))
        _, rest = jax.lax.scan(interval, first, (ts[:-1], ts[1:], u))
        return jax.tree_util.tree_map(lambda a, b: jnp.concatenate([a[None], b]), first, rest)

    def total_cost(u: Array, _: Any) -> Array:
        states, running = simulate(u)
        if terminal_cost is None:
            return running[-1]
        return running[-1] + terminal_cost(_tree_last(states), theta)

    res = minimize(total_cost, u_init, None, method=method, bounds=bounds, max_iter=max_iter)
    trajectory, _ = simulate(res.x)
    return OptimalControlResult(u=res.x, cost=res.fun, trajectory=trajectory, result=res)


def _tree_last(traj: Any) -> Any:
    return jax.tree_util.tree_map(lambda leaf: leaf[-1], traj)


# --------------------------------------------------------------------------- #
# Parameter estimation from time-series
# --------------------------------------------------------------------------- #
class DynamicEstimateResult(NamedTuple):
    """Outcome of `estimate_dynamics`.

    Attributes:
        theta: Estimated parameter pytree.
        trajectory: Model trajectory at the estimate (leading time axis).
        cost: Half-sum-of-squares residual at the estimate.
        result: The underlying `fugacio.sim.OptimizeResult`.
    """

    theta: Any
    trajectory: Any
    cost: Array
    result: OptimizeResult


def estimate_dynamics(
    dynamics: Callable[[Array, Any, Any], Any],
    y0: Any,
    ts: Array,
    data: Array,
    theta0: Any,
    *,
    observe: Callable[[Any], Array] | None = None,
    weights: Array | None = None,
    integrator: str = "rk4",
    substeps: int = 2,
    max_iter: int = 100,
) -> DynamicEstimateResult:
    """Fit parameters ``theta`` so the simulated trajectory matches ``data``.

    Minimizes ``sum (w (observe(traj) - data))^2`` by Levenberg-Marquardt, with the
    trajectory produced by integrating ``dynamics(t, y, theta)`` from ``y0`` over
    ``ts``. ``observe`` maps the trajectory pytree to the measured quantity
    (defaults to the trajectory itself); ``weights`` optionally scales residuals.

    Args:
        dynamics: Right-hand side ``f(t, y, theta)``.
        y0: Initial state.
        ts: Times of the measurements (s).
        data: Measurements, one row per time.
        theta0: First guess of the parameters.
        observe: Function from the trajectory to the measured quantity.
        weights: Weight of each residual.
        integrator: Fixed-step method of `odeint`.
        substeps: Integration steps between measurements.
        max_iter: Iteration cap of the fit.

    Returns:
        A `DynamicEstimateResult`. A failed fit doesn't raise, so check
        that its ``result`` has ``converged``.

    Raises:
        ValueError: If the prediction and ``data`` have different shapes.
    """
    ts = jnp.asarray(ts, dtype=float)
    data = jnp.asarray(data, dtype=float)
    obs = observe if observe is not None else (lambda traj: traj)
    w = jnp.asarray(weights) if weights is not None else jnp.asarray(1.0)

    def residual(theta: Any, _: Any) -> Array:
        traj = odeint(dynamics, y0, ts, theta, method=integrator, substeps=substeps)
        pred = jnp.asarray(obs(traj))
        if pred.shape != data.shape:
            raise ValueError(f"the model predicts shape {pred.shape}, but data has {data.shape}")
        return jnp.ravel(w * (pred - data))

    sol = least_squares(residual, theta0, None, max_iter=max_iter)
    traj = odeint(dynamics, y0, ts, sol.x, method=integrator, substeps=substeps)
    return DynamicEstimateResult(theta=sol.x, trajectory=traj, cost=sol.fun, result=sol)


# --------------------------------------------------------------------------- #
# Gradient-based PID tuning
# --------------------------------------------------------------------------- #
_OBJECTIVES: dict[str, Callable[[Array, Array, ArrayLike], Array]] = {
    "iae": iae,
    "ise": ise,
    "itae": itae,
}


def tune_pid(
    response: Callable[[Any], Array],
    gains0: Any,
    setpoint: ArrayLike,
    ts: Array,
    *,
    objective: str = "iae",
    bounds: tuple[Any, Any] | None = None,
    method: str = "bfgs",
    tol: float = 1e-4,
    max_iter: int = 100,
) -> OptimizeResult:
    """Tune controller gains by minimizing a closed-loop error integral.

    ``response(gains)`` must build the closed loop from the gains pytree, simulate
    it, and return the controlled-variable trajectory sampled on ``ts``. This
    function then minimizes the chosen error integral (``"iae"``, ``"ise"`` or
    ``"itae"``) against ``setpoint`` over the gains: gradients flow through the
    whole simulated loop, so the tune is exact first-order, not a grid search.

    Args:
        response: ``response(gains) -> pv_trajectory`` (length ``len(ts)``).
        gains0: Initial gains pytree (e.g., a dict ``{"kc": ..., "tau_i": ...}``).
        setpoint: Target value for the controlled variable.
        ts: Time grid matching ``response``'s output.
        objective: Error integral to minimize.
        bounds: Optional ``(lower, upper)`` box on the gains (recommended: keeps
            gains positive).
        method: Source of the Hessian, ``"bfgs"`` or ``"newton"`` (see
            `fugacio.sim.optimize.minimize`).
        tol: Relative change of the gains at which the search ends. Tighten it if you
            differentiate the tuned gains.
        max_iter: Maximum number of optimizer iterations.

    Returns:
        The `fugacio.sim.OptimizeResult`; ``result.x`` is the tuned gains. A gain can
        converge onto a bound, which then sets it instead of the response, so check
        ``result.at_bound``: -1 is the lower bound, 1 the upper one, and 0 neither.

    Raises:
        ValueError: If ``objective`` is unknown or ``response`` doesn't match ``ts``.
    """
    if objective not in _OBJECTIVES:
        raise ValueError(f"objective must be one of {tuple(_OBJECTIVES)}, got {objective!r}")
    metric = _OBJECTIVES[objective]
    ts = jnp.asarray(ts, dtype=float)

    def loss(gains: Any, _: Any) -> Array:
        pv = jnp.asarray(response(gains))
        if pv.shape != ts.shape:
            raise ValueError(f"response must have the shape of ts, {ts.shape}, got {pv.shape}")
        return metric(ts, pv, setpoint)

    return minimize(loss, gains0, None, method=method, bounds=bounds, tol=tol, max_iter=max_iter)


__all__ = [
    "DynamicEstimateResult",
    "OptimalControlResult",
    "estimate_dynamics",
    "optimal_control",
    "tune_pid",
]
