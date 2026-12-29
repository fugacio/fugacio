"""Differentiable state estimation: Kalman, EKF, UKF, and moving-horizon estimation.

Control is only half of feedback; the other half is *estimation*, reconstructing
the plant state (and the unmeasured disturbances) from noisy, partial
measurements, because MPC and every state-feedback law need a state to act on.
This module supplies the standard recursive estimators and their optimization-
based counterpart, all written against `jax.numpy` so they slot into the
differentiable stack:

* `KalmanFilter`: the exact recursive Bayesian filter for a linear-
  Gaussian model (Joseph-form covariance update for numerical robustness).
* `ExtendedKalmanFilter`: the Kalman filter on the *autodiff*
  linearization of a nonlinear model; the Jacobians are exact ``jax.jacobian``
  evaluations, not finite differences.
* `UnscentedKalmanFilter`: the scaled unscented transform (Wan and van der
  Merwe), which propagates a deterministic set of sigma points through the true
  nonlinear maps and is typically more accurate than the EKF for strong
  nonlinearity, with no Jacobians at all.
* `moving_horizon_estimate`: estimation as *optimization*: fit the state
  trajectory over a sliding window to the measurements subject to the model, with
  an arrival cost summarizing the past. It is the estimation dual of MPC, it can
  keep every state within bounds (such as positivity), and it differentiates through
  the optimum. For a linear-Gaussian model with no bounds, it reproduces the Kalman
  filter.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, NamedTuple

import jax
import jax.numpy as jnp
from jax import Array
from jax.scipy.linalg import solve_triangular

from fugacio.sim.mpc.qp import solve_qp_canonical
from fugacio.sim.mpc.riccati import _weight, kalman_gain
from fugacio.thermo.diagnostics import (
    SolveReport,
    SolveStatus,
    nan_unless_converged,
    require_converged,
    residual_report,
)
from fugacio.thermo.implicit import implicit_solution

ArrayLike = Array | float


class GaussianState(NamedTuple):
    """A Gaussian belief over the state.

    Attributes:
        mean: State estimate ``(n,)``.
        cov: Estimate error covariance ``(n, n)``.
    """

    mean: Array
    cov: Array


def _joseph_update(
    x_prior: Array, cov_prior: Array, c: Array, r: Array, y: Array, y_pred: Array
) -> tuple[GaussianState, Array]:
    """Kalman measurement update in Joseph (symmetric, PSD-preserving) form."""
    n = x_prior.shape[0]
    s = c @ cov_prior @ c.T + r
    gain = jnp.linalg.solve(s.T, (cov_prior @ c.T).T).T  # P C^T S^{-1}
    innovation = y - y_pred
    x_post = x_prior + gain @ innovation
    ikc = jnp.eye(n) - gain @ c
    cov_post = ikc @ cov_prior @ ikc.T + gain @ r @ gain.T
    return GaussianState(mean=x_post, cov=0.5 * (cov_post + cov_post.T)), innovation


# --------------------------------------------------------------------------- #
# Linear Kalman filter
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class KalmanFilter:
    """Recursive linear-Gaussian Kalman filter for ``x+ = A x + B u + w``, ``y = C x + D u + v``.

    Construct directly with the model and noise covariances (``q`` process, ``r``
    measurement; scalars/diagonals broadcast). A filter *step* corrects the prior
    with a prediction: `step` predicts from the previous posterior through
    the input and then updates with the new measurement.
    """

    a: Array
    b: Array
    c: Array
    q: ArrayLike
    r: ArrayLike
    d: Array | None = None

    def predict(self, state: GaussianState, u: ArrayLike = 0.0) -> GaussianState:
        """Time update: propagate the belief one step through the dynamics."""
        a = jnp.asarray(self.a, dtype=float)
        bu = jnp.asarray(self.b, dtype=float) @ jnp.atleast_1d(jnp.asarray(u, dtype=float))
        mean = a @ state.mean + bu
        cov = a @ state.cov @ a.T + _weight(self.q, a.shape[0], "q")
        return GaussianState(mean=mean, cov=0.5 * (cov + cov.T))

    def update(self, state: GaussianState, y: ArrayLike, u: ArrayLike = 0.0) -> GaussianState:
        """Measurement update: correct the belief with an observation ``y``."""
        c = jnp.asarray(self.c, dtype=float)
        y = jnp.atleast_1d(jnp.asarray(y, dtype=float))
        feed = (
            jnp.zeros_like(y)
            if self.d is None
            else jnp.asarray(self.d, dtype=float) @ jnp.atleast_1d(jnp.asarray(u, dtype=float))
        )
        y_pred = c @ state.mean + feed
        post, _ = _joseph_update(
            state.mean, state.cov, c, _weight(self.r, c.shape[0], "r"), y, y_pred
        )
        return post

    def step(self, state: GaussianState, u: ArrayLike, y: ArrayLike) -> GaussianState:
        """One predict-then-update cycle (previous posterior, input, new measurement)."""
        return self.update(self.predict(state, u), y, u)

    def filter(self, state0: GaussianState, us: Array, ys: Array) -> GaussianState:
        """Run the filter over input/measurement sequences; return the belief trajectory.

        ``us`` and ``ys`` have a leading time axis of equal length ``T``; the
        returned `GaussianState` has a leading time axis of length ``T`` on
        ``mean`` and ``cov``.
        """

        def body(
            state: GaussianState, uy: tuple[Array, Array]
        ) -> tuple[GaussianState, GaussianState]:
            u, y = uy
            new = self.step(state, u, y)
            return new, new

        _, traj = jax.lax.scan(body, state0, (jnp.asarray(us, float), jnp.asarray(ys, float)))
        return traj

    def steady_state_gain(self) -> Array:
        """The steady-state Kalman update gain (the dual-DARE solution)."""
        gain, _ = kalman_gain(
            jnp.asarray(self.a, float),
            jnp.asarray(self.c, float),
            _weight(self.q, self.a.shape[0], "q"),
            _weight(self.r, self.c.shape[0], "r"),
        )
        return gain


# --------------------------------------------------------------------------- #
# Extended Kalman filter (autodiff linearization)
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class ExtendedKalmanFilter:
    """Kalman filter on the exact autodiff linearization of a nonlinear model.

    The discrete transition ``f(x, u) -> x+`` and measurement ``h(x) -> y`` are
    arbitrary differentiable callables; the filter linearizes them on the fly with
    `jax.jacobian` (``A = df/dx``, ``C = dh/dx``). For a continuous plant,
    pass a one-step integrator as ``f`` (e.g., a wrapped
    `fugacio.sim.dynamics.odeint_final`).
    """

    f: Callable[[Array, Array], Array]
    h: Callable[[Array], Array]
    q: ArrayLike
    r: ArrayLike

    def predict(self, state: GaussianState, u: ArrayLike = 0.0) -> GaussianState:
        """Time update: push the belief through ``f`` and propagate covariance via ``df/dx``."""
        u = jnp.atleast_1d(jnp.asarray(u, dtype=float))
        mean = self.f(state.mean, u)
        a = jax.jacobian(lambda x: self.f(x, u))(state.mean).reshape(mean.shape[0], -1)
        cov = a @ state.cov @ a.T + _weight(self.q, mean.shape[0], "q")
        return GaussianState(mean=mean, cov=0.5 * (cov + cov.T))

    def update(self, state: GaussianState, y: ArrayLike) -> GaussianState:
        """Measurement update: fold in ``y`` through the linearized ``dh/dx`` (Joseph form)."""
        y = jnp.atleast_1d(jnp.asarray(y, dtype=float))
        y_pred = jnp.atleast_1d(self.h(state.mean))
        c = jax.jacobian(lambda x: jnp.atleast_1d(self.h(x)))(state.mean).reshape(
            y_pred.shape[0], -1
        )
        post, _ = _joseph_update(
            state.mean, state.cov, c, _weight(self.r, y_pred.shape[0], "r"), y, y_pred
        )
        return post

    def step(self, state: GaussianState, u: ArrayLike, y: ArrayLike) -> GaussianState:
        """One predict-then-update cycle for input ``u`` and measurement ``y``."""
        return self.update(self.predict(state, u), y)

    def filter(self, state0: GaussianState, us: Array, ys: Array) -> GaussianState:
        """Run the EKF over input/measurement sequences; return the belief trajectory."""

        def body(
            state: GaussianState, uy: tuple[Array, Array]
        ) -> tuple[GaussianState, GaussianState]:
            u, y = uy
            new = self.step(state, u, y)
            return new, new

        _, traj = jax.lax.scan(body, state0, (jnp.asarray(us, float), jnp.asarray(ys, float)))
        return traj


# --------------------------------------------------------------------------- #
# Unscented Kalman filter (scaled unscented transform)
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class UnscentedKalmanFilter:
    """Sigma-point (unscented) Kalman filter for a nonlinear model.

    Propagates ``2n + 1`` deterministic sigma points through the true nonlinear
    transition ``f(x, u)`` and measurement ``h(x)`` and reconstructs the Gaussian
    by weighted moments: no Jacobians, and accurate to higher order than the EKF
    for strongly nonlinear maps. ``alpha``/``beta``/``kappa`` are the standard
    spread parameters.
    """

    f: Callable[[Array, Array], Array]
    h: Callable[[Array], Array]
    q: ArrayLike
    r: ArrayLike
    alpha: float = field(default=1e-3)
    beta: float = field(default=2.0)
    kappa: float = field(default=0.0)

    def _weights(self, n: int) -> tuple[Array, Array, float]:
        lam = self.alpha**2 * (n + self.kappa) - n
        wm = jnp.concatenate(
            [jnp.array([lam / (n + lam)]), jnp.full((2 * n,), 1.0 / (2.0 * (n + lam)))]
        )
        wc = wm.at[0].add(1.0 - self.alpha**2 + self.beta)
        return wm, wc, lam

    def _sigma_points(self, mean: Array, cov: Array, lam: float) -> Array:
        n = mean.shape[0]
        # Factor the correlations, so that the shift which keeps a semidefinite covariance
        # factorable is small next to every state's own spread.
        var = jnp.diag(cov)
        spread = jnp.where(var > 0.0, jnp.sqrt(jnp.where(var > 0.0, var, 1.0)), 0.0)
        unit = jnp.where(spread > 0.0, spread, 1.0)
        correlation = cov / unit[:, None] / unit
        correlation = jnp.where(jnp.eye(n, dtype=bool), 1.0 + 1e-12, correlation)
        sqrt = jnp.sqrt(n + lam) * spread[:, None] * jnp.linalg.cholesky(correlation)
        pts = [mean]
        for i in range(n):
            pts.append(mean + sqrt[:, i])
        for i in range(n):
            pts.append(mean - sqrt[:, i])
        return jnp.stack(pts, axis=0)

    def predict(self, state: GaussianState, u: ArrayLike = 0.0) -> GaussianState:
        """Time update: propagate the sigma points through ``f`` and rebuild the Gaussian."""
        u = jnp.atleast_1d(jnp.asarray(u, dtype=float))
        n = state.mean.shape[0]
        wm, wc, lam = self._weights(n)
        sig = self._sigma_points(state.mean, state.cov, lam)
        prop = jax.vmap(lambda x: self.f(x, u))(sig)
        mean = wm @ prop
        dev = prop - mean
        cov = jnp.einsum("i,ij,ik->jk", wc, dev, dev) + _weight(self.q, n, "q")
        return GaussianState(mean=mean, cov=0.5 * (cov + cov.T))

    def update(self, state: GaussianState, y: ArrayLike) -> GaussianState:
        """Measurement update: fold in ``y`` via the sigma-point output cross-covariance."""
        y = jnp.atleast_1d(jnp.asarray(y, dtype=float))
        n = state.mean.shape[0]
        wm, wc, lam = self._weights(n)
        sig = self._sigma_points(state.mean, state.cov, lam)
        ypts = jax.vmap(lambda x: jnp.atleast_1d(self.h(x)))(sig)
        y_mean = wm @ ypts
        dy = ypts - y_mean
        dx = sig - state.mean
        p_yy = jnp.einsum("i,ij,ik->jk", wc, dy, dy) + _weight(self.r, y_mean.shape[0], "r")
        p_xy = jnp.einsum("i,ij,ik->jk", wc, dx, dy)
        gain = jnp.linalg.solve(p_yy.T, p_xy.T).T
        mean = state.mean + gain @ (y - y_mean)
        cov = state.cov - gain @ p_yy @ gain.T
        return GaussianState(mean=mean, cov=0.5 * (cov + cov.T))

    def step(self, state: GaussianState, u: ArrayLike, y: ArrayLike) -> GaussianState:
        """One predict-then-update cycle for input ``u`` and measurement ``y``."""
        return self.update(self.predict(state, u), y)

    def filter(self, state0: GaussianState, us: Array, ys: Array) -> GaussianState:
        """Run the UKF over input/measurement sequences; return the belief trajectory."""

        def body(
            state: GaussianState, uy: tuple[Array, Array]
        ) -> tuple[GaussianState, GaussianState]:
            u, y = uy
            new = self.step(state, u, y)
            return new, new

        _, traj = jax.lax.scan(body, state0, (jnp.asarray(us, float), jnp.asarray(ys, float)))
        return traj


# --------------------------------------------------------------------------- #
# Moving-horizon estimation (estimation as optimization)
# --------------------------------------------------------------------------- #
class MHEResult(NamedTuple):
    """Outcome of `moving_horizon_estimate`.

    Attributes:
        x: Estimate of the state at the *end* of the window (the current state).
        trajectory: The full estimated state trajectory over the window ``(N, n)``.
        x0: The estimated state at the start of the window.
        noise: The estimated process-noise sequence ``(N - 1, n)``.
        report: A `fugacio.thermo.SolveReport` for the optimization. If it failed in
            compiled code, the estimates are NaN.
    """

    x: Array
    trajectory: Array
    x0: Array
    noise: Array
    report: SolveReport


def moving_horizon_estimate(
    f: Callable[[Array, Array], Array],
    h: Callable[[Array], Array],
    us: Array,
    ys: Array,
    x_prior: Array,
    *,
    q: ArrayLike,
    r: ArrayLike,
    p0: ArrayLike,
    state_bounds: tuple[ArrayLike, ArrayLike] | None = None,
    max_iter: int = 50,
) -> MHEResult:
    """Estimate the current state by fitting the model to a window of measurements.

    Minimizes the arrival cost plus the stage costs over a window of ``N``
    measurements::

        ||x0 - x_prior||^2_{P0^{-1}}
            + sum_k ||w_k||^2_{Q^{-1}} + sum_k ||y_k - h(x_k)||^2_{R^{-1}}

    subject to ``x_{k+1} = f(x_k, u_k) + w_k`` and the optional box ``state_bounds`` on
    every state. The decision variables are the states themselves, and the process noise
    follows from them. A Gauss-Newton method solves a quadratic program per iteration, so
    a linear model takes one or two. For a linear-Gaussian model with no bounds, the
    result is the Kalman filter's posterior mean.

    The estimate is differentiable, by the implicit function theorem, in every argument
    and in whatever ``f`` and ``h`` close over.

    Args:
        f: Discrete transition ``f(x, u) -> x+``.
        h: Measurement map ``h(x) -> y``.
        us: Window inputs ``(N - 1, m)``.
        ys: Window measurements ``(N, p)``.
        x_prior: Prior mean of the window's first state ``(n,)``.
        q: Process-noise covariance ``(n, n)`` (scalar/diagonal broadcast). It must be
            positive definite, as must ``r`` and ``p0``.
        r: Measurement-noise covariance ``(p, p)`` (scalar/diagonal broadcast).
        p0: Arrival-cost covariance ``(n, n)`` on ``x0 - x_prior``.
        state_bounds: Optional ``(lower, upper)`` box on every state in the window. Each
            side is a scalar or has one entry per state, and can be infinite.
        max_iter: Cap on Gauss-Newton iterations.

    Returns:
        An `MHEResult`.

    Raises:
        ValueError: If the shapes of the window's inputs and measurements don't match.
        ConvergenceError: If a concrete optimization fails.
    """
    us = jnp.asarray(us, dtype=float)
    ys = jnp.asarray(ys, dtype=float)
    x_prior = jnp.atleast_1d(jnp.asarray(x_prior, dtype=float))
    if us.ndim != 2 or ys.ndim != 2 or us.shape[0] != ys.shape[0] - 1:
        raise ValueError(
            "us must have shape (N - 1, m) and ys must have shape (N, p), "
            f"got {us.shape} and {ys.shape}"
        )
    n, horizon = x_prior.shape[0], ys.shape[0]

    def whitener(cov: ArrayLike, dim: int, name: str) -> Array:
        """``W`` with ``W^T W`` equal to the inverse covariance."""
        root = jnp.linalg.cholesky(_weight(cov, dim, name))
        return solve_triangular(root, jnp.eye(dim), lower=True)

    w_q, w_r, w_p = whitener(q, n, "q"), whitener(r, ys.shape[1], "r"), whitener(p0, n, "p0")

    def noise_of(traj: Array) -> Array:
        return traj[1:] - jax.vmap(f)(traj[:-1], us)

    def residual(z: Array) -> Array:
        """Whitened residuals, whose sum of squares is the cost."""
        traj = z.reshape(horizon, n)
        misfit = ys - jax.vmap(lambda x: jnp.atleast_1d(h(x)))(traj)
        parts = [w_p @ (traj[0] - x_prior), noise_of(traj) @ w_q.T, misfit @ w_r.T]
        return jnp.concatenate([part.ravel() for part in parts])

    def predict(x: Array, u: Array) -> tuple[Array, Array]:
        x_next = f(x, u)
        return x_next, x_next

    _, rest = jax.lax.scan(predict, x_prior, us)
    start = jnp.concatenate([x_prior[None, :], rest]).ravel()
    lower, upper = (-jnp.inf, jnp.inf) if state_bounds is None else state_bounds
    low, up = (
        jnp.tile(jnp.broadcast_to(jnp.asarray(side, dtype=float), (n,)), horizon)
        for side in (lower, upper)
    )
    # Hoist the traced values that the residual closes over, so that the solution can be
    # differentiated with respect to them.
    residual_fn, values = jax.closure_convert(residual, start)
    z, report = _bounded_least_squares(residual_fn, start, values, low, up, max_iter)
    require_converged(report, "moving-horizon estimate")
    z = nan_unless_converged(z, report)
    traj = z.reshape(horizon, n)
    return MHEResult(x=traj[-1], trajectory=traj, x0=traj[0], noise=noise_of(traj), report=report)


def _bounded_least_squares(
    residual: Callable[..., Array],
    start: Array,
    values: Any,
    low: Array,
    up: Array,
    max_iter: int,
) -> tuple[Array, SolveReport]:
    """Minimize ``0.5 ||residual(z, *values)||^2`` over the box ``low <= z <= up``.

    Gauss-Newton with a line search. Each step solves the linearized problem in the box, so
    it's zero only at a point that satisfies the optimality conditions.
    """
    tol = 1e-9
    size = start.shape[0]
    fixed, lo, hi = jax.lax.stop_gradient((values, low, up))

    def cost(z: Array) -> Array:
        return 0.5 * jnp.sum(residual(z, *fixed) ** 2)

    def cond(carry: tuple[Array, Array, Array, Array]) -> Array:
        z, step, i, stalled = carry
        return (step > tol) & (i < max_iter) & ~stalled & jnp.all(jnp.isfinite(z))

    def body(carry: tuple[Array, Array, Array, Array]) -> tuple[Array, Array, Array, Array]:
        z, _, i, _ = carry
        r, jac = residual(z, *fixed), jax.jacfwd(residual)(z, *fixed)
        gradient = jac.T @ r
        qp = solve_qp_canonical(jac.T @ jac, gradient, jnp.eye(size), lo - z, hi - z)
        dz = jnp.where(qp.converged, qp.x, jnp.nan)
        slope, c0 = jnp.vdot(gradient, dz), cost(z)

        def search(state: tuple[Array, Array]) -> Array:
            alpha, trial = state
            # Allow for roundoff in the cost, or the last steps would be rejected.
            enough = trial <= c0 + 1e-4 * alpha * slope + 1e-14 * (1.0 + c0)
            return ~enough & (alpha > 1e-8)

        def shrink(state: tuple[Array, Array]) -> tuple[Array, Array]:
            alpha = 0.5 * state[0]
            return alpha, cost(z + alpha * dz)

        alpha, _ = jax.lax.while_loop(search, shrink, (jnp.asarray(1.0), cost(z + dz)))
        step = jnp.max(jnp.abs(dz) / (1.0 + jnp.abs(z)))
        return jnp.clip(z + alpha * dz, lo, hi), step, i + 1, alpha <= 1e-8

    z0 = jnp.clip(jax.lax.stop_gradient(start), lo, hi)
    z, step, iterations, _ = jax.lax.while_loop(
        cond, body, (z0, jnp.asarray(jnp.inf), jnp.asarray(0), jnp.asarray(False))
    )
    # The last full step measures the distance to the optimum in the units of the state.
    report = residual_report(step[None], tol, iterations=iterations, step_norm=step)
    report = report._replace(
        status=jnp.where(jnp.any(lo > hi), SolveStatus.INFEASIBLE, report.status)
    )

    def objective(zz: Array, args: Any) -> Array:
        return 0.5 * jnp.sum(residual(zz, *args) ** 2)

    slope = jax.grad(objective)(z, fixed)
    near = 1e-9 * (1.0 + jnp.abs(z))
    at_low = jnp.where((z - lo <= near) & (slope > 0.0) | (lo == hi), 1.0, 0.0)
    at_up = jnp.where((hi - z <= near) & (slope < 0.0) & (lo != hi), 1.0, 0.0)

    def optimality(zz: Array, theta: Any) -> Array:
        args, lower, upper, pins = theta
        free = 1.0 - pins[0] - pins[1]
        lower = jnp.where(jnp.isfinite(lower), lower, 0.0)
        upper = jnp.where(jnp.isfinite(upper), upper, 0.0)
        return (
            free * jax.grad(objective)(zz, args) + pins[0] * (zz - lower) + pins[1] * (zz - upper)
        )

    solution = implicit_solution(
        optimality,
        jax.lax.stop_gradient(z),
        (values, low, up, jax.lax.stop_gradient((at_low, at_up))),
        report.converged,
    )
    return solution, report


__all__ = [
    "ExtendedKalmanFilter",
    "GaussianState",
    "KalmanFilter",
    "MHEResult",
    "UnscentedKalmanFilter",
    "moving_horizon_estimate",
]
