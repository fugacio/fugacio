"""Differentiable time integration of ordinary differential equations.

Everything in `fugacio.sim` up to here is *steady state*: a flash, a column,
a recycle loop is the solution of an algebraic system. Dynamics adds the missing
dimension (time) and with it the question every real plant asks: not just
*where* does the process settle, but *how* does it get there, how fast, and is
the path stable. This module is the engine for that: a small, self-contained,
end-to-end-differentiable ODE integrator written against `jax.numpy`.

Two complementary drivers are provided, and the split is deliberate:

* `odeint`: a **fixed output grid** integrator built on
  `jax.lax.scan`. Because the step pattern is static, it is differentiable
  in *both* directions out of the box (forward- and reverse-mode), returns the
  whole trajectory at the requested times, and is the workhorse for simulating
  dynamic flowsheets where a uniform sampling grid is wanted anyway. Several
  steppers are available: explicit Euler, classical RK4, the Dormand-Prince
  5(4) stages used as a fixed step, and three implicit methods for stiff systems:
  implicit Euler, the trapezoidal rule, and TR-BDF2. Each implicit step is solved by a damped Newton
  iteration that checks its own convergence, and it's differentiated implicitly.
* `integrate`: an **adaptive-step** Dormand-Prince 5(4) integrator with an
  error-based step controller, for when only the final state matters and the
  system isn't stiff. You can't back-propagate through its data-dependent
  `jax.lax.while_loop`, so a hand-written ``custom_vjp`` records the accepted steps
  and applies the adjoint of each one in reverse. That gives the gradient of the
  computed solution itself. A *continuous* adjoint would integrate the state backward
  in time instead, which is unstable for any process that settles.

Neither driver passes a failure off as a solution. A step that doesn't converge, or a
march that runs out of steps, gives NaN with NaN derivatives.

Both accept an arbitrary JAX pytree as the state ``y`` and an arbitrary pytree of
differentiable parameters ``theta``; they are flattened internally with
`jax.flatten_util.ravel_pytree`, so you integrate in the natural shape of
your problem (a dict of unit holdups, a `Stream`, a
bare vector) and differentiate with respect to parameters in their natural shape.
"""

from __future__ import annotations

from collections.abc import Callable
from functools import partial
from typing import Any, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array
from jax.flatten_util import ravel_pytree
from jax.scipy.linalg import lu_factor, lu_solve

from fugacio.sim.compilation import make_room
from fugacio.sim.numerics import only_if
from fugacio.thermo._iteration import is_traced
from fugacio.thermo.diagnostics import FugacioWarning, SolveReport, SolveStatus, warn_caller
from fugacio.thermo.implicit import implicit_solution

ArrayLike = Array | float

#: A right-hand side ``f(t, y, theta) -> dy`` returning the time derivative of the
#: state pytree ``y`` (same structure as ``y``). ``t`` is a scalar and ``theta`` is
#: an arbitrary differentiable parameter pytree (or ``None``).
RHS = Callable[[Array, Any, Any], Any]

#: The flattened form used by the numeric core: ``f(t, y_flat) -> dy_flat``.
_FlatRHS = Callable[[Array, Array], Array]


def _flatten(func: RHS, y0: Any, theta: Any) -> tuple[_FlatRHS, Array, Callable[[Array], Any]]:
    """Flatten an ODE to ``(f(t, y_flat), y0_flat, unravel)``."""

    def inexact(leaf: Any) -> Array:
        leaf = jnp.asarray(leaf)
        return leaf.astype(jnp.promote_types(leaf.dtype, jnp.asarray(0.0).dtype))

    y0 = jax.tree_util.tree_map(inexact, y0)
    flat0, unravel = ravel_pytree(y0)
    sizes = [leaf.size for leaf in jax.tree_util.tree_leaves(y0)]

    def f(t: Array, y: Array) -> Array:
        dy = func(t, unravel(y), theta)
        got = [jnp.size(leaf) for leaf in jax.tree_util.tree_leaves(dy)]
        if got != sizes:
            raise ValueError(
                f"the derivative must match the state: its leaves have sizes {got}, not {sizes}"
            )
        return ravel_pytree(dy)[0]

    return f, flat0, unravel


# --------------------------------------------------------------------------- #
# Explicit steppers (operate on a flat state vector)
# --------------------------------------------------------------------------- #
class _Tableau(NamedTuple):
    """Butcher tableau of an explicit Runge-Kutta method."""

    c: np.ndarray
    a: np.ndarray
    b: np.ndarray


# The second stage has no weight. It only shows `_Watch` how the slope depends on the state.
_EULER = _Tableau(np.zeros(2), np.array([[0.0, 0.0], [1.0, 0.0]]), np.array([1.0, 0.0]))
_RK4 = _Tableau(
    np.array([0.0, 0.5, 0.5, 1.0]),
    np.diag([0.5, 0.5, 1.0], k=-1),
    np.array([1.0, 2.0, 2.0, 1.0]) / 6.0,
)
# Dormand-Prince 5(4), the method behind MATLAB's ``ode45``.
_DOPRI5 = _Tableau(
    np.array([0.0, 1 / 5, 3 / 10, 4 / 5, 8 / 9, 1.0, 1.0]),
    np.array(
        [
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            [1 / 5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            [3 / 40, 9 / 40, 0.0, 0.0, 0.0, 0.0, 0.0],
            [44 / 45, -56 / 15, 32 / 9, 0.0, 0.0, 0.0, 0.0],
            [19372 / 6561, -25360 / 2187, 64448 / 6561, -212 / 729, 0.0, 0.0, 0.0],
            [9017 / 3168, -355 / 33, 46732 / 5247, 49 / 176, -5103 / 18656, 0.0, 0.0],
            [35 / 384, 0.0, 500 / 1113, 125 / 192, -2187 / 6784, 11 / 84, 0.0],
        ]
    ),
    np.array([35 / 384, 0.0, 500 / 1113, 125 / 192, -2187 / 6784, 11 / 84, 0.0]),
)
#: Weights of the embedded fourth-order solution.
_DOPRI5_B4 = np.array(
    [5179 / 57600, 0.0, 7571 / 16695, 393 / 640, -92097 / 339200, 187 / 2100, 1 / 40]
)


def _stages(tableau: _Tableau, f: _FlatRHS, t: Array, y: Array, dt: Array) -> Array:
    """Stage derivatives ``(stages, n)`` of one step.

    A scan over the stages compiles ``f`` once. Unrolled stages would compile it once
    each, which takes far longer than the integration when ``f`` contains a flash.
    """

    def stage(k: Array, row: tuple[Array, Array, Array]) -> tuple[Array, None]:
        i, c, a = row
        return k.at[i].set(f(t + c * dt, y + dt * (a @ k))), None

    size = tableau.c.shape[0]
    rows = (jnp.arange(size), jnp.asarray(tableau.c), jnp.asarray(tableau.a))
    k, _ = jax.lax.scan(stage, jnp.zeros((size, y.shape[0]), y.dtype), rows)
    return k


def _explicit_step(
    tableau: _Tableau, f: _FlatRHS, t: Array, y: Array, dt: Array
) -> tuple[Array, Array, Array]:
    """One step of an explicit Runge-Kutta method.

    Also returns how far apart the states and the slopes (times ``dt``) of two stages at the
    same time are, for `_Watch`.
    """
    k = _stages(tableau, f, t, y, dt)
    c = tableau.c
    i = max(i for i in range(1, len(c)) if c[i] == c[i - 1])
    moved = dt * (jnp.asarray(tableau.a[i] - tableau.a[i - 1]) @ k)
    change = dt * (k[i] - k[i - 1])
    return y + dt * (jnp.asarray(tableau.b) @ k), moved, change


def _dopri5_step_err(f: _FlatRHS, t: Array, y: Array, dt: Array) -> tuple[Array, Array]:
    """One Dormand-Prince step returning ``(y5, error)`` (5th-order step, embedded estimate)."""
    k = _stages(_DOPRI5, f, t, y, dt)
    return y + dt * (_DOPRI5.b @ k), dt * ((_DOPRI5.b - _DOPRI5_B4) @ k)


# --------------------------------------------------------------------------- #
# Implicit steppers for stiff systems (damped Newton, implicitly differentiated)
# --------------------------------------------------------------------------- #
def _damped_newton(g: Callable[[Array], Array], start: Array) -> tuple[Array, Array]:
    """Solve ``g(y) = 0`` by an error-oriented damped Newton iteration.

    Both the damping and the convergence test measure the Newton step, not the residual.
    The step estimates the error in ``y`` itself, however the equations are scaled, which
    matters for a stiff system, whose residual can be large next to a tiny error.

    Returns ``(y, converged)``.
    """
    tol, floor, max_iter = 1e-10, 1e-7, 50
    jacobian = jax.jacfwd(g)

    def size(step: Array, y: Array) -> Array:
        magnitude = jnp.maximum(jnp.abs(y), jnp.abs(start))
        largest = jnp.max(magnitude, initial=0.0)
        scale = jnp.maximum(magnitude, jnp.where(largest > 0.0, 1e-6 * largest, 1.0))
        return jnp.max(jnp.abs(step) / scale, initial=0.0)

    def cond(carry: tuple[Array, Array, Array, Array]) -> Array:
        _y, error, stalled, i = carry
        return (error > tol) & ~stalled & (i < max_iter)

    def body(carry: tuple[Array, Array, Array, Array]) -> tuple[Array, Array, Array, Array]:
        y, _, _, i = carry
        lu = lu_factor(jacobian(y))
        step = lu_solve(lu, -g(y))
        error = size(step, y)

        def contraction(alpha: Array) -> Array:
            """How far the step at the trial point has shrunk (natural monotonicity)."""
            ratio = size(lu_solve(lu, -g(y + alpha * step)), y) / error
            return jnp.where(jnp.isfinite(ratio), ratio, jnp.inf)

        def search(state: tuple[Array, Array]) -> Array:
            alpha, ratio = state
            return (error > tol) & (ratio > 1.0 - 0.5 * alpha) & (alpha > 1e-6)

        def shrink(state: tuple[Array, Array]) -> tuple[Array, Array]:
            alpha = 0.5 * state[0]
            return alpha, contraction(alpha)

        one = jnp.asarray(1.0)
        alpha, _ = jax.lax.while_loop(search, shrink, (one, contraction(one)))
        stalled = ~jnp.isfinite(error) | (alpha <= 1e-6)
        return jnp.where(stalled, y, y + alpha * step), error, stalled, i + 1

    init = (start, jnp.asarray(jnp.inf), jnp.asarray(False), jnp.asarray(0))
    y, error, stalled, _ = jax.lax.while_loop(cond, body, init)
    # Roundoff can stop the steps from shrinking just above the tolerance.
    return y, (error <= tol) | (stalled & (error <= floor))


def _implicit_step(f: _FlatRHS, t: Array, y: Array, dt: Array, *, weight: float) -> Array:
    """One step of ``y1 = y + dt ((1 - weight) f(t, y) + weight f(t + dt, y1))``.

    The result is NaN if the Newton iteration fails.
    """
    f_values, values = jax.closure_convert(f, t, y)

    def residual(y1: Array, theta: Any) -> Array:
        t0, y0, h, captured = theta
        slope = weight * f_values(t0 + h, y1, *captured)
        if weight < 1.0:
            slope = slope + (1.0 - weight) * f_values(t0, y0, *captured)
        return y1 - y0 - h * slope

    theta = (t, y, dt, values)
    fixed = jax.lax.stop_gradient(theta)
    root, converged = _damped_newton(lambda y1: residual(y1, fixed), fixed[1])
    y1 = implicit_solution(residual, jax.lax.stop_gradient(root), theta, converged)
    return only_if(converged, y1, theta)


def _implicit_euler_step(f: _FlatRHS, t: Array, y: Array, dt: Array) -> Array:
    """One backward-Euler step (first order, L-stable). Robust for stiff systems."""
    return _implicit_step(f, t, y, dt, weight=1.0)


def _trapezoidal_step(f: _FlatRHS, t: Array, y: Array, dt: Array) -> Array:
    """One trapezoidal (Crank-Nicolson) step (second order, A-stable)."""
    return _implicit_step(f, t, y, dt, weight=0.5)


#: The part of a TR-BDF2 step that the trapezoidal rule covers. With this value, both
#: stages have the same implicit weight, and the method is L-stable.
_GAMMA = 2.0 - 2.0**0.5


def _tr_bdf2_step(f: _FlatRHS, t: Array, y: Array, dt: Array) -> Array:
    """One TR-BDF2 step (second order, L-stable).

    The trapezoidal rule takes the state to ``t + _GAMMA * dt``, and the second-order
    backward difference through both points takes it to the end.
    """
    middle = _implicit_step(f, t, y, _GAMMA * dt, weight=0.5)
    ahead = 1.0 / (_GAMMA * (2.0 - _GAMMA))
    # The backward difference is an implicit Euler step from a point between the two.
    behind = y + ahead * (middle - y)
    rest = (1.0 - _GAMMA) / (2.0 - _GAMMA) * dt
    return _implicit_step(f, t + dt - rest, behind, rest, weight=1.0)


_EXPLICIT_TABLEAUS = {"euler": _EULER, "rk4": _RK4, "dopri5": _DOPRI5}
_IMPLICIT_STEPPERS: dict[str, Callable[..., Array]] = {
    "implicit_euler": _implicit_euler_step,
    "trapezoidal": _trapezoidal_step,
    "tr_bdf2": _tr_bdf2_step,
}

#: Names of the implicit (stiff-capable) fixed-step methods.
IMPLICIT_METHODS = tuple(_IMPLICIT_STEPPERS)
#: Names of every method understood by `odeint`.
FIXED_METHODS = (*_EXPLICIT_TABLEAUS, *IMPLICIT_METHODS)


# --------------------------------------------------------------------------- #
# Steps that are too long for an explicit method
# --------------------------------------------------------------------------- #
class StepSizeWarning(FugacioWarning):
    """A fixed step was too long, so the path is wrong or stops at NaN."""


#: Step over the fastest time constant above which each explicit method is unstable.
_LONGEST_STEP = {"euler": 2.0, "rk4": 2.75, "dopri5": 2.75}
#: Consecutive unstable steps that count. A short upset can also cause a few.
_PATIENCE = 10


class _Watch(NamedTuple):
    """What the steps of an explicit method say about their own length.

    Two stages at the same time differ only in their states, so the ratio of the change of
    slope to the change of state estimates the step over the fastest time constant. Beyond
    a limit, the method no longer follows that part of the system. The path then grows,
    oscillates, or even settles smoothly at a state that isn't steady.
    """

    scale: Array
    run: Array
    longest_run: Array

    @classmethod
    def start(cls, y0: Array) -> _Watch:
        return cls(jnp.abs(y0), jnp.asarray(0), jnp.asarray(0))

    def update(self, limit: float, y: Array, moved: Array, change: Array) -> _Watch:
        scale = jnp.maximum(self.scale, jnp.abs(y))
        unit = jnp.where(scale > 0.0, scale, 1.0)
        state = jnp.max(jnp.abs(moved) / unit, initial=0.0)
        slope = jnp.max(jnp.abs(change) / unit, initial=0.0)
        ratio = slope / jnp.where(state > 0.0, state, 1.0)
        # Differences near roundoff say nothing. A controller at its limits can hold a loop
        # in a cycle that isn't there, although no step is much beyond the limit.
        unstable = (slope > 1e-6) & (ratio > limit) | (slope > 1e-2) & (ratio > 1.0)
        run = jnp.where(unstable, self.run + 1, 0)
        return _Watch(scale, run, jnp.maximum(self.longest_run, run))


def _warn_about_steps(
    method: str, substeps: int, ts: Array, path: Array, watch: _Watch | None
) -> None:
    """Warn if a concrete path stopped at NaN, or if its steps were too long."""
    if is_traced((ts, path, watch)):
        return
    finite = np.all(np.isfinite(np.asarray(path)), axis=1)
    unstable = watch is not None and int(watch.longest_run) >= _PATIENCE
    if not finite[0] or (finite.all() and not unstable):
        return
    if finite.all():
        message = (
            f"a step of {method} is too long for the fastest part of the system, so the path can "
            "be wrong, even if it settles"
        )
    else:
        failed = float(ts[int(np.argmin(finite))])
        message = f"the path stops before t = {failed:.4g}, where a step of {method} failed"
    message += f". Raise substeps, which is {substeps}"
    if watch is not None:
        message += ', or use method="tr_bdf2"'
    warn_caller(StepSizeWarning(message))


# --------------------------------------------------------------------------- #
# Fixed output-grid integrator (scan-based; differentiable both ways)
# --------------------------------------------------------------------------- #
def odeint(
    func: RHS,
    y0: Any,
    ts: Array,
    theta: Any = None,
    *,
    method: str = "rk4",
    substeps: int = 1,
) -> Any:
    """Integrate ``dy/dt = func(t, y)`` over the output grid ``ts``.

    The state is advanced from ``ts[0]`` to ``ts[-1]``, taking ``substeps`` uniform
    inner steps of the chosen ``method`` between successive output points, and the
    state is recorded at every entry of ``ts``. Because the step pattern is static
    the whole integration is an ordinary `jax.lax.scan`, hence differentiable in
    forward *and* reverse mode with respect to ``y0``, ``ts``, ``theta``, and whatever
    ``func`` closes over.

    Args:
        func: Right-hand side ``func(t, y) -> dy`` (``dy`` matches ``y``'s
            pytree structure).
        y0: Initial state pytree at ``ts[0]``.
        ts: 1-D array of strictly increasing output times (length >= 2).
        theta: Optional differentiable parameter pytree forwarded to ``func``.
        method: One of `FIXED_METHODS`: ``"euler"``, ``"rk4"`` (default),
            ``"dopri5"``, or an implicit method for a stiff system. ``"tr_bdf2"`` is second
            order and settles at once in a step much longer than the fastest time constant.
            ``"implicit_euler"`` does too, but is first order. ``"trapezoidal"`` is second
            order, but it rings there.
        substeps: Number of inner integration steps per output interval (>= 1);
            raise it to cut discretization error without densifying ``ts``.

    Returns:
        The trajectory as a pytree of the same structure as ``y0`` with a leading
        time axis of length ``len(ts)`` on each leaf (so ``out[k]`` is the state at
        ``ts[k]``). If an implicit step doesn't converge, every state from there on is
        NaN.

    Warns:
        StepSizeWarning: If an eager path stops at NaN, or if the steps are too long for an
            explicit method, which can then settle at a wrong state.

    Raises:
        ValueError: If ``method`` is unknown, ``substeps`` is below 1, ``ts`` isn't 1-D,
            or ``func`` returns a derivative that doesn't match the state.
    """
    if method not in FIXED_METHODS:
        raise ValueError(f"unknown method {method!r}; choose one of {FIXED_METHODS}")
    if substeps < 1:
        raise ValueError("substeps must be >= 1")
    ts = jnp.asarray(ts, dtype=float)
    if ts.ndim != 1 or ts.shape[0] < 1:
        raise ValueError(f"ts must be a 1-D array of times, got shape {ts.shape}")
    make_room()  # Each new right-hand side is a new program.
    f, flat0, unravel = _flatten(func, y0, theta)

    tableau = _EXPLICIT_TABLEAUS.get(method)
    Carry = tuple[Array, _Watch | None]

    def step(carry: tuple[Array, Carry], dt: Array) -> tuple[Array, Carry]:
        t, (y, watch) = carry
        if tableau is None:
            return t + dt, (_IMPLICIT_STEPPERS[method](f, t, y, dt), watch)
        y, moved, change = _explicit_step(tableau, f, t, y, dt)
        assert watch is not None
        seen = jax.lax.stop_gradient((y, moved, change))
        return t + dt, (y, watch.update(_LONGEST_STEP[method], *seen))

    def interval(carry: Carry, bounds: tuple[Array, Array]) -> tuple[Carry, Array]:
        t0, t1 = bounds
        dt = (t1 - t0) / substeps
        (_, carry), _ = jax.lax.scan(
            lambda inner, _: (step(inner, dt), None), (t0, carry), None, length=substeps
        )
        return carry, carry[0]

    start = None if tableau is None else _Watch.start(jax.lax.stop_gradient(flat0))
    (_, watch), ys_rest = jax.lax.scan(interval, (flat0, start), (ts[:-1], ts[1:]))
    ys_flat = jnp.concatenate([flat0[None, :], ys_rest], axis=0)
    _warn_about_steps(method, substeps, ts, ys_flat, watch)
    return jax.vmap(unravel)(ys_flat)


def odeint_final(
    func: RHS,
    y0: Any,
    t0: ArrayLike,
    t1: ArrayLike,
    theta: Any = None,
    *,
    method: str = "rk4",
    steps: int = 100,
) -> Any:
    """Integrate from ``t0`` to ``t1`` and return only the final state.

    A convenience wrapper over `odeint` for the common case of a single
    interval with ``steps`` uniform steps; differentiable in ``y0``, ``t0``, ``t1``, and
    ``theta``.

    Args:
        func: Right-hand side ``f(t, y, theta)``.
        y0: Initial state.
        t0: Start time.
        t1: End time.
        theta: Parameters.
        method: Fixed-step method of `odeint`.
        steps: Number of steps.

    Returns:
        The state at ``t1``.
    """
    ts = jnp.stack([jnp.asarray(t0, dtype=float), jnp.asarray(t1, dtype=float)])
    traj = odeint(func, y0, ts, theta, method=method, substeps=steps)
    return jax.tree_util.tree_map(lambda leaf: leaf[-1], traj)


# --------------------------------------------------------------------------- #
# Adaptive Dormand-Prince integrator with a discrete-adjoint custom_vjp
# --------------------------------------------------------------------------- #
class _Tape(NamedTuple):
    """The start of every accepted step."""

    t: Array  # (max_steps,)
    dt: Array  # (max_steps,)
    y: Array  # (max_steps, n)


class _March(NamedTuple):
    y: Array
    n_accepted: Array
    report: SolveReport
    tape: _Tape


def _error_norm(err: Array, y0: Array, y1: Array, rtol: float, atol: float) -> Array:
    """RMS error norm scaled by ``atol + rtol * max(|y0|, |y1|)`` (target <= 1 to accept)."""
    scale = atol + rtol * jnp.maximum(jnp.abs(y0), jnp.abs(y1))
    return jnp.sqrt(jnp.mean((err / scale) ** 2))


def _adaptive_solve(
    f: _FlatRHS,
    y0: Array,
    t0: Array,
    t1: Array,
    dt0: float,
    rtol: float,
    atol: float,
    max_steps: int,
    *,
    record: bool,
) -> _March:
    """Adaptive Dormand-Prince march from ``t0`` to ``t1``, with a tape if ``record``."""
    safety, min_factor, max_factor = 0.9, 0.2, 10.0
    direction = jnp.where(t1 >= t0, 1.0, -1.0)
    resolution = 4.0 * jnp.finfo(float).eps

    def cond(carry: tuple[Any, ...]) -> Array:
        t, _y, dt, n, _acc, _tape = carry
        # A step too small to change t can't make progress.
        moving = jnp.abs(dt) > resolution * jnp.abs(t)
        return (t != t1) & (n < max_steps) & moving

    def body(carry: tuple[Any, ...]) -> tuple[Any, ...]:
        t, y, dt, n, acc, tape = carry
        remaining = jnp.abs(t1 - t)
        last = jnp.abs(dt) >= remaining
        dt = jnp.where(last, remaining, jnp.abs(dt)) * direction
        y5, err = _dopri5_step_err(f, t, y, dt)
        enorm = _error_norm(err, y, y5, rtol, atol)
        accept = enorm <= 1.0
        # A nonfinite trial says nothing about the error, so take the largest cut.
        factor = safety * jnp.where(enorm > 0.0, enorm, 1e-10) ** (-0.2)
        factor = jnp.where(
            jnp.isfinite(enorm), jnp.clip(factor, min_factor, max_factor), min_factor
        )
        if record:
            entry = _Tape(t, dt, y)
            tape = jax.tree_util.tree_map(
                lambda store, v: store.at[acc].set(jnp.where(accept, v, store[acc])), tape, entry
            )
        t_new = jnp.where(accept, jnp.where(last, t1, t + dt), t)
        return t_new, jnp.where(accept, y5, y), dt * factor, n + 1, acc + accept, tape

    slots = max_steps if record else 0
    tape = _Tape(jnp.zeros(slots), jnp.zeros(slots), jnp.zeros((slots, y0.shape[0]), y0.dtype))
    init: tuple[Any, ...] = (
        t0,
        y0,
        jnp.asarray(dt0, dtype=float),
        jnp.asarray(0),
        jnp.asarray(0),
        tape,
    )
    t, y, _, n_steps, n_accepted, tape = jax.lax.while_loop(cond, body, init)
    # Without a finite step that is short enough, the march stalls.
    cause = jnp.where(n_steps >= max_steps, SolveStatus.MAX_ITERATIONS, SolveStatus.STALLED)
    status = jnp.where(t == t1, SolveStatus.CONVERGED, cause)
    status = jnp.where(jnp.all(jnp.isfinite(y)), status, SolveStatus.NONFINITE)
    remaining = jnp.where(t == t1, 0.0, (t1 - t) / jnp.where(t1 == t0, 1.0, t1 - t0))
    report = SolveReport(status, n_steps, remaining, jnp.asarray(0.0), jnp.asarray(-1))
    return _March(jnp.where(report.converged, y, jnp.nan), n_accepted, report, tape)


@partial(jax.custom_vjp, nondiff_argnums=(0, 1, 2, 3, 4))
def _adaptive_flat(
    f: Callable[..., Array],
    dt0: float,
    rtol: float,
    atol: float,
    max_steps: int,
    values: Any,
    y0: Array,
    t0: Array,
    t1: Array,
) -> tuple[Array, Array, SolveReport]:
    march = _adaptive_solve(
        lambda t, y: f(t, y, *values), y0, t0, t1, dt0, rtol, atol, max_steps, record=False
    )
    return march[:3]


def _adaptive_flat_fwd(
    f: Callable[..., Array],
    dt0: float,
    rtol: float,
    atol: float,
    max_steps: int,
    values: Any,
    y0: Array,
    t0: Array,
    t1: Array,
) -> tuple[tuple[Array, Array, SolveReport], tuple[Any, ...]]:
    march = _adaptive_solve(
        lambda t, y: f(t, y, *values), y0, t0, t1, dt0, rtol, atol, max_steps, record=True
    )
    return march[:3], (march, values, y0, t0, t1)


def _adaptive_flat_bwd(
    f: Callable[..., Array],
    _dt0: float,
    _rtol: float,
    _atol: float,
    _max_steps: int,
    res: tuple[Any, ...],
    cotangents: tuple[Array, ...],
) -> tuple[Any, Array, Array, Array]:
    """Discrete adjoint: pull the cotangent back through each accepted step, last to first.

    The step sizes are held fixed. A change in them would change the solution only within
    the error tolerance. The two end times enter through the flow at each end.
    """
    march, values, y0, t0, t1 = res
    y_bar = cotangents[0] * jnp.where(march.report.converged, 1.0, jnp.nan)

    def cond(carry: tuple[Array, Array, Any]) -> Array:
        return carry[0] > 0

    def body(carry: tuple[Array, Array, Any]) -> tuple[Array, Array, Any]:
        k, a, total = carry
        t, dt, y = jax.tree_util.tree_map(lambda store: store[k - 1], march.tape)
        _, pull = jax.vjp(
            lambda yy, vals: _explicit_step(_DOPRI5, lambda s, v: f(s, v, *vals), t, yy, dt)[0],
            y,
            values,
        )
        a, share = pull(a)
        return k - 1, a, jax.tree_util.tree_map(jnp.add, total, share)

    init = (march.n_accepted, y_bar, jax.tree_util.tree_map(jnp.zeros_like, values))
    _, y0_bar, values_bar = jax.lax.while_loop(cond, body, init)
    t0_bar = -jnp.vdot(y0_bar, f(t0, y0, *values))
    t1_bar = jnp.vdot(y_bar, f(t1, march.y, *values))
    return values_bar, y0_bar, t0_bar, t1_bar


_adaptive_flat.defvjp(_adaptive_flat_fwd, _adaptive_flat_bwd)


class ODEResult(NamedTuple):
    """Outcome of an adaptive `integrate` call.

    Attributes:
        y: Final state pytree at ``t1``, or NaN if the march didn't get there.
        n_accepted: Accepted steps.
        report: Report of the march. Its iterations are the attempted steps, and its
            residual is the fraction of the interval that's left. ``STALLED`` means that
            the steps became too small to go on, as they do where a solution blows up.
    """

    y: Any
    n_accepted: Array
    report: SolveReport

    @property
    def converged(self) -> Array:
        """Whether the march reached ``t1`` with a finite state."""
        return self.report.converged

    @property
    def n_steps(self) -> Array:
        """Attempted steps, accepted or not."""
        return self.report.iterations


def integrate(
    func: RHS,
    y0: Any,
    t0: ArrayLike,
    t1: ArrayLike,
    theta: Any = None,
    *,
    rtol: float = 1e-6,
    atol: float = 1e-9,
    dt0: float = 1e-3,
    max_steps: int = 10_000,
) -> ODEResult:
    """Adaptively integrate ``dy/dt = func(t, y, theta)`` from ``t0`` to ``t1``.

    Uses an explicit Dormand-Prince 5(4) embedded pair with an error-based step-size
    controller and returns only the final state.

    Reverse-mode gradients cover ``y0``, ``t0``, ``t1``, ``theta``, and whatever ``func``
    closes over. They come from the adjoint of the accepted steps, so they cost about as
    much as the integration and store its states, up to ``max_steps`` of them.
    Forward-mode derivatives aren't available. Use `odeint` for those.

    Prefer `odeint` when you want the whole trajectory on a fixed grid, and use its
    implicit methods for a stiff system. Prefer `integrate` when only the endpoint
    matters and the system isn't stiff.

    Args:
        func: Right-hand side ``func(t, y, theta) -> dy/dt``.
        y0: Initial state (any pytree).
        t0: Start time.
        t1: End time, which can be before ``t0``.
        theta: Parameters passed to ``func``.
        rtol: Relative error tolerance per step.
        atol: Absolute error tolerance per step, in the units of ``y``.
        dt0: Size of the first step to try, in the units of ``t``.
        max_steps: Cap on attempted steps.

    Returns:
        An `ODEResult`. Its state is NaN if ``max_steps`` ran out, or if the solution blew
        up before ``t1``.

    Raises:
        ValueError: If a tolerance, ``dt0``, or ``max_steps`` isn't positive, or if ``func``
            returns a derivative that doesn't match the state.
    """
    if rtol < 0.0 or atol < 0.0 or rtol + atol <= 0.0 or dt0 <= 0.0 or max_steps < 1:
        raise ValueError("tolerances, dt0, and max_steps must be positive")
    make_room()
    f, flat0, unravel = _flatten(func, y0, theta)
    start, end = jnp.asarray(t0, dtype=float), jnp.asarray(t1, dtype=float)
    f_values, values = jax.closure_convert(f, start, flat0)
    y_f, n_accepted, report = _adaptive_flat(
        f_values, dt0, rtol, atol, max_steps, values, flat0, start, end
    )
    return ODEResult(y=unravel(y_f), n_accepted=n_accepted, report=report)


__all__ = [
    "FIXED_METHODS",
    "IMPLICIT_METHODS",
    "ODEResult",
    "StepSizeWarning",
    "integrate",
    "odeint",
    "odeint_final",
]
