"""Differentiable numerical optimization for process design.

A flowsheet is differentiable end to end, so a design problem (minimize a cost,
maximize a yield, meet a purity at the least operating cost) is a smooth
optimization that gradients can solve directly. This module supplies the
optimizers, and it differentiates *through the optimum*: the solution
``x*(theta)`` of a parametric problem carries exact derivatives with respect to
the parameters ``theta``, by the implicit function theorem applied to the
optimality (KKT) conditions, exactly as `fugacio.thermo.implicit` differentiates a
converged flash.

Every entry point accepts an arbitrary JAX pytree as the decision variable (a dict
of operating conditions, a `Stream`, ...), so you optimize in the natural shape of
your problem.

* `minimize` handles bounds, equalities, and inequalities with one method,
  **sequential quadratic programming** (SQP). Each step solves a quadratic model of
  the Lagrangian under linearized constraints, with a quasi-Newton (BFGS) or an
  exact (Newton) Hessian, and a line search on a penalty function keeps the
  iteration from diverging. A trial point where the objective isn't finite is
  rejected, and no trial leaves the bounds.
* `least_squares` is a **Levenberg-Marquardt** method for sums of squares: data
  fitting, reconciliation, and several specifications at once.
* `argmin` returns just the optimal decision, and raises if there isn't one.

Variables, objective, and constraints are scaled internally, so the tolerances mean
the same for a temperature as for a flow, and for a cost in dollars as for one in
millions.

An eager call runs the iteration in Python around compiled evaluations. Pass
``jit=False`` to call the functions as they are instead, which is faster when they
run a whole flowsheet out of units that are already compiled.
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

from fugacio.sim.compilation import make_room
from fugacio.sim.qp import solve_qp_canonical
from fugacio.thermo._iteration import (
    is_traced,
    lift_captures,
    primal_call,
    ravel_floats,
    while_loop,
)
from fugacio.thermo.diagnostics import SolveReport, SolveStatus, require_converged
from fugacio.thermo.implicit import implicit_solution

ArrayLike = Array | float

#: A scalar objective ``f(x, theta) -> ()`` of the decision pytree ``x`` and a
#: differentiable parameter pytree ``theta``.
Objective = Callable[[Any, Any], Array]
#: A vector constraint map ``c(x, theta) -> (m,)`` (``= 0`` for equalities,
#: ``<= 0`` for inequalities).
Constraint = Callable[[Any, Any], Array]
#: A residual map ``r(x, theta) -> (m,)`` for least squares.
Residual = Callable[[Any, Any], Array]

_RUNNING = -1
_STEPS = 30
#: Sweeps in forward mode that take about as long as one in reverse mode.
_FORWARD_SWEEPS = 4


class Multipliers(NamedTuple):
    """Shadow prices: what relaxing each constraint would save.

    Relaxing constraint ``i`` by a small ``e`` lowers the optimal objective by
    ``e`` times its multiplier. An inactive constraint has a multiplier of zero.

    Attributes:
        equality: One per equality ``h = 0``; the objective changes by ``-e`` times it
            when the equality becomes ``h = e``.
        inequality: One per inequality ``g <= 0``, zero or more.
        lower: One per decision, in its shape, for the lower bound.
        upper: One per decision, in its shape, for the upper bound.
    """

    equality: Array
    inequality: Array
    lower: Any
    upper: Any


class OptimizeResult(NamedTuple):
    """Outcome of an optimization run.

    Attributes:
        x: The optimal decision variable, in the pytree structure of ``x0``. It's
            differentiable in ``theta``, and nonfinite in its derivatives when the
            optimization failed.
        fun: Objective value at ``x``.
        grad_norm: Largest entry of the projected gradient of the Lagrangian, in the
            scaled variables and relative to the size of the first gradient.
        constraint_violation: Largest constraint violation, in the constraint's own
            units (``0`` when unconstrained).
        report: A `SolveReport`. Its residual is the larger of the scaled optimality and
            feasibility errors.
        multipliers: Shadow prices of the constraints and bounds.
        at_bound: Where each decision ended, in the structure of ``x0``: -1 on its lower
            bound, 1 on its upper bound, and 0 in between. That includes a decision
            within ten times the tolerance of the bound. A bound that holds the
            optimum has a positive multiplier.
    """

    x: Any
    fun: Array
    grad_norm: Array
    constraint_violation: Array
    report: SolveReport
    multipliers: Multipliers
    at_bound: Any

    @property
    def converged(self) -> Array:
        """Whether ``x`` is feasible and satisfies the optimality conditions."""
        return self.report.converged

    @property
    def n_iter(self) -> Array:
        """Number of iterations taken."""
        return self.report.iterations

    def check(self) -> None:
        """Raise when optimization didn't reach a finite feasible stationary point."""
        status = self.report.status
        starts_badly = not is_traced(status) and bool(jnp.any(status == SolveStatus.NONFINITE))
        hint = (
            "the objective, a constraint, or a derivative isn't finite at the starting point"
            if starts_badly
            else ""
        )
        require_converged(self.report, "optimization", ("optimality", "feasibility"), hint=hint)


# --------------------------------------------------------------------------- #
# Problem setup
# --------------------------------------------------------------------------- #
class _Scales(NamedTuple):
    """Characteristic sizes: ``x = x_s * y``, ``f = f_s * F``, and ``c = c_s * C``."""

    x: Array
    f: Array
    c: Array


class _Point(NamedTuple):
    """Scaled objective, constraints, and their derivatives at one point."""

    f: Array
    c: Array
    g: Array
    jac: Array


def _bounds_to_flat(
    bounds: tuple[Any, Any] | None, unravel: Callable[[Array], Any], n: int
) -> tuple[Array, Array]:
    """Flatten a ``(lower, upper)`` bound pytree pair to flat vectors."""
    lower, upper = (None, None) if bounds is None else bounds
    return _broadcast_bound(lower, unravel, n, -jnp.inf), _broadcast_bound(
        upper, unravel, n, jnp.inf
    )


def _broadcast_bound(bound: Any, unravel: Callable[[Array], Any], n: int, fill: ArrayLike) -> Array:
    """Turn a scalar or pytree bound into a flat vector aligned with the decision vector.

    A single scalar broadcasts to every variable. A pytree bound matches the
    decision structure, and a ``None`` leaf leaves that variable unbounded on
    this side (``fill``), so the remaining bounds stay aligned with their
    variables.

    Raises:
        ValueError: If a pytree bound's structure doesn't match the decision's.
    """
    if bound is None:
        return jnp.full((n,), fill)
    leaves = jax.tree_util.tree_leaves(bound, is_leaf=lambda v: v is None)
    if len(leaves) == 1 and leaves[0] is not None and jnp.size(leaves[0]) == 1:
        return jnp.full((n,), jnp.reshape(jnp.asarray(leaves[0], dtype=float), ()))
    template = unravel(jnp.zeros(n))
    filled = jax.tree_util.tree_map(
        lambda b, x: jnp.broadcast_to(jnp.asarray(fill if b is None else b, dtype=float), x.shape),
        bound,
        template,
        is_leaf=lambda v: v is None,
    )
    flat, _ = ravel_pytree(filled)
    return flat


def _at_bound(
    x: Array, lower: Array, upper: Array, near: Array, unravel: Callable[[Array], Any]
) -> Any:
    """-1 for a decision on its lower bound, 1 on its upper bound, and 0 in between."""
    side = jnp.where(x <= lower + near, -1.0, jnp.where(x >= upper - near, 1.0, 0.0))
    return unravel(jax.lax.stop_gradient(side))


def _variable_scales(x0: Array, lower: Array, upper: Array) -> Array:
    """A typical size of each variable, from its starting value and its bounds."""
    width = upper - lower
    bounded = jnp.isfinite(width) & (width > 0.0)
    size = jnp.maximum(jnp.abs(x0), jnp.where(bounded, 1e-3 * width, 0.0))
    size = jnp.where(bounded, jnp.minimum(size, width), size)
    return jnp.where(size > 0.0, size, 1.0)


def _outward(size: Array) -> Array:
    """Reciprocal of a size, or 1 where there's nothing to scale."""
    return jnp.where(size > 0.0, size, 1.0)


# --------------------------------------------------------------------------- #
# Sequential quadratic programming
# --------------------------------------------------------------------------- #
# Smallest curvature that's told from zero, relative to the largest one.
_FLATTEST = 1e-20
# Longest step that measures a curvature, relative to the size of the variable.
_PROBE = 1e-3
# A slope that has fallen this far, relative to its largest value, has vanished.
_VANISHED = 1e-5
# Largest slope, relative to the constraint forces, that counts as balanced by them.
_BALANCED = 1e-3


class _State(NamedTuple):
    y: Array  # scaled variables
    at: _Point
    hessian: Array  # quasi-Newton model of the Lagrangian's Hessian
    fresh: Array  # whether that model is still the initial multiple of the identity
    restarted: Array  # whether the model was reduced to its diagonal, after a failed search
    doubtful: Array  # whether the search failed from here, with steep variables left
    peak: Array  # largest slope of the Lagrangian seen along each variable
    queue: Array  # variables along which the curvature remains to be measured here
    probe: Array  # length of the step that measures it, or 0 before the first one
    checked: Array  # whether that has been done here
    lam: Array  # multipliers of the scaled constraints
    penalty: Array  # weight of each constraint in the merit function
    relax: Array  # price of relaxing the linearized constraints
    hopeless: Array  # whether no step reduces a violation that remains
    status: Array
    iterations: Array
    errors: Array  # scaled stationarity and feasibility
    step: Array


class _Trial(NamedTuple):
    y: Array
    at: _Point
    alpha: Array
    accepted: Array
    tries: Array


def _violation(c: Array, equality: Array) -> Array:
    """How far each constraint is from being met."""
    return jnp.where(equality, jnp.abs(c), jnp.maximum(c, 0.0))


@jax.jit
def _quadratic_step(
    y: Array,
    at: _Point,
    hessian: Array,
    lower: Array,
    upper: Array,
    equality: Array,
    relax: Array,
) -> tuple[Array, Array, Array, Array]:
    """Minimize the quadratic model under the linearized constraints.

    One extra variable ``r`` between 0 and 1 relaxes every violated constraint by
    the same fraction, at a price, so that the step exists even where the
    linearized constraints contradict each other. Returns the step, the
    multipliers, ``r``, and whether the quadratic program converged.
    """
    n, m = y.size, at.c.size
    short = jnp.where(equality, at.c, jnp.maximum(at.c, 0.0))
    p = jnp.zeros((n + 1, n + 1)).at[:n, :n].set(hessian)
    p = p.at[n, n].set(1e-8 * relax)
    rows = jnp.zeros((m + n + 1, n + 1))
    rows = rows.at[:m, :n].set(at.jac).at[:m, n].set(-short)
    rows = rows.at[m:, :].set(jnp.eye(n + 1))
    # A model without curvature would otherwise send the step to infinity.
    reach = 10.0 * jnp.maximum(jnp.abs(y), 1.0)
    below, above = jnp.maximum(lower - y, -reach), jnp.minimum(upper - y, reach)
    # Curvatures many orders of magnitude apart are more than the solver can resolve, so
    # give every variable about the same one.
    curvature = jnp.diag(hessian)
    size = 1.0 / jnp.sqrt(jnp.maximum(curvature, _FLATTEST * jnp.max(curvature)))
    size = size / jnp.min(size)
    p = p.at[:n, :n].set(hessian * jnp.outer(size, size))
    rows = rows.at[:m, :n].set(at.jac * size)
    below, above = below / size, above / size
    low = jnp.concatenate([jnp.where(equality, -at.c, -jnp.inf), below, jnp.zeros(1)])
    high = jnp.concatenate([-at.c, above, jnp.ones(1)])
    solved = solve_qp_canonical(p, jnp.append(at.g * size, relax), rows, low, high, tol=1e-9)
    step = jnp.clip(solved.x[:n] * size, lower - y, upper - y)
    # A solution that's merely good still makes a good step.
    usable = solved.report.converged | (solved.report.residual_norm <= 1e-5)
    return step, solved.multipliers[:m], jnp.clip(solved.x[n], 0.0, 1.0), usable


@jax.jit
def _second_order_correction(trial_c: Array, at: _Point, lam: Array, equality: Array) -> Array:
    """The smallest step that takes the curvature out of the active constraints."""
    active = equality | (lam > 0.0) | (trial_c > 0.0)
    rows = jnp.where(active[:, None], at.jac, 0.0)
    return -jnp.linalg.lstsq(rows, jnp.where(active, trial_c, 0.0))[0]


@jax.jit
def _quasi_newton(hessian: Array, fresh: Array, s: Array, change: Array) -> Array:
    """Powell's damped BFGS update, which stays positive definite."""
    sy, ss, yy = jnp.vdot(s, change), jnp.vdot(s, s), jnp.vdot(change, change)
    # Give the first model the curvature that the first step measured.
    start = jnp.where(sy > 1e-10 * jnp.sqrt(ss * yy), yy / jnp.where(sy > 0.0, sy, 1.0), 0.0)
    hessian = jnp.where(fresh & (start > 0.0), start * jnp.eye(s.size), hessian)
    bs = hessian @ s
    sbs = jnp.vdot(s, bs)
    theta = jnp.where(sy >= 0.2 * sbs, 1.0, 0.8 * sbs / jnp.where(sbs == sy, 1.0, sbs - sy))
    blend = theta * change + (1.0 - theta) * bs
    updated = (
        hessian
        - jnp.outer(bs, bs) / jnp.where(sbs > 0.0, sbs, 1.0)
        + jnp.outer(blend, blend) / jnp.where(sbs > 0.0, jnp.vdot(s, blend), 1.0)
    )
    ok = (sbs > 0.0) & jnp.all(jnp.isfinite(updated))
    return jnp.where(ok, updated, hessian)


@jax.jit
def _measured(hessian: Array, j: Array, column: Array, last: Array) -> Array:
    """The model with a measured row and column ``j``, made convex after the ``last`` one."""
    updated = hessian.at[:, j].set(column).at[j, :].set(column)
    return jnp.where(last, _convexify(updated), updated)


@jax.jit
def _convexify(hessian: Array) -> Array:
    """A similar matrix with usefully positive curvature in every direction."""
    hessian = 0.5 * (hessian + hessian.T)
    # Make the largest entry of each row 1 first, so that the floor doesn't depend on the
    # units of the variables.
    size = jnp.ones(hessian.shape[0])
    for _ in range(8):
        largest = jnp.max(jnp.abs(hessian) / jnp.outer(size, size), axis=1)
        size = size * jnp.sqrt(jnp.where(largest > 0.0, largest, 1.0))
    values, vectors = jnp.linalg.eigh(hessian / jnp.outer(size, size))
    floor = 1e-8 * jnp.maximum(jnp.max(jnp.abs(values)), 1e-8)
    model = (vectors * jnp.maximum(jnp.abs(values), floor)) @ vectors.T
    return model * jnp.outer(size, size)


def _sqp(
    evaluate: Callable[[Array], _Point],
    value: Callable[[Array], tuple[Array, Array]],
    exact: Callable[[Array, Array], Array] | None,
    y0: Array,
    lower: Array,
    upper: Array,
    equality: Array,
    *,
    tol: float,
    max_iter: int,
) -> _State:
    """Run the SQP iteration on the scaled problem."""
    n, m = y0.size, equality.size

    def initial_model(g: Array) -> Array:
        """A model that sends the first step about a tenth of a characteristic size."""
        return jnp.eye(n) * jnp.maximum(10.0 * jnp.max(jnp.abs(g)), 1e-8)

    def begin(state: _State) -> tuple[Array, Array, Array, Array, _State]:
        """Solve the quadratic model, and test the current point with its multipliers."""
        y, at, before = state.y, state.at, state
        model = state.hessian if exact is None else _convexify(exact(y, state.lam))
        step, lam, relax, usable = _quadratic_step(
            y, at, model, lower, upper, equality, state.relax
        )
        slope = at.g + at.jac.T @ lam
        stationarity = jnp.max(jnp.abs(y - jnp.clip(y - slope, lower, upper)))
        gap = jnp.where(equality, 0.0, jnp.minimum(jnp.abs(lam), jnp.abs(at.c)))
        stationarity = jnp.maximum(stationarity, jnp.max(gap, initial=0.0))
        short = _violation(at.c, equality)
        feasibility = jnp.max(short, initial=0.0)
        gain = -(jnp.vdot(at.g, step) + 0.5 * jnp.vdot(step, model @ step))
        # A model that promises less than the objective can resolve is a stationary point.
        resolved = jnp.abs(gain) <= 1e-13 * (1.0 + jnp.abs(at.f))
        settled = (jnp.max(jnp.abs(step)) <= tol) | resolved
        done = usable & (feasibility <= tol) & (stationarity <= np.sqrt(tol)) & settled
        # A step can also be short because the model takes the curvature of one variable for
        # that of another. That shows in a slope that never fell, or in one that isn't small
        # next to the constraint forces that should balance it.
        pinned = ((y <= lower) & (slope > 0.0)) | ((y >= upper) & (slope < 0.0))
        peak = jnp.maximum(state.peak, jnp.abs(slope))
        forces = jnp.abs(at.jac.T) @ jnp.abs(lam)
        unbalanced = (forces > 0.0) & (jnp.abs(slope) > _BALANCED * forces)
        steep = ~pinned & ((jnp.abs(slope) > _VANISHED * peak) | unbalanced)
        unsure = jnp.any(steep) & ~state.checked & (exact is None)
        measuring = jnp.any(state.queue)
        queue = jnp.where((done | state.doubtful) & unsure, steep, False)
        queue = jnp.where(measuring, state.queue, queue)
        done = done & ~jnp.any(queue)
        hopeless = settled & (feasibility > tol) & (relax > 1e-3) & (state.relax >= 1e6)
        penalty = jnp.maximum(jnp.abs(lam), 0.5 * (state.penalty + jnp.abs(lam)))
        descent = jnp.vdot(at.g, step) - (1.0 - relax) * jnp.vdot(penalty, short)
        state = state._replace(
            lam=jnp.where(usable, lam, state.lam),
            penalty=jnp.where(usable, penalty, state.penalty),
            # Relaxing is a last resort, so raise its price until it stops.
            relax=jnp.where(relax > 1e-3, jnp.minimum(10.0 * state.relax, 1e10), state.relax),
            hopeless=usable & hopeless,
            peak=jnp.where(usable, peak, state.peak),
            errors=jnp.stack([stationarity, feasibility]),
            step=jnp.max(jnp.abs(step)),
        )
        # Fall back to the projected gradient when there's no usable model.
        plain = jnp.clip(y - at.g / initial_model(at.g)[0, 0], lower, upper) - y
        step = jnp.where(usable, step, plain)
        descent = jnp.where(usable, descent, jnp.vdot(at.g, plain))
        # Nothing but the queue changes until the last curvature is known.
        state = jax.tree_util.tree_map(
            lambda new, old: jnp.where(measuring, old, new), state, before
        )
        j = jnp.argmax(queue)
        slope = (at.g + at.jac.T @ state.lam)[j]
        first = jnp.minimum(jnp.abs(slope) / model[j, j], _PROBE * jnp.maximum(jnp.abs(y[j]), 1.0))
        length = jnp.where(state.probe > 0.0, state.probe, first)
        probe = jnp.zeros(n).at[j].set(jnp.where(slope > 0.0, -length, length))
        step = jnp.where(jnp.any(queue), probe, step)
        return step, descent, done, unsure, state._replace(queue=queue, probe=length)

    def measure(state: _State, change: Array) -> _State:
        """Put the change of the slopes over a probe into the model."""
        j = jnp.argmax(state.queue)
        slope = (state.at.g + state.at.jac.T @ state.lam)[j]
        longest = _PROBE * jnp.maximum(jnp.abs(state.y[j]), 1.0)
        finite = jnp.all(jnp.isfinite(change))
        # A change that's lost in the roundoff of the slope says nothing.
        clear = jnp.abs(change[j]) > 1e-6 * jnp.abs(slope)
        settled = ~finite | clear | (state.probe >= longest)
        queue = state.queue.at[j].set(~settled)
        last = ~jnp.any(queue)
        signed = jnp.where(slope > 0.0, -state.probe, state.probe)
        known = _measured(state.hessian, j, change / signed, last)
        use = settled & finite & jnp.all(jnp.isfinite(known))
        return state._replace(
            hessian=jnp.where(use, known, state.hessian),
            queue=queue,
            probe=jnp.where(settled, 0.0, jnp.minimum(1e4 * state.probe, longest)),
            checked=last,
            doubtful=jnp.asarray(False),
        )

    def search(step: Array, descent: Array, whole: Array, state: _State) -> _Trial:
        """Back off from the full step until the merit function falls enough.

        ``whole`` takes the step as it is.
        """

        def merit(at: _Point) -> Array:
            return at.f + jnp.vdot(state.penalty, _violation(at.c, equality))

        now = merit(state.at)
        slack = 1e-14 * (1.0 + jnp.abs(now))

        def attempt(y: Array, at: _Point, alpha: Array, tries: Array) -> _Trial:
            finite = jnp.all(jnp.stack([jnp.all(jnp.isfinite(part)) for part in at]))
            enough = merit(at) <= now + 1e-4 * alpha * jnp.minimum(descent, 0.0) + slack
            return _Trial(y, at, alpha, finite & enough, tries + 1)

        def unfinished(trial: _Trial) -> Array:
            return ~trial.accepted & (trial.tries < _STEPS) & ~whole

        def shorten(trial: _Trial) -> _Trial:
            correct = (trial.tries == 1) & jnp.all(jnp.isfinite(trial.at.c)) if m else False
            if m:
                fix = _second_order_correction(
                    jnp.where(jnp.isfinite(trial.at.c), trial.at.c, 0.0),
                    state.at,
                    state.lam,
                    equality,
                )
                small = jnp.linalg.norm(fix) <= jnp.linalg.norm(step)
                correct = correct & small & jnp.all(jnp.isfinite(fix))
            else:
                fix = jnp.zeros(n)
            # The minimum of a parabola through what's known, within limits.
            rise = merit(trial.at) - now - trial.alpha * descent
            ideal = -0.5 * descent * trial.alpha**2 / jnp.where(rise > 0.0, rise, 1.0)
            ideal = jnp.where(jnp.isfinite(rise) & (rise > 0.0), ideal, 0.25 * trial.alpha)
            alpha = jnp.clip(ideal, 0.1 * trial.alpha, 0.5 * trial.alpha)
            alpha = jnp.where(correct, trial.alpha, alpha)
            y = state.y + alpha * step + jnp.where(correct, fix, 0.0)
            y = jnp.clip(y, lower, upper)
            f, c = value(y)
            # The slopes are those of the current point until this one is accepted.
            return attempt(y, state.at._replace(f=f, c=c), alpha, trial.tries)

        def finish(trial: _Trial) -> _Trial:
            at = evaluate(trial.y)
            return attempt(trial.y, at, trial.alpha, trial.tries)

        # Most full steps are accepted, so find their slopes along with the value.
        y = jnp.clip(state.y + step, lower, upper)
        first = attempt(y, evaluate(y), jnp.asarray(1.0), jnp.asarray(0))
        trial = while_loop(unfinished, shorten, first)
        shortened = trial.accepted & (trial.tries > 1)
        if is_traced(shortened):
            return jax.lax.cond(shortened, finish, lambda trial: trial, trial)
        return finish(trial) if bool(shortened) else trial

    def running(state: _State) -> Array:
        return state.status == _RUNNING

    def advance(state: _State) -> _State:
        step, descent, done, unsure, state = begin(state)
        probing = jnp.any(state.queue)
        if not is_traced(done) and bool(done):
            return state._replace(status=jnp.asarray(int(SolveStatus.CONVERGED)))
        trial = search(jnp.where(done, 0.0, step), descent, done | probing, state)
        moved = trial.accepted & ~done & ~probing
        s = trial.y - state.y
        slope_change = (trial.at.g + trial.at.jac.T @ state.lam) - (
            state.at.g + state.at.jac.T @ state.lam
        )
        measured = measure(state, slope_change)
        safe = jnp.where(moved, slope_change, 0.0)
        hessian = _quasi_newton(state.hessian, state.fresh, jnp.where(moved, s, 0.0), safe)
        # A failed search means a poor model: keep only its diagonal, and then measure what's
        # in doubt, before giving up. So does a search from a feasible point that has to back
        # off to within the tolerance, as at a kink.
        creeping = moved & (trial.alpha < 1.0) & (jnp.max(jnp.abs(s)) <= tol)
        creeping &= state.errors[1] <= tol
        failed = (~moved | creeping) & ~probing
        stuck = failed & (state.fresh | state.restarted | (exact is not None))
        doubtful = stuck & unsure
        stuck &= ~doubtful
        near = (state.errors[0] <= np.sqrt(tol)) & (state.errors[1] <= tol)
        i = state.iterations + 1
        status = jnp.where(i >= max_iter, int(SolveStatus.MAX_ITERATIONS), _RUNNING)
        status = jnp.where(
            stuck, jnp.where(near, int(SolveStatus.CONVERGED), int(SolveStatus.STALLED)), status
        )
        status = jnp.where(state.hopeless, int(SolveStatus.INFEASIBLE), status)
        status = jnp.where(done, int(SolveStatus.CONVERGED), status)
        at = jax.tree_util.tree_map(lambda new, old: jnp.where(moved, new, old), trial.at, state.at)
        following = state._replace(
            y=jnp.where(moved, trial.y, state.y),
            at=at,
            hessian=jnp.where(failed, jnp.diag(jnp.diag(state.hessian)), hessian),
            fresh=state.fresh & ~moved,
            restarted=failed,
            doubtful=doubtful,
            checked=state.checked & ~moved,
            status=status,
            iterations=jnp.where(done, state.iterations, i),
        )
        return jax.tree_util.tree_map(
            lambda new, old: jnp.where(probing, new, old), measured, following
        )

    at = evaluate(y0)
    finite = jnp.isfinite(at.f) & jnp.all(jnp.isfinite(at.c)) & jnp.all(jnp.isfinite(at.g))
    finite &= jnp.all(jnp.isfinite(at.jac))
    status = jnp.asarray(_RUNNING if max_iter else int(SolveStatus.MAX_ITERATIONS))
    status = jnp.where(finite, status, int(SolveStatus.NONFINITE))
    status = jnp.where(jnp.any(lower > upper), int(SolveStatus.INVALID_INPUT), status)
    start = _State(
        y0,
        at,
        initial_model(at.g),
        jnp.asarray(True),
        jnp.asarray(False),
        jnp.asarray(False),
        jnp.zeros(n),
        jnp.zeros(n, dtype=bool),
        jnp.asarray(0.0),
        jnp.asarray(False),
        jnp.zeros(m),
        jnp.zeros(m),
        jnp.asarray(1e3),
        jnp.asarray(False),
        status,
        jnp.asarray(0),
        jnp.full(2, jnp.inf),
        jnp.asarray(0.0),
    )
    return while_loop(running, advance, start)


def _derivatives(function: Callable[[Array], Array], x: Array, rows: int) -> tuple[Array, Array]:
    """Values and the Jacobian, by the mode that's likely to be faster."""

    def twice(x: Array) -> tuple[Array, Array]:
        value = function(x)
        return value, value

    if x.size <= _FORWARD_SWEEPS * rows:
        try:
            jac, value = jax.jacfwd(twice, has_aux=True)(x)
            return value, jac
        except TypeError as error:
            if "custom_vjp" not in str(error):
                raise  # An adaptive integration only has a reverse mode.
    jac, value = jax.jacrev(twice, has_aux=True)(x)
    return value, jac


# --------------------------------------------------------------------------- #
# Public API
# --------------------------------------------------------------------------- #
def minimize(
    fun: Objective,
    x0: Any,
    theta: Any = None,
    *,
    method: str = "bfgs",
    bounds: tuple[Any, Any] | None = None,
    eq_constraints: Constraint | None = None,
    ineq_constraints: Constraint | None = None,
    tol: float = 1e-6,
    max_iter: int = 200,
    jit: bool = True,
) -> OptimizeResult:
    """Minimize ``fun(x, theta)`` over the decision pytree ``x``.

    The result is a local optimum. It's differentiable in ``theta``, and in any
    traced value that the functions or bounds use, however the iteration got there:
    the derivative comes from the optimality conditions, with the active bounds and
    inequalities held active.

    Args:
        fun: Scalar objective ``fun(x, theta) -> ()``.
        x0: Initial decision pytree (its structure defines the unknown). It's moved
            into the bounds if necessary.
        theta: Optional parameter pytree forwarded to ``fun`` and the constraints.
        method: ``"bfgs"`` builds a Hessian from gradients. ``"newton"`` computes the
            exact one, which takes fewer iterations when second derivatives are cheap.
        bounds: Optional ``(lower, upper)`` box. Each side may be a scalar or a
            pytree matching ``x0``; ``None`` on a side means unbounded.
        eq_constraints: Optional ``h(x, theta) -> (m,)`` enforced ``= 0``.
        ineq_constraints: Optional ``g(x, theta) -> (k,)`` enforced ``<= 0``.
        tol: Tolerance on the relative change that the next step would make in any
            variable, and on the scaled constraint violation.
        max_iter: Iteration cap.
        jit: Compile the functions. Pass ``False`` for functions that solve a flowsheet
            or another set of units that are compiled already.

    Returns:
        An `OptimizeResult`. A failure doesn't raise, so check ``converged`` or call
        ``check()``.
    """
    if method not in ("bfgs", "newton"):
        raise ValueError(f"unknown method {method!r}; choose 'bfgs' or 'newton'")
    if tol <= 0.0 or max_iter < 0:
        raise ValueError("tol must be positive and max_iter must be nonnegative")
    flat0, unravel = ravel_floats(x0)
    make_room()
    n = flat0.size
    lower, upper = _bounds_to_flat(bounds, unravel, n)

    def values(x: Array, theta: Any) -> Array:
        """The objective, then the equalities, then the inequalities."""
        point = unravel(x)
        parts = [jnp.reshape(fun(point, theta), (1,))]
        for constraint in (eq_constraints, ineq_constraints):
            if constraint is not None:
                parts.append(jnp.ravel(jnp.asarray(constraint(point, theta), dtype=float)))
        return jnp.concatenate(parts)

    def count(constraint: Constraint | None) -> int:
        if constraint is None:
            return 0
        return int(jax.eval_shape(lambda x: jnp.ravel(constraint(unravel(x), theta)), flat0).size)

    n_eq, n_in = count(eq_constraints), count(ineq_constraints)
    equality = jnp.arange(n_eq + n_in) < n_eq
    lifted, joint = lift_captures(values, flat0, theta)
    end = primal_call(
        partial(
            _solve_scaled,
            jax.jit(lifted) if jit else lifted,
            n_eq,
            n_in,
            method == "newton",
            jit,
            tol,
            max_iter,
        ),
        (flat0, joint, lower, upper),
    )

    # Attach the derivative of the optimality conditions, in the scaled variables.
    scales, at_low, at_high = end.scales, end.at_low, end.at_high
    held = jnp.concatenate([at_low | at_high, equality | (end.lam > 0.0)])
    side = jnp.where(at_low, lower, jnp.where(at_high, upper, 0.0))

    def optimality(u: Array, theta: Any) -> Array:
        joint, side, scales, held = theta
        y, lam = u[:n], u[n:]
        stationary = _lagrangian_slope(lifted, scales, y, lam, joint)
        c = lifted(y * scales.x, joint)[1:] / scales.c
        return jnp.concatenate(
            [
                jnp.where(held[:n], y - side / scales.x, stationary),
                jnp.where(held[n:], c, lam),
            ]
        )

    root = implicit_solution(
        optimality,
        jnp.concatenate([end.y, end.lam]),
        (joint, side, scales, held),
        end.report.converged,
    )
    x, lam = root[:n] * scales.x, root[n:]
    final, slope = end.values, end.slope
    if is_traced((joint, lower, upper)):
        final = lifted(x, joint)
        slope = _lagrangian_slope(lifted, scales, root[:n], lam, joint)
    shadow = lam * scales.f / scales.c
    pull = slope * scales.f / scales.x
    return OptimizeResult(
        x=unravel(x),
        fun=final[0],
        grad_norm=end.errors[0],
        constraint_violation=jnp.max(_violation(final[1:], equality), initial=0.0),
        report=end.report,
        multipliers=Multipliers(
            shadow[:n_eq],
            shadow[n_eq:],
            unravel(jnp.where(at_low, pull, 0.0)),
            unravel(jnp.where(at_high, -pull, 0.0)),
        ),
        at_bound=_at_bound(x, lower, upper, 10.0 * tol * scales.x, unravel),
    )


class _Solved(NamedTuple):
    """A detached solution of the scaled problem, with its active bounds."""

    scales: _Scales
    y: Array
    lam: Array
    values: Array  # objective and constraints, unscaled
    slope: Array  # gradient of the scaled Lagrangian
    at_low: Array
    at_high: Array
    report: SolveReport
    errors: Array


def _lagrangian_slope(
    values: Callable[[Array, Any], Array], scales: _Scales, y: Array, lam: Array, theta: Any
) -> Array:
    """Gradient of the scaled Lagrangian in the scaled variables."""
    _, pull = jax.vjp(lambda y: values(y * scales.x, theta), y)
    return pull(jnp.concatenate([jnp.reshape(1.0 / scales.f, (1,)), lam / scales.c]))[0]


def _solve_scaled(
    values: Callable[[Array, Any], Array],
    n_eq: int,
    n_in: int,
    newton: bool,
    compiled: bool,
    tol: float,
    max_iter: int,
    x0: Array,
    theta: Any,
    lower: Array,
    upper: Array,
) -> _Solved:
    """Scale the problem from its first evaluation, and solve it."""
    m = n_eq + n_in
    x_s = _variable_scales(jnp.clip(x0, lower, upper), lower, upper)
    low, high = lower / x_s, upper / x_s
    y0 = jnp.clip(x0 / x_s, low, high)

    def differentiate(y: Array, weights: Array, x_s: Array, theta: Any) -> tuple[Array, Array]:
        return _derivatives(lambda y: weights * values(y * x_s, theta), y, m + 1)

    if compiled:
        differentiate = jax.jit(differentiate)
    first, slopes = differentiate(y0, jnp.ones(m + 1), x_s, theta)
    # A gradient below the roundoff of the objective says nothing about its size.
    f_s = jnp.maximum(jnp.max(jnp.abs(slopes[0])), 1e-8 * jnp.abs(first[0]))
    c_s = jnp.max(jnp.abs(slopes[1:]), axis=1, initial=0.0)
    scales = _Scales(x_s, _outward(f_s), _outward(c_s))
    weights = jnp.concatenate([jnp.reshape(1.0 / scales.f, (1,)), 1.0 / scales.c])

    def evaluate(y: Array) -> _Point:
        value, jac = differentiate(y, weights, x_s, theta)
        return _Point(value[0], value[1:], jac[0], jac[1:])

    def value(y: Array) -> tuple[Array, Array]:
        scaled = weights * values(y * x_s, theta)
        return scaled[0], scaled[1:]

    def exact(y: Array, lam: Array) -> Array:
        slope = partial(_lagrangian_slope, values, scales)
        return jax.jacfwd(lambda y: slope(y, lam, theta))(y)

    end = _sqp(
        evaluate,
        value,
        exact if newton else None,
        y0,
        low,
        high,
        jnp.arange(m) < n_eq,
        tol=tol,
        max_iter=max_iter,
    )
    slope = end.at.g + end.at.jac.T @ end.lam
    at_low = slope > end.y - low
    at_high = ~at_low & (-slope > high - end.y)
    values_at = jnp.concatenate([jnp.reshape(end.at.f, (1,)), end.at.c]) / weights
    report = SolveReport(
        end.status, end.iterations, jnp.max(end.errors), end.step, jnp.argmax(end.errors)
    )
    return _Solved(scales, end.y, end.lam, values_at, slope, at_low, at_high, report, end.errors)


def argmin(
    fun: Objective,
    x0: Any,
    theta: Any = None,
    *,
    method: str = "bfgs",
    bounds: tuple[Any, Any] | None = None,
    eq_constraints: Constraint | None = None,
    ineq_constraints: Constraint | None = None,
    tol: float = 1e-7,
    max_iter: int = 200,
    jit: bool = True,
) -> Any:
    """The minimizer ``x*(theta) = argmin_x fun(x, theta)``, differentiable in ``theta``.

    This is the ``x`` of `minimize`, which describes the arguments. Use it to
    differentiate an optimized design with respect to prices, feed specifications,
    or the parameters of a thermodynamic model.

    Args:
        fun: The objective ``fun(x, theta)``.
        x0: First estimate, any pytree.
        theta: Differentiable parameters of the problem.
        method: Name of the method.
        bounds: Lower and upper bounds, each with the structure of ``x0``.
        eq_constraints: Function that's zero at a feasible point.
        ineq_constraints: Function that's zero or less at a feasible point, as in `minimize`.
        tol: Convergence tolerance.
        max_iter: Largest number of iterations.
        jit: Whether to compile the problem.

    Returns:
        The minimizer, with the structure of ``x0``.

    Raises:
        ConvergenceError: If an eager optimization fails. A traced one returns the
            best iterate with nonfinite derivatives.
    """
    result = minimize(
        fun,
        x0,
        theta,
        method=method,
        bounds=bounds,
        eq_constraints=eq_constraints,
        ineq_constraints=ineq_constraints,
        tol=tol,
        max_iter=max_iter,
        jit=jit,
    )
    result.check()
    return result.x


# --------------------------------------------------------------------------- #
# Least squares
# --------------------------------------------------------------------------- #
class _FitState(NamedTuple):
    y: Array
    r: Array
    jac: Array
    column: Array  # largest size seen of each Jacobian column
    damping: Array
    status: Array
    iterations: Array
    error: Array
    step: Array


def _levenberg_marquardt(
    evaluate: Callable[[Array], tuple[Array, Array]],
    y0: Array,
    lower: Array,
    upper: Array,
    *,
    bounded: bool,
    tol: float,
    max_iter: int,
) -> _FitState:
    """Damped Gauss-Newton on scaled variables, inside a box."""
    n = y0.size

    @jax.jit
    def damped_step(state: _FitState) -> tuple[Array, Array, Array]:
        """The step, the fall in cost that the linear model promises, and the slope error."""
        weight = jnp.sqrt(state.damping) * state.column
        g = state.jac.T @ state.r
        if bounded:
            # The quadratic program finds which bounds hold the step back.
            model = state.jac.T @ state.jac + jnp.diag(weight**2)
            low, high = lower - state.y, upper - state.y
            solved = solve_qp_canonical(model, g, jnp.eye(n), low, high, tol=1e-9)
            step = jnp.clip(solved.x, low, high)
        else:
            system = jnp.concatenate([state.jac, jnp.diag(weight)])
            step = jnp.linalg.lstsq(system, jnp.concatenate([-state.r, jnp.zeros(n)]))[0]
        held = ((state.y <= lower) & (g > 0.0)) | ((state.y >= upper) & (g < 0.0))
        predicted = state.r + state.jac @ step
        gain = 0.5 * (jnp.vdot(state.r, state.r) - jnp.vdot(predicted, predicted))
        # The cosine of the angle between the residual and each free column.
        size = jnp.linalg.norm(state.r) * jnp.linalg.norm(state.jac, axis=0)
        cosine = jnp.where(held | (size == 0.0), 0.0, jnp.abs(g) / jnp.where(size > 0.0, size, 1.0))
        return step, gain, jnp.max(cosine)

    def advance(state: _FitState) -> _FitState:
        step, gain, cosine = damped_step(state)
        cost = 0.5 * jnp.vdot(state.r, state.r)
        length = jnp.max(jnp.abs(step) / jnp.maximum(jnp.abs(state.y), 1.0))
        done = (cosine <= tol) | (length <= tol) | (gain <= 1e-16 * cost)
        i = state.iterations + 1
        if not is_traced(done) and bool(done):
            return state._replace(
                status=jnp.asarray(int(SolveStatus.CONVERGED)), error=cosine, step=length
            )
        trial = state.y + step
        r, jac = evaluate(trial)
        fall = cost - 0.5 * jnp.vdot(r, r)
        finite = jnp.all(jnp.isfinite(r)) & jnp.all(jnp.isfinite(jac))
        ratio = jnp.where(finite, fall / jnp.where(gain > 0.0, gain, 1.0), -1.0)
        accept = finite & (ratio > 1e-4) & ~done
        damping = jnp.where(ratio > 0.75, state.damping / 10.0, state.damping)
        damping = jnp.where(ratio < 0.25, state.damping * 4.0, damping)
        damping = jnp.clip(damping, 1e-14, 1e14)
        status = jnp.where(i >= max_iter, int(SolveStatus.MAX_ITERATIONS), _RUNNING)
        status = jnp.where(~accept & (damping >= 1e14), int(SolveStatus.STALLED), status)
        status = jnp.where(done, int(SolveStatus.CONVERGED), status)
        jac = jnp.where(accept, jac, state.jac)
        return _FitState(
            jnp.where(accept, trial, state.y),
            jnp.where(accept, r, state.r),
            jac,
            jnp.maximum(state.column, jnp.linalg.norm(jac, axis=0)),
            damping,
            status,
            jnp.where(done, state.iterations, i),
            cosine,
            length,
        )

    r, jac = evaluate(y0)
    column = jnp.linalg.norm(jac, axis=0)
    finite = jnp.all(jnp.isfinite(r)) & jnp.all(jnp.isfinite(jac))
    status = jnp.asarray(_RUNNING if max_iter else int(SolveStatus.MAX_ITERATIONS))
    status = jnp.where(finite, status, int(SolveStatus.NONFINITE))
    status = jnp.where(jnp.any(lower > upper), int(SolveStatus.INVALID_INPUT), status)
    return while_loop(
        lambda state: state.status == _RUNNING,
        advance,
        _FitState(
            y0,
            r,
            jac,
            jnp.where(column > 0.0, column, 1.0),
            jnp.asarray(1e-3),
            status,
            jnp.asarray(0),
            jnp.asarray(jnp.inf),
            jnp.asarray(jnp.inf),
        ),
    )


def _fit_scaled(
    values: Callable[[Array, Any], Array],
    rows: int,
    bounded: bool,
    compiled: bool,
    tol: float,
    max_iter: int,
    x0: Array,
    theta: Any,
    lower: Array,
    upper: Array,
) -> tuple[Array, Array, SolveReport, Array, Array, Array]:
    """Scale the variables and fit, and find the slope and the bounds that hold it."""
    x_s = _variable_scales(jnp.clip(x0, lower, upper), lower, upper)

    def differentiate(y: Array, x_s: Array, theta: Any) -> tuple[Array, Array]:
        return _derivatives(lambda y: values(y * x_s, theta), y, rows)

    if compiled:
        differentiate = jax.jit(differentiate)

    def evaluate(y: Array) -> tuple[Array, Array]:
        return differentiate(y, x_s, theta)

    end = _levenberg_marquardt(
        evaluate,
        jnp.clip(x0, lower, upper) / x_s,
        lower / x_s,
        upper / x_s,
        bounded=bounded,
        tol=tol,
        max_iter=max_iter,
    )
    slope = end.jac.T @ end.r
    at_low = (end.y <= lower / x_s) & (slope > 0.0)
    at_high = (end.y >= upper / x_s) & (slope < 0.0)
    report = SolveReport(end.status, end.iterations, end.error, end.step, jnp.asarray(0))
    return x_s, end.y, report, slope / x_s, at_low, at_high


def least_squares(
    residual: Residual,
    x0: Any,
    theta: Any = None,
    *,
    bounds: tuple[Any, Any] | None = None,
    tol: float = 1e-8,
    max_iter: int = 100,
    jit: bool = True,
) -> OptimizeResult:
    """Solve ``min_x 0.5 ||residual(x, theta)||^2`` by Levenberg-Marquardt.

    A damped Gauss-Newton method for nonlinear least squares: parameter
    reconciliation, fitting a model to several measurements at once, or driving a
    set of design residuals to zero. The result is differentiable in ``theta``, as
    in `minimize`.

    Args:
        residual: Vector ``residual(x, theta) -> (m,)``. Divide each entry by the
            uncertainty of its measurement.
        x0: Initial decision pytree.
        theta: Optional parameter pytree forwarded to ``residual``.
        bounds: Optional ``(lower, upper)`` box, as in `minimize`.
        tol: The fit stops when the next step would change every variable by less than
            this fraction, or when the residual is this close to perpendicular to
            every column of the Jacobian.
        max_iter: Iteration cap.
        jit: Compile the residual, as in `minimize`.

    Returns:
        An `OptimizeResult` whose ``fun`` is half the sum of squares.
    """
    if tol <= 0.0 or max_iter < 0:
        raise ValueError("tol must be positive and max_iter must be nonnegative")
    flat0, unravel = ravel_floats(x0)
    n = flat0.size
    lower, upper = _bounds_to_flat(bounds, unravel, n)

    def values(x: Array, theta: Any) -> Array:
        return jnp.ravel(jnp.asarray(residual(unravel(x), theta), dtype=float))

    lifted, joint = lift_captures(values, flat0, theta)
    rows = int(jax.eval_shape(lifted, flat0, joint).size)
    residuals = jax.jit(lifted) if jit else lifted
    x_s, y, report, pull, at_low, at_high = primal_call(
        partial(_fit_scaled, residuals, rows, bounds is not None, jit, tol, max_iter),
        (flat0, joint, lower, upper),
    )

    side = jnp.where(at_low, lower, jnp.where(at_high, upper, 0.0))

    def optimality(y: Array, theta: Any) -> Array:
        joint, side, x_s, held = theta
        r, pull = jax.vjp(lambda y: lifted(y * x_s, joint), y)
        return jnp.where(held, y - side / x_s, pull(r)[0])

    root = implicit_solution(optimality, y, (joint, side, x_s, at_low | at_high), report.converged)
    x = root * x_s
    r = lifted(x, joint)
    none = jnp.zeros(0)
    return OptimizeResult(
        x=unravel(x),
        fun=0.5 * jnp.vdot(r, r),
        grad_norm=report.residual_norm,
        constraint_violation=jnp.asarray(0.0),
        report=report,
        multipliers=Multipliers(
            none,
            none,
            unravel(jnp.where(at_low, pull, 0.0)),
            unravel(jnp.where(at_high, -pull, 0.0)),
        ),
        at_bound=_at_bound(x, lower, upper, 10.0 * tol * x_s, unravel),
    )
