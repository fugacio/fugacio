"""Bubble and dew points of any model that supplies fugacity coefficients.

One solver covers all four calculations (a bubble or a dew point, at a given
temperature or pressure) for every equation of state. A saturation point of a
phase with composition ``z`` is a trial composition ``w`` on the other phase's
branch that satisfies::

    w_i = z_i phi_i(z) / phi_i(w),    sum_i w_i = 1,

that is, ``n`` compositions and one pressure or temperature. The equations also
have a useless root, ``w = z``, whenever both branches share one density root,
and an iteration that starts on the wrong side of the envelope falls into it.
The solver therefore works in two stages:

1. Successive substitution from a cheap estimate, then Newton's method. This is
   enough for most states.
2. If that fails, a search for the envelope itself. Between its bubble and dew
   points, a single phase of composition ``z`` is unstable, and a trial phase
   that starts below the tangent plane can only move farther below it. So the
   unstable range is found on a grid with short tangent-plane searches, the
   wanted edge of it is refined, and Newton's method runs again from there.

A root of the equations has to pass two more tests. The feed has to become unstable on
the proper side of it: below a bubble pressure, for example. And a vapor at its dew point
has to be stable toward every liquid. If water condenses from a gas before the
hydrocarbons do, their dew point is a root too, but the gas has already lost its water
there. The solver then starts again from the liquid that shows the instability.

The converged point is differentiated by the implicit function theorem.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array, lax

from fugacio.thermo.diagnostics import SolveReport, SolveStatus, residual_report, with_status
from fugacio.thermo.implicit import implicit_solution
from fugacio.thermo.stability import enrichment_starts, tpd_search

#: ``(params, t, p, compositions, vapor) -> (ln phi, Z)`` of several phases, one per row, with
#: whether each one is a vapor.
FugacityFn = Callable[[Any, Array, Array, Array, np.ndarray], tuple[Array, Array]]

_SUBSTITUTIONS = 25
_MAX_ITER = 60
_DIFFERENCE = 1e-7
_GRID = 48
_ZOOMS = 5
#: Levels that close in on the point where a liquid and a vapor exchange stability.
_CLOSING = 3
#: Levels that go from there toward the liquid. Each one starts from the trial phase of
#: the one before, which follows a weak instability further.
_LEAVING = 3
_TRIAL_SWEEPS = 12
#: A tangent-plane distance below this proves that a phase is unstable.
_UNSTABLE = -1e-10
#: The same at a dew point, where the distance of the incipient liquid is zero but for roundoff.
_EARLIER = -1e-8
#: Steepest ``d ln p / d ln T`` of a liquid that stops boiling as it's heated. The boundary
#: between two liquids hardly depends on pressure, so it's far steeper.
_STEEPEST = 50.0
#: How many times a dew point gives way to an earlier one.
_RESTARTS = 4
#: Phases closer than this in density and composition count as one. Near ``w = z``
#: the equations hold to third order in the difference, so a residual at
#: roundoff level can't tell a closer pair from the trivial solution.
_SAME_PHASE = 1e-3
#: Compressibility factor that separates vapor from liquid on a single root.
_Z_SPLIT = 0.3


class SaturationSeed(NamedTuple):
    """A starting point, and the range to search if it doesn't lead to a solution.

    Attributes:
        value: Pressure (Pa) or temperature (K) estimate.
        k: Estimated ``K_i = y_i / x_i`` at ``value``.
        lower: Lower end of the search range.
        upper: Upper end of the search range.
    """

    value: Array
    k: Array
    lower: Array
    upper: Array


class _Point(NamedTuple):
    state: Array
    residual: Array
    jacobian: Array
    pressure_slope: Array  # of the first residual, at the bubble point of a given pressure
    z: Array
    ln_phi: Array  # of the feed
    iterations: Array


def _blank(state: Array, iterations: int) -> _Point:
    """A point that hasn't been evaluated."""
    n = state.size
    unsolved, count = jnp.full(n, jnp.inf), jnp.asarray(iterations)
    slope = jnp.asarray(0.0)
    return _Point(state, unsolved, jnp.eye(n), slope, jnp.zeros(2), jnp.zeros(n - 1), count)


def _norm(r: Array) -> Array:
    return jnp.max(jnp.abs(r))


def mole_fractions(z: Array) -> Array:
    """``z`` made to add up to exactly one, since rounded fractions seldom do."""
    total = jnp.sum(z)
    return z / jnp.where(total > 0.0, total, 1.0)


def solve_saturation(
    fugacity: FugacityFn,
    params: Any,
    given: Array,
    feed: Array,
    seed: SaturationSeed,
    *,
    bubble: bool,
    pressure: bool,
    distinct: bool = False,
    tol: float = 1e-11,
) -> tuple[Array, Array, SolveReport]:
    """Solve for a saturation pressure or temperature and the incipient phase.

    Args:
        fugacity: Fugacity coefficients and compressibility factors of several phases.
        params: Differentiable model parameters, passed on to ``fugacity``.
        given: The given temperature (K) or pressure (Pa).
        feed: Mole fractions of the saturated phase.
        seed: Starting point and search range; it carries no derivative.
        bubble: Whether ``feed`` is a liquid at its bubble point, rather than a
            vapor at its dew point.
        pressure: Whether to solve for the pressure, rather than the temperature.
        distinct: Whether the liquid and the vapor have separate models, so that they
            can't become identical. A dew point then needs no search for the envelope.
        tol: Tolerance on the equilibrium equations.

    Returns:
        The pressure (Pa) or temperature (K), the incipient composition, and the
        report. A point where both phases are the same is ``TRIVIAL``. If the
        incipient phase turns out to be on the wrong side (a bubble point was
        requested where the envelope has only dew points), it's ``INFEASIBLE``.
    """
    kinds = np.array([not bubble, bubble])
    feed = mole_fractions(feed)
    seed = lax.stop_gradient(seed)
    theta = (params, given, feed)

    def conditions(s: Array, given_: Array) -> tuple[Array, Array]:
        return (given_, jnp.exp(s)) if pressure else (jnp.exp(s), given_)

    def equations(state: Array, theta_: Any) -> tuple[Array, Array, Array]:
        params_, given_, feed_ = theta_
        t, p = conditions(state[0], given_)
        w = state[1:]
        ln_phi, z = fugacity(params_, t, p, jnp.stack([feed_, w]), kinds)
        target = feed_ * jnp.exp(ln_phi[0] - ln_phi[1])
        total = jnp.sum(target)
        residual = jnp.concatenate([jnp.log(total)[None], w - target / total])
        return residual, z, ln_phi[0]

    frozen = lax.stop_gradient(theta)
    bounds = jnp.log(jnp.stack([seed.lower, seed.upper]))
    size = feed.shape[0] + 1
    # One extra state per unknown gives the Jacobian by forward differences. They
    # share one compiled copy of the model, which exact derivatives would not, and
    # Newton's method only needs the direction. The result's own derivative is exact.
    offsets = jnp.concatenate([jnp.zeros((1, size)), _DIFFERENCE * jnp.eye(size)])

    # At a bubble temperature, one more state tells how the pressure acts.
    boiling = bubble and not pressure
    pressures = frozen[1] * jnp.exp(_DIFFERENCE * (jnp.arange(size + 2) == size + 1))
    if boiling:
        offsets = jnp.concatenate([offsets, jnp.zeros((1, size))])

    def evaluate(state: Array, iterations: Array) -> _Point:
        if boiling:
            by_row = jax.vmap(lambda row, p: equations(row, (frozen[0], p, frozen[2])))
            residuals, z, ln_phi = by_row(state + offsets, pressures)
        else:
            residuals, z, ln_phi = jax.vmap(equations, (0, None))(state + offsets, frozen)
        slopes = (residuals[1:] - residuals[0]) / _DIFFERENCE
        slope = slopes[-1, 0] if boiling else jnp.asarray(0.0)
        return _Point(state, residuals[0], slopes[:size].T, slope, z[0], ln_phi[0], iterations)

    def refine(start: Array, substitutions: Array) -> _Point:
        """Substitute until Newton's method can take over, then converge."""
        # Substitution raises a bubble pressure by the excess of ``sum w`` over
        # one, and lowers a dew pressure. For a temperature, the same excess is
        # divided by a typical slope ``d ln K / d ln T`` and changes sign.
        gain = (1.0 if bubble else -1.0) * (1.0 if pressure else -0.1)
        reach = 2.0 if pressure else 0.3

        def cond(carry: tuple[_Point, Array, Array]) -> Array:
            best, _, damping = carry
            # The first pass evaluates the start, so the model is compiled once.
            return (best.iterations < 0) | (
                (_norm(best.residual) > tol)
                & jnp.all(jnp.isfinite(best.residual))
                & (best.iterations < _MAX_ITER)
                & (damping > 1e-4)
            )

        def body(carry: tuple[_Point, Array, Array]) -> tuple[_Point, Array, Array]:
            best, newton, damping = carry
            fresh = best.iterations < 0
            x, r = best.state, best.residual
            newton = newton | (_norm(r) < 1e-3) | (best.iterations >= substitutions)
            step = jnp.linalg.solve(best.jacobian, -r)
            newton = newton & jnp.all(jnp.isfinite(step))
            shift = jnp.concatenate([gain * r[:1], -r[1:]])
            step = jnp.where(newton, damping * step, shift)
            step = step.at[0].set(jnp.clip(step[0], -reach, reach))
            trial = x + step
            # Compositions stay positive, but may approach zero.
            w = jnp.where(trial[1:] > 0.0, trial[1:], 0.1 * x[1:])
            level = trial[:1] if pressure else jnp.clip(trial[:1], bounds[0], bounds[1])
            state = jnp.where(fresh, x, jnp.concatenate([level, w]))
            point = evaluate(state, best.iterations + 1)
            better = jnp.all(jnp.isfinite(point.residual)) & (
                ~newton | (_norm(point.residual) < _norm(r))
            )
            better, newton = fresh | better, newton & ~fresh
            kept = jax.tree_util.tree_map(lambda a, b: jnp.where(better, a, b), point, best)
            kept = kept._replace(iterations=point.iterations)
            return kept, newton, jnp.where(better, 1.0, 0.25 * damping)

        first = _blank(start, -1)
        return lax.while_loop(cond, body, (first, jnp.asarray(False), jnp.asarray(1.0)))[0]

    def misplaced(point: _Point) -> Array:
        """Whether the feed is stable on the side of the root where it should split.

        The first entry of the Jacobian is the slope of ``ln sum w``, which is minus the
        slope of the tangent-plane distance of the incipient phase.
        """
        slope = point.jacobian[0, 0]
        wrong = (slope if bubble == pressure else -slope) >= 0.0
        if not boiling:
            return wrong
        # A liquid with a light gas can boil when it's cooled, but not when it's compressed.
        expands = -point.pressure_slope
        return wrong & ~((expands > 0.0) & (jnp.abs(slope) < _STEEPEST * expands))

    def verdict(point: _Point) -> tuple[Array, Array, Array]:
        w = point.state[1:]
        z_feed, z_other = point.z
        gap = (z_other - z_feed) if bubble else (z_feed - z_other)
        same = (jnp.abs(gap) <= _SAME_PHASE * jnp.max(jnp.abs(point.z))) & (
            jnp.max(jnp.abs(w - frozen[2])) <= _SAME_PHASE
        )
        # The vapor has the larger volume. Close to a critical point of an
        # asymmetric mixture, that can reverse, and volatility decides instead.
        difference = w - frozen[2]
        volatile = jnp.sum(difference * jnp.log(seed.k)) * (1.0 if bubble else -1.0)
        ambiguous = (jnp.abs(gap) < 0.1 * jnp.max(jnp.abs(point.z))) & (
            jnp.max(jnp.abs(difference)) > _SAME_PHASE
        )
        solved = _norm(point.residual) <= tol
        reversed_ = jnp.where(ambiguous, volatile, gap) <= 0.0
        return solved, same, reversed_ | misplaced(point)

    def accepted(point: _Point) -> Array:
        solved, same, reversed_ = verdict(point)
        return solved & ~same & ~reversed_

    def search(i: Array) -> Array:
        return _envelope_edge(
            fugacity, frozen, conditions, bounds, seed, i, bubble=bubble, pressure=pressure
        )

    k0 = seed.k
    w0 = frozen[2] * (k0 if bubble else 1.0 / k0)
    estimate = jnp.concatenate([jnp.log(seed.value)[None], w0 / jnp.sum(w0)])

    def first_liquid(point: _Point) -> tuple[Array, Array]:
        """The stablest liquid beside a vapor feed, and its tangent-plane distance."""
        t, p = conditions(point.state[0], frozen[1])
        support = frozen[2] > 0.0

        def ln_phi(w: Array) -> Array:
            return fugacity(frozen[0], t, p, w[None], np.array([False]))[0][0]

        potentials = jnp.log(jnp.where(support, frozen[2], 1.0)) + point.ln_phi
        found = tpd_search([ln_phi], potentials, support, enrichment_starts(frozen[2])[1:])
        return found.tpd, jnp.concatenate([point.state[:1], found.trial])

    # Heating a liquid can pass a range where it splits in two before it boils, and a
    # liquid with a light gas can stop boiling as it's heated. So a bubble temperature
    # has two more places to look.
    attempts = 4 if boiling else 1 if distinct else 2

    def attempt(carry: tuple) -> tuple:
        previous, tried, restarts, restart, liquid = carry
        kind = jnp.where(restart, 2, jnp.minimum(tried, 1))
        if attempts == 1:
            start = jnp.where(restart, liquid, estimate)
        else:
            start = lax.switch(kind, (lambda _: estimate, search, lambda _: liquid), tried)
        point = refine(start, jnp.where(kind == 1, 0, _SUBSTITUTIONS))
        point = point._replace(iterations=previous.iterations + point.iterations)
        tried, restarts = tried + ~restart, restarts + restart
        if bubble:
            return point, tried, restarts, restart, liquid
        distance, liquid = first_liquid(point)
        # A point that isn't a solution can still be close enough to show the right liquid.
        close = ~restart & jnp.isfinite(distance)
        return (
            point,
            tried,
            restarts,
            jnp.where(accepted(point), distance < _EARLIER, close),
            liquid,
        )

    def unfinished(carry: tuple) -> Array:
        point, tried, restarts, restart, _ = carry
        return (restart & (restarts < _RESTARTS)) | ((tried < attempts) & ~accepted(point))

    begin = (_blank(estimate, 0), jnp.asarray(0), jnp.asarray(0), jnp.asarray(False), estimate)
    point, _, _, unstable, _ = lax.while_loop(unfinished, attempt, begin)
    _, same, wrong_side = verdict(point)
    report = residual_report(point.residual, tol, iterations=point.iterations)
    report = with_status(report, report.converged & unstable, SolveStatus.STALLED)
    report = with_status(report, report.converged & wrong_side, SolveStatus.INFEASIBLE)
    report = with_status(report, same, SolveStatus.TRIVIAL)
    root = implicit_solution(
        lambda state, theta_: equations(state, theta_)[0],
        lax.stop_gradient(point.state),
        theta,
        report.converged,
    )
    return jnp.exp(root[0]), root[1:], report


def _envelope_edge(
    fugacity: FugacityFn,
    frozen: Any,
    conditions: Callable[[Array, Array], tuple[Array, Array]],
    bounds: Array,
    seed: SaturationSeed,
    attempt: Array,
    *,
    bubble: bool,
    pressure: bool,
) -> Array:
    """Locate the wanted edge of the range where a single phase ``feed`` is unstable.

    The grid runs from liquid to vapor, so toward a lower pressure or a higher
    temperature. The bubble point is then the first edge of the unstable range,
    and the dew point the last. Where no grid point is unstable, the range is
    narrow (a nearly pure or close-boiling feed), but it always contains the
    point where the liquid and vapor forms of the feed exchange stability, so
    the search closes in on that instead.

    Attempt 1 is as above. Attempt 2 starts at the exchange of stability, and goes
    toward the liquid until the feed is stable. Attempt 3 takes the last edge of the
    unstable range.
    """
    params, given, feed = frozen
    support = feed > 0.0
    ln_feed = jnp.log(jnp.where(support, feed, 1.0))
    ln_k = jnp.log(seed.k)
    # Trials are vapor-like and liquid-like estimates, plus the best one so far.
    estimates = jnp.stack([ln_feed + ln_k, ln_feed - ln_k])

    def compose(ln_w: Array) -> Array:
        return jax.nn.softmax(jnp.where(support, ln_w, -jnp.inf), axis=-1)

    def total(terms: Array) -> Array:
        return jnp.sum(jnp.where(support, terms, 0.0), axis=-1)

    def classify(s: Array, found: Array) -> tuple[Array, Array, Array]:
        """The lowest tangent-plane distance, its trial, and whether the feed is a liquid."""
        t, p = conditions(s, given)

        def sweep(carry: tuple, _: None) -> tuple:
            ln_w, _, _, _ = carry
            # Each branch evaluates the feed too: one row for it, then its trials.
            rows = jnp.concatenate([jnp.broadcast_to(feed, (2, 1, feed.size)), compose(ln_w)], 1)
            branches = np.repeat([True, False], rows.shape[1])
            ln_phi, z = fugacity(params, t, p, rows.reshape(-1, feed.size), branches)
            ln_phi, z = ln_phi.reshape(rows.shape), z.reshape(rows.shape[:2])
            excess = total(feed * (ln_phi[0, 0] - ln_phi[1, 0]))
            liquid = jnp.where(jnp.abs(excess) < 1e-12, z[0, 0] < _Z_SPLIT, excess > 0.0)
            d = ln_feed + jnp.where(liquid, ln_phi[1, 0], ln_phi[0, 0])
            target = d - ln_phi[:, 1:]
            w = rows[:, 1:]
            distance = total(w * (jnp.log(jnp.where(w > 0, w, 1.0)) - target))
            distance = jnp.where(jnp.isfinite(distance), distance, jnp.inf)
            return (target, ln_w, distance, liquid), None

        # One row per branch; one column per starting composition.
        ln_w = jnp.stack([jnp.stack([row, found]) for row in estimates])
        start = (ln_w, ln_w, jnp.full((2, 2), jnp.inf), jnp.asarray(False))
        (_, ln_w, distance, liquid), _ = lax.scan(sweep, start, None, length=_TRIAL_SWEEPS)
        lowest = jnp.argmin(distance)
        return distance.reshape(-1)[lowest], ln_w.reshape(4, -1)[lowest], liquid

    lo, hi = (bounds[1], bounds[0]) if pressure else (bounds[0], bounds[1])
    count = jnp.arange(_GRID)
    # The wanted edge is the first one met on the way from liquid to vapor, or the last.
    ahead = (attempt != 3) if bubble else jnp.asarray(False)

    def close_in(carry: tuple, grid: Array, unstable: Array, trials: Array, liquid: Array) -> tuple:
        """Toward the last exchange of stability, or an unstable point beyond it."""
        highest = jnp.max(jnp.where(unstable, count, -1))
        cell = jnp.max(jnp.where(liquid[:-1] & ~liquid[1:], count[:-1], -1))
        found = highest > cell
        high = jnp.where(found, grid[highest], grid[cell + 1])
        low = jnp.where(found, high, grid[jnp.maximum(cell, 0)])
        return low, high, jnp.where(found, trials[highest], carry[2]), high

    def leave(carry: tuple, grid: Array, unstable: Array, trials: Array, liquid: Array) -> tuple:
        """From an unstable point toward the liquid, until the feed is stable."""
        del liquid
        inside = jnp.minimum(1 + jnp.max(jnp.where(unstable, -1, count)), _GRID - 1)
        moved = (grid[jnp.maximum(inside - 2, 0)], grid[inside], trials[inside], grid[inside])
        return jax.tree_util.tree_map(
            lambda new, old: jnp.where(unstable[-1], new, old), moved, carry
        )

    def zoom(carry: tuple, grid: Array, unstable: Array, trials: Array, liquid: Array) -> tuple:
        """Toward the wanted edge."""
        del carry
        any_unstable = jnp.any(unstable)
        inside = jnp.where(ahead, jnp.argmax(unstable), _GRID - 1 - jnp.argmax(unstable[::-1]))
        # Search two cells past the edge: short trials miss a weak instability,
        # and the next level starts from a trial that has already found one.
        outside = grid[inside] + jnp.where(ahead, -2.0, 2.0) * (grid[1] - grid[0])
        cell = jnp.argmax(liquid[:-1] & ~liquid[1:])
        low, high = jnp.where(ahead, outside, grid[inside]), jnp.where(ahead, grid[inside], outside)
        return (
            jnp.where(any_unstable, low, grid[cell]),
            jnp.where(any_unstable, high, grid[cell + 1]),
            jnp.where(any_unstable, trials[inside], ln_feed),
            jnp.where(any_unstable, grid[inside], 0.5 * (grid[cell] + grid[cell + 1])),
        )

    # The levels of attempt 2, whose last ones are those of every other attempt.
    kinds = jnp.array([0] * _CLOSING + [1] * _LEAVING + [2] * _ZOOMS)

    def level(state: tuple) -> tuple:
        i, carry = state
        first, last, best, _ = carry
        growing = last + (lo - last) * jnp.geomspace(1.0, 1e-6, _GRID)
        grid = jnp.where(kinds[i] == 1, growing, jnp.linspace(first, last, _GRID))
        distance, trials, liquid = jax.vmap(classify, in_axes=(0, None))(grid, best)
        found = (carry, grid, distance < _UNSTABLE, trials, liquid)
        return i + 1, lax.switch(kinds[i], (close_in, leave, zoom), *found)

    begin = jnp.where(attempt == 2, 0, _CLOSING + _LEAVING)
    _, (_, _, ln_w, s) = lax.while_loop(
        lambda state: state[0] < kinds.size, level, (begin, (lo, hi, ln_feed, lo))
    )
    return jnp.concatenate([s[None], compose(ln_w)])
