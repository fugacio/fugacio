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

The converged point is differentiated by the implicit function theorem.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, NamedTuple

import jax
import jax.numpy as jnp
from jax import Array, lax

from fugacio.thermo.diagnostics import SolveReport, SolveStatus, residual_report, with_status
from fugacio.thermo.implicit import implicit_solution

#: ``(params, t, p, composition, phase) -> (ln phi, Z)`` on one phase branch.
FugacityFn = Callable[[Any, Array, Array, Array, str], tuple[Array, Array]]

_SUBSTITUTIONS = 25
_MAX_ITER = 60
_DIFFERENCE = 1e-7
_GRID = 48
_ZOOMS = 5
_TRIAL_SWEEPS = 12
#: A tangent-plane distance below this proves that a phase is unstable.
_UNSTABLE = -1e-10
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
    z: Array
    iterations: Array


def _norm(r: Array) -> Array:
    return jnp.max(jnp.abs(r))


def solve_saturation(
    fugacity: FugacityFn,
    params: Any,
    given: Array,
    feed: Array,
    seed: SaturationSeed,
    *,
    bubble: bool,
    pressure: bool,
    tol: float = 1e-11,
) -> tuple[Array, Array, SolveReport]:
    """Solve for a saturation pressure or temperature and the incipient phase.

    Args:
        fugacity: Fugacity coefficients and compressibility factor of a branch.
        params: Differentiable model parameters, passed on to ``fugacity``.
        given: The given temperature (K) or pressure (Pa).
        feed: Mole fractions of the saturated phase.
        seed: Starting point and search range; it carries no derivative.
        bubble: Whether ``feed`` is a liquid at its bubble point, rather than a
            vapor at its dew point.
        pressure: Whether to solve for the pressure, rather than the temperature.
        tol: Tolerance on the equilibrium equations.

    Returns:
        The pressure (Pa) or temperature (K), the incipient composition, and the
        report. A point where both phases are the same is ``TRIVIAL``. If the
        incipient phase turns out to be on the wrong side (a bubble point was
        requested where the envelope has only dew points), it's ``INFEASIBLE``.
    """
    own, other = ("liquid", "vapor") if bubble else ("vapor", "liquid")
    seed = lax.stop_gradient(seed)
    theta = (params, given, feed)

    def conditions(s: Array, given_: Array) -> tuple[Array, Array]:
        return (given_, jnp.exp(s)) if pressure else (jnp.exp(s), given_)

    def equations(state: Array, theta_: Any) -> tuple[Array, Array]:
        params_, given_, feed_ = theta_
        t, p = conditions(state[0], given_)
        w = state[1:]
        ln_phi_z, z_z = fugacity(params_, t, p, feed_, own)
        ln_phi_w, z_w = fugacity(params_, t, p, w, other)
        target = feed_ * jnp.exp(ln_phi_z - ln_phi_w)
        total = jnp.sum(target)
        residual = jnp.concatenate([jnp.log(total)[None], w - target / total])
        return residual, jnp.stack([z_z, z_w])

    frozen = lax.stop_gradient(theta)
    bounds = jnp.log(jnp.stack([seed.lower, seed.upper]))
    size = feed.shape[0] + 1
    # One extra state per unknown gives the Jacobian by forward differences. They
    # share one compiled copy of the model, which exact derivatives would not, and
    # Newton's method only needs the direction. The result's own derivative is exact.
    offsets = jnp.concatenate([jnp.zeros((1, size)), _DIFFERENCE * jnp.eye(size)])

    def evaluate(state: Array, iterations: Array) -> _Point:
        residuals, z = jax.vmap(equations, in_axes=(0, None))(state + offsets, frozen)
        jacobian = (residuals[1:] - residuals[0]).T / _DIFFERENCE
        return _Point(state, residuals[0], jacobian, z[0], iterations)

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

        blank = jnp.zeros(size)
        first = _Point(start, blank, jnp.eye(size), jnp.zeros(2), jnp.asarray(-1))
        return lax.while_loop(cond, body, (first, jnp.asarray(False), jnp.asarray(1.0)))[0]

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
        return solved, same, jnp.where(ambiguous, volatile, gap) <= 0.0

    def accepted(point: _Point) -> Array:
        solved, same, reversed_ = verdict(point)
        return solved & ~same & ~reversed_

    def search(_: None) -> Array:
        return _envelope_edge(
            fugacity, frozen, conditions, bounds, seed, bubble=bubble, pressure=pressure
        )

    k0 = seed.k
    w0 = frozen[2] * (k0 if bubble else 1.0 / k0)
    estimate = jnp.concatenate([jnp.log(seed.value)[None], w0 / jnp.sum(w0)])

    def attempt(carry: tuple[_Point, Array]) -> tuple[_Point, Array]:
        previous, i = carry
        start = lax.cond(i == 0, lambda _: estimate, search, None)
        point = refine(start, jnp.where(i == 0, _SUBSTITUTIONS, 0))
        return point._replace(iterations=previous.iterations + point.iterations), i + 1

    empty = _Point(
        estimate,
        jnp.full(size, jnp.inf),
        jnp.zeros((size, size)),
        jnp.zeros(2),
        jnp.asarray(0),
    )
    point, _ = lax.while_loop(
        lambda carry: (carry[1] < 2) & ~accepted(carry[0]), attempt, (empty, jnp.asarray(0))
    )
    _, same, reversed_ = verdict(point)
    report = residual_report(point.residual, tol, iterations=point.iterations)
    report = with_status(report, report.converged & reversed_, SolveStatus.INFEASIBLE)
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
            ln_phi, z = (
                jnp.stack(columns)
                for columns in zip(
                    *(
                        jax.vmap(lambda w, b=b: fugacity(params, t, p, w, b))(rows[i])
                        for i, b in enumerate(("vapor", "liquid"))
                    ),
                    strict=True,
                )
            )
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

    def zoom(carry: tuple, _: None) -> tuple:
        first, last, best, _ = carry
        grid = jnp.linspace(first, last, _GRID)
        distance, trials, liquid = jax.vmap(classify, in_axes=(0, None))(grid, best)
        unstable = distance < _UNSTABLE
        any_unstable = jnp.any(unstable)
        inside = jnp.argmax(unstable) if bubble else _GRID - 1 - jnp.argmax(unstable[::-1])
        # Search two cells past the edge: short trials miss a weak instability,
        # and the next level starts from a trial that has already found one.
        step = grid[1] - grid[0]
        outside = grid[inside] + (-2.0 if bubble else 2.0) * step
        cell = jnp.argmax(liquid[:-1] & ~liquid[1:])
        carry = (
            jnp.where(any_unstable, outside if bubble else grid[inside], grid[cell]),
            jnp.where(any_unstable, grid[inside] if bubble else outside, grid[cell + 1]),
            jnp.where(any_unstable, trials[inside], ln_feed),
            jnp.where(any_unstable, grid[inside], 0.5 * (grid[cell] + grid[cell + 1])),
        )
        return carry, None

    lo, hi = (bounds[1], bounds[0]) if pressure else (bounds[0], bounds[1])
    (_, _, ln_w, s), _ = lax.scan(zoom, (lo, hi, ln_feed, lo), None, length=_ZOOMS)
    return jnp.concatenate([s[None], compose(ln_w)])
