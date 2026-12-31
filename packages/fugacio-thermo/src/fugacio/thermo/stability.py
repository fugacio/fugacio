"""Tangent-plane stability analysis: does a phase split at all?

A mixture of overall composition ``z`` is stable as a single phase only if no
trial phase ``w`` lies below the Gibbs-energy tangent plane at ``z``, i.e., if the
reduced tangent-plane distance

    tpd(w) = sum_i w_i (ln w_i + ln coeff_i(w) - d_i),   d_i = ln z_i + ln coeff_i(z)

is non-negative at every stationary point. ``coeff_i`` is whatever turns a
composition into a fugacity: the activity coefficient ``gamma_i`` of a liquid
activity model, or the fugacity coefficient ``phi_i`` of any phase branch of a
property package. Casting the test in terms of trial-phase functions lets one
search serve every model, and lets a caller test against any reference phase
(the feed's own lowest-Gibbs phase, or a returned flash phase).

`tpd_search` is that one search: a damped successive substitution in ``ln w``,
then a quasi-Newton minimization, which stays fast where the substitution slows to a
crawl (near a critical point or the edge of a miscibility gap). It runs from several
starts on every trial branch and tracks the most negative distance it meets.
Components absent from the feed stay exactly absent, so feeds with zero entries are
routine. A finite-start search can't prove a global minimum; the result reports
whether every trial reached a stationary point, and a stability verdict is only
established when it did.

Package-level tests live on every `fugacio.thermo.package.PropertyPackage`
(``stability``); `liquid_stability` tests a liquid against a second liquid for
activity models and seeds `fugacio.thermo.lle.flash_lle`.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from functools import partial
from typing import NamedTuple

import jax
import jax.numpy as jnp
from jax import Array, lax

from fugacio.thermo._iteration import lift_captures
from fugacio.thermo._kernel import compile_function
from fugacio.thermo.activity.models import ActivityModel
from fugacio.thermo.implicit import stationary_value

ArrayLike = Array | float
LnCoeffFn = Callable[[Array], Array]

#: Largest step of a scaled mole number ``2 sqrt(W)`` in the minimization.
_LONGEST_STEP = 0.5
#: Error in the mole fractions of a trial phase below which its minimization ends.
_STATIONARY = 1e-11


class StabilityResult(NamedTuple):
    """Outcome of a tangent-plane stability search.

    Attributes:
        stable: ``True`` if no trial phase reached a distance below ``-tol``.
        tpd: The most negative reduced tangent-plane distance observed.
        trial: The (normalized) composition with that distance, a ready initial guess
            for the incipient phase of an unstable feed.
        branch: Index of the trial branch that produced ``trial`` (for package
            tests, 0 is liquid-like and 1 is vapor-like).
        converged: Whether every trial reached a finite stationary point. A
            verdict of stability is established only when this is also true.
    """

    stable: Array
    tpd: Array
    trial: Array
    branch: Array
    converged: Array


class _Search(NamedTuple):
    """State of one trial phase's minimization."""

    trial: Array  # 2 sqrt(W) to evaluate next
    point: Array  # best 2 sqrt(W) so far, and the distance and its slope there
    value: Array
    slope: Array
    inverse: Array  # approximate inverse Hessian
    direction: Array
    length: Array
    w: Array  # normalized composition of ``point``, and ln W of its substitution
    target: Array
    distance: Array  # of ``w``, and the lowest one seen, with its composition
    lowest: Array
    best: Array
    settled: Array  # whether ``point`` is stationary, or can't be evaluated


def _normalize(w: Array, support: Array) -> Array:
    w = jnp.where(support, jnp.maximum(w, 0.0), 0.0)
    return w / jnp.maximum(jnp.sum(w), 1e-300)


def tangent_plane_distance(ln_coeff_fn: LnCoeffFn, z: Array, w: Array) -> Array:
    """Reduced tangent-plane distance of trial phase ``w`` relative to feed ``z``.

    ``tpd(w) = sum_i w_i (ln w_i + ln coeff_i(w) - ln z_i - ln coeff_i(z))``; a
    negative value means the trial phase ``w`` lies below the tangent plane at
    ``z`` and the feed can lower its Gibbs energy by forming it. Components
    absent from ``z`` must be absent from ``w``; they contribute nothing.

    Args:
        ln_coeff_fn: Function from mole fractions to log activity or fugacity coefficients.
        z: Mole fractions of the tested phase, shape ``(n,)``.
        w: Mole fractions of the trial phase, shape ``(n,)``.

    Returns:
        The distance over ``R T``. It's negative if the trial phase shows an instability.
    """
    z = jnp.asarray(z)
    w = jnp.asarray(w)
    support = z > 0
    d = jnp.log(jnp.where(support, z, 1.0)) + ln_coeff_fn(z)
    term = jnp.log(jnp.where(support, w, 1.0)) + ln_coeff_fn(w) - d
    return jnp.sum(jnp.where(support, w * term, 0.0))


def tpd_search(
    branches: Sequence[LnCoeffFn],
    d: Array,
    support: Array,
    starts: Array,
    *,
    z: Array | None = None,
    iterations: int = 160,
    tol: float = 1e-7,
) -> StabilityResult:
    """Search trial phases on every branch against the reference potentials ``d``.

    Args:
        branches: Trial-phase functions ``w -> ln coeff(w)``, one per phase branch.
        d: Reference potentials ``ln x_i + ln coeff_i(x)`` of the tested phase.
        support: Components present in the tested system; others stay absent.
        starts: Initial trial compositions, shape ``(n_starts, n)``.
        z: Mole fractions of the tested phase. They matter only for the slope of the
            distance toward an absent component, for which ``d`` has to be ``ln coeff``.
        iterations: Largest number of evaluations of a trial function per start. The first
            quarter are substitutions, and the rest stop at a stationary point.
        tol: Stationarity tolerance on trial compositions and the stability
            threshold on the distance.

    Returns:
        The most negative distance observed and its trial phase. The distance is
        differentiable with respect to ``d`` and to what the branches depend on, with the
        trial phase held fixed, because it's stationary there. The rest carries no
        derivative.
    """
    branches = tuple(branches)
    potentials = jnp.asarray(d)
    d, support, starts = lax.stop_gradient((jnp.asarray(d), jnp.asarray(support), starts))
    d = jnp.where(support, d, 0.0)
    starts = jax.vmap(lambda w: _normalize(w, support))(jnp.asarray(starts, dtype=float))

    n = d.shape[0]
    substitutions = iterations // 4

    def detached(fn: LnCoeffFn) -> LnCoeffFn:
        """``fn`` without derivatives, which a loop with an open end can't follow backward."""
        lifted, held = lift_captures(lambda w, _: fn(w), starts[0], ())
        held = lax.stop_gradient(held)
        return lambda w: lifted(w, held)

    def trial(fn: LnCoeffFn, w0: Array) -> tuple[Array, Array, Array, Array]:
        """One start. The loop evaluates ``fn`` once per pass, in one place.

        Michelsen's modified tangent-plane distance, ``1 + sum W (ln W + ln coeff - d - 1)``,
        needs no constraint on the trial mole numbers ``W``. In the variables
        ``a = 2 sqrt(W)``, its second derivatives are close to the identity for an ideal
        mixture, which is where the minimization's inverse Hessian begins.
        """

        def open_(loop: tuple[Array, _Search]) -> Array:
            i, state = loop
            return (i <= iterations) & ~((i > substitutions) & state.settled)

        def body(loop: tuple[Array, _Search]) -> tuple[Array, _Search]:
            i, state = loop
            amount = 0.25 * state.trial**2
            total = jnp.maximum(jnp.sum(amount), 1e-300)
            w = amount / total
            ln_coeff = fn(w)
            gap = jnp.log(jnp.maximum(amount, 1e-300)) + ln_coeff - d
            gap = jnp.where(support, gap, 0.0)
            value = 1.0 + jnp.sum(amount * (gap - 1.0))
            slope = 0.5 * state.trial * gap
            distance = jnp.sum(w * gap) - jnp.log(total)
            best = jnp.where(distance < state.lowest, w, state.best)
            lowest = jnp.fmin(state.lowest, distance)
            # Damped successive substitution comes first: it scales trace components well.
            target = jnp.clip(d - ln_coeff, -690.0, 50.0)
            damped = 0.5 * jnp.log(jnp.maximum(w, 1e-300)) + 0.5 * target
            substituted = jnp.where(support, 2.0 * jnp.exp(0.5 * damped), 0.0)

            step, change = state.trial - state.point, slope - state.slope
            # Close to the minimum, the decrease drowns in rounding, but the slope doesn't.
            flat = jnp.abs(value - state.value) <= 1e-13 * (1.0 + jnp.abs(state.value))
            first = i <= substitutions
            accepted = (
                first
                | (value <= state.value + 1e-4 * jnp.vdot(state.slope, step))
                | (flat & (jnp.linalg.norm(slope) < jnp.linalg.norm(state.slope)))
            )
            curvature = jnp.vdot(step, change)
            usable = curvature > 1e-12 * jnp.linalg.norm(step) * jnp.linalg.norm(change)
            usable = usable & accepted & ~first
            rho = jnp.where(usable, 1.0 / jnp.where(usable, curvature, 1.0), 0.0)
            left = jnp.eye(n) - rho * jnp.outer(step, change)
            inverse = left @ state.inverse @ left.T + rho * jnp.outer(step, step)
            point, value, slope, w, target, distance = jax.tree_util.tree_map(
                lambda new, old: jnp.where(accepted, new, old),
                (state.trial, value, slope, w, target, distance),
                (state.point, state.value, state.slope, state.w, state.target, state.distance),
            )
            fresh = -inverse @ slope
            limit = _LONGEST_STEP / jnp.maximum(jnp.max(jnp.abs(fresh)), 1e-300)
            direction = jnp.where(accepted, fresh, state.direction)
            length = jnp.where(accepted, jnp.minimum(1.0, limit), 0.25 * state.length)
            # A mole number can shrink a lot in one step, but it can't change sign.
            minimized = jnp.maximum(point + length * direction, 0.1 * point)
            following = jnp.where(i < substitutions, substituted, minimized)
            error = jnp.max(jnp.abs(w - jax.nn.softmax(jnp.where(support, target, -jnp.inf))))
            settled = ~(error > _STATIONARY)
            return i + 1, _Search(
                following, point, value, slope, inverse, direction, length, w, target, distance,
                lowest, best, settled,
            )  # fmt: skip

        a0 = 2.0 * jnp.sqrt(w0)
        zero = jnp.zeros(n)
        start = _Search(
            a0, a0, jnp.asarray(jnp.inf), zero, jnp.eye(n), zero, jnp.asarray(1.0), w0, zero,
            jnp.asarray(jnp.inf), jnp.asarray(jnp.inf), w0, jnp.asarray(False),
        )  # fmt: skip
        _, end = lax.while_loop(open_, body, (jnp.asarray(0), start))
        final = jax.nn.softmax(jnp.where(support, end.target, -jnp.inf))
        ok = (jnp.max(jnp.abs(end.w - final)) <= tol) & jnp.all(jnp.isfinite(end.w))
        # The search can pass a lower point than the one it settles on. A nonfinite trial (a
        # branch that doesn't exist at this state) offers no evidence of a split, but it does
        # leave the verdict unestablished.
        settled = end.distance <= end.lowest + 1e-10 * (1.0 + jnp.abs(end.lowest))
        found = jnp.where(settled, end.w, end.best)
        return jnp.where(settled, end.distance, end.lowest), found, ok, ok & settled

    results = [jax.vmap(partial(trial, detached(fn)))(starts) for fn in branches]
    distances = jnp.stack([r[0] for r in results])
    trials = jnp.stack([r[1] for r in results])
    oks = jnp.stack([r[2] for r in results])
    stationary = jnp.stack([r[3] for r in results])
    flat = jnp.argmin(distances)
    branch, start = jnp.unravel_index(flat, distances.shape)
    found = lax.stop_gradient(
        StabilityResult(
            stable=distances[branch, start] >= -tol,
            tpd=distances[branch, start],
            trial=trials[branch, start],
            branch=branch,
            converged=jnp.all(oks),
        )
    )

    def stationarity(w: Array, params: tuple[Array, ...]) -> Array:
        potentials, branch, _, support = params
        ln_coeff = jnp.stack([fn(w) for fn in branches])[branch]
        return w - jax.nn.softmax(jnp.where(support, potentials - ln_coeff, -jnp.inf))

    def distance(state: tuple[Array, Array], params: tuple[Array, ...]) -> Array:
        tpd, w = state
        potentials, branch, traces, support = params
        gap = jnp.stack([fn(w) for fn in branches])[branch] - potentials
        # A trace of an absent component enters the trial phase in proportion to its amount.
        taken = jnp.exp(lax.stop_gradient(jnp.where(support, -jnp.inf, tpd - gap)))
        return jnp.sum(jnp.where(support, w * gap, -taken * traces))

    traces = jnp.zeros(n) if z is None else jnp.asarray(z, dtype=float)
    tpd = stationary_value(
        distance,
        stationarity,
        found.tpd,
        found.trial,
        (potentials, branch, traces, support),
        stationary[branch, start],
    )
    return found._replace(tpd=tpd)


def enrichment_starts(z: Array, *, strength: float = 0.95) -> Array:
    """Trial compositions enriched toward each pure component, plus the feed.

    Args:
        z: Overall mole fractions, shape ``(n,)``.
        strength: Mole fraction that each start adds of its component.

    Returns:
        Mole fractions, shape ``(n + 1, n)``.
    """
    z = jnp.asarray(z, dtype=float)
    spikes = strength * jnp.eye(z.shape[0]) + (1.0 - strength) * z[None, :]
    return jnp.concatenate((z[None, :], spikes))


def feed_potentials(branches: Sequence[LnCoeffFn], z: Array, support: Array) -> Array:
    """Reference potentials of the feed's lowest-Gibbs single-phase branch.

    Args:
        branches: Functions from mole fractions to log fugacity coefficients, one for each
            phase branch.
        z: Overall mole fractions, shape ``(n,)``.
        support: Which components are present, shape ``(n,)``.

    Returns:
        ``ln z_i + ln phi_i`` of the feed, shape ``(n,)``.
    """
    z = jnp.asarray(z, dtype=float)
    ln_z = jnp.log(jnp.where(support, z, 1.0))
    values = jnp.stack([fn(z) for fn in branches])
    gibbs = jnp.sum(jnp.where(support, z * (ln_z + values), 0.0), axis=1)
    gibbs = jnp.where(jnp.isfinite(gibbs), gibbs, jnp.inf)
    return ln_z + values[jnp.argmin(gibbs)]


@compile_function("iterations", "tol")
def liquid_stability(
    model: ActivityModel,
    t: ArrayLike,
    z: Array,
    *,
    iterations: int = 160,
    tol: float = 1e-7,
) -> StabilityResult:
    """Test a liquid of composition ``z`` for splitting into two liquids at ``T``.

    Uses the activity coefficients as the trial function and starts enriched
    toward each pure component. A negative ``tpd`` flags a miscibility gap; the
    returned ``trial`` seeds `fugacio.thermo.lle.flash_lle`.

    Args:
        model: Liquid activity model.
        t: Temperature (K).
        z: Mole fractions of the liquid, shape ``(n,)``.
        iterations: Evaluations of a trial phase per start.
        tol: Largest change of a stationary trial composition, and the distance below zero
            that counts as unstable.

    Returns:
        The verdict and the most unstable trial phase.
    """
    z = jnp.asarray(z, dtype=float)
    support = z > 0

    def ln_gamma(w: Array) -> Array:
        return model.ln_gamma(w, t)

    d = jnp.log(jnp.where(support, z, 1.0)) + ln_gamma(z)
    return tpd_search(
        (ln_gamma,), d, support, enrichment_starts(z), z=z, iterations=iterations, tol=tol
    )


__all__ = [
    "StabilityResult",
    "enrichment_starts",
    "feed_potentials",
    "liquid_stability",
    "tangent_plane_distance",
    "tpd_search",
]
