"""Energy targeting: the problem table algorithm, composite curves, and the pinch.

This is the differentiable heart of heat integration. Given a set of hot and cold
`HeatStream` objects and a minimum
approach temperature ``dt_min``, the **problem table algorithm** computes the
thermodynamic minimum hot- and cold-utility duties and locates the **pinch**, the
temperature that divides the process into a heat-deficit region (above) and a
heat-surplus region (below) and sets the ceiling on heat recovery.

The construction is the textbook one (Linnhoff and Flower):

1. *Shift* temperatures into a common interval scale (hot streams down by
   ``dt_min / 2`` and cold streams up by ``dt_min / 2``) so that a hot and a
   cold stream exactly ``dt_min`` apart in real temperature coincide, and any
   overlap in shifted temperature is feasible heat exchange.
2. Form temperature intervals at the shifted supply/target temperatures and, in
   each, net the hot against the cold heat-capacity flowrates to get the interval
   heat surplus/deficit.
3. *Cascade* heat down the intervals. The most negative point of the cascade
   started with zero input is the minimum hot utility; adding it makes the
   cascade non-negative everywhere and the point where it touches zero is the
   pinch. The heat leaving the bottom is the minimum cold utility.

Every quantity is a smooth (a.e.) function of the stream temperatures, the
heat-capacity flowrates, and ``dt_min``, so ``jax.grad`` flows through the whole
target, the basis for gradient-based heat-recovery optimization.

Composite curves (`composite_curves`) and the grand composite curve
(`grand_composite_curve`) return the canonical temperature-enthalpy data
for plotting and area targeting.
"""

from __future__ import annotations

from typing import NamedTuple

import jax.numpy as jnp
from jax import Array, lax

from fugacio.sim.integration.streams import HeatStream, require, stack

ArrayLike = Array | float

#: Fraction of the total stream duty below which a duty is treated as zero.
_DUTY_TOL = 1e-9
#: Distance that tells coincident interval boundaries apart (K).
_NUDGE = 1e-8


def _intervals(lo: Array, hi: Array, shift: Array | float = 0.0) -> tuple[Array, Array, Array]:
    """Sort the ends of the streams into temperature intervals, with sound derivatives.

    Where boundaries coincide, a stream belongs to the empty interval between them or it
    doesn't, depending on which way they're about to move. That changes no duty, but it
    does change the derivatives. So the order and the membership come from boundaries
    that are nudged apart, as if ``dt_min`` and each temperature were a hair larger. The
    derivatives are then those on one side of a kink, and exact where there's no kink.

    Args:
        lo: Lower temperature of each stream (K), shape ``(n,)``.
        hi: Upper temperature of each stream (K), shape ``(n,)``.
        shift: Direction in which ``dt_min`` moves each stream, shape ``(n,)``.

    Returns:
        ``(edges, nudged, present)``: the ``2 n`` boundaries, ascending (K), the same
        nudged apart, and whether each stream is present in each of the ``2 n - 1``
        intervals, shape ``(2 n - 1, n)``.
    """
    n = lo.shape[0]
    apart = 0.1 * _NUDGE * jnp.arange(2 * n) / n
    lo_nudged = lax.stop_gradient(lo) + _NUDGE * shift + apart[:n]
    # The nudge mustn't turn an empty stream inside out.
    hi_nudged = lax.stop_gradient(hi) + _NUDGE * shift + apart[n:]
    ends = jnp.concatenate([lo_nudged, hi_nudged])
    order = jnp.argsort(ends)
    nudged = ends[order]
    mid = 0.5 * (nudged[:-1] + nudged[1:])
    present = (lo_nudged[None, :] < mid[:, None]) & (mid[:, None] < hi_nudged[None, :])
    return jnp.concatenate([lo, hi])[order], nudged, present


class HeatCascade(NamedTuple):
    """The problem-table heat cascade and the targets read off it.

    Attributes:
        dt_min: Minimum approach temperature used (K).
        shifted_temperatures: Interval-boundary temperatures on the shifted
            scale, descending (K), shape ``(m,)``.
        interval_cp: Net ``sum(CP_hot) - sum(CP_cold)`` in each interval (W/K),
            shape ``(m - 1,)``.
        interval_dh: Net heat surplus of each interval (W), shape ``(m - 1,)``.
        cascade: Feasible (non-negative) cascaded heat flow at each boundary (W),
            shape ``(m,)``; ``cascade[0]`` is the hot utility, ``cascade[-1]`` the
            cold utility, and it touches zero at the pinch.
        hot_utility: Minimum hot-utility duty ``Q_h,min`` (W).
        cold_utility: Minimum cold-utility duty ``Q_c,min`` (W).
        pinch_shifted_temperature: Shifted temperature of the pinch (K). Without a pinch,
            it's the end of the problem that needs no utility.
        has_pinch: Whether a genuine pinch exists (both utilities non-zero).
    """

    dt_min: Array
    shifted_temperatures: Array
    interval_cp: Array
    interval_dh: Array
    cascade: Array
    hot_utility: Array
    cold_utility: Array
    pinch_shifted_temperature: Array
    has_pinch: Array


def heat_cascade(streams: list[HeatStream], dt_min: ArrayLike) -> HeatCascade:
    """Run the problem table algorithm and return the full `HeatCascade`.

    Args:
        streams: The hot and cold process streams (classified by their own
            supply/target temperatures).
        dt_min: Minimum approach temperature ``dt_min`` (K).

    Returns:
        A `HeatCascade` carrying the minimum utilities, the pinch, and the
        interval data.

    Raises:
        ValueError: If there are no streams or a concrete ``dt_min`` is negative.
    """
    t_supply, t_target, cp, _ = stack(streams)
    dt = jnp.asarray(dt_min, dtype=float)
    require(dt >= 0.0, "dt_min can't be negative")
    half = 0.5 * dt

    is_hot = t_supply > t_target
    # Shift each stream onto the common (interval) temperature scale.
    shift = jnp.where(is_hot, -half, half)
    sh_supply = t_supply + shift
    sh_target = t_target + shift
    hi = jnp.maximum(sh_supply, sh_target)
    lo = jnp.minimum(sh_supply, sh_target)
    # Signed heat-capacity flowrate: hot streams release (+), cold absorb (-).
    signed_cp = jnp.where(is_hot, cp, -cp)

    # Interval boundaries: every shifted supply/target temperature, descending.
    edges, nudged, present = (a[::-1] for a in _intervals(lo, hi, jnp.where(is_hot, -1.0, 1.0)))
    interval_cp = jnp.sum(present * signed_cp[None, :], axis=1)
    interval_dh = interval_cp * (edges[:-1] - edges[1:])

    # Infeasible cascade (zero heat input at the top), then shift up to feasible. Its
    # lowest point is the pinch, or the top itself if the problem needs no heating.
    def fall(boundaries: Array) -> Array:
        steps = interval_cp * (boundaries[:-1] - boundaries[1:])
        return jnp.concatenate([jnp.zeros((1,)), jnp.cumsum(steps)])

    infeasible = fall(edges)
    pinch_index = jnp.argmin(fall(nudged))
    hot_utility = 0.0 - infeasible[pinch_index]
    cascade = infeasible + hot_utility
    cold_utility = cascade[-1]
    pinch_shifted = edges[pinch_index]
    zero_duty = _DUTY_TOL * jnp.sum(cp * jnp.abs(t_supply - t_target))
    has_pinch = (hot_utility > zero_duty) & (cold_utility > zero_duty)

    return HeatCascade(
        dt_min=dt,
        shifted_temperatures=edges,
        interval_cp=interval_cp,
        interval_dh=interval_dh,
        cascade=cascade,
        hot_utility=hot_utility,
        cold_utility=cold_utility,
        pinch_shifted_temperature=pinch_shifted,
        has_pinch=has_pinch,
    )


class PinchResult(NamedTuple):
    """Headline energy targets for a heat-integration problem.

    Attributes:
        dt_min: Minimum approach temperature (K).
        hot_utility: Minimum hot-utility duty ``Q_h,min`` (W).
        cold_utility: Minimum cold-utility duty ``Q_c,min`` (W).
        heat_recovery: Process-to-process heat recovered at the target (W).
        pinch_temperature: Mean (shifted) pinch temperature (K). This and the next two are
            NaN if there's no pinch.
        hot_pinch_temperature: Pinch temperature on the hot-stream scale (K).
        cold_pinch_temperature: Pinch temperature on the cold-stream scale (K).
        has_pinch: Whether a genuine pinch exists (``False`` for a threshold
            problem needing only one utility).
    """

    dt_min: Array
    hot_utility: Array
    cold_utility: Array
    heat_recovery: Array
    pinch_temperature: Array
    hot_pinch_temperature: Array
    cold_pinch_temperature: Array
    has_pinch: Array


def pinch_analysis(streams: list[HeatStream], dt_min: ArrayLike) -> PinchResult:
    """Compute the minimum utilities, heat recovery, and pinch temperatures.

    Args:
        streams: Hot and cold process streams.
        dt_min: Minimum approach temperature (K).

    Returns:
        A `PinchResult`.
    """
    casc = heat_cascade(streams, dt_min)
    half = 0.5 * casc.dt_min
    t_supply, t_target, cp, _ = stack(streams)
    is_hot = t_supply > t_target
    total_hot_duty = jnp.sum(jnp.where(is_hot, cp * jnp.abs(t_supply - t_target), 0.0))
    # Heat recovered = hot duty served by the process rather than cold utility.
    heat_recovery = total_hot_duty - casc.cold_utility
    pinch = jnp.where(casc.has_pinch, casc.pinch_shifted_temperature, jnp.nan)
    return PinchResult(
        dt_min=casc.dt_min,
        hot_utility=casc.hot_utility,
        cold_utility=casc.cold_utility,
        heat_recovery=heat_recovery,
        pinch_temperature=pinch,
        hot_pinch_temperature=pinch + half,
        cold_pinch_temperature=pinch - half,
        has_pinch=casc.has_pinch,
    )


def minimum_utilities(streams: list[HeatStream], dt_min: ArrayLike) -> tuple[Array, Array]:
    """Return just ``(hot_utility, cold_utility)`` minimum duties (W), a convenience.

    Args:
        streams: Hot and cold streams, from `make_stream` or `heat_stream`.
        dt_min: Minimum approach temperature (K).

    Returns:
        ``(hot_utility, cold_utility)`` (W).
    """
    casc = heat_cascade(streams, dt_min)
    return casc.hot_utility, casc.cold_utility


class CompositeSegments(NamedTuple):
    """A composite curve as contiguous temperature segments (one side, hot or cold).

    There are ``k = 2 n - 1`` segments for ``n`` streams in all, whatever the split
    between hot and cold, and the ones that a side doesn't need have no width.

    Attributes:
        t_lo: Lower temperature of each segment (K), shape ``(k,)``.
        t_hi: Upper temperature of each segment (K), shape ``(k,)``.
        h_lo: Cumulative enthalpy at ``t_lo`` (W), shape ``(k,)``.
        h_hi: Cumulative enthalpy at ``t_hi`` (W), shape ``(k,)``.
        cp: Total heat-capacity flowrate of the segment (W/K), shape ``(k,)``.
        inv_h: Enthalpy-weighted mean film resistance ``sum(CP/h)/sum(CP)``
            (m^2*K/W), shape ``(k,)``, the area-target weight of the segment.
    """

    t_lo: Array
    t_hi: Array
    h_lo: Array
    h_hi: Array
    cp: Array
    inv_h: Array


def _side_segments(streams: list[HeatStream], *, hot: bool) -> CompositeSegments:
    """Build the composite segments for one side from its member streams.

    The streams of the other side stay in the arrays with no width and no ``CP``, so the
    shapes don't depend on which streams are hot, and temperatures can be traced.
    """
    t_supply, t_target, cp_s, h_s = stack(streams)
    member = (t_supply > t_target) if hot else (t_supply <= t_target)
    t_lo_s = jnp.minimum(t_supply, t_target)
    t_hi_s = jnp.maximum(t_supply, t_target)
    # A side without streams collapses to one temperature.
    bottom = jnp.where(jnp.any(member), jnp.min(jnp.where(member, t_lo_s, jnp.inf)), t_lo_s[0])
    t_lo_s = jnp.where(member, t_lo_s, bottom)
    t_hi_s = jnp.where(member, t_hi_s, bottom)
    cp_s = jnp.where(member, cp_s, 0.0)

    temps, _, present = _intervals(t_lo_s, t_hi_s)
    seg_lo = temps[:-1]
    seg_hi = temps[1:]
    seg_cp = jnp.sum(present * cp_s[None, :], axis=1)
    seg_cp_over_h = jnp.sum(present * (cp_s / h_s)[None, :], axis=1)
    inv_h = seg_cp_over_h / jnp.where(seg_cp > 0.0, seg_cp, 1.0)

    dh = seg_cp * (seg_hi - seg_lo)
    h_boundaries = jnp.concatenate([jnp.zeros((1,)), jnp.cumsum(dh)])
    return CompositeSegments(
        t_lo=seg_lo,
        t_hi=seg_hi,
        h_lo=h_boundaries[:-1],
        h_hi=h_boundaries[1:],
        cp=seg_cp,
        inv_h=inv_h,
    )


class CompositeCurves(NamedTuple):
    """Hot and cold composite curves positioned for the given ``dt_min``.

    The cold composite is offset in enthalpy by the cold-utility target so the
    curves overlap exactly over the recoverable heat and approach to ``dt_min``
    at the pinch.

    Attributes:
        hot_t, hot_h: Hot composite temperature (K) and enthalpy (W) breakpoints,
            ascending. Points can repeat.
        cold_t, cold_h: Cold composite temperature (K) and enthalpy (W).
        min_approach: Minimum vertical temperature gap between the curves (K). It's
            never below ``dt_min``, and it equals ``dt_min`` if the utility targets
            change with ``dt_min``. It's infinite if the streams can't exchange any
            heat.
    """

    hot_t: Array
    hot_h: Array
    cold_t: Array
    cold_h: Array
    min_approach: Array


def composite_curves(streams: list[HeatStream], dt_min: ArrayLike) -> CompositeCurves:
    """Hot and cold composite curves (temperature-enthalpy), positioned by ``dt_min``.

    Args:
        streams: Hot and cold process streams.
        dt_min: Minimum approach temperature (K).

    Returns:
        A `CompositeCurves` with the two curves and the minimum approach between them.
    """
    casc = heat_cascade(streams, dt_min)
    hot = _side_segments(streams, hot=True)
    cold = _side_segments(streams, hot=False)

    hot_t = jnp.concatenate([hot.t_lo[:1], hot.t_hi])
    hot_h = jnp.concatenate([hot.h_lo[:1], hot.h_hi])
    cold_t = jnp.concatenate([cold.t_lo[:1], cold.t_hi])
    cold_h = jnp.concatenate([cold.h_lo[:1], cold.h_hi]) + casc.cold_utility

    # The gap between two piecewise-linear curves is extremized at a breakpoint of
    # either, so sampling the union of breakpoints (clipped to the overlap) is exact.
    # A curve jumps in temperature where none of its streams is present, so sample a
    # hair to each side of the breakpoints, on both curves at once.
    overlap_lo = casc.cold_utility
    overlap_hi = jnp.minimum(hot_h[-1], cold_h[-1])
    hair = 1e-11 * jnp.maximum(hot_h[-1], cold_h[-1])
    breaks = jnp.concatenate([hot_h, cold_h])
    samples = jnp.clip(
        jnp.concatenate([breaks - hair, breaks + hair]), overlap_lo + hair, overlap_hi - hair
    )
    gap = jnp.interp(samples, hot_h, hot_t) - jnp.interp(samples, cold_h, cold_t)
    exchanges_heat = overlap_hi - overlap_lo > 1e3 * hair
    min_approach = jnp.where(exchanges_heat, jnp.min(gap), jnp.inf)

    return CompositeCurves(
        hot_t=hot_t,
        hot_h=hot_h,
        cold_t=cold_t,
        cold_h=cold_h,
        min_approach=min_approach,
    )


class GrandComposite(NamedTuple):
    """The grand composite curve: net heat flow vs shifted temperature.

    Attributes:
        shifted_temperature: Interval-boundary shifted temperatures (K), shape
            ``(m,)``, descending.
        net_heat_flow: Feasible cascaded heat flow at each boundary (W); the
            curve touches zero at the pinch, equals the hot utility at the top and
            the cold utility at the bottom.
    """

    shifted_temperature: Array
    net_heat_flow: Array


def grand_composite_curve(streams: list[HeatStream], dt_min: ArrayLike) -> GrandComposite:
    """Grand composite curve (shifted temperature vs net heat flow).

    The GCC is the master diagram for utility selection: its shape shows where
    multiple utility levels can be placed and where heat pockets recover
    internally.

    Args:
        streams: Hot and cold streams, from `make_stream` or `heat_stream`.
        dt_min: Minimum approach temperature (K).

    Returns:
        The curve.
    """
    casc = heat_cascade(streams, dt_min)
    return GrandComposite(
        shifted_temperature=casc.shifted_temperatures,
        net_heat_flow=casc.cascade,
    )
