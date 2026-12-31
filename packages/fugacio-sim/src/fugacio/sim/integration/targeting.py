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

from collections.abc import Sequence
from typing import Any, NamedTuple

import jax.numpy as jnp
from jax import Array, lax

from fugacio.sim.integration.streams import HeatStream, require, stack
from fugacio.sim.numerics import only_if

ArrayLike = Array | float

#: Fraction of the total stream duty below which a duty is treated as zero.
_DUTY_TOL = 1e-9
#: Distance that tells coincident interval boundaries apart (K).
_NUDGE = 1e-8
#: The same for the temperatures of a utility, which is no process stream (K).
UTILITY_NUDGE = 0.17 * _NUDGE


def nudged(streams: list[HeatStream], dt_min: Array) -> tuple[list[HeatStream], Array]:
    """The same problem with a slightly larger ``dt_min`` and no two temperatures equal.

    Where temperatures coincide, the targets have a kink: a stream belongs to the empty
    interval between them or it doesn't, depending on which way they're about to move.
    That changes no target, but it does change the derivatives. So everything that's
    discrete (the order of the temperatures, which stream is where, and the pinch) comes
    from this copy, and the numbers come from the real problem. All the derivatives are
    then those on the same side of the kink, and exact where there's no kink.

    Args:
        streams: Hot and cold process streams.
        dt_min: Minimum approach temperature (K).

    Returns:
        ``(streams, dt_min)`` of the copy, which no derivative passes through.
    """
    copy = []
    trace = 1e-10 * lax.stop_gradient(jnp.sum(stack(streams)[2]))
    for i, s in enumerate(streams):
        t_supply, t_target = (
            lax.stop_gradient(jnp.asarray(t, dtype=float)) for t in (s.t_supply, s.t_target)
        )
        # The top of a stream moves further than its bottom, so an empty one stays cold.
        bottom = 0.1 * _NUDGE * i / (len(streams) + 1)
        top = bottom + 0.1 * _NUDGE
        is_hot = t_supply > t_target
        copy.append(
            HeatStream(
                t_supply + jnp.where(is_hot, top, bottom),
                t_target + jnp.where(is_hot, bottom, top),
                # A stream without a ``CP`` is about to get one.
                lax.stop_gradient(jnp.asarray(s.cp, dtype=float)) + trace,
                lax.stop_gradient(jnp.asarray(s.h, dtype=float)),
                s.name,
            )
        )
    return copy, lax.stop_gradient(jnp.asarray(dt_min, dtype=float)) + _NUDGE


def _intervals(lo: Array, hi: Array) -> tuple[Array, Array]:
    """Order the ends of the streams into temperature intervals.

    Args:
        lo: Lower temperature of each stream (K), shape ``(n,)``, from a `nudged` problem.
        hi: Upper temperature of each stream (K), shape ``(n,)``.

    Returns:
        ``(order, present)``: the ascending order of ``[*lo, *hi]``, and whether each
        stream is present in each of the ``2 n - 1`` intervals, shape ``(2 n - 1, n)``.
    """
    ends = jnp.concatenate([lo, hi])
    order = jnp.argsort(ends)
    edges = ends[order]
    mid = 0.5 * (edges[:-1] + edges[1:])
    return order, (lo[None, :] < mid[:, None]) & (mid[:, None] < hi[None, :])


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


def _shifted(streams: list[HeatStream], dt_min: Array) -> tuple[Array, Array, Array]:
    """Lower and upper shifted temperatures (K), and ``CP`` above zero for a hot stream (W/K)."""
    t_supply, t_target, cp, _ = stack(streams)
    is_hot = t_supply > t_target
    # Shift each stream onto the common (interval) temperature scale.
    shift = jnp.where(is_hot, -0.5 * dt_min, 0.5 * dt_min)
    lo = jnp.where(is_hot, t_target, t_supply) + shift
    hi = jnp.where(is_hot, t_supply, t_target) + shift
    return lo, hi, jnp.where(is_hot, cp, -cp)


def paired_cascade(
    streams: list[HeatStream], dt_min: Array, copy: list[HeatStream], copy_dt_min: Array
) -> tuple[HeatCascade, HeatCascade]:
    """The cascades of a problem and of its `nudged` copy, both in the order of the copy.

    Args:
        streams: Hot and cold process streams.
        dt_min: Minimum approach temperature (K).
        copy: The nudged streams.
        copy_dt_min: The nudged minimum approach temperature (K).

    Returns:
        ``(cascade, cascade of the copy)``.
    """
    lo, hi, signed_cp = _shifted(copy, copy_dt_min)
    # Descending, from the top of the problem.
    order, present = (a[::-1] for a in _intervals(lo, hi))

    def fall(ends: tuple[Array, Array, Array]) -> tuple[Array, Array, Array, Array]:
        lo, hi, signed_cp = ends
        edges = jnp.concatenate([lo, hi])[order]
        interval_cp = jnp.sum(present * signed_cp[None, :], axis=1)
        interval_dh = interval_cp * (edges[:-1] - edges[1:])
        return (
            edges,
            interval_cp,
            interval_dh,
            jnp.concatenate([jnp.zeros((1,)), jnp.cumsum(interval_dh)]),
        )

    # Infeasible cascade (zero heat input at the top), then shift up to feasible. Its
    # lowest point is the pinch, or the top itself if the problem needs no heating.
    fallen = fall((lo, hi, signed_cp))
    pinch_index = jnp.argmin(fallen[-1])

    def cascade(problem: list[HeatStream], dt: Array, fallen: tuple[Array, ...]) -> HeatCascade:
        edges, interval_cp, interval_dh, infeasible = fallen
        hot_utility = 0.0 - infeasible[pinch_index]
        flow = infeasible + hot_utility
        t_supply, t_target, cp, _ = stack(problem)
        zero_duty = _DUTY_TOL * jnp.sum(cp * jnp.abs(t_supply - t_target))
        return HeatCascade(
            dt_min=dt,
            shifted_temperatures=edges,
            interval_cp=interval_cp,
            interval_dh=interval_dh,
            cascade=flow,
            hot_utility=hot_utility,
            cold_utility=flow[-1],
            pinch_shifted_temperature=edges[pinch_index],
            has_pinch=(hot_utility > zero_duty) & (flow[-1] > zero_duty),
        )

    return (
        cascade(streams, dt_min, fall(_shifted(streams, dt_min))),
        cascade(copy, copy_dt_min, fallen),
    )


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
    dt = jnp.asarray(dt_min, dtype=float)
    require(dt >= 0.0, "dt_min can't be negative")
    return paired_cascade(streams, dt, *nudged(streams, dt))[0]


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
    total_hot_duty = jnp.sum(jnp.where(is_hot, cp * (t_supply - t_target), 0.0))
    # Heat recovered = hot duty served by the process rather than cold utility.
    heat_recovery = total_hot_duty - casc.cold_utility
    pinch = only_if(casc.has_pinch, casc.pinch_shifted_temperature, t_supply, t_target, cp, dt_min)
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
        streams: Hot and cold streams, from `make_heat_stream` or `heat_stream`.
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


def side_segments(
    streams: list[HeatStream], copy: list[HeatStream], *, hot: bool
) -> tuple[CompositeSegments, CompositeSegments]:
    """Build the composite segments of one side, for a problem and its `nudged` copy.

    The streams of the other side stay in the arrays with no width and no ``CP``, so the
    shapes don't depend on which streams are hot, and temperatures can be traced.

    Args:
        streams: Hot and cold streams.
        copy: The nudged streams.
        hot: Whether to build the hot side.

    Returns:
        ``(segments, segments of the copy)``.
    """
    t_supply, t_target, _, _ = stack(copy)
    member = (t_supply > t_target) if hot else (t_supply <= t_target)
    lowest = jnp.argmin(jnp.where(member, t_target if hot else t_supply, jnp.inf))

    def ends(problem: list[HeatStream]) -> tuple[Array, Array]:
        t_supply, t_target, _, _ = stack(problem)
        lo, hi = (t_target, t_supply) if hot else (t_supply, t_target)
        # A side without streams collapses to one temperature.
        return jnp.where(member, lo, lo[lowest]), jnp.where(member, hi, lo[lowest])

    order, present = _intervals(*ends(copy))

    def segments(problem: list[HeatStream], empty: Array) -> CompositeSegments:
        _, _, cp_s, h_s = stack(problem)
        cp_s = jnp.where(member, cp_s, 0.0)
        temps = jnp.concatenate(ends(problem))[order]
        cp = jnp.sum(present * cp_s[None, :], axis=1)
        cp_over_h = jnp.sum(present * (cp_s / h_s)[None, :], axis=1)
        dh = cp * (temps[1:] - temps[:-1])
        enthalpy = jnp.concatenate([jnp.zeros((1,)), jnp.cumsum(dh)])
        return CompositeSegments(
            t_lo=temps[:-1],
            t_hi=temps[1:],
            h_lo=enthalpy[:-1],
            h_hi=enthalpy[1:],
            cp=cp,
            inv_h=jnp.where(cp > 0.0, cp_over_h / jnp.where(cp > 0.0, cp, 1.0), empty),
        )

    other = segments(copy, jnp.zeros(()))
    return segments(streams, other.inv_h), other


class ApproachGrid(NamedTuple):
    """The gap between a hot and a cold curve, on every interval between their breakpoints.

    Attributes:
        start: Enthalpy at the lower end of each interval (W).
        width: Heat exchanged in each interval (W).
        gap_lo: Temperature gap at the lower end of each interval (K).
        gap_hi: Temperature gap at the upper end of each interval (K).
        hot_index: Hot segment of each interval.
        cold_index: Cold segment of each interval.
    """

    start: Array
    width: Array
    gap_lo: Array
    gap_hi: Array
    hot_index: Array
    cold_index: Array


def approach_grids(
    curves: tuple[Sequence[Array], Sequence[Array]],
    copy: tuple[Sequence[Array], Sequence[Array]],
) -> tuple[ApproachGrid, ApproachGrid]:
    """Compare two curves over the union of their breakpoints, in the order of a copy.

    An interval that's about to open has no width in the problem, but it has one in the
    `nudged` copy.

    Args:
        curves: The hot and the cold curve, each as ``(h_lo, h_hi, t_lo, t_hi)`` of its
            segments, in W and K.
        copy: The same for the nudged problem.

    Returns:
        ``(grid, grid of the copy)``.
    """
    points = jnp.concatenate([*copy[0][:2], *copy[1][:2]])
    order = jnp.argsort(points)
    points = points[order]
    mid = 0.5 * (points[:-1] + points[1:])
    # The segment of each side whose upper enthalpy comes next.
    index = [
        jnp.clip(jnp.searchsorted(side[1], mid, side="left"), 0, side[1].shape[0] - 1)
        for side in copy
    ]

    def grid(
        pair: tuple[Sequence[Array], Sequence[Array]], parts: Any, narrow: float
    ) -> tuple[ApproachGrid, Any]:
        """The grid, and how far along its segment each end of an interval is on each curve."""
        points = jnp.concatenate([*pair[0][:2], *pair[1][:2]])[order]
        ends = (points[:-1], points[1:])
        found, temperatures = [], []
        for k, (side, i) in enumerate(zip(pair, index, strict=True)):
            h_lo, h_hi, t_lo, t_hi = (a[i] for a in side)
            wide = h_hi - h_lo > narrow
            span = jnp.where(wide, h_hi - h_lo, 1.0)
            # A segment without heat still has two temperatures.
            part = [
                jnp.where(wide, (h - h_lo) / span, 0.0 if parts is None else parts[k][n])
                for n, h in enumerate(ends)
            ]
            found.append(part)
            temperatures.append([t_lo + (t_hi - t_lo) * p for p in part])
        gaps = [hot - cold for hot, cold in zip(*temperatures, strict=True)]
        return ApproachGrid(ends[0], ends[1] - ends[0], *gaps, *index), found

    copy_grid, parts = grid(copy, None, 0.0)
    return grid(curves, parts, 1e-12)[0], copy_grid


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
    dt = jnp.asarray(dt_min, dtype=float)
    require(dt >= 0.0, "dt_min can't be negative")
    copy, copy_dt = nudged(streams, dt)
    cascades = paired_cascade(streams, dt, copy, copy_dt)
    hots = side_segments(streams, copy, hot=True)
    colds = tuple(
        c._replace(h_lo=c.h_lo + casc.cold_utility, h_hi=c.h_hi + casc.cold_utility)
        for c, casc in zip(side_segments(streams, copy, hot=False), cascades, strict=True)
    )
    hot, cold = hots[0], colds[0]
    hot_, cold_ = hots[1], colds[1]
    grid, copy_grid = approach_grids(
        (hot[2:4] + hot[:2], cold[2:4] + cold[:2]), (hot_[2:4] + hot_[:2], cold_[2:4] + cold_[:2])
    )
    # The gap between two piecewise-linear curves is extremized at the end of an interval.
    # It counts only where both curves are, and not in the slivers that roundoff makes.
    middle = grid.start + 0.5 * grid.width
    counts = (
        (grid.width > 1e-11 * jnp.maximum(hot.h_hi[-1], cold.h_hi[-1]))
        & (middle > jnp.maximum(hot.h_lo[0], cold.h_lo[0]))
        & (middle < jnp.minimum(hot.h_hi[-1], cold.h_hi[-1]))
    )
    nearest = jnp.argmin(
        jnp.where(jnp.tile(counts, 2), jnp.append(copy_grid.gap_lo, copy_grid.gap_hi), jnp.inf)
    )
    gap = jnp.append(grid.gap_lo, grid.gap_hi)[nearest]
    min_approach = jnp.where(jnp.any(counts), gap, jnp.inf)

    hot_t = jnp.concatenate([hot.t_lo[:1], hot.t_hi])
    hot_h = jnp.concatenate([hot.h_lo[:1], hot.h_hi])
    cold_t = jnp.concatenate([cold.t_lo[:1], cold.t_hi])
    cold_h = jnp.concatenate([cold.h_lo[:1], cold.h_hi])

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
        streams: Hot and cold streams, from `make_heat_stream` or `heat_stream`.
        dt_min: Minimum approach temperature (K).

    Returns:
        The curve.
    """
    casc = heat_cascade(streams, dt_min)
    return GrandComposite(
        shifted_temperature=casc.shifted_temperatures,
        net_heat_flow=casc.cascade,
    )


class UtilityTemperatures(NamedTuple):
    """How hot the hot utility must be, and how cold the cold one.

    Attributes:
        hot: Lowest temperature at which one hot utility can give all of the heat.
        cold: Highest temperature at which one cold utility can take all of the heat.
    """

    hot: Array
    cold: Array


def utility_temperatures(streams: list[HeatStream], dt_min: ArrayLike) -> UtilityTemperatures:
    """The mildest temperatures at which one hot and one cold utility can do the job.

    They come from the grand composite curve. Heat that enters at the hot temperature or
    above reaches every stream that needs it, and the streams above it heat each other. A
    utility at a milder temperature would leave some of the minimum duty undone.

    Args:
        streams: Hot and cold streams, from `make_heat_stream` or `heat_stream`.
        dt_min: Minimum approach temperature (K), which the utilities keep as well.

    Returns:
        The temperatures, on the scale of the streams. One is NaN if the streams don't need
        that utility.
    """
    curve = grand_composite_curve(streams, dt_min)
    t, heat = curve
    t_supply, t_target, cp, _ = stack(streams)
    slack = _DUTY_TOL * jnp.sum(cp * jnp.abs(t_supply - t_target))

    def mildest(t: Array, heat: Array) -> Array:
        """Where the curve first falls below the duty that enters at its start."""
        duty = heat[0]
        i = jnp.argmax(heat < duty - slack)
        above, below = heat[i - 1], heat[i]
        share = (above - duty) / jnp.where(above > below, above - below, 1.0)
        return jnp.where(duty > slack, t[i - 1] + share * (t[i] - t[i - 1]), jnp.nan)

    half = 0.5 * jnp.asarray(dt_min, dtype=float)
    return UtilityTemperatures(mildest(t, heat) + half, mildest(t[::-1], heat[::-1]) - half)
