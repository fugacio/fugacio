"""Heat-exchanger network synthesis by the pinch design method.

Targeting says *how much* heat to recover and *how much* area it needs; this
module proposes an actual network of exchangers. It follows Linnhoff and
Hindmarsh's **pinch design method**:

1. Divide each stream at the pinch, where its own supply and target allow it. No
   heat crosses the pinch, so the two sides are designed separately.
2. On each side, start at the pinch, where the driving forces are tightest, and work
   outward. A match gets the largest duty that finishes one of its streams or, before
   that, closes the approach to ``dt_min``. At the pinch itself, that limit is the CP
   criterion of the method: a match whose approach would shrink gets no duty.
3. Search the possible orders of matches for the one that leaves the least heat to
   extra utilities and then needs the fewest units.
4. Serve what's left of each stream with a heater or a cooler.

A threshold problem has no pinch at ``dt_min``. It's designed from the end that needs no
utility and, if that misses the target, at the largest approach that needs no more utility.
A pinch appears there, and a network that keeps the larger approach keeps ``dt_min`` too.

Some problems can't reach the minimum utilities unless streams split. If the search
misses the target, each side of the pinch is designed again as a few stages, after Yee and
Grossmann. In a stage, a stream can split into parallel branches that all leave at the same
temperature. With the utilities fixed at the target, that makes every equation linear, and
an integer program finds the network with the fewest units.

`verify_network` checks every result from the outside: the temperature path of each
stream, the balance and approach of each exchanger, and the utilities against the target.

Unlike the targeting layer this is a discrete design step, so it works in plain
Python floats rather than as a differentiable computation.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field, replace

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, linprog, milp

from fugacio.sim.economics import lmtd
from fugacio.sim.integration.streams import (
    DEFAULT_UTILITY_FILM_COEFFICIENT,
    HeatStream,
    utility_range,
)
from fugacio.sim.integration.targeting import heat_cascade, pinch_analysis

#: Search steps allowed on each side of the pinch.
_SEARCH_BUDGET = 3000
#: Stages tried first on each side of the pinch if streams have to split, and at the most.
_STAGES = (3, 8)
#: Nodes of the search tree, and time (s), that each number of stages may take.
_NODES, _SECONDS = 500, 60.0
#: Worth of avoiding a split, in units.
_SPLIT_COST = 0.01
#: Temperature mismatch (K) that `verify_network` tolerates along a stream.
_T_TOL = 1e-2
#: Relative duty mismatch that `verify_network` tolerates.
_DUTY_TOL = 1e-3
#: Utility above the minimum, relative to all duties, that still counts as the minimum.
_MER_TOL = 1e-4


@dataclass
class Exchanger:
    """One countercurrent heat-exchange unit in a network.

    Attributes:
        kind: ``"process"`` (stream-stream), ``"heater"`` (hot utility), or
            ``"cooler"`` (cold utility).
        hot: Label of the hot side (a stream name, or ``"HU"`` in a heater).
        cold: Label of the cold side (a stream name, or ``"CU"`` in a cooler).
        duty: Exchanger duty (W).
        t_hot_in, t_hot_out: Hot-side inlet/outlet temperatures (K).
        t_cold_in, t_cold_out: Cold-side inlet/outlet temperatures (K).
        area: Heat-transfer area from ``Q / (U * LMTD)`` with series film
            resistances (m^2). It's infinite where the approach isn't positive.
        hot_fraction: Share of the hot stream's flow that goes through the unit. Below 1,
            the stream splits, and the branches enter at the same temperature.
        cold_fraction: Share of the cold stream's flow.
    """

    kind: str
    hot: str
    cold: str
    duty: float
    t_hot_in: float
    t_hot_out: float
    t_cold_in: float
    t_cold_out: float
    area: float
    hot_fraction: float = 1.0
    cold_fraction: float = 1.0

    @property
    def dt_hot_end(self) -> float:
        """Approach where the hot side enters and the cold side leaves (K)."""
        return self.t_hot_in - self.t_cold_out

    @property
    def dt_cold_end(self) -> float:
        """Approach where the hot side leaves and the cold side enters (K)."""
        return self.t_hot_out - self.t_cold_in


@dataclass
class HeatExchangerNetwork:
    """A heat-exchanger network and its verification.

    Give `verify_network` a network with ``exchangers`` and ``dt_min``, and it fills in
    the rest.

    Attributes:
        exchangers: The units (process exchangers, heaters, coolers).
        dt_min: Minimum approach temperature (K).
        hot_utility: Total duty of the heaters (W).
        cold_utility: Total duty of the coolers (W).
        n_units: Number of units.
        total_area: Sum of exchanger areas (m^2).
        min_approach: Smallest terminal approach over all exchangers (K).
        problems: What's wrong with the network, one sentence for each fault.
        feasible: Whether ``problems`` is empty: every stream runs from its supply to its
            target without a gap, every exchanger balances, and every approach is at
            least ``dt_min``.
        achieves_mer: Whether the network is feasible and its utilities match the
            minimum (MER) targets.
    """

    exchangers: list[Exchanger]
    dt_min: float
    hot_utility: float = 0.0
    cold_utility: float = 0.0
    n_units: int = 0
    total_area: float = 0.0
    min_approach: float = 0.0
    problems: list[str] = field(default_factory=list)
    feasible: bool = False
    achieves_mer: bool = False


@dataclass(frozen=True)
class _Side:
    """The part of a stream on one side of the pinch that has no match yet.

    ``cursor`` is the temperature of its pinch-side end (K), which moves away from the
    pinch as matches are added.
    """

    name: str
    cp: float
    h: float
    duty: float
    cursor: float


@dataclass(frozen=True)
class _Region:
    """A problem that's designed on its own: one side of the pinch, or a threshold problem.

    ``above`` means that the design starts at the cold end and works toward higher
    temperatures.
    """

    hots: list[_Side]
    colds: list[_Side]
    above: bool


def _labels(streams: list[HeatStream]) -> list[str]:
    """Stream names, with ``S1``, ``S2``, ... by position for the ones without a name."""
    labels = [s.name or f"S{i}" for i, s in enumerate(streams, start=1)]
    repeated = sorted({name for name in labels if labels.count(name) > 1})
    if repeated:
        raise ValueError(f"each stream needs its own name; repeated: {', '.join(repeated)}")
    return labels


def _exchanger_area(duty: float, h_hot: float, h_cold: float, dt_a: float, dt_b: float) -> float:
    """Area of one exchanger from series film resistances and the LMTD."""
    if min(dt_a, dt_b) <= 0.0:
        return float("inf")
    return duty * (1.0 / h_hot + 1.0 / h_cold) / float(lmtd(dt_a, dt_b))


def _threshold_approach(streams: list[HeatStream], dt: float, duty_tol: float) -> float | None:
    """Smallest approach above ``dt`` (K) that needs more utility, or None if none does."""
    base = float(heat_cascade(streams, dt).hot_utility)

    def needs_more(approach: float) -> bool:
        return float(heat_cascade(streams, approach).hot_utility) > base + 0.1 * duty_tol

    temps = [float(t) for s in streams for t in (s.t_supply, s.t_target)]
    low, high = dt, max(temps) - min(temps)
    if high <= dt or not needs_more(high):
        return None
    while high - low > 1e-10 * high:
        middle = 0.5 * (low + high)
        low, high = (low, middle) if needs_more(middle) else (middle, high)
    return high


def _regions(
    streams: list[HeatStream],
    labels: list[str],
    dt: float,
    duty_tol: float,
    *,
    pinched: bool,
) -> list[_Region]:
    """Split the streams at the pinch, or return the whole problem if it isn't ``pinched``.

    A threshold problem starts from the end that needs no utility: the hot end when it
    only needs cooling, and the cold end when it only needs heating.
    """
    casc = heat_cascade(streams, dt)
    pinch = float(casc.pinch_shifted_temperature)
    sides = (True, False) if pinched else (float(casc.hot_utility) > float(casc.cold_utility),)
    regions = []
    for above in sides:
        hots: list[_Side] = []
        colds: list[_Side] = []
        for s, name in zip(streams, labels, strict=True):
            hot = bool(s.is_hot)
            low, high = float(s.t_cold), float(s.t_hot)
            if pinched:
                t_pinch = pinch + 0.5 * dt if hot else pinch - 0.5 * dt
                low, high = (max(low, t_pinch), high) if above else (low, min(high, t_pinch))
            cp = float(s.cp)
            duty = cp * (high - low)
            if duty > duty_tol:
                side = _Side(name, cp, float(s.h), duty, low if above else high)
                (hots if hot else colds).append(side)
        regions.append(_Region(hots, colds, above))
    return regions


_Match = tuple[_Side, _Side, float]
#: Hot inlet, hot outlet, cold inlet, and cold outlet temperatures of a unit (K).
_Ends = tuple[float, float, float, float]


@dataclass(frozen=True)
class _Unit:
    """A process exchanger between two sides, with the share of each flow that it takes."""

    hot: _Side
    cold: _Side
    duty: float
    ends: _Ends
    hot_fraction: float = 1.0
    cold_fraction: float = 1.0


def _advance(s: _Side, duty: float, *, above: bool) -> _Side:
    """``s`` after a match with ``duty`` (W) at its pinch-side end."""
    step = duty / s.cp if above else -duty / s.cp
    return replace(s, duty=s.duty - duty, cursor=s.cursor + step)


#: Finds the units of a region, for an approach and the smallest duty that counts.
_Matcher = Callable[[_Region, float, float], tuple[list[_Unit], _Region]]


def _possible_matches(region: _Region, dt: float, duty_tol: float) -> list[tuple[int, int, float]]:
    """Matches available at the current pinch-side ends, the most promising first.

    Each gets the largest duty that both streams can give or take and that keeps the
    approach at ``dt`` or more. Matches that finish a stream come first, then those at
    the tightest approach, then the largest.
    """
    options = []
    for i, h in enumerate(region.hots):
        for j, c in enumerate(region.colds):
            spare = h.cursor - c.cursor - dt
            if spare < -1e-9:
                continue
            duty = min(h.duty, c.duty)
            # How fast the approach closes with duty, moving away from the pinch (K/W).
            closing = 1.0 / c.cp - 1.0 / h.cp if region.above else 1.0 / h.cp - 1.0 / c.cp
            finishes = closing * duty <= spare + 1e-9
            if not finishes:
                duty = max(spare, 0.0) / closing
            if duty > duty_tol:
                options.append((not finishes, spare > 1e-6, -duty, i, j))
    return [(i, j, -negative) for _, _, negative, i, j in sorted(options)]


def _whole_streams(region: _Region, dt: float, duty_tol: float) -> tuple[list[_Unit], _Region]:
    """Units for one region without a split, and the parts of its streams that they leave.

    A depth-first search over the order of matches, bounded by `_SEARCH_BUDGET`. Heat
    left on the side that has no utility of its own (hot streams above the pinch, cold
    ones below) counts first, because it adds to both utilities. The number of units
    breaks ties.
    """
    best: tuple[tuple[float, int], list[_Match], _Region] | None = None
    steps = 0

    def search(state: _Region, matches: list[_Match]) -> None:
        nonlocal best, steps
        steps += 1
        captive = sum(s.duty for s in (state.hots if state.above else state.colds))
        remaining = len(state.hots) + len(state.colds)
        score = (captive if captive > duty_tol else 0.0, len(matches) + remaining)
        if best is None or score < best[0]:
            best = (score, matches, state)
        # A match finishes two streams at the most.
        elif best[0] <= (0.0, len(matches) + (remaining + 1) // 2):
            return
        for i, j, duty in _possible_matches(state, dt, duty_tol):
            if steps >= _SEARCH_BUDGET:
                return
            h, c = state.hots[i], state.colds[j]
            left = [
                _advance(s, duty, above=state.above) if s in (h, c) else s
                for s in (*state.hots, *state.colds)
            ]
            hots, colds = left[: len(state.hots)], left[len(state.hots) :]
            search(
                _Region(
                    [s for s in hots if s.duty > duty_tol],
                    [s for s in colds if s.duty > duty_tol],
                    state.above,
                ),
                [*matches, (h, c, duty)],
            )

    search(region, [])
    assert best is not None
    units = []
    for h, c, duty in best[1]:
        hot = sorted((h.cursor, _advance(h, duty, above=region.above).cursor))
        cold = sorted((c.cursor, _advance(c, duty, above=region.above).cursor))
        units.append(_Unit(h, c, duty, (hot[1], hot[0], cold[0], cold[1])))
    return units, best[2]


def _split_streams(region: _Region, dt: float, duty_tol: float) -> tuple[list[_Unit], _Region]:
    """Units for one region that leave nothing for extra utilities, with split streams.

    It tries more and more stages, and falls back on `_whole_streams`.
    """
    if region.hots and region.colds:
        for stages in range(_STAGES[0], _STAGES[1] + 1):
            duties = _stage_duties(region, dt, stages)
            if duties is not None:
                return _stage_units(region, duties, duty_tol)
    return _whole_streams(region, dt, duty_tol)


def _stage_duties(region: _Region, dt: float, stages: int) -> np.ndarray | None:
    """Duties (W) between each hot and cold stream in each stage, counted from the pinch.

    The unknowns are the duties, the temperature change of every stream up to the end of
    each stage, whether a match exists, whether a stream needs a utility, and how often each
    stream splits. Returns None if no network with this many stages reaches the target.
    """
    hots, colds, above = region.hots, region.colds, region.above
    shape = (len(hots), len(colds), stages)
    sides = [*hots, *colds]
    captive = range(len(hots)) if above else range(len(hots), len(sides))
    unit = sum(s.cp for s in sides) / len(sides)  # scales duties to temperatures
    size = 0

    def block(*dimensions: int) -> np.ndarray:
        nonlocal size
        size += int(np.prod(dimensions))
        return np.arange(size - int(np.prod(dimensions)), size).reshape(dimensions)

    q, match = block(*shape), block(*shape)
    change = block(len(sides), stages + 1)
    utility, splits = block(len(sides)), block(len(sides), stages)
    # The duties, and the matches, of each stream in each stage.
    of_stream = [[block_[i] for i in range(shape[0])] for block_ in (q, match)]
    for lines, block_ in zip(of_stream, (q, match), strict=True):
        lines += [block_[:, j] for j in range(shape[1])]

    rows: list[np.ndarray] = []
    limits: list[tuple[float, float]] = []

    def require(terms: list[tuple[np.ndarray | int, float]], low: float, high: float) -> None:
        row = np.zeros(size)
        for index, factor in terms:
            row[index] = factor
        rows.append(row)
        limits.append((low, high))

    lower, upper = np.zeros(size), np.full(size, np.inf)
    upper[match], upper[utility] = 1.0, 1.0
    for i, side in enumerate(sides):
        span = side.duty / side.cp
        upper[change[i]] = span
        upper[change[i, 0]] = 0.0
        if i in captive:
            lower[change[i, -1]] = span
        else:
            require([(change[i, -1], 1.0), (utility[i], span)], span, np.inf)
        for k in range(stages):
            ends = [(change[i, k + 1], side.cp / unit), (change[i, k], -side.cp / unit)]
            require([*ends, (of_stream[0][i][:, k], -1.0)], 0.0, 0.0)
            require([(of_stream[1][i][:, k], 1.0), (splits[i, k], -1.0)], -np.inf, 1.0)

    sign = 1.0 if above else -1.0
    approaches = []  # row, match, and its slack if the match doesn't exist
    for i, j, k in np.ndindex(shape):
        h, c, exists = hots[i], colds[j], match[i, j, k]
        require([(q[i, j, k], 1.0), (exists, -min(h.duty, c.duty) / unit)], -np.inf, 0.0)
        spare = h.cursor - c.cursor - dt
        least = spare - (c.duty / c.cp if above else h.duty / h.cp)
        slack = max(0.0, -least)
        for end in (k, k + 1):
            hot, cold = change[i, end], change[len(hots) + j, end]
            approaches.append((len(rows), exists, slack))
            require([(hot, sign), (cold, -sign), (exists, -slack)], -spare - slack, np.inf)

    cost = np.zeros(size)
    cost[match], cost[utility], cost[splits] = 1.0, 1.0, _SPLIT_COST
    whole = np.zeros(size)
    whole[match], whole[utility] = 1, 1
    matrix = np.array(rows)
    low, high = np.array(limits).T
    found = milp(
        cost,
        integrality=whole,
        bounds=Bounds(lower, upper),
        constraints=LinearConstraint(matrix, low, high),
        options={"node_limit": _NODES, "time_limit": _SECONDS},
    )
    if found.x is None:
        return None
    # Solve again for the network that was found, to its own tight tolerance. Of the
    # possible duties, take those with the largest approaches, for a small area.
    chosen = np.round(found.x)
    lower[match] = upper[match] = chosen[match]
    lower[utility] = upper[utility] = 1.0
    upper[splits] = np.inf
    widest = -sum(matrix[r] for r, exists, _ in approaches if chosen[exists] > 0)
    widest[match] = 0.0
    bounded = np.isfinite(high)
    polished = linprog(
        widest,
        A_ub=np.concatenate([matrix[bounded], -matrix[np.isfinite(low)]]),
        b_ub=np.concatenate([high[bounded], -low[np.isfinite(low)]]),
        bounds=np.stack([lower, upper], axis=1),
        options={"primal_feasibility_tolerance": 1e-10},
    )
    return None if polished.x is None else unit * polished.x[q]


def _stage_units(
    region: _Region, duties: np.ndarray, duty_tol: float
) -> tuple[list[_Unit], _Region]:
    """The units of a network in stages, and the parts of the streams that they leave."""
    units = []
    hots, colds = list(region.hots), list(region.colds)
    for stage in np.moveaxis(np.where(duties > duty_tol, duties, 0.0), 2, 0):
        totals = stage.sum(axis=1), stage.sum(axis=0)
        ahead = [
            [_advance(s, float(q), above=region.above) for s, q in zip(side, total, strict=True)]
            for side, total in zip((hots, colds), totals, strict=True)
        ]
        for i, j in zip(*np.nonzero(stage), strict=True):
            hot = sorted((hots[i].cursor, ahead[0][i].cursor))
            cold = sorted((colds[j].cursor, ahead[1][j].cursor))
            duty = float(stage[i, j])
            units.append(
                _Unit(
                    hots[i],
                    colds[j],
                    duty,
                    (hot[1], hot[0], cold[0], cold[1]),
                    duty / float(totals[0][i]),
                    duty / float(totals[1][j]),
                )
            )
        hots, colds = ahead
    # What's left of a stream that needs no utility is rounding, far below the duties.
    least = 100.0 * duty_tol
    rest = [[s for s in side if s.duty > least] for side in (hots, colds)]
    return units, _Region(rest[0], rest[1], region.above)


def synthesize_network(
    streams: list[HeatStream],
    dt_min: float,
    *,
    split: bool = True,
    hot_utility_t: float | tuple[float, float] | None = None,
    cold_utility_t: float | tuple[float, float] | None = None,
    hot_utility_h: float = DEFAULT_UTILITY_FILM_COEFFICIENT,
    cold_utility_h: float = DEFAULT_UTILITY_FILM_COEFFICIENT,
) -> HeatExchangerNetwork:
    """Synthesize a heat-exchanger network by the pinch design method.

    Args:
        streams: Hot and cold process streams. A stream without a name is called ``S1``,
            ``S2``, and so on, by its position in the list.
        dt_min: Minimum approach temperature (K), above zero.
        split: Split streams into parallel branches if the minimum utilities need it.
        hot_utility_t: Hot-utility temperature (K), or a pair of its inlet and outlet
            temperatures, which every heater shares. It defaults to ``dt_min`` above the
            hottest process temperature.
        cold_utility_t: Cold-utility temperature (K), or a pair. It defaults to
            ``dt_min`` below the coldest process temperature.
        hot_utility_h: Hot-utility film coefficient (W/m^2/K).
        cold_utility_h: Cold-utility film coefficient (W/m^2/K).

    Returns:
        A verified `HeatExchangerNetwork`. The process exchangers always keep ``dt_min``,
        so ``feasible`` can only be false because of a utility temperature you gave.
        ``achieves_mer`` is false if the search found no network with the minimum
        utilities, usually because it takes a split and ``split`` is false.

    Raises:
        ValueError: If two streams share a name, ``dt_min`` isn't positive, or a utility's
            temperature changes the wrong way.
    """
    dt = float(dt_min)
    if not dt > 0.0:
        raise ValueError(f"dt_min must be above zero, not {dt:g} K")
    labels = _labels(streams)
    temps = [float(t) for s in streams for t in (s.t_supply, s.t_target)]
    steam_ends = utility_range(hot_utility_t, max(temps) + dt, hot=True)
    water_ends = utility_range(cold_utility_t, min(temps) - dt, hot=False)
    t_hu, t_hu_out = (float(t) for t in steam_ends)
    t_cu, t_cu_out = (float(t) for t in water_ends)
    duty_tol = 1e-9 * sum(float(s.duty) for s in streams)

    steam = _Side("HU", float("inf"), hot_utility_h, 0.0, t_hu)
    water = _Side("CU", float("inf"), cold_utility_h, 0.0, t_cu)

    def design(
        approach: float, *, pinched: bool, matcher: _Matcher = _whole_streams
    ) -> HeatExchangerNetwork:
        exchangers = _design(
            _regions(streams, labels, approach, duty_tol, pinched=pinched),
            approach,
            duty_tol,
            (steam, t_hu_out),
            (water, t_cu_out),
            matcher,
        )
        return verify_network(HeatExchangerNetwork(exchangers, dt), streams)

    pinched = bool(heat_cascade(streams, dt).has_pinch)
    network = design(dt, pinched=pinched)
    if not pinched and not network.achieves_mer:
        threshold = _threshold_approach(streams, dt, duty_tol)
        if threshold is not None:
            other = design(threshold, pinched=True)
            network = min(network, other, key=lambda net: net.hot_utility)
    if split and _misses(network, streams):
        branched = design(dt, pinched=pinched, matcher=_split_streams)
        network = min(network, branched, key=lambda net: net.hot_utility)
    return network


def _misses(network: HeatExchangerNetwork, streams: list[HeatStream]) -> bool:
    """Whether a network uses more than the minimum hot utility."""
    slack = _MER_TOL * sum(float(s.duty) for s in streams)
    return network.hot_utility > float(heat_cascade(streams, network.dt_min).hot_utility) + slack


def _design(
    regions: list[_Region],
    dt: float,
    duty_tol: float,
    hot_utility: tuple[_Side, float],
    cold_utility: tuple[_Side, float],
    matcher: _Matcher,
) -> list[Exchanger]:
    """The process exchangers of each region, and the heaters and coolers for the rest.

    Each utility comes with its outlet temperature (K).
    """
    (steam, t_hu_out), (water, t_cu_out) = hot_utility, cold_utility
    t_hu, t_cu = steam.cursor, water.cursor
    exchangers: list[Exchanger] = []

    def add(kind: str, unit: _Unit) -> None:
        hot, cold, duty = unit.hot, unit.cold, unit.duty
        t_hot_in, t_hot_out, t_cold_in, t_cold_out = unit.ends
        area = _exchanger_area(duty, hot.h, cold.h, t_hot_in - t_cold_out, t_hot_out - t_cold_in)
        shares = (unit.hot_fraction, unit.cold_fraction)
        exchangers.append(Exchanger(kind, hot.name, cold.name, duty, *unit.ends, area, *shares))

    leftovers: list[tuple[bool, _Side, float, float]] = []
    for region in regions:
        units, rest = matcher(region, dt, duty_tol)
        for unit in units:
            add("process", unit)
        for s in (*rest.hots, *rest.colds):
            ends = sorted((s.cursor, _advance(s, s.duty, above=region.above).cursor))
            leftovers.append((s in rest.hots, s, ends[0], ends[1]))
    for is_hot, s, low, high in leftovers:
        if is_hot:
            add("cooler", _Unit(s, water, s.duty, (high, low, t_cu, t_cu_out)))
        else:
            add("heater", _Unit(steam, s, s.duty, (t_hu, t_hu_out, low, high)))
    return exchangers


def _path_problems(
    label: str, stream: HeatStream, visits: list[tuple[float, float, float]]
) -> list[str]:
    """Faults in the temperature path of one stream through its exchangers.

    Args:
        label: Name of the stream.
        stream: The stream.
        visits: Inlet and outlet temperature of each exchanger on the stream (K), and its
            share of the flow. Visits that begin at the same temperature are parallel.
    """
    supply, target = float(stream.t_supply), float(stream.t_target)
    direction = -1.0 if bool(stream.is_hot) else 1.0
    problems = []
    at = supply
    ordered = sorted(visits, key=lambda visit: direction * visit[0])
    while ordered:
        t_in, _, share = ordered[0]
        group, ordered = ordered[:1], ordered[1:]
        if share < 1.0:
            group += [v for v in ordered if v[2] < 1.0 and abs(v[0] - t_in) <= _T_TOL]
            ordered = [v for v in ordered if v[2] == 1.0 or abs(v[0] - t_in) > _T_TOL]
        if abs(t_in - at) > _T_TOL:
            problems.append(f"{label} is at {at:g} but enters its next exchanger at {t_in:g}")
        used = sum(share for _, _, share in group)
        if used > 1.0 + _DUTY_TOL:
            problems.append(f"{label} splits into branches with {used:.4g} times its flow")
        # What bypasses the exchangers mixes in again unchanged.
        at = t_in + sum(share * (t_out - t_in) for _, t_out, share in group)
    if abs(at - target) > _T_TOL:
        problems.append(f"{label} ends at {at:g} instead of its target of {target:g}")
    return problems


def verify_network(net: HeatExchangerNetwork, streams: list[HeatStream]) -> HeatExchangerNetwork:
    """Check a network, from any source, against the streams it serves.

    The check follows each stream from its supply to its target through the exchangers
    that name it. Exchangers that take a fraction of a stream at the same inlet temperature
    are parallel, and their outlets mix before the next one. The check also makes sure that
    each duty is positive and matches the temperatures and ``CP`` on both sides, and that
    both ends of each exchanger keep ``net.dt_min``.

    Args:
        net: The network. Its ``exchangers`` and ``dt_min`` are read, and the other
            attributes are filled in.
        streams: The process streams. Unnamed ones are called ``S1``, ``S2``, and so on,
            by position.

    Returns:
        The same network, with what the check found in ``problems``.

    Raises:
        ValueError: If two streams share a name.
    """
    by_name = dict(zip(_labels(streams), streams, strict=True))
    visits: dict[str, list[tuple[float, float, float]]] = {name: [] for name in by_name}
    problems: list[str] = []

    for number, e in enumerate(net.exchangers, start=1):
        unit = f"exchanger {number} ({e.hot} to {e.cold})"
        if e.kind not in ("process", "heater", "cooler"):
            problems.append(f"{unit} has an unknown kind, {e.kind!r}")
            continue
        if not e.duty > 0.0:
            problems.append(f"{unit} has a duty of {e.duty:g} W")
        for name, t_in, t_out, share, is_hot in (
            (e.hot, e.t_hot_in, e.t_hot_out, e.hot_fraction, True),
            (e.cold, e.t_cold_in, e.t_cold_out, e.cold_fraction, False),
        ):
            if e.kind == ("heater" if is_hot else "cooler"):
                continue  # the utility side
            stream = by_name.get(name)
            if stream is None or bool(stream.is_hot) != is_hot:
                problems.append(f"{unit}: {name!r} isn't a {'hot' if is_hot else 'cold'} stream")
                continue
            if not 0.0 < share <= 1.0:
                problems.append(f"{unit} takes {share:g} times the flow of {name}")
            visits[name].append((t_in, t_out, share))
            change = share * float(stream.cp) * (t_in - t_out if is_hot else t_out - t_in)
            if not abs(change - e.duty) <= _DUTY_TOL * abs(e.duty):
                problems.append(
                    f"{unit}: {name} exchanges {change:g} W between its temperatures, "
                    f"but the duty is {e.duty:g} W"
                )
        approach = min(e.dt_hot_end, e.dt_cold_end)
        if not approach >= net.dt_min - 1e-6:
            problems.append(f"{unit} has an approach of {approach:g} K, below {net.dt_min:g} K")

    for name, stream in by_name.items():
        if float(stream.duty) > 0.0:
            problems += _path_problems(name, stream, visits[name])

    net.hot_utility = sum(e.duty for e in net.exchangers if e.kind == "heater")
    net.cold_utility = sum(e.duty for e in net.exchangers if e.kind == "cooler")
    net.n_units = len(net.exchangers)
    net.total_area = sum(e.area for e in net.exchangers)
    net.min_approach = min(
        (min(e.dt_hot_end, e.dt_cold_end) for e in net.exchangers), default=float("inf")
    )
    net.problems = problems
    net.feasible = not problems
    targets = pinch_analysis(streams, net.dt_min)
    slack = _MER_TOL * sum(float(s.duty) for s in streams)
    net.achieves_mer = net.feasible and (
        abs(net.hot_utility - float(targets.hot_utility)) <= slack
        and abs(net.cold_utility - float(targets.cold_utility)) <= slack
    )
    return net
