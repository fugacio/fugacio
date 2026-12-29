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

The method doesn't split streams, and some problems can't reach the minimum utilities
without a split. The network then uses more utility than the target, and
``achieves_mer`` is false. `verify_network` checks every result from the outside: the
temperature path of each stream, the balance and approach of each exchanger, and the
utilities against the target.

Unlike the targeting layer this is a discrete design step, so it works in plain
Python floats rather than as a differentiable computation.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace

from fugacio.sim.economics import lmtd
from fugacio.sim.integration.streams import (
    DEFAULT_UTILITY_FILM_COEFFICIENT,
    HeatStream,
    utility_range,
)
from fugacio.sim.integration.targeting import heat_cascade, pinch_analysis

#: Search steps allowed on each side of the pinch.
_SEARCH_BUDGET = 3000
#: Temperature mismatch (K) that `verify_network` tolerates along a stream.
_T_TOL = 1e-2
#: Relative duty mismatch that `verify_network` tolerates.
_DUTY_TOL = 1e-3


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
    streams: list[HeatStream], labels: list[str], dt: float, duty_tol: float, *, pinched: bool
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


def _advance(s: _Side, duty: float, *, above: bool) -> _Side:
    """``s`` after a match with ``duty`` (W) at its pinch-side end."""
    step = duty / s.cp if above else -duty / s.cp
    return replace(s, duty=s.duty - duty, cursor=s.cursor + step)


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


def _best_matches(region: _Region, dt: float, duty_tol: float) -> tuple[list[_Match], _Region]:
    """Matches for one region, and the parts of its streams that they leave.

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
    return best[1], best[2]


def synthesize_network(
    streams: list[HeatStream],
    dt_min: float,
    *,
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
        utilities, usually because it takes a stream split.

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

    def design(approach: float, *, pinched: bool) -> HeatExchangerNetwork:
        exchangers = _design(
            _regions(streams, labels, approach, duty_tol, pinched=pinched),
            approach,
            duty_tol,
            (steam, t_hu_out),
            (water, t_cu_out),
        )
        return verify_network(HeatExchangerNetwork(exchangers, dt), streams)

    pinched = bool(heat_cascade(streams, dt).has_pinch)
    network = design(dt, pinched=pinched)
    if pinched or network.achieves_mer:
        return network
    threshold = _threshold_approach(streams, dt, duty_tol)
    if threshold is None:
        return network
    return min(network, design(threshold, pinched=True), key=lambda net: net.hot_utility)


def _design(
    regions: list[_Region],
    dt: float,
    duty_tol: float,
    hot_utility: tuple[_Side, float],
    cold_utility: tuple[_Side, float],
) -> list[Exchanger]:
    """The process exchangers of each region, and the heaters and coolers for the rest.

    Each utility comes with its outlet temperature (K).
    """
    (steam, t_hu_out), (water, t_cu_out) = hot_utility, cold_utility
    t_hu, t_cu = steam.cursor, water.cursor
    exchangers: list[Exchanger] = []

    def add(kind: str, hot: _Side, cold: _Side, duty: float, temperatures: _Ends) -> None:
        t_hot_in, t_hot_out, t_cold_in, t_cold_out = temperatures
        area = _exchanger_area(duty, hot.h, cold.h, t_hot_in - t_cold_out, t_hot_out - t_cold_in)
        exchangers.append(Exchanger(kind, hot.name, cold.name, duty, *temperatures, area))

    leftovers: list[tuple[bool, _Side, float, float]] = []
    for region in regions:
        matches, rest = _best_matches(region, dt, duty_tol)
        for h, c, duty in matches:
            hot = sorted((h.cursor, _advance(h, duty, above=region.above).cursor))
            cold = sorted((c.cursor, _advance(c, duty, above=region.above).cursor))
            add("process", h, c, duty, (hot[1], hot[0], cold[0], cold[1]))
        for s in (*rest.hots, *rest.colds):
            ends = sorted((s.cursor, _advance(s, s.duty, above=region.above).cursor))
            leftovers.append((s in rest.hots, s, ends[0], ends[1]))
    for is_hot, s, low, high in leftovers:
        if is_hot:
            add("cooler", s, water, s.duty, (high, low, t_cu, t_cu_out))
        else:
            add("heater", steam, s, s.duty, (t_hu, t_hu_out, low, high))
    return exchangers


def _path_problems(label: str, stream: HeatStream, visits: list[tuple[float, float]]) -> list[str]:
    """Faults in the temperature path of one stream through its exchangers.

    Args:
        label: Name of the stream.
        stream: The stream.
        visits: Inlet and outlet temperature of each exchanger on the stream (K).
    """
    supply, target = float(stream.t_supply), float(stream.t_target)
    direction = -1.0 if bool(stream.is_hot) else 1.0
    problems = []
    at = supply
    for t_in, t_out in sorted(visits, key=lambda visit: direction * visit[0]):
        if abs(t_in - at) > _T_TOL:
            problems.append(f"{label} is at {at:g} but enters its next exchanger at {t_in:g}")
        at = t_out
    if abs(at - target) > _T_TOL:
        problems.append(f"{label} ends at {at:g} instead of its target of {target:g}")
    return problems


def verify_network(net: HeatExchangerNetwork, streams: list[HeatStream]) -> HeatExchangerNetwork:
    """Check a network, from any source, against the streams it serves.

    The check follows each stream from its supply to its target through the exchangers
    that name it, so it takes a network without split streams. It also checks that each
    duty is positive and matches the temperatures and ``CP`` on both sides, and that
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
    visits: dict[str, list[tuple[float, float]]] = {name: [] for name in by_name}
    problems: list[str] = []

    for number, e in enumerate(net.exchangers, start=1):
        unit = f"exchanger {number} ({e.hot} to {e.cold})"
        if e.kind not in ("process", "heater", "cooler"):
            problems.append(f"{unit} has an unknown kind, {e.kind!r}")
            continue
        if not e.duty > 0.0:
            problems.append(f"{unit} has a duty of {e.duty:g} W")
        for name, t_in, t_out, is_hot in (
            (e.hot, e.t_hot_in, e.t_hot_out, True),
            (e.cold, e.t_cold_in, e.t_cold_out, False),
        ):
            if e.kind == ("heater" if is_hot else "cooler"):
                continue  # the utility side
            stream = by_name.get(name)
            if stream is None or bool(stream.is_hot) != is_hot:
                problems.append(f"{unit}: {name!r} isn't a {'hot' if is_hot else 'cold'} stream")
                continue
            visits[name].append((t_in, t_out))
            change = float(stream.cp) * (t_in - t_out if is_hot else t_out - t_in)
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
    slack = 1e-4 * sum(float(s.duty) for s in streams)
    net.achieves_mer = net.feasible and (
        abs(net.hot_utility - float(targets.hot_utility)) <= slack
        and abs(net.cold_utility - float(targets.cold_utility)) <= slack
    )
    return net
