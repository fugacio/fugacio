"""Copilot tools for the heat-integration / pinch-analysis layer.

These expose `fugacio.sim.integration` to the LLM design agent as
deterministic, JSON-in/JSON-out calculations: compute the minimum-utility and
pinch targets for a set of process streams, return the composite / grand
composite curves, find the cost-optimal minimum approach temperature, and
synthesize a heat-exchanger network by the pinch design method.

A stream is supplied as ``{"t_supply", "t_target"}`` plus either a heat-capacity
flowrate ``"cp"`` (W/K) or a ``"duty"`` (W), and an optional film coefficient
``"h"``; everything else follows from the differentiable targets.
"""

from __future__ import annotations

from typing import Any

from fugacio.copilot.registry import (
    JsonDict,
    ToolSpec,
    choice,
    finite,
    number,
    parameters,
    positive,
    temperature,
)
from fugacio.sim.economics import UTILITIES
from fugacio.sim.integration import (
    DEFAULT_FILM_COEFFICIENT,
    composite_curves,
    grand_composite_curve,
    make_heat_stream,
    optimal_dt_min,
    pinch_analysis,
    synthesize_network,
    total_annual_cost_target,
    utility_temperatures,
)

#: Utilities from the mildest to the most extreme.
_HOT_UTILITIES = ["lp_steam", "mp_steam", "hp_steam", "fired_heat", "electricity"]
_COLD_UTILITIES = ["cooling_water", "chilled_water", "refrigeration"]


def _build_streams(streams: list[JsonDict], default_h: float) -> list[Any]:
    """Turn a list of stream dicts into `HeatStream` objects."""
    out = []
    for i, s in enumerate(streams):
        name = s.get("name") or f"S{i + 1}"
        t_supply, t_target = s["t_supply"], s["t_target"]
        if t_supply == t_target:
            raise ValueError(
                f"stream {name!r} has the same supply and target temperature; for a stream that "
                "boils or condenses, make them differ by a small amount, such as 0.1 K"
            )
        if ("cp" in s) == ("duty" in s):
            raise ValueError(f"stream {name!r} needs either 'cp' or 'duty', and not both")
        cp = s["cp"] if "cp" in s else s["duty"] / abs(t_supply - t_target)
        out.append(make_heat_stream(t_supply, t_target, cp, h=s.get("h", default_h), name=name))
    return out


def _curve(temperatures: Any, heat: Any, t_key: str, h_key: str) -> JsonDict:
    """The points of a curve without the repeated ones."""
    points = [(float(t), float(h)) for t, h in zip(temperatures, heat, strict=True)]
    distinct = [p for p, before in zip(points, [None, *points[:-1]], strict=True) if p != before]
    return {t_key: [t for t, _ in distinct], h_key: [h for _, h in distinct]}


def _choose_utilities(
    streams: list[Any], dt_min: float, hot: str | None, cold: str | None
) -> tuple[str | None, str | None]:
    """The given utilities, or the mildest ones, if they're hot and cold enough.

    A utility is ``None`` if none was given and none of the priced ones will do.
    """
    needed = utility_temperatures(streams, dt_min)
    chosen = []
    for side, more, given, names, limit in (
        ("hot", "hotter", hot, _HOT_UTILITIES, float(needed.hot)),
        ("cold", "colder", cold, _COLD_UTILITIES, float(needed.cold)),
    ):
        levels = {name: UTILITIES[name].temperature for name in names}
        # The limit is NaN if the streams don't need the utility, and then any will do.
        enough = [
            name
            for name, t in levels.items()
            if t is None or not (t < limit if side == "hot" else t > limit)
        ]
        if given is not None and given not in enough:
            raise ValueError(
                f"{given} is at {levels[given]:g} K, but with an approach of {dt_min:.4g} K, the "
                f"{side} utility has to be at {limit:.4g} K or {more}"
                + (f"; choose from {', '.join(enough)}" if enough else "")
            )
        chosen.append(given or next(iter(enough), None))
    return chosen[0], chosen[1]


def _heat_integration_targets(
    streams: list[JsonDict],
    dt_min: float,
    film_coefficient: float = DEFAULT_FILM_COEFFICIENT,
    hot_utility: str | None = None,
    cold_utility: str | None = None,
    area_cost_b: float = 1200.0,
    area_cost_c: float = 0.6,
) -> JsonDict:
    """Minimum-utility, pinch, area, unit-count and total-annual-cost targets."""
    ss = _build_streams(streams, film_coefficient)
    dt = float(dt_min)
    res = pinch_analysis(ss, dt)
    needed = utility_temperatures(ss, dt)
    hot, cold = _choose_utilities(ss, dt, hot_utility, cold_utility)
    tac = total_annual_cost_target(
        ss,
        dt,
        hot_utility=hot or _HOT_UTILITIES[-1],
        cold_utility=cold or _COLD_UTILITIES[-1],
        area_cost=(0.0, area_cost_b, area_cost_c),
    )
    result: JsonDict = {
        "dt_min_k": dt,
        "hot_utility_w": float(res.hot_utility),
        "cold_utility_w": float(res.cold_utility),
        "hot_utility": hot,
        "cold_utility": cold,
        "lowest_hot_utility_temperature_k": finite(needed.hot),
        "highest_cold_utility_temperature_k": finite(needed.cold),
        "heat_recovery_w": float(res.heat_recovery),
        "pinch": {
            "exists": bool(res.has_pinch),
            "hot_temperature_k": float(res.hot_pinch_temperature) if res.has_pinch else None,
            "cold_temperature_k": float(res.cold_pinch_temperature) if res.has_pinch else None,
        },
        "minimum_units": int(tac.units),
        "area_target_m2": float(tac.area),
        "capital_target_usd": float(tac.capital),
        "utility_cost_usd_yr": float(tac.utility_cost),
        "total_annual_cost_usd_yr": float(tac.total_annual_cost),
    }
    if cold is None:
        result |= {"utility_cost_usd_yr": None, "total_annual_cost_usd_yr": None}
        result["note"] = "No priced utility is cold enough, so there's no cost for utilities."
    return result


def _composite_curves(streams: list[JsonDict], dt_min: float) -> JsonDict:
    """Hot/cold composite curves and the grand composite curve for plotting."""
    ss = _build_streams(streams, DEFAULT_FILM_COEFFICIENT)
    dt = float(dt_min)
    cc = composite_curves(ss, dt)
    gcc = grand_composite_curve(ss, dt)
    return {
        "dt_min_k": dt,
        "minimum_approach_k": finite(cc.min_approach),
        "hot_composite": _curve(cc.hot_t, cc.hot_h, "temperature_k", "enthalpy_w"),
        "cold_composite": _curve(cc.cold_t, cc.cold_h, "temperature_k", "enthalpy_w"),
        "grand_composite": _curve(
            gcc.shifted_temperature, gcc.net_heat_flow, "shifted_temperature_k", "net_heat_flow_w"
        ),
    }


def _optimum_dt_min(
    streams: list[JsonDict],
    film_coefficient: float = DEFAULT_FILM_COEFFICIENT,
    dt_min_low: float = 1.0,
    dt_min_high: float = 60.0,
    hot_utility: str | None = None,
    cold_utility: str | None = None,
    area_cost_b: float = 1200.0,
    area_cost_c: float = 0.6,
) -> JsonDict:
    """Cost-optimal minimum approach temperature (supertargeting) and its breakdown."""
    ss = _build_streams(streams, film_coefficient)
    hot, cold = _choose_utilities(ss, float(dt_min_low), hot_utility, cold_utility)
    while True:
        if hot is None or cold is None:
            raise ValueError("no priced utility is cold enough for these streams")
        opt = optimal_dt_min(
            ss,
            bounds=(float(dt_min_low), float(dt_min_high)),
            hot_utility=hot,
            cold_utility=cold,
            area_cost=(0.0, area_cost_b, area_cost_c),
        )
        # A larger approach may ask for a hotter or colder utility, which moves the optimum.
        used = (hot, cold)
        needed = _choose_utilities(ss, float(opt.dt_min), hot_utility, cold_utility)
        hot = max(hot, needed[0] or hot, key=_HOT_UTILITIES.index)
        cold = needed[1] and max(cold, needed[1], key=_COLD_UTILITIES.index)
        if (hot, cold) == used:
            break
    t = opt.target
    step = (dt_min_high - dt_min_low) / 120.0
    at_bound = not dt_min_low + step < float(opt.dt_min) < dt_min_high - step
    return {
        "optimal_dt_min_k": float(opt.dt_min),
        "at_search_bound": at_bound,
        "total_annual_cost_usd_yr": float(opt.total_annual_cost),
        "hot_utility_w": float(t.hot_utility),
        "cold_utility_w": float(t.cold_utility),
        "hot_utility": hot,
        "cold_utility": cold,
        "area_target_m2": float(t.area),
        "capital_target_usd": float(t.capital),
        "utility_cost_usd_yr": float(t.utility_cost),
        "annualized_capital_usd_yr": float(t.annualized_capital),
    }


def _heat_exchanger_network(
    streams: list[JsonDict],
    dt_min: float,
    film_coefficient: float = DEFAULT_FILM_COEFFICIENT,
) -> JsonDict:
    """Synthesize a heat-exchanger network by the pinch design method and verify it."""
    ss = _build_streams(streams, film_coefficient)
    net = synthesize_network(ss, float(dt_min))
    return {
        "dt_min_k": float(net.dt_min),
        "feasible": bool(net.feasible),
        "problems": net.problems,
        "achieves_minimum_utilities": bool(net.achieves_mer),
        "hot_utility_w": float(net.hot_utility),
        "cold_utility_w": float(net.cold_utility),
        "number_of_units": int(net.n_units),
        "total_area_m2": float(net.total_area),
        "minimum_approach_k": finite(net.min_approach),
        "exchangers": [
            {
                "kind": e.kind,
                "hot": e.hot,
                "cold": e.cold,
                "duty_w": float(e.duty),
                "area_m2": float(e.area),
                "hot_inlet_k": e.t_hot_in,
                "hot_outlet_k": e.t_hot_out,
                "cold_inlet_k": e.t_cold_in,
                "cold_outlet_k": e.t_cold_out,
                "hot_fraction": float(e.hot_fraction),
                "cold_fraction": float(e.cold_fraction),
            }
            for e in net.exchangers
        ],
    }


def integration_tool_specs() -> list[ToolSpec]:
    """Tools for pinch analysis and heat-exchanger networks.

    Returns:
        The tools.
    """
    streams = {
        "type": "array",
        "minItems": 1,
        "maxItems": 40,
        "description": "Process streams; one that cools down is hot, one that warms up is cold",
        "items": {
            "type": "object",
            "properties": {
                "name": {"type": "string", "description": "Name, different for each stream"},
                "t_supply": temperature("Supply temperature"),
                "t_target": temperature("Target temperature"),
                "cp": positive("Heat-capacity flowrate (W/K); give this or duty"),
                "duty": positive("Heat to add or remove (W); give this or cp"),
                "h": positive("Film coefficient (W/m^2/K)"),
            },
            "required": ["t_supply", "t_target"],
        },
    }
    dt_min = positive("Minimum approach temperature (K)")
    film = {
        "film_coefficient": positive("Film coefficient of streams without h (W/m^2/K, default 500)")
    }
    costs = {
        "hot_utility": choice(
            _HOT_UTILITIES, "Priced hot utility (default: the first that's hot enough)"
        ),
        "cold_utility": choice(
            _COLD_UTILITIES, "Priced cold utility (default: the first that's cold enough)"
        ),
        "area_cost_b": positive("b in the cost of a unit, b * area^c ($, m^2; default 1200)"),
        "area_cost_c": number(
            "c in the cost of a unit (default 0.6)", exclusiveMinimum=0, maximum=1
        ),
    }
    return [
        ToolSpec(
            name="heat_integration_targets",
            description=(
                "Pinch-analysis targets of a set of streams, before any network is designed: "
                "the least heating and cooling, the pinch temperatures (null if there's no "
                "pinch), the heat recovered, the fewest units, the area, and the annual cost "
                "for 8000 hours a year with capital spread over 10 years at 10%."
            ),
            parameters=parameters({"streams": streams, "dt_min": dt_min}, film | costs),
            run=_heat_integration_targets,
        ),
        ToolSpec(
            name="composite_curves",
            description=(
                "Hot and cold composite curves and the grand composite curve of a set of "
                "streams, as temperature and heat-flow points to connect with straight lines."
            ),
            parameters=parameters({"streams": streams, "dt_min": dt_min}),
            run=_composite_curves,
        ),
        ToolSpec(
            name="optimum_dt_min",
            description=(
                "Find the minimum approach temperature with the lowest total annual cost, the "
                "best trade between energy and exchanger area, with the targets there."
            ),
            parameters=parameters(
                {"streams": streams},
                film
                | {
                    "dt_min_low": positive("Lowest approach to try (K, default 1)"),
                    "dt_min_high": positive("Highest approach to try (K, default 60)"),
                }
                | costs,
            ),
            run=_optimum_dt_min,
        ),
        ToolSpec(
            name="heat_exchanger_network",
            description=(
                "Design a heat-exchanger network by the pinch design method and check it. "
                "Returns the exchangers, heaters (hot side HU), and coolers (cold side CU) with "
                "their duties, temperatures, and areas. A hot_fraction or cold_fraction below 1 "
                "means that the stream splits, and only that share of it goes through the unit. "
                "achieves_minimum_utilities says whether the design reaches the target."
            ),
            parameters=parameters({"streams": streams, "dt_min": dt_min}, film),
            run=_heat_exchanger_network,
        ),
    ]
