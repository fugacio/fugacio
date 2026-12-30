"""Copilot tools for distillation columns and absorbers."""

from __future__ import annotations

import math
from typing import Any

import jax.numpy as jnp

from fugacio.copilot.economics_tools import MATERIAL, priced
from fugacio.copilot.registry import (
    FEED,
    METHOD,
    JsonDict,
    ToolSpec,
    choice,
    component_list,
    distinct,
    floats,
    fractions,
    index,
    integer,
    mole_fractions,
    number,
    package,
    parameters,
    positive,
    pressure,
    stream,
    stream_dict,
    temperature,
    with_evidence,
)
from fugacio.sim import (
    ColumnFeed,
    SideDraw,
    Stream,
    absorber,
    column_diameter,
    column_height,
    distillate_rate,
    purity,
    reflux_ratio,
    relative_volatility,
    rigorous_column,
    shortcut_column,
    tray_quantity_factor,
)
from fugacio.sim.economics import cylinder_volume, vapor_molar_volume_ideal
from fugacio.thermo import henry_gases


def _recoveries(
    alpha: list[float], lk: int, hk: int, lk_recovery: float, hk_recovery: float
) -> list[float]:
    """Recovery of each component to the distillate, from the two keys and the volatilities.

    Components lighter than the light key go overhead (0.999) and those heavier than the
    heavy key to the bottoms (0.001). Those in between are interpolated in volatility.
    """
    recoveries = []
    for i, a in enumerate(alpha):
        if i == lk:
            recoveries.append(lk_recovery)
        elif i == hk:
            recoveries.append(hk_recovery)
        elif a >= alpha[lk]:
            recoveries.append(0.999)
        elif a <= alpha[hk]:
            recoveries.append(0.001)
        else:
            weight = (a - alpha[hk]) / (alpha[lk] - alpha[hk])
            recoveries.append(hk_recovery + weight * (lk_recovery - hk_recovery))
    return recoveries


def _shortcut_distillation(
    components: list[str],
    z: list[float],
    feed_flow: float,
    temperature: float,
    pressure: float,
    light_key: int,
    heavy_key: int,
    lk_recovery: float = 0.99,
    hk_recovery: float = 0.01,
    q: float = 1.0,
    method: str = "pr",
) -> JsonDict:
    names = distinct(components)
    z_arr = fractions(names, z, "z")
    lk = index(light_key, names, "light_key")
    hk = index(heavy_key, names, "heavy_key")
    if hk_recovery >= lk_recovery:
        raise ValueError(
            "both recoveries are fractions that go to the distillate, so hk_recovery must be "
            "below lk_recovery"
        )
    model = package(names, method)
    alpha = floats(relative_volatility(model, temperature, pressure, z_arr, ref=hk))
    if not all(map(math.isfinite, alpha)) or not alpha[lk] > 1.0 + 1e-6:
        raise ValueError(
            f"at {temperature:g} K and {pressure:g} Pa, {names[lk]} isn't more volatile than "
            f"{names[hk]} (relative volatility {alpha[lk]:.4g}). Swap the keys if they're the "
            "wrong way around, or choose a temperature near the feed's boiling point"
        )
    recoveries = _recoveries(alpha, lk, hk, lk_recovery, hk_recovery)
    top = jnp.asarray(recoveries) * feed_flow * z_arr
    res = shortcut_column(z_arr, top, feed_flow * z_arr - top, jnp.asarray(alpha), q, lk, hk)
    result = {
        "components": names,
        "minimum_stages": float(res.n_min),
        "minimum_reflux": float(res.r_min),
        "reflux_ratio": float(res.r),
        "actual_stages": float(res.n_stages),
        "stages_above_feed": float(res.feed_stage),
        "relative_volatilities": alpha,
        "distillate_recoveries": recoveries,
        "distillate_flow_mol_s": float(jnp.sum(top)),
    }
    return with_evidence(result, model)


def _product(s: Any) -> JsonDict:
    return {
        "flow_mol_s": float(s.total),
        "composition": floats(s.z),
        "temperature_k": float(s.t),
    }


def _check_feed_stage(feed_stage: int, n_stages: int) -> None:
    if feed_stage > n_stages:
        raise ValueError(
            f"feed_stage must be from 1 (the condenser) to n_stages={n_stages} (the reboiler)"
        )


def _check_distillate(rate: float, feed_flow: float) -> None:
    if rate >= feed_flow:
        raise ValueError(f"distillate_rate must be below the feed flow of {feed_flow:g} mol/s")


def _rigorous_distillation(
    components: list[str],
    z: list[float],
    feed_flow: float,
    feed_temperature: float,
    pressure: float,
    n_stages: int,
    feed_stage: int,
    reflux: float,
    distillate_rate: float,
    condenser: str = "total",
    efficiency: float = 1.0,
    side_draw_stage: int | None = None,
    side_draw_rate: float | None = None,
    side_draw_phase: str = "liquid",
    method: str = "pr",
) -> JsonDict:
    _check_feed_stage(feed_stage, n_stages)
    _check_distillate(distillate_rate, feed_flow)
    draws = []
    if side_draw_stage is not None and side_draw_rate is not None:
        if not 1 < side_draw_stage < n_stages:
            raise ValueError(f"side_draw_stage must be between 1 and n_stages={n_stages}")
        if distillate_rate + side_draw_rate >= feed_flow:
            raise ValueError(
                "distillate_rate and side_draw_rate must add up to less than the feed flow of "
                f"{feed_flow:g} mol/s"
            )
        draws = [SideDraw(side_draw_stage, side_draw_phase, rate=side_draw_rate)]
    elif side_draw_stage is not None or side_draw_rate is not None:
        raise ValueError("a side draw needs both side_draw_stage and side_draw_rate")
    model = package(components, method)
    feed = stream(components, z, feed_flow, feed_temperature, pressure)
    res = rigorous_column(
        [ColumnFeed(feed, feed_stage)],
        n_stages,
        p=pressure,
        condenser=condenser,
        specs=[reflux_ratio(reflux), _distillate_rate(distillate_rate)],
        side_draws=draws,
        efficiency=efficiency,
        model=model,
    )
    result = {
        "components": list(feed.components),
        "converged": bool(res.report.converged),
        "report": res.report.to_dict(),
        "distillate": _product(res.distillate),
        "bottoms": _product(res.bottoms),
        **({"side_draw": _product(res.side_draws[0])} if draws else {}),
        "condenser_duty_w": float(res.condenser_duty),
        "reboiler_duty_w": float(res.reboiler_duty),
        "stage_temperatures_k": floats(res.t),
        "liquid_flows_mol_s": floats(res.liquid_flow),
        "vapor_flows_mol_s": floats(res.vapor_flow),
    }
    return with_evidence(result, model)


#: The column specification, under a name that the tools' own argument doesn't hide.
_distillate_rate = distillate_rate


def _optimize_column_reflux(
    components: list[str],
    z: list[float],
    feed_flow: float,
    feed_temperature: float,
    pressure: float,
    n_stages: int,
    feed_stage: int,
    distillate_rate: float,
    light_key: int,
    target_purity: float,
    method: str = "pr",
) -> JsonDict:
    _check_feed_stage(feed_stage, n_stages)
    _check_distillate(distillate_rate, feed_flow)
    model = package(components, method)
    feed = stream(components, z, feed_flow, feed_temperature, pressure)
    lk = index(light_key, components, "light_key")
    reachable = min(1.0, float(feed.n[lk]) / distillate_rate)
    if target_purity >= reachable:
        raise ValueError(
            f"the feed holds {float(feed.n[lk]):.4g} mol/s of {feed.components[lk]}, so a "
            f"distillate of {distillate_rate:g} mol/s can't be purer than {reachable:.4g}; "
            "lower target_purity or distillate_rate"
        )
    res = rigorous_column(
        [ColumnFeed(feed, feed_stage)],
        n_stages,
        p=pressure,
        specs=[
            _distillate_rate(distillate_rate),
            purity(lk, "distillate", target_purity),
        ],
        model=model,
    )
    if float(res.reflux_ratio) < 0.0:
        raise ValueError(
            "the target needs a negative reflux ratio, which means that the column is purer "
            "than the target without any reflux; raise target_purity or use fewer stages"
        )
    result = {
        "components": list(feed.components),
        "reflux_ratio": float(res.reflux_ratio),
        "achieved_purity": float(res.distillate.z[lk]),
        "target_purity": target_purity,
        "converged": bool(res.report.converged),
        "condenser_duty_w": float(res.condenser_duty),
        "reboiler_duty_w": float(res.reboiler_duty),
    }
    return with_evidence(result, model)


def _absorber(
    components: list[str],
    gas_z: list[float],
    gas_flow: float,
    gas_temperature: float,
    solvent_z: list[float],
    solvent_flow: float,
    solvent_temperature: float,
    pressure: float,
    n_stages: int,
    method: str = "pr",
) -> JsonDict:
    gas = stream(components, gas_z, gas_flow, gas_temperature, pressure, "gas_z")
    solvent = stream(
        components, solvent_z, solvent_flow, solvent_temperature, pressure, "solvent_z"
    )
    model = package(components, method)
    res = absorber(gas=gas, liquid=solvent, n_stages=n_stages, p=pressure, model=model)
    result = {
        "components": list(gas.components),
        "converged": bool(res.report.converged),
        "treated_gas": stream_dict(res.distillate),
        "rich_solvent": stream_dict(res.bottoms),
        "fraction_absorbed": [
            (fed - left) / fed if fed > 0.0 else None
            for fed, left in zip(floats(gas.n), floats(res.distillate.n), strict=True)
        ],
        "stage_temperatures_k": floats(res.t),
    }
    note = _dissolved_gas_note(gas, solvent, method)
    if note:
        result["check_method"] = note
    return with_evidence(result, model)


def _dissolved_gas_note(gas: Stream, solvent: Stream, method: str) -> str:
    """Point out gases whose solubility in a watery solvent ``method`` doesn't describe."""
    in_solvent = dict(zip(solvent.components, floats(solvent.z), strict=True))
    if method == "henry" or in_solvent.get("water", 0.0) < 0.5:
        return ""
    fed = dict(zip(gas.components, floats(gas.n), strict=True))
    gases = [name for name in henry_gases() if fed.get(name, 0.0) > 0.0]
    if not gases:
        return ""
    return (
        f"{method} isn't made for the solubility of {', '.join(gases)} in water, so the "
        "fractions absorbed can be far off. Call the tool again with method henry."
    )


def _size_column(
    vapor_molar_flow: float,
    temperature: float,
    pressure: float,
    n_stages: int,
    molar_mass: float,
    liquid_density: float = 700.0,
    material: str = "CS",
) -> JsonDict:
    """Size a distillation column (diameter, height) and cost the shell and trays."""
    vapor_density = float(1e-3 * molar_mass / vapor_molar_volume_ideal(temperature, pressure))
    if vapor_density >= liquid_density:
        raise ValueError(
            f"the vapor would be denser ({vapor_density:.4g} kg/m^3) than the liquid; "
            "molar_mass is in g/mol (44.1 for propane) and liquid_density in kg/m^3"
        )
    diameter = column_diameter(
        vapor_molar_flow, vapor_density, liquid_density, molar_mass=molar_mass
    )
    height = column_height(n_stages)
    volume = cylinder_volume(diameter, height)
    gauge = (pressure - 101325.0) / 1e5
    shell = priced("vessel", volume, gauge, material, diameter)
    tray = priced("tray", cylinder_volume(diameter, 1.0), 0.0, material)
    trays = float(tray.bare_module * tray_quantity_factor(n_stages)) * n_stages
    return {
        "diameter_m": float(diameter),
        "height_m": float(height),
        "shell_volume_m3": float(volume),
        "vapor_density_kg_m3": vapor_density,
        "pressure_barg": gauge,
        "shell_cost_usd": float(shell.bare_module),
        "trays_cost_usd": trays,
        "installed_cost_usd": float(shell.bare_module) + trays,
        "scope": "Shell and trays, without the condenser, reboiler, reflux drum, and pump.",
    }


def column_tool_specs() -> list[ToolSpec]:
    """Tools for distillation columns and absorbers.

    Returns:
        The tools.
    """
    recovery = {"exclusiveMinimum": 0, "exclusiveMaximum": 1}
    stages = integer("Equilibrium stages, with the condenser and the reboiler", 3, 200)
    feed: JsonDict = {
        "components": component_list(2),
        "z": FEED["z"],
        "feed_flow": FEED["flow"],
        "feed_temperature": FEED["temperature"],
        "pressure": pressure("Column pressure, the same on every stage"),
        "n_stages": stages,
        "feed_stage": integer("Feed stage, counted from the condenser as stage 1", 1, 200),
    }
    light_key = integer("Position of the light key in components, from 0", 0, 19)
    rate = positive("Distillate flow (mol/s), below the feed flow")
    return [
        ToolSpec(
            name="shortcut_distillation",
            description=(
                "Fenske-Underwood-Gilliland shortcut design from the recoveries of two key "
                "components: minimum stages, minimum reflux, stages at 1.3 times the minimum "
                "reflux, and the feed location. The volatilities are those at the given "
                "temperature, so choose one near the feed's boiling point."
            ),
            parameters=parameters(
                {
                    "components": component_list(2),
                    "z": FEED["z"],
                    "feed_flow": FEED["flow"],
                    "temperature": temperature("Temperature for the volatilities"),
                    "pressure": pressure("Column pressure"),
                    "light_key": light_key,
                    "heavy_key": integer("Position of the heavy key in components, from 0", 0, 19),
                },
                {
                    "lk_recovery": number(
                        "Fraction of the light key that goes to the distillate (default 0.99)",
                        **recovery,
                    ),
                    "hk_recovery": number(
                        "Fraction of the heavy key that goes to the distillate (default 0.01)",
                        **recovery,
                    ),
                    "q": number("Feed quality: 1 saturated liquid (default), 0 saturated vapor"),
                    "method": METHOD,
                },
            ),
            run=_shortcut_distillation,
        ),
        ToolSpec(
            name="rigorous_distillation",
            description=(
                "Rigorous multistage column with energy balances on every stage, at a given "
                "reflux ratio and distillate rate, with an optional side product; returns the "
                "products, the duties, and the profiles from the condenser down."
            ),
            parameters=parameters(
                feed
                | {
                    "reflux": positive("Reflux ratio, liquid returned per mole of distillate"),
                    "distillate_rate": rate,
                },
                {
                    "condenser": choice(["total", "partial"], "Condenser (default total)"),
                    "efficiency": number(
                        "Murphree vapor efficiency (0 to 1, default 1)",
                        exclusiveMinimum=0,
                        maximum=1,
                    ),
                    "side_draw_stage": integer(
                        "Stage of a side product (1 is the condenser), with side_draw_rate", 2, 199
                    ),
                    "side_draw_rate": positive("Flow of the side product (mol/s)"),
                    "side_draw_phase": choice(
                        ["liquid", "vapor"], "Phase of the side product (default liquid)"
                    ),
                    "method": METHOD,
                },
            ),
            run=_rigorous_distillation,
        ),
        ToolSpec(
            name="absorber",
            description=(
                "Countercurrent absorber without a condenser or reboiler: gas enters the "
                "bottom stage and lean solvent the top one. Returns the treated gas, the rich "
                "solvent, the fraction absorbed of each component in the gas (null if it "
                "isn't in the gas, negative if the solvent gives some off), and the stage "
                "temperatures from the top. For a water scrubber, which dissolves a gas such "
                "as CO2 or H2S in water, set method to henry."
            ),
            parameters=parameters(
                {
                    "components": component_list(2),
                    "gas_z": mole_fractions("Gas"),
                    "gas_flow": positive("Gas flow (mol/s)"),
                    "gas_temperature": temperature("Gas temperature"),
                    "solvent_z": mole_fractions("Solvent"),
                    "solvent_flow": positive("Solvent flow (mol/s)"),
                    "solvent_temperature": temperature("Solvent temperature"),
                    "pressure": pressure("Column pressure"),
                    "n_stages": integer("Equilibrium stages", 1, 200),
                },
                {"method": METHOD},
            ),
            run=_absorber,
        ),
        ToolSpec(
            name="optimize_column_reflux",
            description=(
                "Reflux ratio that gives the distillate a target purity of the light key, at a "
                "fixed distillate rate, from the rigorous column."
            ),
            parameters=parameters(
                feed
                | {
                    "distillate_rate": rate,
                    "light_key": light_key,
                    "target_purity": number(
                        "Mole fraction of the light key in the distillate", **recovery
                    ),
                },
                {"method": METHOD},
            ),
            run=_optimize_column_reflux,
        ),
        ToolSpec(
            name="size_column",
            description=(
                "Size a tray column from its vapor load (diameter at 80% of flooding, height "
                "with 0.6 m between trays) and cost the shell, for the wall that the pressure "
                "needs, and one sieve tray for each stage."
            ),
            parameters=parameters(
                {
                    "vapor_molar_flow": positive("Largest vapor flow in the column (mol/s)"),
                    "temperature": temperature("Temperature at that point"),
                    "pressure": pressure("Column pressure"),
                    "n_stages": integer("Trays", 1, 200),
                    "molar_mass": number("Vapor molar mass (g/mol)", minimum=1),
                },
                {
                    "liquid_density": positive("Liquid density (kg/m^3, default 700)"),
                    "material": MATERIAL,
                },
            ),
            run=_size_column,
        ),
    ]
