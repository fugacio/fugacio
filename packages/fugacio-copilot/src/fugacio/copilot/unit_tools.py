"""Copilot tools for flash drums, heat exchangers, and pressure changers."""

from __future__ import annotations

import jax
import jax.numpy as jnp

from fugacio.copilot.evidence_tools import checked_flash
from fugacio.copilot.registry import (
    FEED,
    METHOD,
    JsonDict,
    ToolSpec,
    choice,
    component_list,
    distinct,
    finite,
    floats,
    fractions,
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
from fugacio.sim import compressor, flash_drum, heat_exchanger, pump, turbine, valve
from fugacio.sim.acceptance import heater_checked
from fugacio.thermo import SolveStatus, require_converged
from fugacio.thermo.implicit import scanned_root_with_info


def _flash(
    components: list[str],
    z: list[float],
    flow: float,
    temperature: float,
    pressure: float,
    method: str = "pr",
) -> JsonDict:
    checked = checked_flash(components, z, temperature, pressure, method)
    beta = checked["vapor_fraction"]
    return {
        "vapor_fraction": beta,
        "vapor": {"flow_mol_s": flow * beta, "composition": checked["vapor_composition"]},
        "liquid": {"flow_mol_s": flow * (1 - beta), "composition": checked["liquid_composition"]},
        "physical_acceptance": checked["physical_acceptance"],
        "parameter_evidence": checked["parameter_evidence"],
        "empirical_qualification": checked["empirical_qualification"],
    }


def _heat_exchanger(
    components: list[str],
    z: list[float],
    flow: float,
    temperature: float,
    pressure: float,
    t_out: float | None = None,
    duty: float | None = None,
    method: str = "pr",
) -> JsonDict:
    if (t_out is None) == (duty is None):
        raise ValueError("give exactly one of t_out and duty")
    feed = stream(components, z, flow, temperature, pressure)
    model = package(components, method)
    checked = heater_checked(feed, t_out=t_out, duty=duty, model=model)
    checked.check()
    res = checked.value
    result = {
        "outlet_temperature_k": float(res.outlet.t),
        "duty_w": float(res.duty),
        "outlet_pressure_pa": float(res.outlet.p),
        "physical_acceptance": checked.to_dict(),
    }
    return with_evidence(result, model)


def _two_sided_heat_exchanger(
    hot_components: list[str],
    hot_z: list[float],
    hot_flow: float,
    hot_temperature: float,
    hot_pressure: float,
    cold_components: list[str],
    cold_z: list[float],
    cold_flow: float,
    cold_temperature: float,
    cold_pressure: float,
    duty: float | None = None,
    t_hot_out: float | None = None,
    t_cold_out: float | None = None,
    min_approach: float | None = None,
    ua: float | None = None,
    zones: int = 4,
    flow: str = "counter",
    hot_method: str = "pr",
    cold_method: str = "pr",
) -> JsonDict:
    if sum(v is not None for v in (duty, t_hot_out, t_cold_out, min_approach, ua)) != 1:
        raise ValueError("give exactly one of duty, t_hot_out, t_cold_out, min_approach, and ua")
    if hot_temperature <= cold_temperature:
        raise ValueError("the hot stream must enter hotter than the cold one")
    hot = stream(hot_components, hot_z, hot_flow, hot_temperature, hot_pressure, "hot_z")
    cold = stream(cold_components, cold_z, cold_flow, cold_temperature, cold_pressure, "cold_z")
    model_hot = package(hot_components, hot_method)
    model_cold = package(cold_components, cold_method)
    res = heat_exchanger(
        hot,
        cold,
        duty=duty,
        t_hot_out=t_hot_out,
        t_cold_out=t_cold_out,
        min_approach=min_approach,
        ua=ua,
        zones=zones,
        flow=flow,
        model_hot=model_hot,
        model_cold=model_cold,
    )
    res.check()
    return {
        "duty_w": float(res.duty),
        "report": res.report.to_dict(),
        "ua_w_per_k": finite(res.ua),
        "lmtd_k": finite(res.lmtd),
        "approach_hot_end_k": float(res.approach_hot_end),
        "approach_cold_end_k": float(res.approach_cold_end),
        "min_approach_k": float(res.min_approach),
        "hot_out": stream_dict(res.hot_out),
        "cold_out": stream_dict(res.cold_out),
        "hot_curve_k": floats(res.hot_curve),
        "cold_curve_k": floats(res.cold_curve),
        "parameter_evidence": {
            "hot": model_hot.evidence.to_dict(),
            "cold": model_cold.evidence.to_dict(),
        },
        "physical_acceptance": "not_checked",
        "empirical_qualification": "not_checked",
    }


def _compressor(
    components: list[str],
    z: list[float],
    flow: float,
    temperature: float,
    pressure: float,
    pressure_out: float,
    efficiency: float = 0.75,
    machine: str = "compressor",
    method: str = "pr",
) -> JsonDict:
    feed = stream(components, z, flow, temperature, pressure)
    model = package(components, method)
    unit = turbine if machine == "turbine" else compressor
    res = unit(feed, pressure_out, efficiency=efficiency, model=model)
    result = {
        "machine": machine,
        "outlet_temperature_k": float(res.outlet.t),
        "outlet_pressure_pa": float(res.outlet.p),
        "work_w": float(res.work),
        "ideal_work_w": float(res.ideal_work),
    }
    return with_evidence(result, model)


def _pump(
    components: list[str],
    z: list[float],
    flow: float,
    temperature: float,
    pressure: float,
    pressure_out: float,
    efficiency: float = 0.75,
    method: str = "pr",
) -> JsonDict:
    feed = stream(components, z, flow, temperature, pressure)
    model = package(components, method)
    res = pump(feed, pressure_out, efficiency=efficiency, model=model)
    result = {
        "outlet_temperature_k": float(res.outlet.t),
        "outlet_pressure_pa": float(res.outlet.p),
        "work_w": float(res.work),
    }
    return with_evidence(result, model)


def _valve(
    components: list[str],
    z: list[float],
    flow: float,
    temperature: float,
    pressure: float,
    pressure_out: float,
    method: str = "pr",
) -> JsonDict:
    feed = stream(components, z, flow, temperature, pressure)
    model = package(components, method)
    out = valve(feed, pressure_out, model=model)
    result = {
        "outlet_temperature_k": float(out.t),
        "outlet_pressure_pa": float(out.p),
        "temperature_drop_k": temperature - float(out.t),
    }
    return with_evidence(result, model)


def _flash_sensitivity(
    components: list[str],
    z: list[float],
    flow: float,
    temperature: float,
    pressure: float,
    method: str = "pr",
) -> JsonDict:
    """Sensitivities of a flash to temperature and pressure, by automatic differentiation."""
    feed = stream(components, z, flow, temperature, pressure)
    model = package(components, method)

    def vapor_flow(t: float, p: float) -> jax.Array:
        return flash_drum(feed, t, p, model=model)[0].total

    vapor, (by_t, by_p) = jax.value_and_grad(vapor_flow, argnums=(0, 1))(temperature, pressure)
    fraction = float(vapor) / flow
    result: JsonDict = {
        "vapor_fraction": fraction,
        "d_vapor_fraction_dT_per_k": float(by_t) / flow,
        "d_vapor_fraction_dP_per_pa": float(by_p) / flow,
        "d_vapor_flow_dT_mol_s_per_k": float(by_t),
        "d_vapor_flow_dP_mol_s_per_pa": float(by_p),
    }
    if not 0.0 < fraction < 1.0:
        result["note"] = (
            "The feed has one phase here, so a small change does nothing. The derivatives "
            "say nothing about where the second phase appears."
        )
    return with_evidence(result, model)


def _optimize_flash_temperature(
    components: list[str],
    z: list[float],
    pressure: float,
    target_vapor_fraction: float,
    t_min: float = 100.0,
    t_max: float = 800.0,
    method: str = "pr",
) -> JsonDict:
    names = distinct(components)
    if len(names) == 1:
        raise ValueError(
            "a pure component boils at one temperature, so its vapor fraction doesn't fix the "
            "temperature; use saturation_pressure or reference_saturation"
        )
    if t_min >= t_max:
        raise ValueError("t_min must be below t_max")
    z_arr = fractions(names, z, "z")
    pkg = package(names, method)

    solved = scanned_root_with_info(
        lambda t, target: pkg.flash_pt(t, pressure, z_arr).beta - target,
        target_vapor_fraction,
        jnp.asarray(t_min),
        jnp.asarray(t_max),
        points=36,
    )
    if int(solved.report.status) == int(SolveStatus.INVALID_INPUT):
        raise ValueError(
            f"no temperature from {t_min:g} to {t_max:g} K gives this feed a vapor fraction of "
            f"{target_vapor_fraction:g} at {pressure:g} Pa; change t_min and t_max or the pressure"
        )
    require_converged(solved.report, "flash temperature")
    t = float(solved.value)
    checked = checked_flash(names, z, t, pressure, method)
    return {
        "temperature_k": t,
        "achieved_vapor_fraction": checked["vapor_fraction"],
        "target_vapor_fraction": target_vapor_fraction,
        "physical_acceptance": checked["physical_acceptance"],
        "parameter_evidence": checked["parameter_evidence"],
        "empirical_qualification": checked["empirical_qualification"],
    }


def unit_tool_specs() -> list[ToolSpec]:
    """Tools for flash drums, heat exchangers, and pressure changers.

    Returns:
        The tools.
    """
    method = {"method": METHOD}
    efficiency = number(
        "Efficiency relative to the ideal machine (0 to 1, default 0.75)",
        exclusiveMinimum=0,
        maximum=1,
    )
    outlet = {"pressure_out": pressure("Outlet pressure")}
    sides: JsonDict = {}
    for side in ("hot", "cold"):
        sides |= {
            f"{side}_components": component_list(),
            f"{side}_z": mole_fractions(f"{side.capitalize()}-stream"),
            f"{side}_flow": positive(f"{side.capitalize()}-stream flow (mol/s)"),
            f"{side}_temperature": temperature(f"{side.capitalize()}-stream inlet temperature"),
            f"{side}_pressure": pressure(f"{side.capitalize()}-stream pressure"),
        }
    return [
        ToolSpec(
            name="flash_drum",
            description=(
                "Vapor-liquid flash of a feed at a temperature and pressure; returns the "
                "vapor fraction and the flow and composition of both products. Fails if the "
                "result isn't a stable equilibrium, such as when a second liquid forms."
            ),
            parameters=parameters(FEED, method),
            run=_flash,
        ),
        ToolSpec(
            name="heat_exchanger",
            description=(
                "Heat or cool a stream. Give exactly one of t_out (outlet temperature) and "
                "duty (heat added, negative for cooling); returns the other."
            ),
            parameters=parameters(
                FEED,
                {
                    "t_out": temperature("Outlet temperature"),
                    "duty": number("Heat added to the stream (W), negative for cooling"),
                    **method,
                },
            ),
            run=_heat_exchanger,
        ),
        ToolSpec(
            name="two_sided_heat_exchanger",
            description=(
                "Exchanger between a hot and a cold stream with rigorous enthalpy curves on "
                "both sides. Give exactly one of duty, t_hot_out, t_cold_out, min_approach, "
                "and ua. Returns duty, UA, LMTD, approaches, both outlets, and the "
                "temperature curves. Each side may use its own method, such as iapws for "
                "steam and nrtl for an aqueous mixture."
            ),
            parameters=parameters(
                sides,
                {
                    "duty": positive("Heat moved from the hot to the cold stream (W)"),
                    "t_hot_out": temperature("Hot-stream outlet temperature"),
                    "t_cold_out": temperature("Cold-stream outlet temperature"),
                    "min_approach": positive("Smallest temperature difference (K)"),
                    "ua": positive("Heat-transfer coefficient times area (W/K)"),
                    "zones": integer("Zones along the exchanger (default 4)", 1, 50),
                    "flow": choice(["counter", "parallel"], "Flow pattern (default counter)"),
                    "hot_method": METHOD,
                    "cold_method": METHOD,
                },
            ),
            run=_two_sided_heat_exchanger,
        ),
        ToolSpec(
            name="compressor",
            description=(
                "Compressor, or turbine with machine='turbine', with an isentropic "
                "efficiency; returns the outlet temperature and the shaft work (positive "
                "into a compressor, negative out of a turbine)."
            ),
            parameters=parameters(
                FEED | outlet,
                {
                    "efficiency": efficiency,
                    "machine": choice(["compressor", "turbine"], "Machine (default compressor)"),
                    **method,
                },
            ),
            run=_compressor,
        ),
        ToolSpec(
            name="pump",
            description=(
                "Pump a liquid to a higher pressure; returns the shaft work and the outlet "
                "temperature. Fails if the feed holds vapor."
            ),
            parameters=parameters(FEED | outlet, {"efficiency": efficiency, **method}),
            run=_pump,
        ),
        ToolSpec(
            name="valve",
            description=(
                "Isenthalpic (Joule-Thomson) letdown to a lower pressure; returns the outlet "
                "temperature."
            ),
            parameters=parameters(FEED | outlet, method),
            run=_valve,
        ),
        ToolSpec(
            name="flash_sensitivity",
            description=(
                "Exact derivatives of a flash's vapor fraction and vapor flow with respect "
                "to temperature and pressure, by automatic differentiation."
            ),
            parameters=parameters(FEED, method),
            run=_flash_sensitivity,
        ),
        ToolSpec(
            name="optimize_flash_temperature",
            description=(
                "Find the flash temperature that gives a mixture a target vapor fraction at "
                "a fixed pressure."
            ),
            parameters=parameters(
                {
                    "components": component_list(2),
                    "z": mole_fractions("Feed"),
                    "pressure": pressure(),
                    "target_vapor_fraction": number(
                        "Moles of vapor per mole of feed, between 0 and 1",
                        exclusiveMinimum=0,
                        exclusiveMaximum=1,
                    ),
                },
                {
                    "t_min": temperature("Lowest temperature to search (default 100)"),
                    "t_max": temperature("Highest temperature to search (default 800)"),
                    **method,
                },
            ),
            run=_optimize_flash_temperature,
        ),
    ]
