"""Copilot tools for nonideal liquids: activity models, diagrams, and azeotropes."""

from __future__ import annotations

import warnings
from typing import Any

import jax.numpy as jnp

from fugacio.copilot.registry import (
    COMPONENT,
    FEED,
    JsonDict,
    ToolSpec,
    choice,
    component_list,
    distinct,
    floats,
    fractions,
    integer,
    mole_fractions,
    number,
    numbers,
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
    METHODS,
    azeotrope_pressure,
    azeotrope_temperature,
    decanter_with_info,
    pxy_diagram,
    residue_curve_map,
    three_phase_flash_with_info,
    txy_diagram,
)
from fugacio.thermo import (
    SolveStatus,
    fit_nrtl_binary,
    flash_lle_with_info,
    liquid_stability,
    require_converged,
    vapor_pressures_for,
)
from fugacio.thermo.acceptance import PhysicalAcceptanceWarning

_ACTIVITY_METHODS = ("nrtl", "uniquac", "unifac", "dortmund")


#: Any package describes two liquids, but polar ones need an activity model.
SEPARATOR_METHOD = choice(
    METHODS,
    "Property package (default nrtl, for polar liquids; use pr or srk for water with "
    "natural gas and other hydrocarbons, and henry for how much gas dissolves in water)",
)


def activity_method(default: str) -> JsonDict:
    """Schema of the choice of an activity model.

    Args:
        default: Model to use if the caller names none.

    Returns:
        The schema.
    """
    return choice(
        _ACTIVITY_METHODS,
        "Activity model: nrtl and uniquac need curated pairs, unifac and dortmund predict "
        f"(default {default})",
    )


def _activity_coefficients(
    components: list[str], x: list[float], temperature: float, method: str = "unifac"
) -> JsonDict:
    names = distinct(components)
    model = package(names, method)
    x_arr = fractions(names, x, "x")
    ln_g = model.activity.ln_gamma(x_arr, temperature)
    result = {
        "components": names,
        "x": floats(x_arr),
        "temperature_k": temperature,
        "method": method,
        "activity_coefficients": floats(jnp.exp(ln_g)),
        "ln_gamma": floats(ln_g),
    }
    return with_evidence(result, model)


def _check_bracket(t_min: float, t_max: float) -> None:
    if t_min >= t_max:
        raise ValueError("t_min must be below t_max")


def _binary_curves(
    model: Any,
    temperature: float | None,
    pressure: float | None,
    points: int,
    t_min: float,
    t_max: float,
) -> tuple[Any, Any, Any]:
    """Liquid ``x1``, vapor ``y1``, and bubble pressure or temperature across a binary."""
    curve: Any
    if temperature is not None:
        curve = pxy_diagram(model, temperature, n=points)
        other = curve.p
    else:
        assert pressure is not None
        _check_bracket(t_min, t_max)
        curve = txy_diagram(model, pressure, n=points, t_min=t_min, t_max=t_max)
        other = curve.t
    if not bool(jnp.all(jnp.isfinite(other) & jnp.isfinite(curve.y1))):
        hint = (
            "the temperature may be above a component's critical one"
            if temperature is not None
            else f"the boiling points may lie outside {t_min:g} to {t_max:g} K, so change t_min "
            "and t_max"
        )
        raise ValueError(f"the bubble point wasn't found for every composition; {hint}")
    return curve.x1, curve.y1, other


def _vle_diagram(
    components: list[str],
    method: str = "nrtl",
    kind: str = "Pxy",
    temperature: float | None = None,
    pressure: float | None = None,
    points: int = 21,
    t_min: float = 200.0,
    t_max: float = 600.0,
) -> JsonDict:
    fixed, varying = (temperature, pressure) if kind == "Pxy" else (pressure, temperature)
    if fixed is None or varying is not None:
        needed, other = (
            ("temperature", "pressure") if kind == "Pxy" else ("pressure", "temperature")
        )
        raise ValueError(f"a {kind} diagram needs {needed}, and calculates {other} itself")
    names = distinct(components)
    model = package(names, method)
    x1, y1, curve = _binary_curves(model, temperature, pressure, points, t_min, t_max)
    axes = (
        {"temperature_k": temperature, "pressure_pa": floats(curve)}
        if kind == "Pxy"
        else {"pressure_pa": pressure, "temperature_k": floats(curve)}
    )
    result = {
        "kind": kind,
        "components": names,
        "method": method,
        "x1": floats(x1),
        "y1": floats(y1),
        **axes,
    }
    return with_evidence(result, model)


def _find_azeotrope(
    components: list[str],
    method: str = "nrtl",
    temperature: float | None = None,
    pressure: float | None = None,
    t_min: float = 200.0,
    t_max: float = 600.0,
) -> JsonDict:
    if (temperature is None) == (pressure is None):
        raise ValueError("give exactly one of temperature and pressure")
    names = distinct(components)
    model = package(names, method)
    # The search only knows whether it found a root, so make sure that it can see one.
    _binary_curves(model, temperature, pressure, 5, t_min, t_max)
    if temperature is not None:
        az = azeotrope_pressure(model, temperature)
    else:
        assert pressure is not None
        az = azeotrope_temperature(model, pressure, t_min=t_min, t_max=t_max)
    exists = bool(az.exists)
    x1 = float(az.x1)
    result = {
        "components": names,
        "method": method,
        "exists": exists,
        "x_azeotrope": [x1, 1.0 - x1] if exists else None,
        "heterogeneous": bool(az.heterogeneous),
        "temperature_k": float(az.t) if exists else temperature,
        "pressure_pa": float(az.p) if exists else pressure,
    }
    return with_evidence(result, model)


def _liquid_liquid_split(
    components: list[str], z: list[float], temperature: float, method: str = "unifac"
) -> JsonDict:
    names = distinct(components)
    model = package(names, method)
    z_arr = fractions(names, z, "z")
    stab = liquid_stability(model.activity, temperature, z_arr)
    solved = flash_lle_with_info(model.activity, temperature, z_arr)
    require_converged(solved.report, "liquid-liquid split")
    res = solved.value
    result = {
        "components": names,
        "temperature_k": temperature,
        "method": method,
        "splits_into_two_liquids": 0.0 < float(res.psi) < 1.0,
        "tangent_plane_distance": float(stab.tpd),
        "stability_search_converged": bool(stab.converged),
        "phase_I": {"fraction": float(1.0 - res.psi), "composition": floats(res.x_i)},
        "phase_II": {"fraction": float(res.psi), "composition": floats(res.x_ii)},
    }
    return with_evidence(result, model)


def _decanter(
    components: list[str],
    z: list[float],
    flow: float,
    temperature: float,
    pressure: float,
    t_out: float | None = None,
    method: str = "nrtl",
) -> JsonDict:
    """Liquid-liquid settler with product streams and its heat duty."""
    feed = stream(components, z, flow, temperature, pressure)
    model = package(components, method)
    with warnings.catch_warnings():
        # A product that would boil isn't an answer, so the model has to hear about it.
        warnings.simplefilter("error", PhysicalAcceptanceWarning)
        try:
            res = decanter_with_info(feed, model=model, t=t_out)
        except PhysicalAcceptanceWarning as exc:
            raise ValueError(str(exc)) from None
    require_converged(res.report, "decanter")
    two = float(res.liquid_ii.total) > 0.0
    result = {
        "components": list(feed.components),
        "method": method,
        "splits_into_two_liquids": two,
        "liquid_I": stream_dict(res.liquid_i),
        "liquid_II": stream_dict(res.liquid_ii) if two else None,
        "duty_w": float(res.duty),
    }
    return with_evidence(result, model)


def _three_phase_flash(
    components: list[str],
    z: list[float],
    temperature: float,
    pressure: float,
    flow: float | None = None,
    method: str = "nrtl",
) -> JsonDict:
    feed = stream(components, z, 1.0 if flow is None else flow, temperature, pressure)
    names = list(feed.components)
    model = package(names, method)
    res = three_phase_flash_with_info(feed, temperature, pressure, model=model)
    result: JsonDict = {"components": names, "method": method}
    if int(res.report.status) == int(SolveStatus.INFEASIBLE):
        result |= {
            "three_phase": False,
            "message": (
                "The feed isn't three-phase at this temperature and pressure; use "
                "flash_drum for a vapor-liquid split or decanter for two liquids."
            ),
        }
        return with_evidence(result, model)
    require_converged(res.report, "three-phase flash")
    result["three_phase"] = True
    phases = {"vapor": res.vapor, "liquid_I": res.liquid_i, "liquid_II": res.liquid_ii}
    for name, phase in phases.items():
        result[name] = {
            "fraction": float(phase.total / feed.total),
            "composition": floats(phase.z),
        }
        if flow is not None:
            result[name]["flow_mol_s"] = float(phase.total)
    return with_evidence(result, model)


#: Starting compositions of a residue-curve map, near each corner and in the middle.
_STARTS = [
    [0.8, 0.1, 0.1],
    [0.1, 0.8, 0.1],
    [0.1, 0.1, 0.8],
    [0.34, 0.33, 0.33],
    [0.45, 0.45, 0.10],
]


def _residue_curve_map(
    components: list[str],
    pressure: float,
    method: str = "unifac",
    starts: list[list[float]] | None = None,
    steps: int = 60,
    t_min: float = 250.0,
    t_max: float = 500.0,
) -> JsonDict:
    """Residue-curve map for a ternary at fixed pressure (simple-distillation paths)."""
    _check_bracket(t_min, t_max)
    names = distinct(components)
    model = package(names, method)
    seeds = [fractions(names, start, f"starts[{i}]") for i, start in enumerate(starts or _STARTS)]
    curves = residue_curve_map(
        model, jnp.stack(seeds), pressure, steps=steps, t_min=t_min, t_max=t_max
    )
    out: list[JsonDict] = []
    for curve in curves:
        if not bool(jnp.all(jnp.isfinite(curve.t))):
            raise ValueError(
                f"a boiling point on the map lies outside {t_min:g} to {t_max:g} K, or isn't "
                "defined; change t_min and t_max"
            )
        n = curve.x.shape[0]
        rows = [round(i * (n - 1) / 40) for i in range(41)] if n > 41 else range(n)
        out.append(
            {
                "x": [floats(curve.x[i]) for i in rows],
                "temperature_k": [float(curve.t[i]) for i in rows],
            }
        )
    result = {
        "components": names,
        "method": method,
        "pressure_pa": pressure,
        "curves": out,
    }
    return with_evidence(result, model)


def _solvent_screening(
    solute: str, solvents: list[str], temperature: float = 298.15, method: str = "unifac"
) -> JsonDict:
    """Rank candidate solvents by the solute's infinite-dilution activity coefficient."""
    ranking: list[JsonDict] = []
    unavailable: list[JsonDict] = []
    for solvent in solvents:
        pair = distinct([solute, solvent])
        try:
            model = package(pair, method)
        except KeyError as exc:
            unavailable.append({"solvent": pair[1], "reason": str(exc.args[0])})
            continue
        ln_g = model.activity.ln_gamma(jnp.array([0.0, 1.0]), temperature)
        ranking.append({"solvent": pair[1], "gamma_inf_solute": float(jnp.exp(ln_g[0]))})
    if not ranking:
        raise ValueError(
            f"{method} has no parameters for {solute} with any of these solvents; "
            "try another method"
        )
    result: JsonDict = {
        "solute": distinct([solute])[0],
        "temperature_k": temperature,
        "method": method,
        "ranking": sorted(ranking, key=lambda entry: entry["gamma_inf_solute"]),
        "empirical_qualification": "not_checked",
    }
    if unavailable:
        result["unavailable"] = unavailable
    return result


def _fit_activity_parameters(
    components: list[str],
    x1: list[float],
    temperature: list[float],
    bubble_pressure: list[float],
    alpha: float = 0.3,
) -> JsonDict:
    """Fit binary NRTL ``b`` parameters to bubble-pressure data."""
    names = distinct(components)
    if not len(x1) == len(temperature) == len(bubble_pressure):
        raise ValueError(
            "x1, temperature, and bubble_pressure need one entry for each data point; they "
            f"have {len(x1)}, {len(temperature)}, and {len(bubble_pressure)}"
        )
    if min(x1) < 0.0 or max(x1) > 1.0 or min(temperature) <= 0.0 or min(bubble_pressure) <= 0.0:
        raise ValueError("x1 must be from 0 to 1, and temperatures and pressures above zero")
    if sum(0.0 < x < 1.0 for x in x1) < 2:
        raise ValueError("two parameters need at least two points with 0 < x1 < 1")
    x1_arr = jnp.asarray(x1)
    p_exp = jnp.asarray(bubble_pressure)
    curves = vapor_pressures_for(names)
    model, cost = fit_nrtl_binary(
        names,
        jnp.asarray(temperature),
        jnp.stack([x1_arr, 1.0 - x1_arr], axis=1),
        p_exp,
        alpha=alpha,
        vapor_pressure=curves,
    )
    return {
        "model": "nrtl",
        "form": "tau_ij = b_ij / T, with b in K; ideal vapor",
        "components": names,
        "alpha": alpha,
        "b12_k": float(model.b[0, 1]),
        "b21_k": float(model.b[1, 0]),
        "rmse_pa": float((2.0 * cost / len(x1)) ** 0.5 * jnp.mean(p_exp)),
        "points": len(x1),
        "vapor_pressures": dict(zip(names, curves.sources, strict=True)),
        "evidence": "user_supplied_data_fit",
        "empirical_qualification": "not_checked",
    }


def phase_tool_specs() -> list[ToolSpec]:
    """Tools for nonideal liquids: activity models, diagrams, and azeotropes.

    Returns:
        The tools.
    """
    binary = component_list(2, 2)
    bracket = {
        "t_min": temperature("Lowest boiling point to look for (default 200)"),
        "t_max": temperature("Highest boiling point to look for (default 600)"),
    }
    return [
        ToolSpec(
            name="activity_coefficients",
            description=(
                "Activity coefficients of a liquid mixture at a composition and temperature."
            ),
            parameters=parameters(
                {
                    "components": component_list(),
                    "x": mole_fractions("Liquid"),
                    "temperature": temperature(),
                },
                {"method": activity_method("unifac")},
            ),
            run=_activity_coefficients,
        ),
        ToolSpec(
            name="vle_diagram",
            description=(
                "Vapor-liquid diagram of a binary: P-x-y at a fixed temperature, or T-x-y at a "
                "fixed pressure. Returns the liquid x1, the vapor y1, and the pressures or "
                "temperatures. Two liquids show as a flat part of the bubble curve."
            ),
            parameters=parameters(
                {"components": binary},
                {
                    "method": activity_method("nrtl"),
                    "kind": choice(["Pxy", "Txy"], "Diagram (default Pxy)"),
                    "temperature": temperature("Fixed temperature of a Pxy diagram"),
                    "pressure": pressure("Fixed pressure of a Txy diagram"),
                    "points": integer("Compositions to calculate (default 21)", 2, 101),
                    **bracket,
                },
            ),
            run=_vle_diagram,
        ),
        ToolSpec(
            name="find_azeotrope",
            description=(
                "Find the azeotrope of a binary at a fixed temperature or pressure (exactly "
                "one), or report that there is none. If it's heterogeneous, the liquid is two "
                "liquids, x_azeotrope is their overall composition, and a decanter can cross it."
            ),
            parameters=parameters(
                {"components": binary},
                {
                    "method": activity_method("nrtl"),
                    "temperature": temperature("Fixed temperature; finds the pressure"),
                    "pressure": pressure("Fixed pressure; finds the temperature"),
                    **bracket,
                },
            ),
            run=_find_azeotrope,
        ),
        ToolSpec(
            name="liquid_liquid_split",
            description=(
                "Test whether a liquid splits in two, and if so, return the fraction and "
                "composition of both liquids. decanter gives streams and the duty."
            ),
            parameters=parameters(
                {
                    "components": component_list(2),
                    "z": mole_fractions("Feed"),
                    "temperature": temperature(),
                },
                {"method": activity_method("unifac")},
            ),
            run=_liquid_liquid_split,
        ),
        ToolSpec(
            name="decanter",
            description=(
                "Separate a stream into two liquids; returns both product streams and the heat "
                "duty. liquid_I is richer in the first component. Fails if a product would boil."
            ),
            parameters=parameters(
                {**FEED, "components": component_list(2)},
                {
                    "t_out": temperature("Decanter temperature; default, the feed's"),
                    "method": SEPARATOR_METHOD,
                },
            ),
            run=_decanter,
        ),
        ToolSpec(
            name="three_phase_flash",
            description=(
                "Vapor-liquid-liquid flash of a heterogeneous mixture; returns the fraction "
                "and composition of the vapor and of both liquids."
            ),
            parameters=parameters(
                {
                    "components": component_list(2),
                    "z": mole_fractions("Feed"),
                    "temperature": temperature(),
                    "pressure": pressure(),
                },
                {
                    "flow": positive("Feed flow (mol/s), to get the flow of each phase"),
                    "method": SEPARATOR_METHOD,
                },
            ),
            run=_three_phase_flash,
        ),
        ToolSpec(
            name="residue_curve_map",
            description=(
                "Residue-curve map of a ternary at a fixed pressure: the paths of the liquid "
                "in a simple still, with their boiling temperatures. It shows distillation "
                "boundaries and helps to sequence columns."
            ),
            parameters=parameters(
                {"components": component_list(3, 3), "pressure": pressure()},
                {
                    "method": activity_method("unifac"),
                    "starts": {
                        "type": "array",
                        "items": mole_fractions("Starting"),
                        "minItems": 1,
                        "maxItems": 12,
                        "description": "Liquid compositions to start from (default five)",
                    },
                    "steps": integer("Steps in each direction (default 60)", 1, 300),
                    "t_min": temperature("Lowest boiling point to look for (default 250)"),
                    "t_max": temperature("Highest boiling point to look for (default 500)"),
                },
            ),
            run=_residue_curve_map,
        ),
        ToolSpec(
            name="solvent_screening",
            description=(
                "Rank solvents for a solute by the solute's activity coefficient at infinite "
                "dilution: the lower it is, the stronger the affinity."
            ),
            parameters=parameters(
                {"solute": COMPONENT, "solvents": component_list(1, 50)},
                {
                    "temperature": temperature("Temperature, 298.15 by default"),
                    "method": activity_method("unifac"),
                },
            ),
            run=_solvent_screening,
        ),
        ToolSpec(
            name="fit_activity_parameters",
            description=(
                "Fit the two NRTL parameters of a binary to measured bubble pressures by "
                "least squares; returns the parameters and the root-mean-square error."
            ),
            parameters=parameters(
                {
                    "components": binary,
                    "x1": numbers("Liquid mole fraction of the first component", low=2),
                    "temperature": numbers("Temperature of each point (K)", low=2),
                    "bubble_pressure": numbers("Measured pressure of each point (Pa)", low=2),
                },
                {
                    "alpha": number(
                        "NRTL nonrandomness, held fixed (default 0.3)",
                        exclusiveMinimum=0,
                        maximum=1,
                    )
                },
            ),
            run=_fit_activity_parameters,
        ),
    ]
