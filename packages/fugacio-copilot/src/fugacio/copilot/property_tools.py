"""Copilot tools for pure components, mixture properties, and saturation."""

from __future__ import annotations

import jax.numpy as jnp

from fugacio.copilot.registry import (
    COMPONENT,
    JsonDict,
    ToolSpec,
    component_list,
    distinct,
    finite,
    floats,
    fractions,
    mole_fractions,
    parameters,
    pressure,
    temperature,
)
from fugacio.thermo import (
    PR,
    bubble_pressure_eos_with_info,
    component_arrays,
    gas_diffusivity,
    gas_mixture_thermal_conductivity,
    gas_mixture_viscosity,
    get,
    heat_of_vaporization,
    liquid_density,
    liquid_diffusivity,
    liquid_heat_capacity,
    liquid_mixture_surface_tension,
    liquid_mixture_thermal_conductivity,
    liquid_mixture_viscosity,
    names,
    require_converged,
    vapor_density,
    vapor_pressures_for,
)


def _list_components(contains: str = "") -> JsonDict:
    found = [name for name in names() if contains.lower() in name]
    return {"count": len(found), "components": found}


def _component_properties(component: str) -> JsonDict:
    c = get(distinct([component])[0])
    return {
        "name": c.name,
        "formula": c.formula,
        "molar_mass_g_mol": c.mw,
        "critical_temperature_k": c.tc,
        "critical_pressure_pa": c.pc,
        "critical_volume_m3_mol": c.vc,
        "acentric_factor": c.omega,
        "normal_boiling_point_k": c.tb,
        "dipole_moment_debye": c.dipole,
    }


def _saturation_pressure(component: str, temperature: float) -> JsonDict:
    c = get(distinct([component])[0])
    if not 0.0 < temperature < c.tc:
        raise ValueError(
            f"{c.name} has no saturation pressure at {temperature} K: that isn't between zero and "
            f"its critical temperature ({c.tc:.2f} K)"
        )
    source = vapor_pressures_for([c.name])
    return {
        "component": c.name,
        "temperature_k": temperature,
        "psat_pa": float(source.pressure(temperature)[0]),
        "source": source.sources[0],
    }


def _physical_properties(
    components: list[str],
    x: list[float],
    temperature: float,
    pressure: float = 101325.0,
) -> JsonDict:
    """Sizing-grade physical and transport properties of a mixture at ``T`` (and ``P``).

    Liquid properties are at saturation (composition-averaged through the curated
    correlations and mixture rules); the vapor density comes from the EOS at the
    given pressure. Heat of vaporization and liquid heat capacity are returned
    per component (J/mol basis).
    """
    names = distinct(components)
    t, p = temperature, pressure
    x_arr = fractions(names, x, "x")
    result: JsonDict = {
        "components": names,
        "x": floats(x_arr),
        "temperature_k": t,
        "pressure_pa": p,
        "liquid_density_kg_m3": finite(liquid_density(names, t, x_arr)),
        "vapor_density_kg_m3": finite(vapor_density(names, t, p, x_arr)),
        "liquid_viscosity_pa_s": finite(liquid_mixture_viscosity(names, t, x_arr)),
        "vapor_viscosity_pa_s": finite(gas_mixture_viscosity(names, t, x_arr)),
        "liquid_thermal_conductivity_w_m_k": finite(
            liquid_mixture_thermal_conductivity(names, t, x_arr)
        ),
        "vapor_thermal_conductivity_w_m_k": finite(
            gas_mixture_thermal_conductivity(names, t, x_arr)
        ),
        "surface_tension_n_m": finite(liquid_mixture_surface_tension(names, t, x_arr)),
        "heat_of_vaporization_j_mol": [finite(v) for v in heat_of_vaporization(names, t)],
        "liquid_heat_capacity_j_mol_k": [finite(v) for v in liquid_heat_capacity(names, t)],
    }

    subcritical = [t < get(name).tc for name in names]
    if not all(subcritical):
        for key in (
            "liquid_density_kg_m3",
            "liquid_viscosity_pa_s",
            "liquid_thermal_conductivity_w_m_k",
            "surface_tension_n_m",
        ):
            result[key] = None
    for key in ("heat_of_vaporization_j_mol", "liquid_heat_capacity_j_mol_k"):
        result[key] = [
            value if valid else None for value, valid in zip(result[key], subcritical, strict=True)
        ]
    unavailable = [
        key
        for key, value in result.items()
        if value is None or (isinstance(value, list) and any(v is None for v in value))
    ]
    if unavailable:
        result["unavailable_properties"] = unavailable
        result["availability_note"] = (
            "Null means that the correlation has no value at this temperature, for example "
            "because a component is above its critical temperature."
        )
    return result


def _binary_diffusivity(
    solute: str,
    solvent: str,
    temperature: float,
    pressure: float = 101325.0,
) -> JsonDict:
    """Binary diffusion coefficients: Fuller (gas) and Wilke-Chang (liquid)."""
    solute, solvent = distinct([solute, solvent])
    return {
        "solute": solute,
        "solvent": solvent,
        "temperature_k": temperature,
        "pressure_pa": pressure,
        "gas_diffusivity_m2_s": finite(gas_diffusivity(solute, solvent, temperature, pressure)),
        "liquid_diffusivity_m2_s": finite(liquid_diffusivity(solute, solvent, temperature)),
    }


def _bubble_pressure(components: list[str], x: list[float], temperature: float) -> JsonDict:
    names = distinct(components)
    arr = component_arrays(names)
    x_arr: jnp.ndarray = fractions(names, x, "x")
    solved = bubble_pressure_eos_with_info(
        PR, temperature, x_arr, arr["tc"], arr["pc"], arr["omega"]
    )
    require_converged(solved.report, "bubble pressure")
    p, y = solved.value
    return {
        "components": names,
        "temperature_k": temperature,
        "bubble_pressure_pa": float(p),
        "vapor_composition": floats(y),
    }


def property_tool_specs() -> list[ToolSpec]:
    """Tools for pure components, mixture properties, and saturation.

    Returns:
        The tools.
    """
    return [
        ToolSpec(
            name="list_components",
            description="List the components in the Fugacio database, by name.",
            parameters=parameters(
                {},
                {
                    "contains": {
                        "type": "string",
                        "description": "Return only the names that contain this text",
                    }
                },
            ),
            run=_list_components,
        ),
        ToolSpec(
            name="component_properties",
            description=(
                "Look up the formula, molar mass, critical constants, boiling point, and "
                "dipole moment of one component."
            ),
            parameters=parameters({"component": COMPONENT}),
            run=_component_properties,
        ),
        ToolSpec(
            name="physical_properties",
            description=(
                "Physical and transport properties of a mixture at T (and P): liquid "
                "and vapor density, viscosity, thermal conductivity, surface tension, "
                "heat of vaporization, and liquid heat capacity (the inputs for "
                "equipment sizing and heat-transfer calculations)."
            ),
            parameters=parameters(
                {
                    "components": component_list(),
                    "x": mole_fractions("Mixture"),
                    "temperature": temperature(),
                },
                {"pressure": pressure("Pressure for the vapor density, 1 atm by default")},
            ),
            run=_physical_properties,
        ),
        ToolSpec(
            name="binary_diffusivity",
            description=(
                "Binary diffusion coefficients of a solute in a solvent: gas-phase "
                "D_AB by Fuller at (T, P) and infinite-dilution liquid D_AB by "
                "Wilke-Chang at T (mass-transfer and column-efficiency inputs)."
            ),
            parameters=parameters(
                {"solute": COMPONENT, "solvent": COMPONENT, "temperature": temperature()},
                {"pressure": pressure("Pressure for the gas-phase value, 1 atm by default")},
            ),
            run=_binary_diffusivity,
        ),
        ToolSpec(
            name="saturation_pressure",
            description=(
                "Saturation pressure (Pa) of a pure component at a temperature below its "
                "critical one, from a correlation of its vapor pressure. source says which one."
            ),
            parameters=parameters({"component": COMPONENT, "temperature": temperature()}),
            run=_saturation_pressure,
        ),
        ToolSpec(
            name="bubble_pressure",
            description=(
                "Bubble-point pressure and vapor composition of a liquid mixture, from "
                "Peng-Robinson."
            ),
            parameters=parameters(
                {
                    "components": component_list(),
                    "x": mole_fractions("Liquid"),
                    "temperature": temperature(),
                }
            ),
            run=_bubble_pressure,
        ),
    ]
