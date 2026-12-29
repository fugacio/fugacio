"""Copilot tools for the PC-SAFT molecular-based equation of state.

These expose `fugacio.thermo.saft` (through ``package_for(..., "pcsaft")``) to the
LLM design agent as deterministic, JSON-in/JSON-out calculations. Every tool raises when
a solve fails, and the density and residual tools also raise when the requested phase
doesn't exist at the state.

* ``saft_flash``: an isothermal-isobaric vapor-liquid flash on PC-SAFT;
* ``saft_density``: molar/mass density and compressibility factor on a phase
  branch;
* ``saft_saturation_pressure``: a pure-component saturation pressure;
* ``saft_bubble_pressure``: a mixture bubble pressure and incipient vapor.

PC-SAFT is the method of choice for associating fluids (water, alcohols), so the
tools accept the same component names as the rest of the registry but route them
through the molecular-based model rather than a cubic EOS. Everything returned is
plain Python (floats / lists) for trivial serialization.
"""

from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp

from fugacio.copilot.registry import JsonDict, ToolSpec, fractions
from fugacio.sim import package_for
from fugacio.thermo import (
    component_arrays,
    require_converged,
    saft_parameters_for,
    saft_residual_properties,
)
from fugacio.thermo.saft import (
    SaftParameters,
    compressibility_factor,
    molar_density,
    pressure,
    psat_saft_with_info,
)


def _wilson_pressure(component: str, temperature: float) -> float:
    """Wilson saturation-pressure estimate (Pa), a seed for the PC-SAFT solve."""
    arr = component_arrays([component])
    tc = float(arr["tc"][0])
    pc = float(arr["pc"][0])
    omega = float(arr["omega"][0])
    return pc * float(jnp.exp(5.373 * (1.0 + omega) * (1.0 - tc / temperature)))


def _phase_of(params: SaftParameters, t: float, x: jax.Array, rho: float) -> str:
    """Name the phase of a fluid at molar density ``rho`` (mol/m^3).

    The isotherm is flattest near the critical density, and below the critical
    temperature it falls there. That point separates vapor from liquid. A pure fluid whose
    isotherm always rises is supercritical, and so is any fluid without a flattest point.
    """
    # Hard spheres of the segment diameter would fill space at about this density.
    packed = 1.0 / float(jnp.sum(x * params.m * params.sigma**3) * 6.02214076e23)
    grid = packed * jnp.linspace(1e-3, 0.9, 300)
    slope = jax.vmap(jax.grad(lambda r: pressure(params, r, t, x)))(grid)
    i = int(jnp.argmin(slope))
    if i == 0 or (x.shape[0] == 1 and float(slope[i]) > 0.0):
        return "supercritical"
    return "liquid" if rho > float(grid[i]) else "vapor"


def _checked_phase(
    params: SaftParameters, t: float, p: float, x: jax.Array, phase: str
) -> tuple[float, JsonDict]:
    """Molar density (mol/m^3) of ``phase``, and the fields that name what it is.

    Raises:
        ValueError: If the state isn't physical or has no such phase.
    """
    if not (t > 0.0 and p > 0.0):
        raise ValueError("temperature (K) and pressure (Pa) must be above zero")
    rho = float(molar_density(params, t, p, x, phase=phase))
    if not (rho > 0.0 and abs(float(pressure(params, rho, t, x)) / p - 1.0) < 1e-6):
        raise ValueError(f"PC-SAFT has no density for a {phase} phase at {t:g} K and {p:g} Pa")
    found = _phase_of(params, t, x, rho)
    wrong = found != "liquid" if phase == "liquid" else phase == "vapor" and found == "liquid"
    if wrong:
        raise ValueError(
            f"there's no {phase} at {t:g} K and {p:g} Pa with this composition; it's {found} "
            "there. Ask for phase 'stable', or change the temperature or pressure."
        )
    stable = float(molar_density(params, t, p, x, phase="stable"))
    labels: JsonDict = {"phase": found}
    if abs(rho / stable - 1.0) > 1e-6:
        labels["note"] = (
            f"This {found} is metastable: at this state and composition, "
            f"{_phase_of(params, t, x, stable)} is more stable."
        )
    return rho, labels


def _saft_flash(
    components: list[str],
    z: list[float],
    temperature: float,
    pressure: float,
) -> JsonDict:
    """Isothermal-isobaric two-phase flash on PC-SAFT."""
    model = package_for(components, "pcsaft")
    solved = model.flash_pt_with_info(
        float(temperature), float(pressure), fractions(components, z, "z")
    )
    require_converged(solved.report, "PC-SAFT flash")
    result = solved.value
    return {
        "components": list(components),
        "temperature_k": float(temperature),
        "pressure_pa": float(pressure),
        "vapor_fraction": float(result.beta),
        "liquid_composition": [float(v) for v in result.x],
        "vapor_composition": [float(v) for v in result.y],
        "k_values": [float(v) for v in result.k],
    }


def _saft_density(
    components: list[str],
    x: list[float],
    temperature: float,
    pressure: float = 101325.0,
    phase: str = "stable",
) -> JsonDict:
    """Molar/mass density and compressibility factor of a mixture on a phase branch."""
    params = saft_parameters_for(components)
    arr = component_arrays(components)
    x_arr = fractions(components, x, "x")
    t = float(temperature)
    p = float(pressure)
    rho, labels = _checked_phase(params, t, p, x_arr, phase)
    z = compressibility_factor(params, rho, t, x_arr)
    molar_mass = float(jnp.sum(x_arr * arr["mw"]))  # g/mol
    return {
        "components": list(components),
        "x": [float(v) for v in x],
        "temperature_k": t,
        "pressure_pa": p,
        **labels,
        "molar_density_mol_m3": rho,
        "mass_density_kg_m3": rho * molar_mass / 1000.0,
        "compressibility_factor": float(z),
    }


def _saft_saturation_pressure(
    component: str, temperature: float, pressure_guess: float | None = None
) -> JsonDict:
    """Pure-component saturation pressure (Pa) from PC-SAFT by equifugacity."""
    params = saft_parameters_for([component])
    t = float(temperature)
    guess = _wilson_pressure(component, t) if pressure_guess is None else float(pressure_guess)
    solved = psat_saft_with_info(params, t, guess)
    require_converged(solved.report, f"PC-SAFT saturation pressure of {component}")
    return {"component": component, "temperature_k": t, "psat_pa": float(solved.value)}


def _saft_bubble_pressure(components: list[str], x: list[float], temperature: float) -> JsonDict:
    """Bubble pressure (Pa) and incipient vapor of a mixture from PC-SAFT."""
    model = package_for(components, "pcsaft")
    solved = model.bubble_pressure_with_info(float(temperature), fractions(components, x, "x"))
    require_converged(solved.report, "PC-SAFT bubble pressure")
    p, y = solved.value
    return {
        "components": list(components),
        "temperature_k": float(temperature),
        "x": [float(v) for v in x],
        "bubble_pressure_pa": float(p),
        "vapor_composition": [float(v) for v in y],
    }


def _saft_residual_enthalpy(
    components: list[str],
    x: list[float],
    temperature: float,
    pressure: float,
    phase: str = "stable",
) -> JsonDict:
    """Residual (departure) molar enthalpy/entropy of a mixture from PC-SAFT."""
    params = saft_parameters_for(components)
    t, p = float(temperature), float(pressure)
    x_arr = fractions(components, x, "x")
    _, labels = _checked_phase(params, t, p, x_arr, phase)
    res = saft_residual_properties(params, t, p, x_arr, phase=phase)
    return {
        "components": list(components),
        "temperature_k": float(temperature),
        "pressure_pa": float(pressure),
        **labels,
        "compressibility_factor": float(res.z),
        "residual_enthalpy_j_mol": float(res.enthalpy),
        "residual_entropy_j_mol_k": float(res.entropy),
        "residual_cp_j_mol_k": float(res.cp),
    }


def saft_tool_specs() -> list[Any]:
    """ToolSpecs for the PC-SAFT layer (folded into ``default_registry``)."""
    components_schema = {"type": "array", "items": {"type": "string"}}
    fractions_schema = {"type": "array", "items": {"type": "number"}}
    return [
        ToolSpec(
            name="saft_flash",
            description=(
                "Isothermal-isobaric vapor-liquid flash on the PC-SAFT equation of "
                "state (the molecular-based method preferred for associating fluids "
                "such as water and alcohols). Returns the vapor fraction and the "
                "liquid/vapor compositions and K-values."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "components": components_schema,
                    "z": {**fractions_schema, "description": "Feed mole fractions."},
                    "temperature": {"type": "number", "description": "Temperature (K)."},
                    "pressure": {"type": "number", "description": "Pressure (Pa)."},
                },
                "required": ["components", "z", "temperature", "pressure"],
            },
            run=_saft_flash,
        ),
        ToolSpec(
            name="saft_density",
            description=(
                "Molar and mass density and the compressibility factor of a mixture "
                "from PC-SAFT for a chosen phase, or for the more stable one by "
                "default. Fails if the chosen phase doesn't exist at the state."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "components": components_schema,
                    "x": {**fractions_schema, "description": "Mole fractions."},
                    "temperature": {"type": "number", "description": "Temperature (K)."},
                    "pressure": {"type": "number", "description": "Pressure (Pa)."},
                    "phase": {
                        "type": "string",
                        "enum": ["liquid", "vapor", "stable"],
                        "description": "Phase to return (default stable).",
                    },
                },
                "required": ["components", "x", "temperature"],
            },
            run=_saft_density,
        ),
        ToolSpec(
            name="saft_saturation_pressure",
            description=(
                "Pure-component saturation (vapor) pressure from PC-SAFT by "
                "equifugacity. A Wilson estimate seeds the solve when no guess is "
                "given."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "component": {"type": "string"},
                    "temperature": {"type": "number", "description": "Temperature (K)."},
                    "pressure_guess": {
                        "type": "number",
                        "description": "Optional initial pressure (Pa).",
                    },
                },
                "required": ["component", "temperature"],
            },
            run=_saft_saturation_pressure,
        ),
        ToolSpec(
            name="saft_bubble_pressure",
            description=(
                "Bubble-point pressure and incipient-vapor composition of a liquid "
                "mixture from PC-SAFT at a fixed temperature."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "components": components_schema,
                    "x": {**fractions_schema, "description": "Liquid mole fractions."},
                    "temperature": {"type": "number", "description": "Temperature (K)."},
                },
                "required": ["components", "x", "temperature"],
            },
            run=_saft_bubble_pressure,
        ),
        ToolSpec(
            name="saft_residual_enthalpy",
            description=(
                "Residual (departure) molar enthalpy, entropy and heat capacity, plus "
                "the compressibility factor, of a mixture from PC-SAFT for a chosen "
                "phase, or for the more stable one by default."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "components": components_schema,
                    "x": {**fractions_schema, "description": "Mole fractions."},
                    "temperature": {"type": "number", "description": "Temperature (K)."},
                    "pressure": {"type": "number", "description": "Pressure (Pa)."},
                    "phase": {
                        "type": "string",
                        "enum": ["liquid", "vapor", "stable"],
                        "description": "Phase to evaluate (default stable).",
                    },
                },
                "required": ["components", "x", "temperature", "pressure"],
            },
            run=_saft_residual_enthalpy,
        ),
    ]


__all__ = ["saft_tool_specs"]
