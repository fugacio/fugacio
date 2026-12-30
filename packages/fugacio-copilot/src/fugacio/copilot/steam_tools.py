"""Copilot tools for water, steam, and other reference fluids."""

from __future__ import annotations

from fugacio.copilot.registry import (
    JsonDict,
    ToolSpec,
    choice,
    finite,
    number,
    parameters,
    positive,
    pressure,
    temperature,
)
from fugacio.sim import STEAM_LEVELS, cooling_water, steam_heating, steam_turbine, utility_cost
from fugacio.thermo import helmholtz


def _fluid(name: str) -> helmholtz.HelmholtzFluid:
    if not helmholtz.has_reference_fluid(name):
        raise ValueError(
            f"no reference equation for {name!r}; known: "
            f"{', '.join(helmholtz.reference_fluid_names())}"
        )
    return helmholtz.reference_fluid(name)


def _check_range(
    fluid: helmholtz.HelmholtzFluid, *, t: float | None = None, p: float | None = None
) -> None:
    """Refuse a state outside the range that the equation of state was fitted to."""
    if t is not None and not fluid.t_triple <= t <= fluid.t_max:
        raise ValueError(
            f"the {fluid.name} equation covers {fluid.t_triple:.6g} to {fluid.t_max:g} K, "
            f"which {t:g} K is outside"
        )
    if p is not None and p > fluid.p_max:
        raise ValueError(
            f"the {fluid.name} equation covers pressures up to {fluid.p_max:g} Pa, "
            f"which {p:g} Pa is above"
        )


def _state_dict(fluid: helmholtz.HelmholtzFluid, state: helmholtz.FluidState) -> JsonDict:
    """Serialize a `fugacio.thermo.FluidState` on a mass basis (steam-table units)."""
    m = fluid.molar_mass
    result: JsonDict = {
        "temperature_k": float(state.t),
        "pressure_pa": float(state.p),
        "density_kg_m3": float(state.rho) * m,
        "compressibility_factor": float(state.z),
        "enthalpy_kj_kg": float(state.h) / m / 1e3,
        "entropy_kj_kg_k": float(state.s) / m / 1e3,
        "internal_energy_kj_kg": float(state.u) / m / 1e3,
        "cp_kj_kg_k": finite(float(state.cp) / m / 1e3),
        "cv_kj_kg_k": finite(float(state.cv) / m / 1e3),
        "speed_of_sound_m_s": finite(state.w),
        "quality": finite(state.q),
        "two_phase": bool(state.two_phase),
    }
    if fluid.name == "water" and not bool(state.two_phase):
        result["viscosity_pa_s"] = float(helmholtz.water_viscosity(state.t, state.rho))
        result["thermal_conductivity_w_m_k"] = float(
            helmholtz.water_thermal_conductivity(state.t, state.rho)
        )
    return result


def _steam_state(
    pressure: float,
    temperature: float | None = None,
    quality: float | None = None,
    enthalpy: float | None = None,
    entropy: float | None = None,
) -> JsonDict:
    """IAPWS-95 steam-table lookup at a pressure plus one other specification."""
    water = helmholtz.reference_fluid("water")
    given = [v is not None for v in (temperature, quality, enthalpy, entropy)]
    if sum(given) != 1:
        raise ValueError("give exactly one of temperature, quality, enthalpy, and entropy")
    _check_range(water, t=temperature, p=pressure)
    m = water.molar_mass
    if temperature is not None:
        state = helmholtz.state_tp(water, temperature, pressure)
    elif quality is not None:
        if not water.p_triple <= pressure < water.p_critical:
            raise ValueError(
                "steam has a quality only between the triple-point and critical pressures, "
                f"{water.p_triple:.4g} and {water.p_critical:.4g} Pa"
            )
        state = helmholtz.state_pq(water, pressure, quality)
    elif enthalpy is not None:
        state = helmholtz.state_ph(water, pressure, enthalpy * 1e3 * m)
    else:
        assert entropy is not None
        state = helmholtz.state_ps(water, pressure, entropy * 1e3 * m)
    result = _state_dict(water, state)
    for name, key, wanted, unit in (
        ("enthalpy", "enthalpy_kj_kg", enthalpy, "kJ/kg"),
        ("entropy", "entropy_kj_kg_k", entropy, "kJ/kg/K"),
    ):
        # NaN, from a search that found nothing, fails the comparison too.
        if wanted is not None and not abs(result[key] - wanted) <= 1e-5 * max(1.0, abs(wanted)):
            raise ValueError(
                f"no state between {water.t_triple:g} and {water.t_max:g} K has an {name} of "
                f"{wanted:g} {unit} at {pressure:g} Pa"
            )
    _check_range(water, t=result["temperature_k"])
    return result


def _reference_fluid_state(fluid: str, temperature: float, pressure: float) -> JsonDict:
    """Reference-EOS single-phase state for any vendored fluid."""
    ref = _fluid(fluid)
    _check_range(ref, t=temperature, p=pressure)
    state = helmholtz.state_tp(ref, temperature, pressure)
    return {"fluid": ref.name, "equation_of_state": ref.bibtex_eos} | _state_dict(ref, state)


def _reference_saturation(
    fluid: str, temperature: float | None = None, pressure: float | None = None
) -> JsonDict:
    """Reference-EOS saturation state at a temperature or a pressure."""
    ref = _fluid(fluid)
    if (temperature is None) == (pressure is None):
        raise ValueError("give exactly one of temperature and pressure")
    if temperature is not None:
        inside = ref.t_triple <= temperature < ref.t_critical
        limits = f"{ref.t_triple:.6g} and {ref.t_critical:.6g} K"
        sat = helmholtz.saturation_state(ref, t=temperature) if inside else None
    else:
        assert pressure is not None
        inside = ref.p_triple <= pressure < ref.p_critical
        limits = f"{ref.p_triple:.4g} and {ref.p_critical:.4g} Pa"
        sat = helmholtz.saturation_state(ref, p=pressure) if inside else None
    if sat is None:
        raise ValueError(f"{ref.name} boils only between its triple and critical points, {limits}")
    m = ref.molar_mass
    return {
        "fluid": ref.name,
        "temperature_k": float(sat.t),
        "pressure_pa": float(sat.p),
        "liquid_density_kg_m3": float(sat.rho_liquid) * m,
        "vapor_density_kg_m3": float(sat.rho_vapor) * m,
        "heat_of_vaporization_kj_kg": float(sat.h_vaporization) / m / 1e3,
        "heat_of_vaporization_j_mol": float(sat.h_vaporization),
        "surface_tension_n_m": finite(helmholtz.surface_tension(ref, sat.t)),
        "critical_temperature_k": ref.t_critical,
        "critical_pressure_pa": ref.p_critical,
    }


_STEAM_UTILITIES = {"lp_steam": "lp", "mp_steam": "mp", "hp_steam": "hp"}


def _steam_utility_requirements(
    duty: float, utility: str, hours_per_year: float = 8000.0
) -> JsonDict:
    """Physical utility sizing (IAPWS-95) plus the priced annual cost."""
    result: JsonDict = {
        "utility": utility,
        "duty_w": abs(duty),
        "hours_per_year": hours_per_year,
        "annual_cost_usd": float(utility_cost(duty, utility, hours_per_year=hours_per_year)),
    }
    if utility in _STEAM_UTILITIES:
        steam = steam_heating(duty, pressure=STEAM_LEVELS[_STEAM_UTILITIES[utility]])
        return result | {
            "pressure_pa": float(steam.p),
            "steam_mass_flow_kg_s": float(steam.mass_flow),
            "steam_temperature_k": float(steam.t_steam),
            "condensate_temperature_k": float(steam.t_condensate),
            "latent_heat_kj_kg": float(steam.dh_specific) / 1e3,
        }
    water = cooling_water(duty)
    return result | {
        "water_mass_flow_kg_s": float(water.mass_flow),
        "supply_temperature_k": float(water.t_supply),
        "return_temperature_k": float(water.t_return),
    }


def _steam_turbine(
    mass_flow: float,
    pressure: float,
    temperature: float,
    pressure_out: float,
    efficiency: float = 0.75,
) -> JsonDict:
    """Steam-turbine expansion through IAPWS-95 with an isentropic efficiency."""
    water = helmholtz.reference_fluid("water")
    _check_range(water, t=temperature, p=pressure)
    if not water.p_triple <= pressure_out < pressure:
        raise ValueError(
            f"pressure_out must be below pressure and at least {water.p_triple:.4g} Pa"
        )
    if pressure < water.p_critical:
        t_boil = float(helmholtz.saturation_state(water, p=pressure).t)
        if temperature <= t_boil:
            raise ValueError(
                f"the turbine needs superheated steam: at {pressure:g} Pa, that's "
                f"above {t_boil:.2f} K, not {temperature:g} K"
            )
    m = water.molar_mass
    result = steam_turbine(
        mass_flow,
        p_in=pressure,
        t_in=temperature,
        p_out=pressure_out,
        efficiency=efficiency,
    )
    return {
        "power_w": float(result.power),
        "mass_flow_kg_s": float(result.mass_flow),
        "outlet_temperature_k": float(result.t_out),
        "outlet_quality": finite(result.q_out),
        "outlet_two_phase": bool(result.two_phase),
        "inlet_enthalpy_kj_kg": float(result.h_in) / m / 1e3,
        "outlet_enthalpy_kj_kg": float(result.h_out) / m / 1e3,
        "isentropic_outlet_enthalpy_kj_kg": float(result.h_out_isentropic) / m / 1e3,
    }


def steam_tool_specs() -> list[ToolSpec]:
    """Tools for steam tables, reference fluids, and steam utilities.

    Returns:
        The tools.
    """
    fluid = {
        "type": "string",
        "description": f"One of: {', '.join(helmholtz.reference_fluid_names())}",
    }
    hours = number("Operating hours a year (default 8000)", exclusiveMinimum=0, maximum=8784)
    return [
        ToolSpec(
            name="steam_state",
            description=(
                "IAPWS-95 steam tables: resolve a water or steam state from the pressure "
                "and exactly one of temperature, quality, enthalpy, or entropy. Returns "
                "density, h, s, cp, speed of sound, quality, and, for one phase, viscosity "
                "and thermal conductivity. Enthalpy and entropy are zero for saturated "
                "liquid at the triple point."
            ),
            parameters=parameters(
                {"pressure": pressure()},
                {
                    "temperature": temperature(),
                    "quality": number("Vapor quality by mass (0 to 1)", minimum=0, maximum=1),
                    "enthalpy": number("Specific enthalpy (kJ/kg)"),
                    "entropy": number("Specific entropy (kJ/kg/K)"),
                },
            ),
            run=_steam_state,
        ),
        ToolSpec(
            name="reference_fluid_state",
            description=(
                "Reference-grade (multiparameter equation of state) single-phase state of a "
                "pure fluid at (T, P): density, Z, h, s, cp, cv, and speed of sound. Use "
                "steam_state for two-phase water."
            ),
            parameters=parameters(
                {"fluid": fluid, "temperature": temperature(), "pressure": pressure()}
            ),
            run=_reference_fluid_state,
        ),
        ToolSpec(
            name="reference_saturation",
            description=(
                "Reference-grade vapor-liquid saturation state of a pure fluid at a "
                "temperature or a pressure (exactly one): the other one, both densities, "
                "latent heat, and surface tension."
            ),
            parameters=parameters(
                {"fluid": fluid}, {"temperature": temperature(), "pressure": pressure()}
            ),
            run=_reference_saturation,
        ),
        ToolSpec(
            name="steam_utility_requirements",
            description=(
                "Size a heating or cooling utility for a duty on real (IAPWS-95) water: the "
                "steam flow from the 5 bar (lp), 11 bar (mp), or 42 bar (hp) header, or the "
                "cooling-water flow from 303 to 318 K, plus the annual cost."
            ),
            parameters=parameters(
                {
                    "duty": number("Duty (W); the sign is ignored"),
                    "utility": choice([*_STEAM_UTILITIES, "cooling_water"], "Utility"),
                },
                {"hours_per_year": hours},
            ),
            run=_steam_utility_requirements,
        ),
        ToolSpec(
            name="steam_turbine",
            description=(
                "Expand superheated steam through a turbine (IAPWS-95): shaft power, outlet "
                "temperature, and the quality of a wet outlet, from an isentropic efficiency."
            ),
            parameters=parameters(
                {
                    "mass_flow": positive("Steam flow (kg/s)"),
                    "pressure": pressure("Inlet pressure"),
                    "temperature": temperature("Inlet temperature, superheated"),
                    "pressure_out": pressure("Outlet pressure, below the inlet's"),
                },
                {
                    "efficiency": number(
                        "Isentropic efficiency (0 to 1, default 0.75)",
                        exclusiveMinimum=0,
                        maximum=1,
                    )
                },
            ),
            run=_steam_turbine,
        ),
    ]
