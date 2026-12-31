"""A state of the wrong shape raises an error instead of broadcasting."""

from __future__ import annotations

from dataclasses import replace

import jax
import jax.numpy as jnp
import pytest

from fugacio.thermo import (
    PR,
    bubble_pressure_eos,
    component_arrays,
    cubic_package,
    dew_pressure_gamma,
    flash_pt,
    gas_mixture_viscosity,
    ideal_gas_coeffs,
    liquid_density,
    liquid_mixture_viscosity,
    margules,
    rachford_rice,
    reference_fluid,
    saft_package,
    saft_parameters_for,
    saft_residual_properties,
    state_tp,
    vapor_pressures_for,
)

NAMES = ["ethanol", "water"]
C = component_arrays(NAMES)
CONSTANTS = (C["tc"], C["pc"], C["omega"])

HEAT = ideal_gas_coeffs(NAMES)
PACKAGES = {
    kind: replace(package, component_names=tuple(NAMES))
    for kind, package in {
        "cubic": cubic_package(*CONSTANTS, HEAT),
        "saft": saft_package(saft_parameters_for(NAMES), *CONSTANTS, HEAT),
    }.items()
}

CALLS = {
    "flash_pt": lambda z: flash_pt(PR, 350.0, 1e5, z, *CONSTANTS),
    "bubble_pressure_eos": lambda x: bubble_pressure_eos(PR, 350.0, x, *CONSTANTS),
    "dew_pressure_gamma": lambda y: dew_pressure_gamma(
        margules(0.5, 0.5), 350.0, y, *CONSTANTS, vapor_pressure=vapor_pressures_for(NAMES)
    ),
    "rachford_rice": lambda z: rachford_rice(z, jnp.array([2.0, 0.4])),
    "saft_residual_properties": lambda x: saft_residual_properties(
        saft_parameters_for(NAMES), 350.0, 1e5, x
    ),
    "liquid_density": lambda x: liquid_density(NAMES, 300.0, x),
    "liquid_mixture_viscosity": lambda x: liquid_mixture_viscosity(NAMES, 300.0, x),
    "gas_mixture_viscosity": lambda y: gas_mixture_viscosity(NAMES, 400.0, y),
}


@pytest.mark.parametrize("fractions", [0.4, [0.4], [0.2, 0.3, 0.5], [[0.4, 0.6]]])
@pytest.mark.parametrize("name", list(CALLS))
def test_a_function_checks_its_composition(name, fractions) -> None:
    with pytest.raises(ValueError, match="needs 2 fractions, one for each component"):
        CALLS[name](jnp.array(fractions))


@pytest.mark.parametrize("kind", list(PACKAGES))
@pytest.mark.parametrize("fractions", [0.4, [0.4], [0.2, 0.3, 0.5], [[0.4, 0.6]]])
def test_a_package_checks_its_compositions(kind, fractions) -> None:
    package = PACKAGES[kind]
    wrong, right = jnp.array(fractions), jnp.array([0.4, 0.6])
    match = r"needs 2 fractions, one for each component \(ethanol, water\), but its shape"
    for method in ("ln_phi", "enthalpy", "entropy", "volume", "gibbs", "heat_capacity"):
        with pytest.raises(ValueError, match=match):
            getattr(package, method)(350.0, 1e5, wrong, phase="liquid")
    with pytest.raises(ValueError, match=match):
        package.k_values(350.0, 1e5, right, wrong)
    with pytest.raises(ValueError, match=match):
        package.flash_pt(350.0, 1e5, wrong)


def test_many_compositions_go_through_vmap() -> None:
    package = PACKAGES["cubic"]
    many = jnp.array([[0.4, 0.6], [0.5, 0.5]])
    volumes = jax.vmap(lambda x: package.volume(350.0, 1e5, x, phase="vapor"))(many)
    assert volumes.shape == (2,)


@pytest.mark.parametrize("kind", list(PACKAGES))
def test_a_package_calculates_one_state(kind) -> None:
    """Two temperatures and two components would otherwise pass for one of each."""
    package, x = PACKAGES[kind], jnp.array([0.4, 0.6])
    two = jnp.array([350.0, 360.0])
    for method in ("volume", "enthalpy", "ln_phi"):
        with pytest.raises(ValueError, match="one number, not an array"):
            getattr(package, method)(two, 1e5, x, phase="liquid")
    with pytest.raises(ValueError, match="one number, not an array"):
        package.flash_pt(350.0, 1e5 * two, x)
    with pytest.raises(ValueError, match="one number, not an array"):
        package.stability(t=two, p=1e5, z=x)


def test_a_function_calculates_one_state() -> None:
    x, two = jnp.array([0.4, 0.6]), jnp.array([350.0, 360.0])
    with pytest.raises(ValueError, match="t must be one number"):
        flash_pt(PR, two, 1e5, x, *CONSTANTS)
    with pytest.raises(ValueError, match="t must be one number"):
        margules(0.5, 0.5).ln_gamma(x, two)
    with pytest.raises(ValueError, match="t must be one number"):
        state_tp(reference_fluid("water"), two, 1e5)
