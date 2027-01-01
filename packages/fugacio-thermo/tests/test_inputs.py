"""Malformed arguments are refused or reported, never silently reinterpreted."""

from dataclasses import replace

import jax
import jax.numpy as jnp
import pytest

from fugacio.thermo import (
    CubicPackage,
    GammaPhiPackage,
    HelmholtzPackage,
    PropertyPackage,
    cubic_package,
    gamma_phi_package,
    helmholtz_package,
    ideal,
    nrtl_from_database,
)
from fugacio.thermo import components as comp
from fugacio.thermo.diagnostics import SolveStatus
from fugacio.thermo.helmholtz import reference_fluid
from fugacio.thermo.vapor_pressure import vapor_pressures_for


def _constants(names: list[str]) -> tuple:
    a = comp.component_arrays(names)
    return a["tc"], a["pc"], a["omega"], ideal.ideal_gas_coeffs([comp.get(n) for n in names])


def _cubic() -> CubicPackage:
    return cubic_package(*_constants(["propane", "n-butane"]))


def _gamma_phi() -> GammaPhiPackage:
    names = ["ethanol", "water"]
    return gamma_phi_package(
        nrtl_from_database(names), *_constants(names), vapor_pressure=vapor_pressures_for(names)
    )


def _water() -> HelmholtzPackage:
    return helmholtz_package(reference_fluid("water"))


CASES = {
    "cubic": (_cubic, jnp.array([0.4, 0.6]), 300.0, 4e5),
    "gamma-phi": (_gamma_phi, jnp.array([0.4, 0.6]), 350.0, 1e5),
    "helmholtz": (_water, jnp.ones(1), 400.0, 1e5),
}


@pytest.mark.parametrize("name", CASES)
def test_an_unknown_phase_label_raises(name: str) -> None:
    """``phase="gas"`` used to return the liquid's properties."""
    build, z, t, p = CASES[name]
    pkg: PropertyPackage = build()
    for method in (pkg.ln_phi, pkg.enthalpy, pkg.entropy, pkg.volume):
        with pytest.raises(ValueError, match="phase"):
            method(t, p, z, phase="gas")


@pytest.mark.parametrize("name", CASES)
def test_a_composition_of_the_wrong_length_names_the_components(name: str) -> None:
    build, z, t, p = CASES[name]
    names = tuple(f"fluid {i + 1}" for i in range(z.size))
    pkg = replace(build(), component_names=names)
    message = f"needs {z.size} fractions?, one for each component .{', '.join(names)}., but"
    with pytest.raises(ValueError, match=message):
        pkg.flash_pt(t, p, jnp.append(z, 0.0))
    with pytest.raises(ValueError, match=message):
        pkg.bubble_pressure(t, z[0])


@pytest.mark.parametrize("name", CASES)
def test_unnormalized_compositions_are_invalid(name: str) -> None:
    """Doubled fractions used to double a gamma-phi bubble pressure."""
    build, z, t, p = CASES[name]
    pkg = build()
    assert int(pkg.flash_pt_with_info(t, p, 2.0 * z).report.status) == SolveStatus.INVALID_INPUT
    bubble = pkg.bubble_pressure_with_info(t, 2.0 * z)
    assert int(bubble.report.status) == SolveStatus.INVALID_INPUT
    assert jnp.isnan(pkg.bubble_pressure(t, 2.0 * z)[0])
    # Rounded fractions stay valid.
    assert jnp.isfinite(pkg.bubble_pressure(t, z * 1.0001)[0])


def test_the_composition_check_works_under_transformations() -> None:
    pkg = _cubic()
    z = jnp.array([[0.4, 0.6], [4.0, 6.0]])
    status = jax.jit(jax.vmap(lambda zi: pkg.flash_pt_with_info(300.0, 4e5, zi).report.status))(z)
    assert status.tolist() == [SolveStatus.CONVERGED, SolveStatus.INVALID_INPUT]
