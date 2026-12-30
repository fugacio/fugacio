"""Gases dissolved in water: Henry's constants and the reference state built from them."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from fugacio.thermo import (
    R,
    component_arrays,
    gamma_phi_package,
    get,
    henry_constant,
    henry_gases,
    henry_references,
    ideal,
    ln_liquid_reference_fugacity,
    nrtl,
    nrtl_from_database,
    vapor_pressures_for,
)
from fugacio.thermo.henry import HENRY_WATER, SolventActivity

#: ``ln(H/GPa)`` at 300 K from the table of check values in IAPWS G7-04.
CHECK = {
    "helium": 2.6576,
    "neon": 2.5134,
    "argon": 1.4061,
    "krypton": 0.8210,
    "xenon": 0.2792,
    "hydrogen": 1.9702,
    "nitrogen": 2.1716,
    "oxygen": 1.5024,
    "carbon monoxide": 1.7652,
    "carbon dioxide": -1.7508,
    "hydrogen sulfide": -2.8784,
    "methane": 1.4034,
    "ethane": 1.1418,
    "sulfur hexafluoride": 3.1445,
}
MIXTURE = ("methane", "ethanol", "carbon dioxide", "water")


def test_constants_match_the_published_check_values() -> None:
    assert set(CHECK) == set(HENRY_WATER) == set(henry_gases())
    for gas, expected in CHECK.items():
        assert float(jnp.log(henry_constant(gas, 300.0) / 1e9)) == pytest.approx(expected, abs=6e-5)


def test_constant_accepts_synonyms_and_arrays() -> None:
    t = jnp.array([[290.0, 300.0], [310.0, 320.0]])
    values = henry_constant("CO2", t)
    assert values.shape == t.shape
    assert values[0, 1] == henry_constant("carbon dioxide", 300.0)
    with pytest.raises(KeyError, match="available: argon"):
        henry_constant("propane", 300.0)


@pytest.mark.parametrize("gas", ["methane", "carbon dioxide"])
def test_constant_continues_smoothly_outside_its_range(gas: str) -> None:
    low, high = HENRY_WATER[gas][-2:]
    slope = jax.grad(lambda u: jnp.log(henry_constant(gas, 1.0 / u)))
    for limit in (low, high):
        inside, outside = (1.0 / (limit + step) for step in (-1e-6, 1e-6))
        assert float(slope(inside)) == pytest.approx(float(slope(outside)), rel=1e-5)
    # Linear in 1/T beyond the range, and finite beside the critical point of water.
    assert float(slope(1.0 / (low - 10.0))) == pytest.approx(float(slope(1.0 / (low - 50.0))))
    assert np.isfinite(float(slope(1.0 / 647.0)))


def test_references_mix_vapor_pressures_and_constants() -> None:
    references = henry_references(MIXTURE, ["CO2", "methane"])
    values = references.pressure(320.0)
    plain = vapor_pressures_for(MIXTURE).pressure(320.0)
    assert values[1] == plain[1] and values[3] == plain[3]
    assert float(values[0]) == pytest.approx(float(henry_constant("methane", 320.0)))
    assert float(values[2]) == pytest.approx(float(henry_constant("carbon dioxide", 320.0)))
    assert references.sources[2].startswith("IAPWS G7-04")
    assert references.condensable.tolist() == [False, True, False, True]
    # Methane is far above its critical temperature; water isn't.
    assert references.exists(320.0).tolist() == [True] * 4
    assert references.exists(650.0).tolist() == [False] * 4


def test_pressure_raises_the_constant_by_the_partial_volume() -> None:
    references = henry_references(MIXTURE, ["methane", "carbon dioxide"])
    omega = component_arrays(MIXTURE)["omega"]
    plain = references.ln_pressure(320.0)
    corrected = ln_liquid_reference_fugacity(
        references, 320.0, 50e5, omega, poynting=True, phi_saturation=True
    )
    expected = 36.0e-6 * (50e5 - float(vapor_pressures_for(MIXTURE).pressure(320.0)[3]))
    assert float(corrected[0] - plain[0]) == pytest.approx(expected / (R * 320.0))
    assert float(corrected[3] - plain[3]) == pytest.approx(0.03, abs=0.02)
    slope = jax.jacfwd(
        lambda t: ln_liquid_reference_fugacity(
            references, t, 50e5, omega, poynting=True, phi_saturation=True
        )
    )(320.0)
    assert np.all(np.isfinite(slope))


@pytest.mark.parametrize(
    ("gases", "match"),
    [([], "at least one"), (["nitrogen"], "nitrogen")],
)
def test_references_reject_gases_that_are_not_there(gases: list[str], match: str) -> None:
    with pytest.raises(ValueError, match=match):
        henry_references(MIXTURE, gases)


def test_references_need_water_and_a_constant() -> None:
    with pytest.raises(ValueError, match="water must be a component"):
        henry_references(("methane", "ethanol"), ["methane"])
    with pytest.raises(KeyError, match="no Henry's constant for 'propane'"):
        henry_references(("propane", "water"), ["propane"])


def test_solvent_activity_satisfies_gibbs_duhem() -> None:
    model = SolventActivity(nrtl_from_database(["ethanol", "water"]), (1, 3))
    n = jnp.array([0.02, 1.0, 0.05, 2.0])

    def excess(n: jax.Array) -> jax.Array:
        return jnp.sum(n * model.ln_gamma(n / jnp.sum(n), 330.0))

    ln_gamma = model.ln_gamma(n / jnp.sum(n), 330.0)
    np.testing.assert_allclose(jax.grad(excess)(n), ln_gamma, atol=1e-12)
    assert ln_gamma[0] == 0.0 and ln_gamma[2] == 0.0
    # The gases don't change the solvents.
    alone = nrtl_from_database(["ethanol", "water"]).ln_gamma(jnp.array([1.0, 2.0]) / 3.0, 330.0)
    np.testing.assert_allclose(ln_gamma[jnp.array([1, 3])], alone, rtol=1e-12)


def test_solvent_activity_is_finite_without_solvents() -> None:
    model = SolventActivity(nrtl_from_database(["ethanol", "water"]), (1, 3))
    gas = jnp.array([0.5, 0.0, 0.5, 0.0])
    assert np.all(np.isfinite(model.ln_gamma(gas, 330.0)))
    assert np.all(np.isfinite(jax.jacfwd(lambda x: model.ln_gamma(x, 330.0))(gas)))


def test_package_gives_solubility_and_heat_of_solution() -> None:
    names = ("carbon dioxide", "water")
    arrays = component_arrays(names)
    package = gamma_phi_package(
        SolventActivity(nrtl(jnp.zeros((1, 1)), jnp.zeros((1, 1)), jnp.zeros((1, 1))), (1,)),
        arrays["tc"],
        arrays["pc"],
        arrays["omega"],
        ideal.ideal_gas_coeffs([get(name) for name in names]),
        vapor_pressure=henry_references(names, ["carbon dioxide"]),
    )
    # Sander's compilation: about 0.034 mol/(kg bar) at 298.15 K.
    flash = package.flash_pt(298.15, 1e5, jnp.array([0.5, 0.5]))
    molality = flash.x[0] / (flash.x[1] * 0.018015)
    assert float(molality / flash.y[0]) == pytest.approx(0.034, rel=0.02)

    def solution(x: jax.Array) -> jax.Array:
        return package.enthalpy(298.15, 1e5, jnp.stack([x, 1.0 - x]), phase="liquid")

    partial = solution(jnp.asarray(0.0)) + jax.grad(solution)(0.0)
    gas = package.enthalpy(298.15, 1e5, jnp.array([1.0, 0.0]), phase="vapor")
    # Calorimetry gives -19.4 to -20.3 kJ/mol for carbon dioxide.
    assert float(partial - gas) / 1e3 == pytest.approx(-19.7, abs=1.0)
