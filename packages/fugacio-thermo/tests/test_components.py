"""Database self-consistency: every curated record must be internally coherent."""

import jax
import jax.numpy as jnp
import pytest

from fugacio.thermo import (
    Reaction,
    has_nrtl,
    kij_from_database,
    nrtl_from_database,
    saft_parameters_for,
    uniquac_from_database,
)
from fugacio.thermo import components as comp
from fugacio.thermo.constants import ATM, R
from fugacio.thermo.data import pr_kij
from fugacio.thermo.groupcontrib.dortmund import modified_unifac_activity
from fugacio.thermo.groupcontrib.unifac import unifac_activity
from fugacio.thermo.ideal import cp_ig, enthalpy_ig, entropy_ig, ideal_gas_coeffs

# Species for which "Antoine reproduces 1 atm at the normal boiling point" does not
# physically hold, so they are excluded from that consistency check:
#   * helium:      a quantum cryogen (Tb = 4.2 K); the Antoine fit cannot be trusted
#                  in that regime.
#   * acetylene:   its triple point (~1.27 atm) lies above 1 atm, so it sublimes and
#                  has no normal (1 atm) boiling point; the tabulated "Tb" is a
#                  sublimation temperature.
_ANTOINE_TB_EXCLUDE = {"helium", "acetylene"}
WITH_ANTOINE = [
    name
    for name, c in comp.DATABASE.items()
    if c.antoine is not None and c.tb is not None and name not in _ANTOINE_TB_EXCLUDE
]
WITH_CP = [name for name, c in comp.DATABASE.items() if c.cp_ig is not None]
WITH_VC_ZC = [name for name, c in comp.DATABASE.items() if c.vc is not None and c.zc is not None]


def test_database_non_empty() -> None:
    assert len(comp.DATABASE) >= 20


@pytest.mark.parametrize("name", WITH_ANTOINE)
def test_antoine_normal_boiling_point_is_one_atm(name: str) -> None:
    c = comp.get(name)
    a = c.antoine
    assert a is not None and c.tb is not None
    p_bar = 10.0 ** (a.a - a.b / (c.tb + a.c))
    assert p_bar * 1e5 == pytest.approx(ATM, rel=0.03)


@pytest.mark.parametrize("name", WITH_VC_ZC)
def test_critical_compressibility_consistency(name: str) -> None:
    c = comp.get(name)
    assert c.vc is not None and c.zc is not None
    zc_calc = c.pc * c.vc / (R * c.tc)
    assert zc_calc == pytest.approx(c.zc, abs=0.01)


@pytest.mark.parametrize("name", WITH_CP)
def test_ideal_gas_cp_is_physical(name: str) -> None:
    c = comp.get(name)
    cp = c.cp_ig
    assert cp is not None
    value = _cp(name, 298.15)
    # Cp must not dip below the monatomic ideal-gas floor (5/2 R; the fitted
    # polynomials for the noble gases sit exactly on it, so allow float wiggle)
    # and must stay sane: the database tops out near n-triacontane's 687 J/mol/K.
    assert 2.5 * R * (1.0 - 1e-6) <= value < 700.0


def test_all_components_have_positive_critical_constants() -> None:
    for c in comp.DATABASE.values():
        assert c.tc > 0.0 and c.pc > 0.0 and c.mw > 0.0


def _cp(name: str, t: float) -> float:
    return float(cp_ig(t, *ideal_gas_coeffs([comp.get(name)]))[0])


@pytest.mark.parametrize(
    ("name", "expected"),
    # J/(mol K) at 298.15 K: NIST-JANAF and the TRC Thermodynamic Tables.
    [
        ("nitrogen", 29.12),
        ("oxygen", 29.38),
        ("hydrogen", 28.84),
        ("carbon monoxide", 29.14),
        ("carbon dioxide", 37.13),
        ("water", 33.59),
        ("ammonia", 35.65),
        ("methane", 35.69),
        ("ethane", 52.50),
        ("propane", 73.60),
        ("ethylene", 42.90),
        ("methanol", 44.04),
        ("ethanol", 65.21),
        ("benzene", 82.44),
    ],
)
def test_ideal_gas_heat_capacity_at_298_k(name: str, expected: float) -> None:
    assert _cp(name, 298.15) == pytest.approx(expected, rel=0.005)


def test_vibrations_have_consistent_integrals_and_physical_limits() -> None:
    names = ["methane", "hydrogen", "r134a", "ethanol"]  # a polynomial among them
    coefficients = ideal_gas_coeffs([comp.get(n) for n in names])
    for t in (200.0, 298.15, 900.0):
        cp = cp_ig(t, *coefficients)
        slope = jax.jacfwd(lambda v: enthalpy_ig(v, *coefficients))(t)
        assert jnp.allclose(slope, cp, rtol=1e-12)
        slope = jax.jacfwd(lambda v: entropy_ig(v, 1e5, *coefficients))(t)
        assert jnp.allclose(slope * t, cp, rtol=1e-12)
    # Rigid rotors without vibration: 7/2 R for nitrogen and 4 R for methane.
    assert _cp("nitrogen", 20.0) / R == pytest.approx(3.5, abs=0.01)
    assert _cp("methane", 60.0) / R == pytest.approx(4.0, abs=0.02)
    assert _cp("n-octane", 3000.0) < 1.2 * _cp("n-octane", 1500.0)


@pytest.mark.parametrize(
    ("name", "t", "expected"),
    # Reference values (J/mol/K): TRC Thermodynamic Tables and NIST WebBook.
    [
        ("oxygen", 90.0, 29.1),  # an air separation plant; it used to give 7
        ("nitrogen", 80.0, 29.1),
        ("carbon dioxide", 200.0, 32.3),
        ("methane", 110.0, 33.3),
        ("ethanol", 298.15, 65.3),
        ("cis-2-butene", 298.15, 80.2),  # swapped with trans-2-butene in the source
        ("trans-2-butene", 298.15, 87.7),
        ("3-methylpentane", 298.15, 140.1),  # in calories in the source
        ("formic acid", 298.15, 45.7),
        ("water", 1000.0, 41.3),
    ],
)
def test_ideal_gas_heat_capacity_reference_values(name: str, t: float, expected: float) -> None:
    assert _cp(name, t) == pytest.approx(expected, rel=0.015)


@pytest.mark.parametrize(
    ("name", "expected"),
    # Ideal-gas enthalpy rise from 300 to 400 K (J/mol) from the reference equations
    # of state in CoolProp, which differ from the TRC tables by up to 0.7%.
    [
        ("methane", 3803.9),
        ("ethane", 5900.1),
        ("propane", 8365.8),
        ("n-hexane", 16335.0),
        ("ethylene", 4798.0),
        ("benzene", 9801.3),
        ("ethanol", 7334.9),
        ("water", 3389.5),
        ("hydrogen", 2906.4),
        ("carbon dioxide", 3935.6),
    ],
)
def test_ideal_gas_heating_duty_matches_reference_equations(name: str, expected: float) -> None:
    coefficients = ideal_gas_coeffs([comp.get(name)])
    rise = float((enthalpy_ig(400.0, *coefficients) - enthalpy_ig(300.0, *coefficients))[0])
    assert rise == pytest.approx(expected, rel=0.008)


def test_get_is_case_insensitive() -> None:
    assert comp.get("WATER").name == "water"
    assert comp.get("  Benzene ").name == "benzene"


def test_get_unknown_raises() -> None:
    with pytest.raises(KeyError):
        comp.get("unobtanium")


def test_component_arrays_shapes() -> None:
    arr = comp.component_arrays(["methane", "propane", "n-pentane"])
    assert arr["tc"].shape == (3,)
    assert jnp.all(arr["pc"] > 0.0)


@pytest.mark.parametrize(
    ("spelling", "name"),
    [("CO2", "carbon dioxide"), ("co2", "carbon dioxide"), ("H2O", "water"), ("NH3", "ammonia"),
     ("CH3OH", "methanol"), ("HF", "hydrogen fluoride"), ("Butane", "n-butane"),
     ("IPA", "2-propanol"), ("R-134a", "r134a"), ("methyl ethyl ketone", "2-butanone")],
)  # fmt: skip
def test_get_accepts_formulas_and_synonyms(spelling: str, name: str) -> None:
    assert comp.get(spelling).name == name


def test_every_name_finds_itself_and_every_synonym_a_component() -> None:
    assert all(comp.canonical_name(name) == name for name in comp.DATABASE)
    assert set(comp.SYNONYMS.values()) <= set(comp.DATABASE)
    assert not set(comp.SYNONYMS) & set(comp.DATABASE)


@pytest.mark.parametrize("formula", ["C2H6O", "C4H10", "C7H14O"])
def test_a_formula_with_isomers_is_refused(formula: str) -> None:
    # 2-heptanone is the only C7H14O in the database, but not the only one there is.
    with pytest.raises(KeyError, match="can mean several compounds"):
        comp.get(formula)


def test_an_unknown_name_gets_a_suggestion() -> None:
    with pytest.raises(KeyError, match="did you mean 'ethanol'"):
        comp.get("ethnol")


def test_parameter_tables_accept_every_spelling_of_a_component() -> None:
    # A spelling that a table doesn't know would silently give an ideal mixture.
    names, spelled = ["ethanol", "water"], ["Ethyl alcohol", "H2O"]
    for build in (nrtl_from_database, uniquac_from_database):
        assert jnp.array_equal(build(spelled).b, build(names).b)
        assert float(jnp.max(jnp.abs(build(names).b))) > 0.0
    assert has_nrtl(spelled)
    x = jnp.array([0.3, 0.7])
    for activity in (unifac_activity, modified_unifac_activity):
        assert jnp.array_equal(activity(spelled, x, 330.0), activity(names, x, 330.0))
    kij = kij_from_database(["CO2", "CH4"])
    assert float(kij[0, 1]) == pr_kij("carbon dioxide", "methane") != 0.0
    assert jnp.array_equal(
        saft_parameters_for(["CH3OH", "H2O"]).kij, saft_parameters_for(["methanol", "water"]).kij
    )
    parsed = Reaction.parse("N2 + 3 H2 = 2 NH3", ("nitrogen", "hydrogen", "ammonia"))
    assert parsed.nu.tolist() == [-1.0, -3.0, 2.0]


def test_every_n_alkane_has_a_heat_capacity_that_grows_by_the_same_step() -> None:
    names = {c.formula: name for name, c in comp.DATABASE.items() if name.startswith("n-")}
    cp = {n: _cp(names[f"C{n}H{2 * n + 2}"], 500.0) for n in (18, 19, 20, 22, 24, 28, 30)}
    step = cp[20] - cp[19]
    for n in (22, 24, 28, 30):
        # The two sources of these rows differ by 0.5%.
        assert cp[n] == pytest.approx(cp[20] + (n - 20) * step, rel=0.01)
    # The reference equation of n-docosane, as tabulated in ``thermo``, is an independent check.
    assert cp[22] == pytest.approx(R * 93.4, rel=0.02)
