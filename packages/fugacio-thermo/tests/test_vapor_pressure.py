"""Pure vapor pressures, and the measured mixture data they let a model reproduce."""

import warnings

import jax
import jax.numpy as jnp
import pytest

from fugacio.thermo import component_arrays, gamma_phi_package, get, ideal_gas_coeffs
from fugacio.thermo.components import DATABASE
from fugacio.thermo.constants import ATM
from fugacio.thermo.data import nrtl_from_database, uniquac_from_database
from fugacio.thermo.gammaphi import bubble_pressure_gamma, gamma_phi_k_values
from fugacio.thermo.implicit import bracketed_root
from fugacio.thermo.package import GammaPhiPackage
from fugacio.thermo.regression import bubble_pressure_residuals
from fugacio.thermo.vapor_pressure import ambrose_walton, vapor_pressures_for
from fugacio.thermo.vlle import heterogeneous_azeotrope

NAMES = tuple(DATABASE)
ALL = vapor_pressures_for(NAMES)
MODELS = {"nrtl": nrtl_from_database, "uniquac": uniquac_from_database}


def _package(names: tuple[str, ...], method: str = "nrtl", **options) -> GammaPhiPackage:
    a = component_arrays(list(names))
    return gamma_phi_package(
        MODELS[method](list(names)),
        a["tc"],
        a["pc"],
        a["omega"],
        ideal_gas_coeffs([get(n) for n in names]),
        vapor_pressure=vapor_pressures_for(names),
        **options,
    )


def test_every_component_boils_at_its_normal_boiling_point() -> None:
    # Handbook boiling points of the same compound differ by up to 2 K, or 8% in pressure.
    # A component that sublimes at 1 atm has none to compare with.
    for i, name in enumerate(NAMES):
        component = get(name)
        if component.tb is None or component.tb >= component.tc:
            continue
        if component.tb < float(ALL.t_min[i]):
            continue
        ratio = float(ALL.pressure(component.tb)[i]) / ATM
        assert ratio == pytest.approx(1.0, abs=0.1), name


def test_every_curve_ends_at_its_critical_point() -> None:
    at_critical = jnp.diagonal(jax.vmap(ALL.pressure)(ALL.tc))
    assert jnp.allclose(at_critical, ALL.pc, rtol=1e-10)


def test_every_curve_is_smooth_and_increasing_far_outside_its_range() -> None:
    t = jnp.geomspace(20.0, 3000.0, 600)
    slope = jax.vmap(jax.jacfwd(ALL.ln_pressure))(t)
    assert bool(jnp.all(jnp.isfinite(slope)))
    assert bool(jnp.all(slope > 0.0))
    curvature = jax.vmap(jax.jacfwd(jax.jacfwd(ALL.ln_pressure)))(t)
    assert bool(jnp.all(jnp.isfinite(curvature)))


@pytest.mark.parametrize("end", ["t_min", "tc"])
def test_extrapolation_continues_the_value_and_the_slope(end: str) -> None:
    edge = getattr(ALL, end)
    value = jax.vmap(ALL.ln_pressure)
    slope = jax.vmap(jax.jacfwd(ALL.ln_pressure))
    below, above = edge * (1.0 - 1e-9), edge * (1.0 + 1e-9)
    assert jnp.allclose(jnp.diagonal(value(below)), jnp.diagonal(value(above)), rtol=0, atol=1e-6)
    assert jnp.allclose(jnp.diagonal(slope(below)), jnp.diagonal(slope(above)), rtol=1e-3)


@pytest.mark.parametrize("name", ["ethanol", "water", "n-hexane"])
def test_pressure_derivative_matches_a_difference(name: str) -> None:
    curve = vapor_pressures_for([name])
    exact = float(jax.jacfwd(curve.pressure)(330.0)[0])
    central = float((curve.pressure(330.01) - curve.pressure(329.99))[0]) / 0.02
    assert exact == pytest.approx(central, rel=1e-6)


def test_estimate_stays_close_to_the_data_for_a_normal_fluid() -> None:
    a = component_arrays(["benzene"])
    estimate = ambrose_walton(a["tc"], a["pc"], a["omega"]).pressure(330.0)
    measured = vapor_pressures_for(["benzene"]).pressure(330.0)
    assert float(estimate[0]) == pytest.approx(float(measured[0]), rel=0.02)


def test_sources_name_the_correlation_and_its_range() -> None:
    (source,) = vapor_pressures_for(["water"]).sources
    assert " K" in source
    assert "estimate" not in source


# The boiling point is fitted, so these check the slope. The vapor is ideal, which
# overstates the heat by its nonideality at 1 atm: 2% to 7%.
@pytest.mark.parametrize(
    ("name", "t", "measured"),
    [
        ("water", 298.15, 43.99e3),
        ("water", 373.15, 40.66e3),
        ("methanol", 337.7, 35.21e3),
        ("ethanol", 351.4, 38.56e3),
        ("acetone", 329.2, 29.10e3),
        ("benzene", 353.2, 30.72e3),
        ("toluene", 383.8, 33.18e3),
    ],
)
def test_heat_of_vaporization_follows_from_the_reference(
    name: str, t: float, measured: float
) -> None:
    # A pure component, held in a binary model at infinite purity.
    partner = "ethanol" if name == "water" else "water"
    if name in ("benzene", "toluene"):
        partner = "ethanol"
    pkg = _package((name, partner))
    x = jnp.array([1.0, 0.0])
    p = float(vapor_pressures_for([name]).pressure(t)[0])
    heat = float(pkg.enthalpy(t, p, x, phase="vapor") - pkg.enthalpy(t, p, x, phase="liquid"))
    assert 0.99 * measured < heat < 1.08 * measured


# Measured azeotropes at 1 atm: mole fraction of the first component, temperature (K).
AZEOTROPES = {
    ("ethanol", "water"): (0.894, 351.3),
    ("acetone", "methanol"): (0.80, 328.7),
    ("acetone", "chloroform"): (0.34, 337.6),
    ("ethanol", "benzene"): (0.448, 341.2),
}


def _azeotrope(pkg: GammaPhiPackage, lower: float, upper: float) -> tuple[float, float]:
    def enrichment(x1: jax.Array, _: None) -> jax.Array:
        return pkg.bubble_temperature(ATM, jnp.array([x1, 1.0 - x1])).composition[0] - x1

    x1 = bracketed_root(enrichment, None, jnp.asarray(lower), jnp.asarray(upper))
    return float(x1), float(pkg.bubble_temperature(ATM, jnp.array([x1, 1.0 - x1])).value)


@pytest.mark.parametrize("names", list(AZEOTROPES))
def test_azeotropes_match_measurements(names: tuple[str, str]) -> None:
    x_measured, t_measured = AZEOTROPES[names]
    x1, t = _azeotrope(_package(names), 0.02, 0.98)
    assert x1 == pytest.approx(x_measured, abs=0.015)
    assert t == pytest.approx(t_measured, abs=0.4)


def test_uniquac_finds_the_ethanol_water_azeotrope() -> None:
    x1, t = _azeotrope(_package(("ethanol", "water"), "uniquac"), 0.02, 0.98)
    assert x1 == pytest.approx(0.894, abs=0.025)
    assert t == pytest.approx(351.3, abs=0.3)


def test_butanol_water_azeotrope_lies_inside_the_miscibility_gap() -> None:
    # Two liquids boil at 365.9 K, under a vapor with 24.5% 1-butanol.
    x1, t = _azeotrope(_package(("1-butanol", "water")), 0.05, 0.9)
    assert x1 == pytest.approx(0.245, abs=0.03)
    assert t == pytest.approx(365.9, abs=0.5)


# Isobaric data at 1 atm: x1, y1, T (K).
MEASURED = {
    ("ethanol", "water"): [
        (0.0966, 0.4375, 359.85),
        (0.2377, 0.5445, 355.85),
        (0.5198, 0.6599, 352.85),
        (0.7472, 0.7815, 351.56),
    ],
    ("methanol", "water"): [
        (0.10, 0.418, 360.85),
        (0.30, 0.665, 351.15),
        (0.50, 0.779, 346.25),
        (0.70, 0.870, 342.45),
        (0.90, 0.958, 339.15),
    ],
}


@pytest.mark.parametrize("names", list(MEASURED))
def test_boiling_points_and_vapor_compositions_match_measurements(names) -> None:
    pkg = _package(names)
    for x1, y1, t in MEASURED[names]:
        solved = pkg.bubble_temperature(ATM, jnp.array([x1, 1.0 - x1]))
        assert float(solved.value) == pytest.approx(t, abs=0.7)
        assert float(solved.composition[0]) == pytest.approx(y1, abs=0.02)


def _estimating_calls():
    a = component_arrays(["ethanol", "water"])
    c = a["tc"], a["pc"], a["omega"]
    model, x = nrtl_from_database(["ethanol", "water"]), jnp.array([0.3, 0.7])
    gap = nrtl_from_database(["1-butanol", "water"])
    b = component_arrays(["1-butanol", "water"])
    return {
        "package": lambda **o: gamma_phi_package(model, *c, None, **o),
        "bubble": lambda **o: bubble_pressure_gamma(model, 350.0, x, *c, **o),
        "compiled": lambda **o: jax.jit(lambda t: bubble_pressure_gamma(model, t, x, *c, **o))(
            350.0
        ),
        "k values": lambda **o: gamma_phi_k_values(model, 350.0, ATM, x, x, *c, **o),
        "azeotrope": lambda **o: heterogeneous_azeotrope(
            gap, ATM, b["tc"], b["pc"], b["omega"], **o
        ),
        "residuals": lambda **o: bubble_pressure_residuals(
            lambda _: model, jnp.array([350.0]), x[None], jnp.array([7e4]), *c, **o
        )(jnp.zeros(1)),
    }


@pytest.mark.parametrize("name", list(_estimating_calls()))
def test_an_estimated_vapor_pressure_gives_one_warning_at_the_callers_line(name: str) -> None:
    call = _estimating_calls()[name]
    for _ in range(2):  # a compiled function has nothing left to trace the second time
        with pytest.warns(UserWarning, match="vapor pressures are estimates") as caught:
            call()
        assert [w.filename for w in caught] == [__file__]


def test_estimates_on_request_give_no_warning() -> None:
    a = component_arrays(["ethanol", "water"])
    curves = ambrose_walton(a["tc"], a["pc"], a["omega"])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        for name, call in _estimating_calls().items():
            if name != "azeotrope":
                call(vapor_pressure=curves)
