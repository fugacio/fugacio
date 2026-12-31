"""Gamma-phi VLE: Raoult limit, bubble/dew round trip, flash balance, gradients."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from fugacio.thermo import components as comp
from fugacio.thermo import gamma_phi_package, ideal_gas_coeffs
from fugacio.thermo import gammaphi as gp
from fugacio.thermo.activity.models import nrtl
from fugacio.thermo.constants import R
from fugacio.thermo.data import nrtl_from_database
from fugacio.thermo.eos import PR, RK, SRK, VDW, CubicEOS, alpha, b_pure, vapor_limit_pressure
from fugacio.thermo.vapor_pressure import vapor_pressures_for

ARR = comp.component_arrays(["ethanol", "water"])
CURVES = vapor_pressures_for(["ethanol", "water"])
ALPHA = jnp.array([[0.0, 0.3], [0.3, 0.0]])


def _ethanol_water() -> object:
    return nrtl(a=jnp.zeros((2, 2)), b=jnp.array([[0.0, 670.0], [310.0, 0.0]]), alpha=ALPHA)


def _ideal() -> object:
    return nrtl(a=jnp.zeros((2, 2)), b=jnp.zeros((2, 2)), alpha=ALPHA)


def test_ideal_activity_recovers_raoult() -> None:
    x = jnp.array([0.4, 0.6])
    t = 350.0
    p, y = gp.bubble_pressure_gamma(
        _ideal(), t, x, ARR["tc"], ARR["pc"], ARR["omega"], vapor_pressure=CURVES
    )
    p_raoult = float(jnp.sum(x * CURVES.pressure(t)))
    assert float(p) == pytest.approx(p_raoult, rel=1e-9)
    assert float(jnp.sum(y)) == pytest.approx(1.0, abs=1e-9)


def test_bubble_dew_round_trip() -> None:
    m = _ethanol_water()
    x = jnp.array([0.3, 0.7])
    t = 350.0
    p_bub, y = gp.bubble_pressure_gamma(
        m, t, x, ARR["tc"], ARR["pc"], ARR["omega"], vapor_pressure=CURVES
    )
    _, x_back = gp.dew_pressure_gamma(
        m, t, y, ARR["tc"], ARR["pc"], ARR["omega"], vapor_pressure=CURVES
    )
    assert float(jnp.max(jnp.abs(x_back - x))) < 1e-3
    assert float(p_bub) > 0.0


def test_flash_material_balance() -> None:
    m = _ethanol_water()
    z = jnp.array([0.5, 0.5])
    t = 351.0
    p_bub, _ = gp.bubble_pressure_gamma(
        m, t, z, ARR["tc"], ARR["pc"], ARR["omega"], vapor_pressure=CURVES
    )
    p_dew, _ = gp.dew_pressure_gamma(
        m, t, z, ARR["tc"], ARR["pc"], ARR["omega"], vapor_pressure=CURVES
    )
    p = 0.5 * (float(p_bub) + float(p_dew))
    r = gp.flash_pt_gamma(m, t, p, z, ARR["tc"], ARR["pc"], ARR["omega"], vapor_pressure=CURVES)
    assert 0.0 < float(r.beta) < 1.0
    balance = (1.0 - r.beta) * r.x + r.beta * r.y - z
    assert float(jnp.max(jnp.abs(balance))) < 1e-4


def test_ethanol_water_shows_azeotrope_enrichment() -> None:
    # Below the azeotrope the vapour is ethanol-enriched relative to the liquid.
    m = _ethanol_water()
    x = jnp.array([0.1, 0.9])
    _, y = gp.bubble_pressure_gamma(
        m, 350.0, x, ARR["tc"], ARR["pc"], ARR["omega"], vapor_pressure=CURVES
    )
    assert float(y[0]) > float(x[0])


def test_bubble_pressure_gradient_matches_fd() -> None:
    m = _ethanol_water()
    x = jnp.array([0.3, 0.7])

    def p_of_t(t: float) -> jax.Array:
        return gp.bubble_pressure_gamma(
            m, t, x, ARR["tc"], ARR["pc"], ARR["omega"], vapor_pressure=CURVES
        )[0]

    ad = float(jax.grad(p_of_t)(350.0))
    fd = float((p_of_t(350.5) - p_of_t(349.5)) / 1.0)
    assert ad == pytest.approx(fd, rel=5e-3)


def test_bubble_pressure_gradient_wrt_parameters() -> None:
    x = jnp.array([0.3, 0.7])

    def p_of_b12(b12: float) -> jax.Array:
        m = nrtl(a=jnp.zeros((2, 2)), b=jnp.array([[0.0, b12], [310.0, 0.0]]), alpha=ALPHA)
        return gp.bubble_pressure_gamma(
            m, 350.0, x, ARR["tc"], ARR["pc"], ARR["omega"], vapor_pressure=CURVES
        )[0]

    ad = float(jax.grad(p_of_b12)(670.0))
    fd = float((p_of_b12(671.0) - p_of_b12(669.0)) / 2.0)
    assert ad == pytest.approx(fd, rel=5e-3)


@pytest.mark.parametrize("eos", [PR, SRK, RK, VDW], ids=lambda eos: eos.name)
@pytest.mark.parametrize("t", [300.0, 450.0, 600.0])
def test_vapor_limit_is_just_below_the_maximum_of_the_isotherm(eos: CubicEOS, t: float) -> None:
    tc, pc, omega = (ARR[key][1:] for key in ("tc", "pc", "omega"))
    one = jnp.ones(1)

    def limit(t: float) -> jax.Array:
        return vapor_limit_pressure(eos, t, one, tc, pc, omega)

    b = float(b_pure(eos, tc, pc)[0])
    a = float(eos.omega_a * (R * tc[0]) ** 2 / pc[0] * alpha(eos, t, tc, omega)[0])
    v = b * np.geomspace(3.0, 5e4, 200_001)
    pressure = R * t / (v - b) - a / (v**2 + eos.u * b * v + eos.w * b**2)
    # Going down in volume, the first maximum is where the vapor ends.
    rising = np.flatnonzero(np.diff(pressure) > 0.0)
    top = pressure[rising[-1] + 1]
    assert 0.98 * top < float(limit(t)) < top
    step = 1e-3 * t
    slope = (limit(t + step) - limit(t - step)) / (2.0 * step)
    assert float(jax.grad(limit)(t)) == pytest.approx(float(slope), rel=1e-4)
    curvature = (jax.grad(limit)(t + step) - jax.grad(limit)(t - step)) / (2.0 * step)
    assert float(jax.grad(jax.grad(limit))(t)) == pytest.approx(float(curvature), rel=1e-3)
    assert limit(1.2 * float(tc[0])) == jnp.inf


@pytest.mark.parametrize("water", [0.5, 0.9, 1.0])
def test_a_compressed_liquid_does_not_flash_to_a_vapor_with_a_liquid_root(water: float) -> None:
    # Peng-Robinson has only a liquid root here. Taken for a vapor, it once beat the liquid.
    package = gamma_phi_package(
        _ethanol_water(),
        *(ARR[key] for key in ("tc", "pc", "omega")),
        ideal_gas_coeffs([comp.get(name) for name in ("ethanol", "water")]),
        vapor="eos",
        phi_saturation=True,
        poynting=True,
        vapor_pressure=CURVES,
    )
    z = jnp.array([1.0 - water, water])
    for t, p in ((280.0, 100e5), (300.0, 50e5), (350.0, 50e5), (450.0, 100e5)):
        flash = package.flash_pt(t, p, z)
        assert float(flash.beta) == pytest.approx(0.0, abs=1e-9)
        for prop in ("enthalpy", "entropy", "volume"):
            value = getattr(package, prop)
            assert value(t, p, z, phase="vapor") > value(t, p, z, phase="liquid")


def _on(names: list[str]) -> tuple[object, dict[str, object], dict[str, object]]:
    return (
        nrtl_from_database(names),
        comp.component_arrays(names),
        {"vapor_pressure": vapor_pressures_for(names)},
    )


def test_a_dew_point_over_partly_miscible_liquids_solves_every_equation() -> None:
    """Substitution alone stopped at 338.6991 K, with x1 = 0.643, and called it converged."""
    m, a, curves = _on(["water", "tetrahydrofuran"])
    constants = a["tc"], a["pc"], a["omega"]
    y = jnp.array([0.2436, 0.7564])

    def dew_t(p: jax.Array) -> gp.SaturationSolveResult:
        return gp.dew_temperature_gamma_with_info(m, p, y, *constants, **curves)

    solved = dew_t(101325.0)
    assert bool(solved.report.converged)
    t, x = solved.value
    assert float(t) == pytest.approx(338.8236, abs=1e-3)
    assert float(x[0]) == pytest.approx(0.91285, abs=1e-4)
    k = gp.gamma_phi_k_values(m, t, 101325.0, x, y, *constants, **curves)
    np.testing.assert_allclose(k * x, y, atol=1e-9)
    # The temperature and pressure solves agree, and so do their slopes.
    dew_p = gp.dew_pressure_gamma(m, t, y, *constants, **curves)
    assert float(dew_p.value) == pytest.approx(101325.0, rel=1e-9)
    slope = jax.grad(lambda p: dew_t(p).value.value)(101325.0)
    inverse = jax.grad(lambda q: gp.dew_pressure_gamma(m, q, y, *constants, **curves).value)(t)
    assert float(slope * inverse) == pytest.approx(1.0, rel=1e-6)


@pytest.mark.parametrize("names", [["water", "2-butanone"], ["methanol", "n-hexane"]])
def test_no_liquid_condenses_before_a_dew_point(names: list[str]) -> None:
    m, a, curves = _on(names)
    constants = a["tc"], a["pc"], a["omega"]
    grid = jnp.linspace(0.02, 0.98, 25)

    @jax.jit
    @jax.vmap
    def check(y1: jax.Array) -> tuple[jax.Array, jax.Array]:
        y = jnp.stack([y1, 1.0 - y1])
        solved = gp.dew_temperature_gamma_with_info(m, 101325.0, y, *constants, **curves)
        t = solved.value.value
        # The pressure that each liquid would need to condense from this vapor.
        first = jnp.linspace(1e-4, 1.0 - 1e-4, 999)
        x = jnp.stack([first, 1.0 - first], axis=1)
        fugacity = jax.vmap(lambda row: m.ln_gamma(row, t))(x) + jnp.log(
            curves["vapor_pressure"].pressure(t)
        )
        needed = jnp.sum(x * (jnp.log(x) + fugacity - jnp.log(y)), axis=1)
        return solved.report.converged, jnp.min(needed) - jnp.log(101325.0)

    converged, margin = check(grid)
    assert bool(jnp.all(converged))
    assert float(jnp.min(margin)) > -1e-9


def test_lists_of_constants_and_fractions_work() -> None:
    lists = [[float(v) for v in ARR[key]] for key in ("tc", "pc", "omega")]
    arrays = ARR["tc"], ARR["pc"], ARR["omega"]
    for function in (gp.bubble_pressure_gamma, gp.dew_pressure_gamma):
        listed = function(_ethanol_water(), 350.0, [0.3, 0.7], *lists, vapor_pressure=CURVES)
        plain = function(
            _ethanol_water(), 350.0, jnp.array([0.3, 0.7]), *arrays, vapor_pressure=CURVES
        )
        assert float(listed.value) == float(plain.value)
