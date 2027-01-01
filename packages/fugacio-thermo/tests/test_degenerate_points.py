"""Derivatives where a formula degenerates: absent components, critical points, range ends."""

import subprocess
import sys

import jax
import jax.numpy as jnp
import pytest

from fugacio.thermo import (
    PR,
    SRK,
    ambrose_walton,
    component_arrays,
    get,
    ideal_gas_coeffs,
    liquid_heat_capacity,
    liquid_stability,
    nrtl,
    pitzer_hvap,
    psat_eos,
    psat_eos_with_info,
    rachford_rice,
    rackett_volume,
    reference_fluid,
    sato_riedel_thermal_conductivity,
    water_thermal_conductivity,
    water_viscosity,
    watson_hvap,
    winterfeld_scriven_davis,
)
from fugacio.thermo._property_data import CP_LIQUID_DIPPR100
from fugacio.thermo.eos import RK, VDW
from fugacio.thermo.helmholtz import props
from fugacio.thermo.kinetics import PowerLaw
from fugacio.thermo.package import cubic_package


def both_modes(f, x):
    """The derivative, which must be the same in forward and in reverse mode."""
    forward, reverse = jax.jacfwd(f)(x), jax.jacrev(f)(x)
    assert jnp.allclose(forward, reverse, rtol=1e-6, atol=1e-12, equal_nan=False)
    return forward


@pytest.mark.parametrize("eos", [PR, SRK, RK, VDW], ids=lambda e: e.name)
def test_saturation_pressures_reach_the_critical_point(eos) -> None:
    c = component_arrays(["methane", "propane", "water", "n-octadecane"])
    distance = jnp.logspace(-10, -0.5, 60)

    @jax.jit
    @jax.vmap
    def solve(tc, pc, omega):
        def one(d):
            t = (1.0 - d) * tc
            solved = psat_eos_with_info(eos, t, tc, pc, omega)
            slope = jax.grad(lambda t: psat_eos(eos, t, tc, pc, omega))(t)
            return solved.report.converged, solved.report.iterations, solved.value / pc, slope

        return jax.vmap(one)(distance)

    converged, iterations, reduced, slope = solve(c["tc"], c["pc"], c["omega"])
    assert bool(jnp.all(converged)) and int(jnp.max(iterations)) <= 15
    assert bool(jnp.all((jnp.diff(reduced, axis=1) < 0.0) & (reduced[:, 1:] < 1.0)))
    assert bool(jnp.all(jnp.isfinite(slope) & (slope > 0.0)))
    # The slope of the curve that starts at Pc.
    near = (1.0 - reduced[:, 20]) / distance[20]
    assert jnp.allclose(slope[:, 0] * c["tc"] / c["pc"], near, rtol=1e-3)


@pytest.mark.parametrize(
    "correlation",
    [
        lambda t: watson_hvap(3e4, 300.0, t, 500.0),
        lambda t: pitzer_hvap(t, 500.0, 0.3),
        lambda t: rackett_volume(t, 500.0, 3e6, 0.26),
        lambda t: sato_riedel_thermal_conductivity(t, 500.0, 340.0, 86.0),
    ],
    ids=["watson", "pitzer", "rackett", "sato-riedel"],
)
def test_correlations_are_flat_above_the_critical_temperature(correlation) -> None:
    step = 1e-3
    below = (correlation(400.0 + step) - correlation(400.0 - step)) / (2.0 * step)
    assert float(both_modes(correlation, 400.0)) == pytest.approx(float(below), rel=1e-6)
    for t in (500.0, 500.1, 700.0):
        assert float(both_modes(correlation, t)) == 0.0


def test_surface_tension_of_a_mixture_with_a_supercritical_component() -> None:
    x, volume = jnp.array([0.3, 0.7]), jnp.array([9e-5, 1.3e-4])

    def tension(sigma):
        return winterfeld_scriven_davis(x, sigma, volume)

    slope = both_modes(tension, jnp.array([0.0, 0.02]))
    share = 0.7 * 1.3e-4 / (0.3 * 9e-5 + 0.7 * 1.3e-4)
    assert float(slope[1]) == pytest.approx(share**2, rel=1e-12)


def test_vapor_pressure_curve_has_one_slope_at_the_critical_temperature() -> None:
    curve = ambrose_walton(*(component_arrays(["ethanol"])[k] for k in ("tc", "pc", "omega")))
    tc = float(curve.tc[0])
    slope = [
        float(both_modes(lambda t: curve.ln_pressure(t)[0], t)) for t in (tc - 1e-6, tc, tc + 1e-6)
    ]
    assert slope == pytest.approx([slope[0]] * 3, rel=1e-4)


def test_a_correlation_has_the_inner_slope_at_the_end_of_its_range() -> None:
    *_, low, high = CP_LIQUID_DIPPR100["water"]
    for end, inside in ((low, low + 1e-3), (high, high - 1e-3)):

        def cp(t):
            return liquid_heat_capacity(["water"], t)[0]

        secant = float((cp(inside) - cp(end)) / (inside - end))
        assert float(both_modes(cp, end)) == pytest.approx(secant, rel=1e-3)


@pytest.mark.parametrize("name", ["water", "carbon dioxide"])
def test_reference_properties_have_an_ideal_gas_limit(name: str) -> None:
    fluid, t = reference_fluid(name), 400.0
    virial = float(props.second_virial(fluid, t))
    assert float(props.compressibility_factor(fluid, 0.0, t)) == 1.0
    slope = both_modes(lambda rho: props.compressibility_factor(fluid, rho, t), 0.0)
    assert float(slope) == pytest.approx(virial, rel=1e-12)
    for function in (
        props.pressure,
        props.enthalpy,
        props.internal_energy,
        props.isobaric_heat_capacity,
        props.isochoric_heat_capacity,
        props.speed_of_sound,
        props.joule_thomson,
    ):

        def value(rho, function=function):
            return function(fluid, rho, t)

        secant = (-3.0 * value(0.0) + 4.0 * value(0.01) - value(0.02)) / 0.02
        assert float(both_modes(value, 0.0)) == pytest.approx(float(secant), rel=1e-4)


def test_transport_properties_of_dilute_steam_are_differentiable() -> None:
    for function in (water_viscosity, water_thermal_conductivity):

        def value(rho, function=function):
            return function(400.0, rho)

        secant = (value(0.02) - value(0.0)) / 0.02
        assert float(both_modes(value, 0.0)) == pytest.approx(float(secant), rel=1e-3)


def test_a_reference_fluid_can_be_built_first_inside_a_trace() -> None:
    # The cache used to keep a tracer, which broke every later call in the process.
    code = """
import jax
from fugacio.thermo import water_viscosity
first = jax.jit(lambda t: water_viscosity(t, 100.0))(400.0)
assert float(first) == float(jax.jit(lambda t: water_viscosity(t, 100.0) + 0.0)(400.0))
assert jax.grad(lambda t: water_viscosity(t, 100.0))(400.0) > 0.0
"""
    subprocess.run([sys.executable, "-c", code], check=True, capture_output=True)


def test_vapor_fraction_of_a_phase_identical_to_the_feed_has_no_slope() -> None:
    z = jnp.array([0.3, 0.7])
    assert float(jnp.max(jnp.abs(both_modes(lambda z: rachford_rice(z, jnp.ones(2)), z)))) == 0.0


GAP = nrtl(
    jnp.zeros((2, 2)),
    jnp.array([[0.0, 1200.0], [1300.0, 0.0]]),
    jnp.array([[0.0, 0.2], [0.2, 0.0]]),
)


def _secants(f, x, step=1e-5):
    """Second-order differences that step up only, since a mole fraction can be zero."""
    unit = step * jnp.eye(x.size)
    return jnp.array([(-3.0 * f(x) + 4.0 * f(x + e) - f(x + 2.0 * e)) / (2.0 * step) for e in unit])


def test_stability_distance_of_a_liquid_is_differentiable() -> None:
    def distance(v):
        return liquid_stability(GAP, 298.15, v / jnp.sum(v)).tpd

    x = jnp.array([0.5, 0.5])
    assert float(distance(x)) < -0.1
    slope = both_modes(distance, x)
    assert jnp.allclose(slope, _secants(distance, x), rtol=1e-5)
    assert float(jnp.max(jnp.abs(slope))) > 1.0


@pytest.mark.parametrize("absent", [0, 1, 2])
def test_stability_distance_is_differentiable_with_an_absent_component(absent: int) -> None:
    names = ["methanol", "water", "n-hexane"]
    c = component_arrays(names)
    pkg = cubic_package(c["tc"], c["pc"], c["omega"], ideal_gas_coeffs([get(n) for n in names]))

    def distance(v):
        return pkg.stability(320.0, 1e5, v / jnp.sum(v)).tpd

    x = jnp.array([0.3, 0.3, 0.4]).at[absent].set(0.0)
    assert jnp.allclose(both_modes(distance, x), _secants(distance, x), rtol=1e-3, atol=1e-6)


def test_a_first_order_rate_responds_to_an_absent_reactant() -> None:
    law = PowerLaw(jnp.array(2.0), jnp.array(0.0), jnp.array([1.0, 2.0, 0.0]))
    slope = both_modes(lambda c: law.rate(400.0, c), jnp.array([0.0, 3.0, 1.0]))
    assert jnp.allclose(slope, jnp.array([18.0, 0.0, 0.0]))
    slope = both_modes(lambda c: law.rate(400.0, c), jnp.array([3.0, 0.0, 1.0]))
    assert jnp.allclose(slope, 0.0)
