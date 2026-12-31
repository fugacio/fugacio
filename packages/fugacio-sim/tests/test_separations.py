"""Decanter and three-phase flash: phase equilibrium, balances, and the failure contract."""

import warnings

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from fugacio.sim import (
    Stream,
    decanter,
    decanter_with_info,
    enthalpy_flow,
    flash_drum,
    flash_drum_with_info,
    heater,
    package_for,
    three_phase_flash,
    three_phase_flash_with_info,
)
from fugacio.sim.separations import _decanter_kernel
from fugacio.thermo.acceptance import PhysicalAcceptanceWarning
from fugacio.thermo.diagnostics import ConvergenceError, SolveStatus

COMPONENTS = ("water", "benzene", "ethanol")
PACKAGE = package_for(COMPONENTS, "unifac")
SIZE = 60


def _ln_fugacity(stream: Stream, phase: str) -> jax.Array:
    x = stream.n / jnp.sum(stream.n)
    return jnp.log(x) + PACKAGE.ln_phi(stream.t, stream.p, x, phase=phase)


def _feeds(seed: int) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    n = rng.uniform(0.1, 1.0, (SIZE, 3)) * 10.0 ** rng.uniform(-2, 3, (SIZE, 1))
    n[:, 2] *= 0.2
    return n, rng.uniform(300.0, 345.0, SIZE)


def test_decanter_liquids_are_in_equilibrium_for_any_feed() -> None:
    n, t = _feeds(0)

    @jax.jit
    @jax.vmap
    def split(n: jax.Array, t: jax.Array) -> tuple[jax.Array, ...]:
        feed = Stream(n, t, jnp.asarray(5e5), COMPONENTS)
        res = decanter_with_info(feed, model=PACKAGE)
        a, b = res.outlets
        gap = _ln_fugacity(a, "liquid") - _ln_fugacity(b, "liquid")
        both = (a.total > 0.0) & (b.total > 0.0)
        return res.report.converged, both, gap, a.n + b.n, a.z[0] - b.z[0]

    ok, both, gap, total, order = (np.asarray(v) for v in split(n, t))
    assert np.all(ok) and np.sum(both) > SIZE // 2
    assert np.max(np.abs(gap[both])) < 1e-9
    assert np.allclose(total, n, rtol=1e-14, atol=0.0)
    assert np.all(order[both] > 0.0)


def test_three_phase_flash_recovers_known_phase_amounts() -> None:
    """Mix equilibrium phases in known amounts, and check that the flash separates them."""
    n, t = _feeds(1)
    amounts = np.random.default_rng(2).uniform(0.1, 1.0, (SIZE, 3))

    @jax.jit
    @jax.vmap
    def recover(n: jax.Array, t: jax.Array, amounts: jax.Array) -> tuple[jax.Array, ...]:
        split = decanter_with_info(Stream(n, t, jnp.asarray(5e5), COMPONENTS), model=PACKAGE)
        a, b = split.outlets
        p, y = PACKAGE.bubble_pressure(t, a.z)
        mixed = amounts @ jnp.stack((y, a.z, b.z))
        res = three_phase_flash_with_info(Stream(mixed, t, p, COMPONENTS), t, p, model=PACKAGE)
        found = jnp.array([s.total for s in res.outlets])
        return b.total > 0.0, res.report.converged, found, sum(s.n for s in res.outlets) - mixed

    two, ok, found, lost = (np.asarray(v) for v in recover(n, t, amounts))
    assert np.sum(two) > SIZE // 2
    assert np.all(ok[two])
    assert np.allclose(found[two], amounts[two], rtol=1e-6)
    assert np.max(np.abs(lost[two])) < 1e-9


def test_separator_duties_close_the_energy_balance() -> None:
    feed = Stream(jnp.array([5.0, 5.0, 0.2]), jnp.asarray(300.0), jnp.asarray(5e5), COMPONENTS)
    warm = decanter_with_info(feed, model=PACKAGE, t=320.0)
    out = sum(float(enthalpy_flow(s, model=PACKAGE)) for s in warm.outlets)
    assert float(warm.duty) == pytest.approx(out - float(enthalpy_flow(feed, model=PACKAGE)))
    assert float(warm.duty) > 0.0


GAS = ("methane", "ethane", "propane", "n-butane", "carbon dioxide", "water")
WET_GAS = Stream.from_fractions(
    GAS, jnp.array([0.85, 0.07, 0.04, 0.02, 0.015, 0.005]), flow=100.0, t=313.15, p=70e5
)


@pytest.mark.parametrize("method", ["pr", "srk"])
def test_three_phase_flash_of_wet_gas_with_an_equation_of_state(method: str) -> None:
    package = package_for(GAS, method)
    drum = three_phase_flash_with_info(WET_GAS, 258.0, 69e5, model=package)
    products = drum.vapor, drum.liquid_i, drum.liquid_ii
    np.testing.assert_allclose(sum(s.n for s in products), WET_GAS.n, atol=1e-8)
    condensate, aqueous = drum.liquid_i, drum.liquid_ii
    assert float(aqueous.z[-1]) > 0.999 and float(condensate.z[-1]) < 0.01
    # Each component has one fugacity, and no fourth phase would form.
    fugacity = [
        jnp.log(s.z) + package.ln_phi(258.0, 69e5, s.z, phase=phase)
        for s, phase in zip(products, ("vapor", "liquid", "liquid"), strict=True)
    ]
    np.testing.assert_allclose(fugacity[1], fugacity[0], atol=1e-9)
    np.testing.assert_allclose(fugacity[2], fugacity[0], atol=1e-9)
    assert all(bool(package.stability(258.0, 69e5, s.z).stable) for s in products)


def test_three_phase_flash_of_wet_gas_is_differentiable() -> None:
    def condensate(t: jax.Array) -> jax.Array:
        return three_phase_flash(WET_GAS, t, 69e5)[1].total

    slope = (condensate(258.001) - condensate(257.999)) / 0.002
    assert float(jax.grad(condensate)(258.0)) == pytest.approx(float(slope), rel=1e-6)


@pytest.mark.parametrize(
    "names, method, z, t, p, vapor",
    [
        ("water acetone toluene", "unifac", [0.4654, 0.0377, 0.4969], 327.3, 65840.0, 0.6234),
        ("water ethyl-acetate ethanol", "unifac", [0.3456, 0.5634, 0.091], 317.9, 35591.0, 0.8676),
        ("propane n-hexane water", "pr", [0.7286, 0.135, 0.1364], 332.25, 1038107.0, 0.8801),
    ],
)
def test_a_flash_pairs_the_vapor_with_the_best_liquid(names, method, z, t, p, vapor) -> None:
    """The other liquid also beats one phase. The amounts are the best of 13 starts."""
    components = tuple(name.replace("ethyl-", "ethyl ") for name in names.split())
    flash = package_for(components, method).flash_pt(t, p, jnp.array(z) / sum(z))
    assert float(flash.beta) == pytest.approx(vapor, abs=1e-4)


def test_flash_drum_points_a_wet_gas_to_the_drum_that_works() -> None:
    with pytest.warns(PhysicalAcceptanceWarning, match="three_phase_flash, or decanter if"):
        flash_drum(WET_GAS, 258.0, 69e5)
    # Warmer, no condensate forms, and one liquid is enough.
    with pytest.raises(ConvergenceError, match="flash_drum"):
        three_phase_flash(WET_GAS, 273.15, 69e5)
    assert float(flash_drum(WET_GAS, 273.15, 69e5)[1].z[-1]) > 0.999


def test_decanter_drains_water_from_oil_with_an_equation_of_state() -> None:
    names = ("n-hexane", "n-octane", "water")
    feed = Stream.from_fractions(names, jnp.array([0.4, 0.4, 0.2]), flow=10.0, t=310.0, p=10e5)
    oil, water = decanter(feed)
    np.testing.assert_allclose(oil.n + water.n, feed.n, atol=1e-9)
    assert float(water.z[-1]) > 0.9999 and float(oil.z[-1]) < 0.05
    package = package_for(names)
    ends = [
        jnp.log(s.z[-1]) + package.ln_phi(310.0, 10e5, s.z, phase="liquid")[-1]
        for s in (oil, water)
    ]
    assert float(ends[0]) == pytest.approx(float(ends[1]), abs=1e-9)


def test_decanter_keeps_the_digits_of_a_trace() -> None:
    """Hexane is one part in a trillion of the water, by this equation of state."""
    pair = ("water", "n-hexane")
    pkg = package_for(pair)
    feed = Stream.from_fractions(pair, jnp.array([0.81, 0.19]), 10.0, 299.05, 5e5)
    water, oil = decanter(feed, model=pkg)
    fugacity = [
        pkg.ln_phi(feed.t, feed.p, s.z, phase="liquid") + jnp.log(s.z) for s in (water, oil)
    ]
    np.testing.assert_allclose(fugacity[0], fugacity[1], atol=1e-9)
    np.testing.assert_allclose(water.n + oil.n, feed.n, rtol=1e-15)


def test_decanter_works_beside_the_plait_point() -> None:
    names = ("water", "acetone", "toluene")
    z = jnp.array([0.1737, 0.7259, 0.1004])
    feed = Stream.from_fractions(names, z, 10.0, 321.66, 5e5)
    solved = decanter_with_info(feed, model="unifac")
    assert bool(solved.report.converged)
    assert float(solved.report.iterations) < 100
    assert float(jnp.abs(solved.liquid_i.z - solved.liquid_ii.z).max()) < 0.2


def test_separators_reject_a_package_for_other_components() -> None:
    feed = Stream(jnp.ones(3), jnp.asarray(320.0), jnp.asarray(1e5), COMPONENTS)
    for call in (
        lambda **kw: decanter(feed, **kw),
        lambda **kw: three_phase_flash(feed, 320.0, 1e5, **kw),
    ):
        with pytest.raises(ValueError, match="component"):
            call(model=package_for(("water", "benzene"), "unifac"))


def test_separators_follow_the_failure_contract() -> None:
    feed = Stream(jnp.array([5.0, 5.0, 0.2]), jnp.asarray(300.0), jnp.asarray(5e5), COMPONENTS)
    with pytest.raises(ValueError, match="pressure"):
        three_phase_flash(feed, 320.0, 6e5, model=PACKAGE)
    with pytest.raises(ConvergenceError, match="decanter"):
        three_phase_flash(feed, 300.0, 5e5, model=PACKAGE)
    tried = three_phase_flash_with_info(feed, 300.0, 5e5, model=PACKAGE)
    assert int(tried.report.status) == int(SolveStatus.INFEASIBLE)
    drum = flash_drum_with_info(feed, -5.0, 5e5, model=PACKAGE)
    settled = decanter_with_info(feed, model=PACKAGE, t=-5.0)
    assert not drum.report.converged and not settled.report.converged
    assert bool(jnp.isnan(drum.vapor.total))
    with pytest.raises(ValueError, match="pressure"):
        flash_drum_with_info(feed, 320.0, 6e5, model=PACKAGE)
    compiled = jax.jit(lambda t: three_phase_flash(feed, t, 5e5, model=PACKAGE))
    assert all(bool(jnp.all(jnp.isnan(s.n))) for s in compiled(300.0))
    with pytest.raises(ConvergenceError):
        decanter(feed, model=PACKAGE, t=-5.0)
    empty = decanter(Stream(jnp.zeros(3), feed.t, feed.p, COMPONENTS), model=PACKAGE)
    assert [float(s.total) for s in empty] == [0.0, 0.0]


def test_decanter_warns_when_its_products_would_boil() -> None:
    feed = Stream(jnp.array([5.0, 5.0, 0.2]), jnp.asarray(360.0), jnp.asarray(1e5), COMPONENTS)
    with pytest.warns(PhysicalAcceptanceWarning, match="boil"):
        decanter(feed, model=PACKAGE)


def test_decanter_compiles_once_for_its_numbers() -> None:
    feed = Stream(jnp.array([5.0, 5.0, 0.2]), jnp.asarray(300.0), jnp.asarray(5e5), COMPONENTS)
    decanter(feed, model=PACKAGE, t=310.0)
    size = _decanter_kernel._cache_size()
    decanter(Stream(2.0 * feed.n, feed.t, feed.p, COMPONENTS), model=PACKAGE, t=315)
    assert _decanter_kernel._cache_size() == size


def test_decanter_differentiates_outside_jit() -> None:
    feed = Stream(jnp.array([5.0, 5.0, 0.2]), jnp.asarray(300.0), jnp.asarray(5e5), COMPONENTS)

    def dissolved(t: float | jax.Array) -> jax.Array:
        return decanter(feed, model=PACKAGE, t=t)[0].n[1]

    slope = (dissolved(310.01) - dissolved(309.99)) / 0.02
    assert float(jax.grad(dissolved)(310.0)) == pytest.approx(float(slope), rel=1e-5)


def test_splits_work_without_an_ideal_gas_heat_capacity() -> None:
    names = ("water", "acetone", "mibk")
    package = package_for(names, "unifac")
    assert "No ideal-gas heat capacity for mibk" in package.evidence.assumptions[0]
    feed = Stream(jnp.array([0.5, 0.1, 0.4]), jnp.asarray(298.15), jnp.asarray(1e5), names)
    aqueous, organic = decanter(feed, model=package)
    assert float(aqueous.z[0]) > 0.95
    assert float(organic.z[2]) > 0.6
    vapor, liquid = flash_drum(feed, 365.0, 1e5)
    assert float(vapor.total) > 0.0 and float(liquid.total) > 0.0
    for model in (package, None):
        with pytest.raises(ValueError, match=r"needs an enthalpy or entropy.*mibk"):
            heater(feed, t_out=320.0, model=model)


def test_a_decanter_says_when_it_needs_another_phase() -> None:
    # One of the two liquids, mostly propane, would boil here.
    names = ("propane", "n-hexane", "water")
    z = jnp.array([0.20977204633893887, 0.12712548688830053, 0.6631024667727606])
    feed = Stream.from_fractions(names, z, 1.0, 403.5487503342599, 3.1798849242552356e6)
    with pytest.raises(ConvergenceError, match="three_phase_flash"):
        decanter(feed)


@pytest.mark.parametrize("t", [345.0, 400.0, 450.0])
@pytest.mark.parametrize("model", ["pr", "unifac"])
def test_decanter_warns_far_above_the_boiling_point_too(t: float, model: str) -> None:
    # Each whole product would boil away, which a stability test of its vapor can't tell.
    feed = Stream.from_fractions(("water", "benzene"), jnp.array([0.5, 0.5]), 10.0, 300.0, 1.013e5)
    with pytest.warns(PhysicalAcceptanceWarning, match="boil"):
        decanter(feed, t=t, model=model)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        decanter(feed, t=320.0, model=model)


def test_a_three_phase_flash_of_nothing_has_regular_derivatives() -> None:
    names = ("water", "ethanol", "1-butanol")
    package = package_for(names, "unifac")
    empty = Stream(jnp.zeros(3), jnp.asarray(300.0), jnp.asarray(3e5), names)

    def totals(t: jax.Array) -> jax.Array:
        return jnp.stack([s.total for s in three_phase_flash(empty, t, 1e5, model=package)])

    assert jnp.array_equal(jax.jacrev(totals)(365.1), jnp.zeros(3))
    assert jnp.array_equal(jax.jacfwd(totals)(365.1), jnp.zeros(3))
