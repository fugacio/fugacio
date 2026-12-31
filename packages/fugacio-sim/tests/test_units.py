"""Differentiable unit operations: stream pytree, flash drum, and mixer balances."""

import warnings

import jax
import jax.numpy as jnp
import pytest

from fugacio.sim import (
    Stream,
    UnlikelyStateWarning,
    adiabatic_flash,
    enthalpy_flow,
    flash_drum,
    heater,
    mix,
    package_for,
    pump,
)
from fugacio.thermo.acceptance import PhysicalAcceptanceWarning
from fugacio.thermo.diagnostics import ConvergenceError


def test_stream_total_and_fractions() -> None:
    s = Stream.from_fractions(("methane", "propane"), jnp.array([0.7, 0.3]), 10.0, 300.0, 5e5)
    assert float(s.total) == pytest.approx(10.0)
    assert float(s.z[0]) == pytest.approx(0.7)
    assert float(s.n[1]) == pytest.approx(3.0)


def test_stream_is_a_pytree() -> None:
    s = Stream.from_fractions(("methane", "propane"), jnp.array([0.7, 0.3]), 10.0, 300.0, 5e5)
    leaves, treedef = jax.tree_util.tree_flatten(s)
    rebuilt = jax.tree_util.tree_unflatten(treedef, [leaf * 2 for leaf in leaves])
    assert float(rebuilt.total) == pytest.approx(20.0)
    assert rebuilt.components == ("methane", "propane")


def test_flash_drum_conserves_mass() -> None:
    feed = Stream.from_fractions(
        ("methane", "propane", "n-pentane"), jnp.array([0.5, 0.3, 0.2]), 100.0, 320.0, 20e5
    )
    vapor, liquid = flash_drum(feed, 320.0, 20e5)
    assert float(vapor.total + liquid.total) == pytest.approx(float(feed.total), rel=1e-9)
    per_component = vapor.n + liquid.n - feed.n
    assert float(jnp.max(jnp.abs(per_component))) < 1e-6


def test_flash_drum_recovery_is_differentiable_in_temperature() -> None:
    feed = Stream.from_fractions(
        ("methane", "propane", "n-pentane"), jnp.array([0.5, 0.3, 0.2]), 100.0, 320.0, 20e5
    )

    def vapor_flow(t: float) -> jax.Array:
        vapor, _ = flash_drum(feed, t, 20e5)
        return vapor.total

    grad = float(jax.grad(vapor_flow)(320.0))
    fd = float((vapor_flow(320.5) - vapor_flow(319.5)) / 1.0)
    assert grad == pytest.approx(fd, rel=1e-3)
    assert grad > 0.0  # heating the drum makes more vapor


def test_mix_material_balance_with_fixed_temperature() -> None:
    a = Stream.from_fractions(("methane", "propane"), jnp.array([1.0, 0.0]), 4.0, 300.0, 5e5)
    b = Stream.from_fractions(("methane", "propane"), jnp.array([0.0, 1.0]), 6.0, 310.0, 4e5)
    out = mix([a, b], t=305.0)
    assert float(out.total) == pytest.approx(10.0)
    assert float(out.z[0]) == pytest.approx(0.4)
    assert float(out.p) == pytest.approx(4e5)  # lowest inlet pressure
    assert float(out.t) == pytest.approx(305.0)


def test_mix_adiabatic_conserves_enthalpy() -> None:
    a = Stream.from_fractions(("methane", "propane"), jnp.array([1.0, 0.0]), 4.0, 300.0, 5e5)
    b = Stream.from_fractions(("methane", "propane"), jnp.array([0.0, 1.0]), 6.0, 310.0, 4e5)
    out = mix([a, b])
    assert float(out.total) == pytest.approx(10.0)
    assert float(out.z[0]) == pytest.approx(0.4)
    assert float(out.p) == pytest.approx(4e5)
    h_in = float(enthalpy_flow(a) + enthalpy_flow(b))
    assert float(enthalpy_flow(out)) == pytest.approx(h_in, rel=1e-6)
    # adiabatic mixing temperature sits between the two inlet temperatures
    assert 300.0 <= float(out.t) <= 310.0


def test_mix_rejects_mismatched_components() -> None:
    a = Stream.from_fractions(("methane",), jnp.array([1.0]), 1.0, 300.0, 5e5)
    b = Stream.from_fractions(("propane",), jnp.array([1.0]), 1.0, 300.0, 5e5)
    with pytest.raises(ValueError):
        mix([a, b])


@pytest.mark.parametrize("t", [None, 300.0])
def test_mix_refuses_a_negative_inlet(t):
    # It used to subtract the material and ignore the energy.
    names = ("propane", "n-pentane")
    feed = Stream(jnp.array([5.0, 5.0]), jnp.asarray(330.0), jnp.asarray(8e5), names)
    drawn = Stream(jnp.array([-1.0, -1.0]), jnp.asarray(300.0), jnp.asarray(8e5), names)
    with pytest.raises(ConvergenceError, match="mixer inlet 1"):
        mix([feed, drawn], t=t)
    assert jnp.all(jnp.isnan(jax.jit(lambda a, b: mix([a, b], t=t).n)(feed, drawn)))


def test_a_second_liquid_is_not_a_silent_vapor() -> None:
    # Above the bubble pressure, Peng-Robinson's two phases are both liquids.
    names = ("water", "n-hexane")
    feed = Stream.from_fractions(names, jnp.array([0.5, 0.5]), 1.0, 300.0, 1.0e6)
    with pytest.warns(PhysicalAcceptanceWarning, match="two liquids"):
        vapor, liquid = flash_drum(feed, 300.0, 1.0e6)
    assert float(vapor.total) > 0.1
    assert float(liquid.total) > 0.1
    assert bool(pump(feed, 2.0e6).report.converged)


@pytest.mark.parametrize("p", [2.0e6, 3.82e6, 4.5e6])
def test_a_dense_mixture_does_not_pass_for_the_vapor(p: float) -> None:
    # Below the vapor pressure of carbon dioxide, only the solvents could make it dense.
    package = package_for(("ethanol", "water", "carbon dioxide"), "nrtl", henry=["carbon dioxide"])
    solved = package.flash_pt_with_info(284.55, p, jnp.array([0.3604, 0.1094, 0.5302]))
    assert bool(solved.report.converged)
    assert 0.5 < float(solved.value.beta) < 0.54
    assert float(solved.value.y[2]) > 0.99


@pytest.mark.parametrize("drum", ["flash_drum", "adiabatic_flash"])
def test_a_compiled_drum_cannot_raise_the_pressure_either(drum: str) -> None:
    feed = Stream.from_fractions(("methane", "propane"), jnp.array([0.5, 0.5]), 10.0, 300.0, 20e5)

    def vapor(p):
        if drum == "flash_drum":
            return flash_drum(feed, 300.0, p)[0].n
        return adiabatic_flash(feed, p).vapor.n

    compiled = jax.jit(vapor)
    assert jnp.allclose(compiled(20e5), vapor(20e5))
    assert bool(jnp.all(jnp.isnan(compiled(25e5))))
    with pytest.raises(ValueError, match="can't raise pressure"):
        vapor(25e5)


def test_values_in_another_unit_are_pointed_out() -> None:
    names, z = ("water", "ethanol"), jnp.array([0.5, 0.5])
    with pytest.warns(UnlikelyStateWarning, match=r"25 °C is 298\.15"):
        Stream.from_fractions(names, z, 1.0, 25.0, 1e5)
    with pytest.warns(UnlikelyStateWarning, match="1 bar is 100000"):
        Stream.from_fractions(names, z, 1.0, 350.0, 1.013)
    with pytest.warns(UnlikelyStateWarning, match="far above any process"):
        Stream.from_fractions(names, z, 1.0, 350.0, 2e9)
    with pytest.raises(ValueError, match="temperatures are in K, and pressures in Pa"):
        Stream.from_fractions(names, z, 1.0, 101325.0, 350.0)
    feed = Stream.from_fractions(names, z, 1.0, 350.0, 1e5)
    with pytest.warns(UnlikelyStateWarning, match="heater: the temperature is 60 K"):
        heater(feed, t_out=60.0)
    with pytest.raises(ConvergenceError, match="no molecule lasts"):
        heater(feed, t_out=1e5)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        # Liquid air and liquid hydrogen are this cold.
        Stream.from_fractions(("nitrogen", "oxygen"), z, 1.0, 78.0, 1.2e5)
        Stream.from_fractions(("hydrogen",), jnp.ones(1), 1.0, 20.0, 1.2e5)
