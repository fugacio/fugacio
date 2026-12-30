"""Energy-specified flashes: PH/PS round-trips, latent heat, and exact sensitivities."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from fugacio.thermo import components as comp
from fugacio.thermo import ideal
from fugacio.thermo.data import nrtl_from_database
from fugacio.thermo.package import (
    CubicPackage,
    EnergySolveResult,
    PropertyPackage,
    cubic_package,
    gamma_phi_package,
    saft_package,
    vapor_fraction_flash,
)
from fugacio.thermo.saft import saft_parameters_for
from fugacio.thermo.vapor_pressure import vapor_pressures_for

MIX = ["methane", "propane", "n-pentane"]
Z = jnp.array([0.5, 0.3, 0.2])


def _package() -> CubicPackage:
    a = comp.component_arrays(MIX)
    cp = ideal.ideal_gas_coeffs([comp.get(n) for n in MIX])
    return cubic_package(a["tc"], a["pc"], a["omega"], cp)


PKG = _package()


def test_ph_flash_recovers_temperature() -> None:
    t_true, p = 320.0, 20e5
    h = PKG.mixture_enthalpy(t_true, p, Z)
    res = PKG.flash_ph(p, h, Z, t_init=350.0)
    assert float(res.t) == pytest.approx(t_true, abs=1e-3)


def test_ps_flash_recovers_temperature() -> None:
    t_true, p = 320.0, 20e5
    s = PKG.mixture_entropy(t_true, p, Z)
    res = PKG.flash_ps(p, s, Z, t_init=300.0)
    assert float(res.t) == pytest.approx(t_true, abs=1e-3)


def test_ph_flash_two_phase_split_matches_isothermal() -> None:
    t_true, p = 320.0, 20e5
    h = PKG.mixture_enthalpy(t_true, p, Z)
    res = PKG.flash_ph(p, h, Z, t_init=300.0)
    assert 0.0 < float(res.beta) < 1.0  # genuinely two-phase
    assert float(res.beta) == pytest.approx(float(PKG.flash_pt(t_true, p, Z).beta), abs=1e-6)
    assert float(jnp.sum(res.x)) == pytest.approx(1.0, abs=1e-6)
    assert float(jnp.sum(res.y)) == pytest.approx(1.0, abs=1e-6)


def test_dt_dh_is_reciprocal_heat_capacity() -> None:
    """In a single-phase region, dT/dH_spec = 1 / Cp (exact, via implicit diff)."""
    p = 5e5
    t0 = 360.0  # superheated vapor at 5 bar
    h0 = PKG.mixture_enthalpy(t0, p, Z)

    def t_of_h(h: jnp.ndarray) -> jnp.ndarray:
        return PKG.flash_ph(p, h, Z, t_init=t0).t

    dt_dh = float(jax.grad(t_of_h)(h0))
    cp_total = float(PKG.heat_capacity(t0, p, Z, phase="vapor"))
    assert dt_dh == pytest.approx(1.0 / cp_total, rel=1e-3)


def test_ph_gradient_matches_finite_difference() -> None:
    p = 5e5
    t0 = 360.0
    h0 = PKG.mixture_enthalpy(t0, p, Z)

    def t_of_h(h: jnp.ndarray) -> jnp.ndarray:
        return PKG.flash_ph(p, h, Z, t_init=t0).t

    ad = float(jax.grad(t_of_h)(h0))
    fd = float((t_of_h(h0 + 10.0) - t_of_h(h0 - 10.0)) / 20.0)
    assert ad == pytest.approx(fd, rel=1e-3)


def test_failed_energy_flash_is_nan_not_a_bracket_end() -> None:
    # An unreachable enthalpy (far above the bracket's hot end) fails explicitly.
    h_hot = PKG.mixture_enthalpy(1400.0, 5e5, Z)
    solved = PKG.flash_ph_with_info(5e5, h_hot + 1e7, Z, t_init=360.0)
    assert not bool(solved.report.converged)
    assert bool(jnp.isnan(PKG.flash_ph(5e5, h_hot + 1e7, Z, t_init=360.0).t))


ArrayLike = jax.Array | float

_BOILING = {
    "pr": (["propane", "n-butane"], 8e5),
    "nrtl": (["ethanol", "water"], 101_325.0),
    "pcsaft": (["propane", "n-butane"], 8e5),
}


def _boiling_package(method: str) -> tuple[PropertyPackage, float]:
    names, p = _BOILING[method]
    a = comp.component_arrays(names)
    constants = (a["tc"], a["pc"], a["omega"], ideal.ideal_gas_coeffs([comp.get(n) for n in names]))
    if method == "pr":
        return cubic_package(*constants), p
    if method == "pcsaft":
        return saft_package(saft_parameters_for(names), *constants), p
    curves = vapor_pressures_for(names)
    return gamma_phi_package(nrtl_from_database(names), *constants, vapor_pressure=curves), p


def _nearly_pure(impurity: ArrayLike, index: ArrayLike) -> jax.Array:
    z = jnp.array([1.0 - impurity, impurity])
    return jnp.where(index == 0, z, z[::-1])


@pytest.mark.parametrize("prop", ["enthalpy", "entropy"])
@pytest.mark.parametrize("method", list(_BOILING))
def test_a_nearly_pure_stream_boils_at_any_vapor_fraction(method: str, prop: str) -> None:
    pkg, p = _boiling_package(method)
    solve = pkg.flash_ph_with_info if prop == "enthalpy" else pkg.flash_ps_with_info

    @jax.jit
    def between(q: jax.Array, z: jax.Array) -> tuple[jax.Array, EnergySolveResult]:
        """A state whose bulk property is ``q`` of the way between the two phases."""
        t = pkg.bubble_temperature(p, jnp.clip(z, 1e-9, 1.0)).value
        liquid, vapor = (getattr(pkg, prop)(t, p, z, phase=s) for s in ("liquid", "vapor"))
        return t, solve(p, liquid + q * (vapor - liquid), z)

    for index in (0, 1):
        for impurity in (0.0, 1e-12, 1e-8, 1e-4, 1e-2):
            for q in (0.001, 0.3, 0.9, 0.999):
                t, solved = between(q, _nearly_pure(impurity, index))
                assert bool(solved.report.converged), (index, impurity, q)
                assert float(solved.value.beta) == pytest.approx(q, abs=5e-8 + 0.4 * impurity)
                assert float(solved.value.t) == pytest.approx(float(t), abs=1e-4 + 400 * impurity)


@pytest.mark.parametrize("method", list(_BOILING))
def test_derivatives_of_a_nearly_pure_boiling_stream(method: str) -> None:
    pkg, p = _boiling_package(method)

    def state(u: jax.Array, index: int) -> jax.Array:
        """Temperature, vapor fraction, and vapor composition for ``(h, p, impurity)``."""
        found = pkg.flash_ph(u[1], u[0], _nearly_pure(u[2], index))
        return jnp.array([found.t, found.beta, found.y[0]])

    value = jax.jit(state)
    slopes = jax.jit(jax.jacrev(state))
    for index in (0, 1):
        z = _nearly_pure(jnp.asarray(0.0), index)
        t = pkg.bubble_temperature(p, jnp.clip(z, 1e-9, 1.0)).value
        liquid, vapor = (pkg.enthalpy(t, p, z, phase=s) for s in ("liquid", "vapor"))
        for impurity in (0.0, 1e-12, 1e-8, 1e-4):
            u = jnp.array([0.6 * liquid + 0.4 * vapor, p, impurity])
            exact = slopes(u, index)
            for j, step in enumerate((3.0, 10.0, 1e-5)):
                d = jnp.zeros(3).at[j].set(step)
                # The impurity can't be negative, so its difference looks ahead.
                points = [value(u + k * d, index) for k in ((0, 1, 2) if j == 2 else (-1, 0, 1))]
                weights = (-1.5, 2.0, -0.5) if j == 2 else (-0.5, 0.0, 0.5)
                difference = sum(w * v for w, v in zip(weights, points, strict=True)) / step
                np.testing.assert_allclose(
                    exact[:, j], difference, rtol=2e-3, atol=1e-9, err_msg=f"{impurity}"
                )


@pytest.mark.parametrize("method", ["pr", "nrtl"])
def test_an_azeotrope_boils_at_any_vapor_fraction(method: str) -> None:
    if method == "nrtl":
        pkg, p = _boiling_package("nrtl")
        low, high = 0.7, 0.99
    else:
        a = comp.component_arrays(["carbon dioxide", "ethane"])
        cp = ideal.ideal_gas_coeffs([comp.get(n) for n in ("carbon dioxide", "ethane")])
        kij = jnp.array([[0.0, 0.13], [0.13, 0.0]])
        pkg, p = cubic_package(a["tc"], a["pc"], a["omega"], cp, kij=kij), 2e6
        low, high = 0.5, 0.8

    @jax.jit
    def excess(x: jax.Array) -> jax.Array:
        z = jnp.array([x, 1.0 - x])
        return pkg.bubble_temperature(p, z).composition[0] - x

    sign = float(excess(low)) > 0.0
    assert (float(excess(high)) > 0.0) != sign
    for _ in range(45):
        middle = 0.5 * (low + high)
        low, high = (middle, high) if (float(excess(middle)) > 0.0) == sign else (low, middle)
    z = jnp.array([low, 1.0 - low])
    t = pkg.bubble_temperature(p, z).value
    liquid, vapor = (pkg.enthalpy(t, p, z, phase=s) for s in ("liquid", "vapor"))
    flash = jax.jit(lambda h: pkg.flash_ph_with_info(p, h, z))
    fixed = jax.jit(lambda q: vapor_fraction_flash(pkg, p, q, z, where="between"))
    for q in (0.01, 0.5, 0.99):
        by_energy, by_fraction = flash(liquid + q * (vapor - liquid)), fixed(q)
        assert bool(by_energy.report.converged & by_fraction.report.converged)
        assert float(by_energy.value.beta) == pytest.approx(q, abs=1e-7)
        for solved in (by_energy, by_fraction):
            assert float(solved.value.t) == pytest.approx(float(t), abs=1e-6)
            np.testing.assert_allclose(solved.value.y, z, atol=1e-6)
