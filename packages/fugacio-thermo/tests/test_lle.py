"""Liquid-liquid equilibrium: isoactivity, mass balance, symmetric binodal."""

import jax
import jax.numpy as jnp
import pytest

from fugacio.thermo.activity.models import NRTL, margules, nrtl
from fugacio.thermo.data import nrtl_from_database
from fugacio.thermo.diagnostics import SolveStatus
from fugacio.thermo.lle import binary_binodal, binodal_curve, flash_lle, flash_lle_with_info
from fugacio.thermo.stability import liquid_stability


def test_flash_lle_isoactivity_and_balance() -> None:
    model = margules(2.5, 2.5)
    z = jnp.array([0.5, 0.5])
    res = flash_lle(model, 300.0, z)
    # Two distinct liquid phases.
    assert float(jnp.max(jnp.abs(res.x_i - res.x_ii))) > 0.1
    # Isoactivity: x_i gamma_i equal across phases.
    a_i = res.x_i * jnp.exp(model.ln_gamma(res.x_i, 300.0))
    a_ii = res.x_ii * jnp.exp(model.ln_gamma(res.x_ii, 300.0))
    assert float(jnp.max(jnp.abs(a_i - a_ii))) < 1e-4
    # Overall mass balance.
    balance = (1.0 - res.psi) * res.x_i + res.psi * res.x_ii - z
    assert float(jnp.max(jnp.abs(balance))) < 1e-4


def test_symmetric_binodal_is_mirror_symmetric() -> None:
    model = margules(2.5, 2.5)
    x1_a, x1_b = binary_binodal(model, 300.0)
    # For a symmetric model the two solubilities mirror about x = 0.5.
    assert float(x1_a + x1_b) == pytest.approx(1.0, abs=1e-3)
    assert abs(float(x1_a) - float(x1_b)) > 0.2


@pytest.mark.parametrize("names", [["1-butanol", "water"], ["water", "1-butanol"]])
def test_binodal_is_found_wherever_the_gap_lies(names: list[str]) -> None:
    # The gap ends below 50% butanol, so an equimolar feed is one liquid.
    model = nrtl_from_database(names)
    t = jnp.array([298.15, 330.0, 365.0])
    low, high = binodal_curve(model, t)
    butanol = jnp.stack([low, high]) if names[0] == "1-butanol" else 1.0 - jnp.stack([low, high])
    assert bool(jnp.all(jnp.min(butanol, axis=0) < 0.03))
    assert bool(jnp.all((jnp.max(butanol, axis=0) > 0.35) & (jnp.max(butanol, axis=0) < 0.5)))
    assert all(bool(jnp.isnan(x)) for x in binary_binodal(model, 298.15, feed=0.6))


def test_a_miscible_pair_has_no_binodal() -> None:
    assert all(bool(jnp.isnan(x)) for x in binary_binodal(margules(1.2, 1.4), 300.0))


def _nrtl(tau: list[list[float]]) -> NRTL:
    n = len(tau)
    return nrtl(a=jnp.array(tau), b=jnp.zeros((n, n)), alpha=0.3 * (1.0 - jnp.eye(n)))


@pytest.mark.parametrize(
    ("tau", "z"),
    [
        # Substitution ends at a metastable pair of liquids.
        ([[0.0, 7.59], [6.51, 0.0]], [0.6167, 0.3833]),
        # Substitution doesn't converge.
        (
            [[0.0, 2.976, -0.491], [2.323, 0.0, -1.422], [4.681, -2.613, 0.0]],
            [0.58449, 0.24885, 0.16666],
        ),
        (
            [[0.0, 1.228, -1.884], [0.278, 0.0, 2.242], [-1.253, 1.556, 0.0]],
            [0.1021, 0.8606, 0.0373],
        ),
    ],
)
def test_the_split_is_the_most_stable_one(tau: list[list[float]], z: list[float]) -> None:
    model = _nrtl(tau)
    solved = flash_lle_with_info(model, 300.0, jnp.array(z))
    assert bool(solved.report.converged)
    res = solved.value
    balance = (1.0 - res.psi) * res.x_i + res.psi * res.x_ii - jnp.array(z)
    assert float(jnp.max(jnp.abs(balance))) < 1e-10
    for liquid in (res.x_i, res.x_ii):
        assert float(liquid_stability(model, 300.0, liquid).tpd) > -1e-7


def test_a_rescued_split_keeps_its_derivative() -> None:
    model = _nrtl([[0.0, 7.59], [6.51, 0.0]])

    def amount(z1: jax.Array) -> jax.Array:
        return flash_lle(model, 300.0, jnp.array([z1, 1.0 - z1])).psi

    step = 1e-5
    slope = (amount(jnp.array(0.6 + step)) - amount(jnp.array(0.6 - step))) / (2.0 * step)
    assert jnp.allclose(jax.grad(amount)(jnp.array(0.6)), slope, rtol=1e-6)


def test_three_liquids_are_reported() -> None:
    model = _nrtl([[0.0, 3.981, 1.418], [1.785, 0.0, 2.884], [3.033, 1.376, 0.0]])
    z = jnp.array([0.44680685, 0.29254877, 0.26064438])
    report = flash_lle_with_info(model, 300.0, z / jnp.sum(z)).report
    assert int(report.status) == int(SolveStatus.INFEASIBLE)
