"""Liquid-liquid equilibrium: isoactivity, mass balance, symmetric binodal."""

import jax.numpy as jnp
import pytest

from fugacio.thermo.activity.models import margules
from fugacio.thermo.data import nrtl_from_database
from fugacio.thermo.lle import binary_binodal, binodal_curve, flash_lle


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
