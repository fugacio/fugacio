"""Tangent-plane stability: detect (and not over-detect) liquid-liquid splits."""

import jax
import jax.numpy as jnp
import pytest

from fugacio.thermo.activity.models import margules
from fugacio.thermo.data import nrtl_from_database
from fugacio.thermo.lle import flash_lle_with_info
from fugacio.thermo.stability import liquid_stability, tangent_plane_distance


def test_strong_positive_deviation_is_unstable() -> None:
    # Symmetric Margules with A > 2 has a miscibility gap.
    model = margules(2.5, 2.5)
    res = liquid_stability(model, 300.0, jnp.array([0.5, 0.5]))
    assert not bool(res.stable)
    assert float(res.tpd) < 0.0
    # The detected split is a genuinely different composition than the feed.
    assert abs(float(res.trial[0]) - 0.5) > 0.1


def test_mild_deviation_is_stable() -> None:
    model = margules(1.0, 1.0)
    res = liquid_stability(model, 300.0, jnp.array([0.5, 0.5]))
    assert bool(res.stable)
    assert float(res.tpd) >= -1e-6


def test_tangent_plane_distance_zero_at_feed() -> None:
    model = margules(2.0, 1.5)
    z = jnp.array([0.4, 0.6])
    tpd = tangent_plane_distance(lambda w: model.ln_gamma(w, 300.0), z, z)
    assert float(tpd) == pytest.approx(0.0, abs=1e-6)


@pytest.mark.parametrize("t", [298.0, 330.0, 360.0])
def test_a_stable_liquid_beside_a_miscibility_gap_is_established(t: float) -> None:
    # Substitution alone needs thousands of steps close to the edge of the gap.
    model = nrtl_from_database(["water", "1-butanol"])
    x1 = jnp.concatenate([jnp.linspace(0.36, 0.52, 60), jnp.linspace(0.97, 0.995, 40)])
    z = jnp.stack([x1, 1.0 - x1], axis=1)
    found = jax.jit(jax.vmap(lambda w: liquid_stability(model, t, w)))(z)
    assert bool(jnp.all(found.converged | ~found.stable))
    assert 0 < int(jnp.sum(found.stable)) < 100
    split = jax.jit(jax.vmap(lambda w: flash_lle_with_info(model, t, w)))(z)
    assert bool(jnp.all(split.report.converged))
    assert jnp.array_equal(split.value.psi == 0.0, found.stable)


def test_the_second_derivative_follows_the_trial_phase() -> None:
    model = nrtl_from_database(["water", "1-butanol"])
    z = jnp.array([0.8, 0.2])

    def slope(t: jax.Array) -> jax.Array:
        return jax.grad(lambda q: liquid_stability(model, q, z).tpd)(t)

    expected = float(slope(330.5) - slope(329.5))
    assert float(jax.grad(slope)(330.0)) == pytest.approx(expected, rel=1e-3)
    assert float(jax.hessian(lambda q: liquid_stability(model, q, z).tpd)(330.0)) == pytest.approx(
        expected, rel=1e-3
    )
