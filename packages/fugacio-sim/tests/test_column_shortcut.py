"""Shortcut (Fenske-Underwood-Gilliland) distillation against closed-form values."""

import math
from itertools import pairwise

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy.optimize import brentq

from fugacio.sim.column import (
    fenske_min_stages,
    gilliland_stages,
    kirkbride_feed_stage,
    relative_volatility,
    shortcut_column,
    underwood_min_reflux,
)


def test_fenske_matches_hand_calculation() -> None:
    # alpha_LK/alpha_HK = 2; separation = (49/1)*(49/1) = 2401; N = ln 2401 / ln 2.
    d = jnp.array([50.0, 49.0, 1.0])
    b = jnp.array([0.0, 1.0, 49.0])
    alpha = jnp.array([4.0, 2.0, 1.0])
    n_min = float(fenske_min_stages(d, b, lk=1, hk=2, alpha=alpha))
    assert n_min == pytest.approx(math.log(2401.0) / math.log(2.0), rel=1e-6)
    assert n_min == pytest.approx(11.229, abs=1e-2)


def test_underwood_binary_matches_closed_form() -> None:
    # Binary, q = 1: theta = alpha / (1 + (alpha - 1) zA); R_min from the 2nd equation.
    alpha = jnp.array([2.5, 1.0])
    z = jnp.array([0.5, 0.5])
    x_d = jnp.array([0.98, 0.02])
    r_min, theta = underwood_min_reflux(z, x_d, alpha, q=1.0, lk=0, hk=1)
    assert float(theta) == pytest.approx(1.42857, abs=1e-4)
    assert float(r_min) == pytest.approx(1.240, abs=2e-3)


def test_underwood_residual_is_satisfied() -> None:
    alpha = jnp.array([3.0, 1.7, 1.0])
    z = jnp.array([0.4, 0.35, 0.25])
    x_d = jnp.array([0.79, 0.20, 0.01])
    _r_min, theta = underwood_min_reflux(z, x_d, alpha, q=1.0, lk=0, hk=1)
    residual = float(jnp.sum(alpha * z / (alpha - theta)))  # should equal 1 - q = 0
    assert residual == pytest.approx(0.0, abs=1e-6)
    assert float(alpha[1]) < float(theta) < float(alpha[0])  # root between the keys


def test_gilliland_agrees_with_another_fit_and_has_the_right_limits() -> None:
    n_min, r_min = 11.23, 1.24
    for x in (0.1, 0.3, 0.5, 0.7, 0.9):
        r = (x + r_min) / (1.0 - x)
        n = float(gilliland_stages(n_min, r_min, r))
        # Eduljee's fit of the same chart; it misses the limit at the minimum reflux.
        assert (n - n_min) / (n + 1.0) == pytest.approx(0.75 * (1.0 - x**0.5668), abs=0.02)
    assert float(gilliland_stages(n_min, r_min, 1e8)) == pytest.approx(n_min, rel=1e-6)
    assert float(gilliland_stages(n_min, r_min, r_min * 1.001)) > 100.0
    assert float(gilliland_stages(n_min, r_min, r_min)) == float("inf")
    assert jnp.isnan(gilliland_stages(n_min, r_min, 1.0))


@pytest.mark.parametrize("q", [-0.3, 0.0, 0.5, 1.0, 1.4])
def test_underwood_handles_components_between_the_keys(q: float) -> None:
    alpha = np.array([5.0, 3.0, 2.0, 1.6, 1.0])
    z = np.array([0.1, 0.3, 0.2, 0.1, 0.3])
    d = np.array([1.0, 0.98, 0.7, 0.3, 0.02]) * z
    x_d = d / d.sum()

    def first(theta: float) -> float:
        return float(np.sum(alpha * z / (alpha - theta))) - (1.0 - q)

    # One root in each gap between the heavy key and the light key, by another solver.
    edges = [1.0, 1.6, 2.0, 3.0]
    roots = [brentq(first, a + 1e-9, b - 1e-9) for a, b in pairwise(edges)]
    needed = [float(np.sum(alpha * x_d / (alpha - theta))) - 1.0 for theta in roots]
    r_min, theta = underwood_min_reflux(z, x_d, alpha, q=q, lk=1, hk=4)
    assert float(r_min) == pytest.approx(max(needed), rel=1e-7)
    assert float(theta) == pytest.approx(roots[int(np.argmax(needed))], rel=1e-7)
    # A component that the feed doesn't have adds no root.
    padded = [jnp.asarray(np.insert(v, 2, x)) for v, x in ((z, 0.0), (x_d, 0.0), (alpha, 2.5))]
    again, _ = underwood_min_reflux(*padded, q=q, lk=1, hk=5)
    assert float(again) == pytest.approx(float(r_min), rel=1e-9)

    def reflux(scale: jax.Array) -> jax.Array:
        return underwood_min_reflux(z, x_d, 1.0 + scale * (alpha - 1.0), q=q, lk=1, hk=4)[0]

    slope = (float(reflux(jnp.asarray(1.0001))) - float(reflux(jnp.asarray(0.9999)))) / 2e-4
    assert float(jax.grad(reflux)(jnp.asarray(1.0))) == pytest.approx(slope, rel=1e-5)


def test_shortcut_rejects_an_impossible_request() -> None:
    z, alpha = jnp.array([0.5, 0.5]), jnp.array([2.5, 1.0])
    d, b = jnp.array([49.0, 1.0]), jnp.array([1.0, 49.0])
    with pytest.raises(ValueError, match="more volatile"):
        shortcut_column(z, d, b, alpha, q=1.0, lk=1, hk=0)
    with pytest.raises(ValueError, match="add up to a feed"):
        shortcut_column(z, d, 2.0 * b, alpha, q=1.0, lk=0, hk=1)
    below = shortcut_column(z, d, b, alpha, q=1.0, lk=0, hk=1, reflux=0.5)
    assert float(below.r_min) > 0.5
    assert jnp.isnan(below.n_stages) and jnp.isnan(below.feed_stage)


def test_gilliland_stage_count_decreases_with_reflux() -> None:
    grad = float(jax.grad(lambda r: gilliland_stages(11.23, 1.24, r))(3.0))
    assert grad < 0.0  # dN/dR < 0


def test_kirkbride_feed_stage_within_column() -> None:
    z = jnp.array([0.4, 0.35, 0.25])
    x_d = jnp.array([0.79, 0.20, 0.01])
    x_b = jnp.array([0.01, 0.49, 0.50])
    nr = float(kirkbride_feed_stage(20.0, z, x_d, x_b, d_total=55.0, b_total=45.0, lk=0, hk=1))
    assert 0.0 < nr < 20.0


def test_relative_volatility_orders_by_volatility() -> None:
    from fugacio.sim import package_for

    z = jnp.array([0.4, 0.3, 0.3])
    pkg = package_for(("methane", "propane", "n-pentane"), "pr")
    alpha = relative_volatility(pkg, 300.0, 10e5, z, ref=2)
    assert float(alpha[2]) == pytest.approx(1.0)  # reference component
    assert float(alpha[0]) > float(alpha[1]) > float(alpha[2])  # methane > propane > pentane
    assert jnp.allclose(relative_volatility(pkg, 300.0, 10e5, z, ref="n-pentane"), alpha)


def test_shortcut_column_is_self_consistent_and_differentiable() -> None:
    z = jnp.array([0.5, 0.5])
    # Feed 100 mol total; sharp split of a binary with alpha = 2.5.
    d = jnp.array([49.0, 1.0])
    b = jnp.array([1.0, 49.0])
    alpha = jnp.array([2.5, 1.0])
    res = shortcut_column(z, d, b, alpha, q=1.0, lk=0, hk=1, reflux_factor=1.3)
    assert float(res.r) == pytest.approx(1.3 * float(res.r_min), rel=1e-6)
    assert float(res.n_stages) > float(res.n_min) > 0.0

    # More reflux should reduce the stage count.
    def stages(factor: float) -> jax.Array:
        return shortcut_column(z, d, b, alpha, q=1.0, lk=0, hk=1, reflux_factor=factor).n_stages

    assert float(jax.grad(stages)(1.5)) < 0.0
