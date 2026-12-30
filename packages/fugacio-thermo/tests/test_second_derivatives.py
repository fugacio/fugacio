"""Second derivatives of solved values, where JAX can drop a custom rule."""

from collections.abc import Callable

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from fugacio.thermo.eos import compress_factor
from fugacio.thermo.equilibrium import rachford_rice
from fugacio.thermo.implicit import (
    attach_derivative,
    attach_rule,
    newton_root,
    newton_system_with_info,
)
from fugacio.thermo.saft.association import site_fractions
from fugacio.thermo.saft.parameters import saft_parameters_for


WATER = saft_parameters_for(["water"])


def _cubic(x: jax.Array, params: tuple) -> jax.Array:
    return x**3 + params[0] * x - params[1]


def _system(v: jax.Array, z: jax.Array) -> jax.Array:
    return newton_system_with_info(_cubic, jnp.ones(1), (v, z)).value[0]


def _sites(v: jax.Array, z: jax.Array) -> jax.Array:
    return site_fractions(WATER, 3e4 * (1.0 + v * z), 300.0 + 50.0 * v, jnp.ones(1))[0][0]


SOLVES = {
    "system": _system,
    "root": lambda v, z: newton_root(_cubic, (v, z), jnp.asarray(1.0)),
    "function": lambda v, z: attach_derivative(
        lambda _, p: jnp.exp(p[0] * p[1]), jax.lax.stop_gradient(jnp.exp(v * z)), (v, z)
    ),
    "rachford-rice": lambda v, z: rachford_rice(
        jnp.stack([z, 1.0 - z]), jnp.stack([1.5 + v, jnp.asarray(0.5)])
    ),
    "cubic equation of state": lambda v, z: compress_factor(0.2 * v, 0.05 * z, 2.0, -1.0, True),
    "association": _sites,
}


@pytest.mark.parametrize("name", SOLVES)
def test_second_derivatives_through_a_scan(name: str) -> None:
    solve = SOLVES[name]
    points = [0.3, 0.45, 0.6]

    def step(carry: jax.Array, z: jax.Array, v: jax.Array) -> tuple[jax.Array, jax.Array]:
        y = solve(v * carry, z)
        return 0.5 + 0.1 * jnp.tanh(y), y**2

    def scanned(v: jax.Array) -> jax.Array:
        carry, squares = jax.lax.scan(
            lambda c, z: step(c, z, v), jnp.asarray(1.0), jnp.asarray(points)
        )
        return carry + jnp.sum(squares)

    def unrolled(v: jax.Array) -> jax.Array:
        carry, total = jnp.asarray(1.0), jnp.asarray(0.0)
        for z in points:
            carry, square = step(carry, jnp.asarray(z), v)
            total = total + square
        return carry + total

    v = jnp.asarray(0.4)
    expected = float(jax.jacfwd(jax.jacfwd(unrolled))(v))
    step_size = 1e-5
    slope = jax.jit(jax.grad(scanned))
    difference = (slope(v + step_size) - slope(v - step_size)) / (2.0 * step_size)
    np.testing.assert_allclose(difference, expected, rtol=1e-6)
    np.testing.assert_allclose(jax.grad(jax.grad(scanned))(v), expected, rtol=1e-8)
    np.testing.assert_allclose(jax.jit(jax.hessian(scanned))(v), expected, rtol=1e-8)


def test_a_rule_survives_every_order_of_derivative() -> None:
    def rule(value: jax.Array, inputs: jax.Array, direction: jax.Array) -> jax.Array:
        return value * direction

    def total(v: jax.Array) -> jax.Array:
        def step(carry: jax.Array, z: jax.Array) -> tuple[jax.Array, None]:
            value = jnp.exp(jax.lax.stop_gradient(v * z))
            return carry + attach_rule(rule, value, v * z), None

        return jax.lax.scan(step, jnp.asarray(0.0), jnp.asarray([0.5, 2.0]))[0]

    derivative: Callable = total
    for order in range(1, 5):
        derivative = jax.grad(derivative)
        expected = 0.5**order * np.exp(0.15) + 2.0**order * np.exp(0.6)
        np.testing.assert_allclose(derivative(jnp.asarray(0.3)), expected, rtol=1e-12)


def test_a_rule_applies_to_an_empty_or_concrete_value() -> None:
    def rule(value: jax.Array, inputs: jax.Array, direction: jax.Array) -> jax.Array:
        return jnp.zeros_like(value)

    empty = jax.jit(lambda x: attach_rule(rule, x, x))(jnp.zeros(0))
    assert empty.shape == (0,)
    np.testing.assert_array_equal(attach_rule(rule, jnp.ones(2), jnp.ones(3)), jnp.ones(2))
