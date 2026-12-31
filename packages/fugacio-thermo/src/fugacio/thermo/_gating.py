"""Nonfinite derivatives for results that failed a check.

A failed result keeps its best value for diagnosis, but nothing downstream may
consume its sensitivity. Multiplying the tangent by NaN isn't enough. In reverse
mode, the NaN cotangent then has to travel back through the calculation that
produced the value, and any `jax.numpy.where` that selected a constant branch
there (a vapor fraction clamped to zero, for example) replaces it with zero. The
gate therefore also poisons the parameters that the calculation depends on.
"""

from __future__ import annotations

from functools import partial
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array, lax

from fugacio.thermo._iteration import is_traced, settled

ArrayLike = Array | float


def _poison(x: Array) -> Array:
    """NaN where ``x`` is nonzero, zero where it's zero, and its own transpose.

    A cotangent of exactly zero marks a value that nothing downstream used, so
    it must stay zero. The rule isn't linear, so it's stated as the solution of
    an identity system, whose forward and transposed solves JAX lets us define.
    """
    return lax.custom_linear_solve(
        lambda v: v, x, lambda _, b: jnp.where(b == 0.0, 0.0, jnp.nan), symmetric=True
    )


if jax.__version_info__ < (0, 7):
    # The linear solve in these versions can't take the symbolic zero cotangent of an
    # unused result. A jitted call with one is never transposed, so it doesn't get there.
    _poison = jax.jit(_poison)


def _is_active(dot: Any) -> bool:
    """Whether a tangent is of something that varies."""
    symbolic = isinstance(dot, jax.custom_derivatives.SymbolicZero)
    return not symbolic and getattr(dot, "dtype", None) != jax.dtypes.float0


def _known_valid(valid: Array) -> bool:
    verdict = settled(valid, detach=True)
    return not is_traced(verdict) and bool(np.all(np.asarray(verdict)))


def active_where(valid: Array, dots: Any) -> Any:
    """Hold the parameters of a failed solve fixed, so that its linear system goes unused.

    The matrix of such a system can be singular or NaN. In reverse mode, even a cotangent of
    zero would come out of it as NaN, and spoil the other members of a batch. The derivative
    of a failed result comes from `gated_tangents` alone.
    """
    if _known_valid(valid):
        return dots
    failed = ~jnp.all(valid)
    return jax.tree_util.tree_map(
        lambda dot: jnp.where(failed, jnp.zeros_like(dot), dot) if _is_active(dot) else dot, dots
    )


def gated_tangents(value_dots: list[Any], valid: Array, param_dots: list[Any]) -> list[Any]:
    """Tangents of a gated result, from the tangents of its values and its parameters.

    Entries may be symbolic zeros, except that a value's tangent must carry its
    shape, and symbolic zeros can come back. Use this in a ``jax.custom_jvp`` rule.
    """
    if _known_valid(valid):
        return value_dots  # Known to be good, as in most eager gradients.

    signal = sum(
        (
            jnp.sum(_poison(jnp.asarray(dot)))
            for dot in (*value_dots, *param_dots)
            if _is_active(dot)
        ),
        start=jnp.asarray(0.0),
    )

    def gated(dot: Any) -> Array:
        # Forward mode always sees the NaN. Reverse mode transposes only the
        # signal, which carries a NaN back exactly when the result was used.
        invalid = jnp.nan + _poison(jnp.broadcast_to(signal, dot.shape).astype(dot.dtype))
        return jnp.where(
            valid, dot if _is_active(dot) else jnp.zeros(dot.shape, dot.dtype), invalid
        )

    return [gated(dot) for dot in value_dots]


@jax.custom_jvp
def _gate(values: list[Array], valid: Array, params: list[Array]) -> list[Array]:
    return values


@partial(_gate.defjvp, symbolic_zeros=True)
def _gate_jvp(primals: tuple, tangents: tuple) -> tuple[list[Array], list[Array]]:
    values, valid, _ = primals
    value_dots, _, param_dots = tangents
    return values, gated_tangents(value_dots, valid, param_dots)


def _is_inexact(leaf: Any) -> bool:
    numeric = isinstance(leaf, Array | np.ndarray | np.generic | float)
    return numeric and jnp.issubdtype(jnp.result_type(leaf), jnp.inexact)


def gate_tree(tree: Any, valid: Array, params: Any = None) -> Any:
    """Apply `gate_derivative` to every floating leaf of a pytree."""
    leaves, structure = jax.tree_util.tree_flatten(tree)
    leaves = [jnp.asarray(leaf) for leaf in leaves]
    floating = [i for i, leaf in enumerate(leaves) if _is_inexact(leaf)]
    inputs = [jnp.asarray(p) for p in jax.tree_util.tree_leaves(params) if _is_inexact(p)]
    gated = _gate([leaves[i] for i in floating], jnp.asarray(valid), inputs)
    for i, leaf in zip(floating, gated, strict=True):
        leaves[i] = leaf
    return jax.tree_util.tree_unflatten(structure, leaves)


def gate_derivative(value: Array, valid: Array, params: Any = None) -> Array:
    """Return ``value`` unchanged, with nonfinite derivatives unless ``valid``.

    Use this when a solve's acceptance depends on checks made after its
    iteration (a trivial solution, a domain limit, a physical audit). The primal
    is retained for diagnosis; downstream optimizers can't consume its
    sensitivity.

    Args:
        value: The result to gate.
        valid: Whether the result may be used.
        params: Every input that ``value`` was calculated from, as a pytree. Without
            it, reverse mode can still return zero: the NaN enters at ``value``,
            and a branch upstream that selected a constant discards it.

    Returns:
        ``value``. If ``valid`` is false, its derivative is NaN in forward mode,
        and in reverse mode the gradient of anything that uses it is NaN. A result
        that a later `jax.numpy.where` discards contributes a gradient of zero.
    """
    return gate_tree(value, valid, params)


def fading_power(tau: Array, exponent: ArrayLike) -> Array:
    """``tau ** exponent`` that ends at zero for ``tau <= 0``, and so does its slope.

    Saturation properties fade like a power of ``1 - T/Tc``. Its own slope has no limit
    at the critical point, or it's NaN once ``tau`` is clipped there. The slope here is
    the one from above, where the property stays zero.

    Args:
        tau: Distance from the critical point, dimensionless.
        exponent: Positive exponent.

    Returns:
        The power, never negative.
    """
    present = tau > 0.0
    return jnp.where(present, jnp.where(present, tau, 1.0) ** exponent, 0.0)


def within(t: Array, low: ArrayLike, high: ArrayLike) -> Array:
    """``t`` limited to a range, with the slope from inside at either end.

    `jax.numpy.clip` averages the two slopes there, which is the slope of neither side.

    Args:
        t: Value.
        low: Lower end of the range.
        high: Upper end of the range.

    Returns:
        The nearest value in the range.
    """
    return jnp.where(t < low, low, jnp.where(t > high, high, t))
