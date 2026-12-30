"""March a stiff reaction path along a tube or through a batch.

Fast reactions finish in a sliver of the reactor, so the mesh has to follow them
and the method has to stay stable once they're done. This module lays a mesh with
an adaptive pass, then marches over that fixed mesh with an L-stable Rosenbrock
method. The mesh carries no derivative; the march over it is an ordinary scan, so
sensitivities are those of the returned solution.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array

from fugacio.thermo._iteration import primal_call

# RODAS4 (Hairer and Wanner, Solving Ordinary Differential Equations II, IV.7), in the
# transformed variables that avoid matrix-vector products. Order 4 with an embedded
# solution of order 3, L-stable and stiffly accurate.
_GAMMA = 0.25
_A = np.zeros((6, 6))
_A[1, :1] = [1.544]
_A[2, :2] = [0.9466785280815826, 0.2557011698983284]
_A[3, :3] = [3.314825187068521, 2.896124015972201, 0.9986419139977817]
_A[4, :4] = [1.221224509226641, 6.019134481288629, 12.53708332932087, -0.6878860361058950]
_A[5, :5] = [*_A[4, :4], 1.0]
_C = np.zeros((6, 6))
_C[1, :1] = [-5.6688]
_C[2, :2] = [-2.430093356833875, -0.2063599157091915]
_C[3, :3] = [-0.1073529058151375, -9.594562251023355, -20.47028614809616]
_C[4, :4] = [7.496443313967647, -10.24680431464352, -33.99990352819905, 11.70890893206160]
_C[5, :5] = [
    8.083246795921522,
    -7.981132988064893,
    -31.52159432874371,
    16.31930543123136,
    -6.058818238834054,
]
_WEIGHTS = np.array([*_A[4, :4], 1.0, 1.0])

_ADAPTIVE_STEPS = 400


class ReactionPath(NamedTuple):
    """States on an adapted mesh with a step-doubling error estimate.

    ``error`` is the largest difference between the returned path and one on
    every other mesh point, relative to the requested tolerance. It's infinite
    when a state isn't finite.
    """

    coordinate: Array
    states: Array
    error: Array


def _step(rhs: Callable[[Array], Array], y: Array, h: Array) -> tuple[Array, Array]:
    """One step of size ``h`` of an autonomous system, with its error estimate."""
    size = y.size
    _, push = jax.linearize(rhs, y)
    jacobian = jax.vmap(push)(jnp.eye(size)).T
    factors = jax.scipy.linalg.lu_factor(jnp.eye(size) - h * _GAMMA * jacobian)

    def stage(ks: Array, row: tuple[Array, Array, Array]) -> tuple[Array, None]:
        a, c, i = row
        value = _GAMMA * (h * rhs(y + a @ ks) + c @ ks)
        return ks.at[i].set(jax.scipy.linalg.lu_solve(factors, value)), None

    rows = (jnp.asarray(_A), jnp.asarray(_C), jnp.arange(6))
    ks, _ = jax.lax.scan(stage, jnp.zeros((6, size)), rows)
    return y + _WEIGHTS @ ks, ks[5]


def _adapted_mesh(
    rhs: Callable[[Array, Any], Array], start: Array, theta: Any, points: int, tolerance: float
) -> Array:
    """Points in [0, 1] that share the local error, blended with a uniform mesh."""

    def f(y: Array) -> Array:
        return rhs(y, theta)

    def condition(state: tuple) -> Array:
        q, _, _, _, _, i = state
        return (q[i] < 1.0) & (i < _ADAPTIVE_STEPS)

    def body(state: tuple) -> tuple:
        q, need, y, h, tries, i = state
        h = jnp.minimum(h, 1.0 - q[i])
        new, estimate = _step(f, y, h)
        error = jnp.max(jnp.abs(estimate) / (1.0 + jnp.abs(y))) / tolerance
        ok = (error <= 1.0) | (tries > 40)
        factor = jnp.where(
            jnp.isfinite(error), jnp.clip(0.9 * jnp.maximum(error, 1e-8) ** -0.25, 0.2, 5.0), 0.2
        )
        q = q.at[i + 1].set(jnp.where(ok, jnp.where(h >= 1.0 - q[i], 1.0, q[i] + h), 1.0))
        # Splitting a step in m divides its error by m ** 4.
        need = need.at[i + 1].set(jnp.where(ok, jnp.clip(error, 1e-4, 1.0) ** 0.25, 0.0))
        return (
            q,
            need,
            jnp.where(ok, new, y),
            h * factor,
            jnp.where(ok, 0, tries + 1),
            jnp.where(ok, i + 1, i),
        )

    slope = jnp.max(jnp.abs(f(start)) / (1.0 + jnp.abs(start)))
    first = jnp.minimum(tolerance**0.25 / jnp.maximum(slope, 1e-300), 1.0)
    q = jnp.ones(_ADAPTIVE_STEPS + 1).at[0].set(0.0)
    need = jnp.zeros(_ADAPTIVE_STEPS + 1)
    q, need, _, _, _, count = jax.lax.while_loop(
        condition, body, (q, need, start, first, jnp.asarray(0), jnp.asarray(0))
    )
    uniform = jnp.linspace(0.0, 1.0, points)
    share = jnp.cumsum(need) / jnp.maximum(jnp.sum(need), 1e-300)
    # Invert a mean of the share of the points that each step needs and the distance,
    # which is strictly increasing.
    mesh = jnp.interp(uniform, (3 * share + q) / 4, q)
    return jnp.where(q[count] >= 1.0, mesh, uniform).at[-1].set(1.0)


def reaction_path(
    rhs: Callable[[Array, Array, Any], Array],
    start: Array,
    theta: Any,
    *,
    steps: int,
    rtol: float,
    atol: float,
) -> ReactionPath:
    """Integrate ``dy/dq = rhs(q, y, theta)`` for ``q`` from 0 to 1.

    ``rhs`` must not close over a traced value. The path has ``2 * steps``
    intervals.
    """

    def autonomous(state: Array, theta: Any) -> Array:
        return jnp.append(rhs(state[-1], state[:-1], theta), 1.0)

    origin = jnp.append(start, 0.0)
    tolerance = max(10.0 * rtol, 1e-7)
    mesh = primal_call(
        lambda y, th: _adapted_mesh(autonomous, y, th, 2 * steps + 1, tolerance), (origin, theta)
    )
    widths = jnp.diff(mesh)
    pairs = widths.reshape(steps, 2)
    # The coarse march takes each pair in one step and then a step of zero width.
    coarse = jnp.stack([jnp.sum(pairs, axis=1), jnp.zeros(steps)], axis=1).ravel()

    def advance(states: Array, sizes: Array) -> tuple[Array, Array]:
        new = jax.vmap(lambda y, h: _step(lambda x: autonomous(x, theta), y, h)[0])(states, sizes)
        return new, new

    both = jnp.stack([origin, origin])
    _, path = jax.lax.scan(advance, both, jnp.stack([widths, coarse], axis=1))
    path = jnp.concatenate([both[None], path])[:, :, :-1]
    fine = path[:, 0]
    difference = jnp.abs(fine[::2] - path[::2, 1]) / (
        atol + rtol * jnp.maximum(jnp.abs(fine[::2]), 1.0)
    )
    # Stiffness lowers the order of the method from four to about three.
    finite = jnp.all(jnp.isfinite(path))
    return ReactionPath(mesh, fine, jnp.where(finite, jnp.max(difference) / 7.0, jnp.inf))
