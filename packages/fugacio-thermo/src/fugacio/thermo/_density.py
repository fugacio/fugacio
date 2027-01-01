"""Follow one density branch of an equation of state to a given pressure.

Below the critical temperature, ``P(rho, T) = P`` has a liquid root, a vapor root,
and at least one meaningless root between them. Newton's method alone can jump
from one branch to another, or converge to nothing. This search starts at the
dense or the dilute end, and never steps onto a stretch where the pressure falls
with density. If the branch ends before it reaches ``P``, the result says so.
"""

from __future__ import annotations

from collections.abc import Callable

import jax.numpy as jnp
from jax import Array, lax

#: Relative density error accepted as a root of ``P(rho, T) = P``.
DENSITY_TOLERANCE = 1e-9
_SMALLEST_STEP = 1e-14
_MAX_ITER = 120


def follow_branch(
    evaluate: Callable[[Array], tuple[Array, Array]],
    start: Array,
    dilute: Array | bool,
    highest: Array,
    *,
    fallback: Array | None = None,
) -> tuple[Array, Array]:
    """Find the root of a pressure residual on the branch that ``start`` lies on.

    Args:
        evaluate: Maps ``ln rho`` to ``P / P_target - 1`` and its derivative.
        start: ``ln rho`` to start from, on the wanted branch.
        dilute: Whether ``start`` is on the gas side. Newton's method then works
            in ``ln P``, which is nearly linear there.
        highest: Upper limit on ``ln rho``.
        fallback: Where to start over, on the other side, if the first branch
            doesn't reach the pressure.

    Returns:
        ``ln rho``, and whether it's a mechanically stable root. The search
        carries no derivative.
    """

    def is_root(f: Array, slope: Array) -> Array:
        return (slope > 0.0) & (jnp.abs(f) <= DENSITY_TOLERANCE * jnp.abs(slope))

    def cond(state: tuple) -> Array:
        _, _, _, _, _, step, _, i = state
        return (jnp.abs(step) > _SMALLEST_STEP) & (i < _MAX_ITER)

    def body(state: tuple) -> tuple:
        x, f, slope, lo, hi, step, gas, i = state
        trial = x + step
        f_new, slope_new = evaluate(trial)
        on_branch = (slope_new > 0.0) & jnp.isfinite(f_new)
        above = jnp.where(on_branch, f_new > 0.0, trial > x)
        lo, hi = jnp.where(above, lo, trial), jnp.where(above, trial, hi)
        x, f, slope = (
            jnp.where(on_branch, new, old)
            for new, old in ((trial, x), (f_new, f), (slope_new, slope))
        )
        # A liquid's pressure can pass through zero, so its step is in ``P``.
        logarithmic = gas & (1.0 + f > 0.0)
        ratio = jnp.where(logarithmic, 1.0 + f, 1.0)
        excess = jnp.where(logarithmic, jnp.log(ratio) * ratio, f)
        newton = jnp.clip(-excess / slope, -0.5, 0.5)
        # At the root, the step rounds to zero and ``x`` itself is an end of the
        # bracket. Bisecting from there would leave for another branch.
        arrived = jnp.abs(newton) <= _SMALLEST_STEP
        inside = arrived | ((x + newton > lo) & (x + newton < hi))
        bound = jnp.where(newton > 0.0, hi, lo)
        halfway = jnp.where(jnp.isfinite(bound), 0.5 * (bound - x), newton)
        step = jnp.where(on_branch & inside, newton, halfway)
        if fallback is not None:
            first = gas == dilute
            ended = ~(jnp.abs(step) > _SMALLEST_STEP) & ~is_root(f, slope) & first
            restart = (fallback, unknown, unknown, -infinity, highest, tiny, ~gas)
            x, f, slope, lo, hi, step, gas = (
                jnp.where(ended, new, old)
                for new, old in zip(restart, (x, f, slope, lo, hi, step, gas), strict=True)
            )
        return x, f, slope, lo, hi, step, gas, i + 1

    # A negligible first step lets the loop body evaluate the starting point too.
    unknown, infinity, tiny = jnp.asarray(jnp.nan), jnp.asarray(jnp.inf), jnp.asarray(1e-12)
    first_state = (
        jnp.asarray(start, dtype=float),
        unknown,
        unknown,
        -infinity,
        jnp.asarray(highest, dtype=float),
        tiny,
        jnp.asarray(dilute),
        jnp.asarray(0),
    )
    x, f, slope, *_ = lax.while_loop(cond, body, first_state)
    return x, is_root(f, slope)
