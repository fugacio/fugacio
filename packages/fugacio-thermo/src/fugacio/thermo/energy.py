"""Energy-specified equilibrium: the shared result type and temperature solver.

The isothermal flash answers "what splits?" at a *given* temperature. Process
units instead fix an *energy* specification (a heat duty, an adiabatic mix, an
isentropic compression) and the temperature is unknown. Every property package
implements ``flash_ph`` / ``flash_ps`` on top of this module:

* `EnergyFlashResult`: the solved temperature and phase split;
* `locate_temperature`: a safeguarded secant search for the temperature at which an
  enthalpy or entropy reaches its specification. It evaluates only values, and it
  returns the state of its last trial, so a flash inside it is compiled once.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, NamedTuple

import jax
import jax.numpy as jnp
from jax import Array

ArrayLike = Array | float


class EnergyFlashResult(NamedTuple):
    """Result of an energy-specified flash (PH or PS).

    Attributes:
        t: Solved temperature (K).
        beta: Vapor molar fraction.
        x: Liquid-phase mole fractions.
        y: Vapor-phase mole fractions.
        k: Equilibrium ratios at the solution.

    A phase that's absent has the composition that it would appear with. Derivatives hold
    this composition and ``k`` fixed. For their own derivatives, call the package's
    ``flash_pt`` at ``t``.
    """

    t: Array
    beta: Array
    x: Array
    y: Array
    k: Array


def locate_temperature(
    evaluate: Callable[[Array], tuple[Array, Any]],
    t_init: ArrayLike,
    t_min: ArrayLike,
    t_max: ArrayLike,
    *,
    tol: float,
    max_iter: ArrayLike,
) -> tuple[Array, Any, Array, Array]:
    """Find where an increasing energy residual crosses zero, and return the state there.

    This is a secant iteration with the safeguards of Brent's method: it keeps a
    bracket, and bisects it whenever the secant step leaves it or doesn't halve the
    step before last. It evaluates the residual once per step, in one place, so the
    flash inside it is compiled once. The state comes from the last evaluation, so
    nothing has to be computed again at the solution. No derivative is attached.

    A NaN residual (outside the model's domain) excludes its side of the last finite
    trial. A residual that jumps, such as a pure fluid's enthalpy at its boiling point,
    converges to the jump.

    Args:
        evaluate: Maps a temperature (K) to the residual and any pytree of results.
        t_init: First trial (K), clipped to the bracket.
        t_min: Lower end of the bracket (K).
        t_max: Upper end of the bracket (K).
        tol: Accepted size of the next step (K).
        max_iter: Largest number of evaluations.

    Returns:
        The temperature of the last evaluation, its results, its residual, and the
        number of evaluations.
    """
    low, high = jnp.asarray(t_min, dtype=float), jnp.asarray(t_max, dtype=float)
    first = jnp.clip(jnp.asarray(t_init, dtype=float), low, high)
    shape = jax.eval_shape(evaluate, first)[1]
    blank = jax.tree_util.tree_map(lambda leaf: jnp.zeros(leaf.shape, leaf.dtype), shape)
    unknown, far = jnp.asarray(jnp.nan), jnp.asarray(jnp.inf)

    def cond(carry: tuple) -> Array:
        *_, step, _, i = carry
        return (jnp.abs(step) > tol) & (i < max_iter)

    def body(carry: tuple) -> tuple:
        lo, hi, t, r, _, step, (last, before), i = carry
        start = i == 0
        t_new = jnp.where(start, first, t + step)
        r_new, aux = evaluate(t_new)
        undefined = ~jnp.isfinite(r_new)
        above = jnp.where(undefined, t_new >= t, r_new > 0.0)
        # Before any finite trial, an undefined one is assumed to be too hot.
        above = jnp.where(undefined & ~jnp.isfinite(r), True, above)
        lo, hi = jnp.where(above, lo, t_new), jnp.where(above, t_new, hi)
        slope = (r_new - r) / (t_new - t)
        # The first step only probes the slope.
        probe = jnp.where(above, -1.0, 1.0) * jnp.maximum(1e-3 * t_new, 0.1)
        secant = jnp.where(jnp.isfinite(slope), -r_new / slope, probe)
        inside = (t_new + secant > lo) & (t_new + secant < hi)
        shrinking = jnp.abs(secant) < 0.5 * jnp.abs(before)
        bisect = 0.5 * (lo + hi) - t_new
        useful = ~undefined & inside & (shrinking | ~jnp.isfinite(slope)) & (slope > 0.0)
        useful = useful | (~undefined & inside & ~jnp.isfinite(slope))
        next_step = jnp.where(r_new == 0.0, 0.0, jnp.where(useful, secant, bisect))
        # Keep the last finite point for the next secant.
        t_kept, r_kept = jnp.where(undefined, t, t_new), jnp.where(undefined, r, r_new)
        next_step = jnp.where(undefined, bisect + t_new - t_kept, next_step)
        # The probe is short by choice, so it doesn't limit the steps after it.
        taken = jnp.where(jnp.isfinite(slope), next_step, far)
        return lo, hi, t_kept, r_kept, aux, next_step, (taken, last), i + 1

    state = (low, high, first, unknown, blank, far, (far, far), jnp.asarray(0))
    _, _, t, r, aux, _, _, count = jax.lax.while_loop(cond, body, state)
    return t, aux, r, count
