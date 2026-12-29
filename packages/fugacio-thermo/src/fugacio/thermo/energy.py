"""Energy-specified equilibrium: the shared result type and temperature solver.

The isothermal flash answers "what splits?" at a *given* temperature. Process
units instead fix an *energy* specification (a heat duty, an adiabatic mix, an
isentropic compression) and the temperature is unknown. Every property package
implements ``flash_ph`` / ``flash_ps`` on top of this module:

* `EnergyFlashResult`: the solved temperature and phase split;
* `_implicit_temperature`: a safeguarded Newton/bisection solve of a monotone
  energy residual (enthalpy or entropy minus a specification) for the
  temperature. The forward pass brackets the root in ``[t_min, t_max]`` and
  only evaluates residual values, falling back to bisection whenever a Newton
  step would leave the bracket, so it's robust when a trial temperature crosses
  a phase boundary. The converged temperature is differentiated by the implicit
  function theorem with no differentiation through the iteration itself, and
  an unconverged temperature has nonfinite derivatives.
"""

from __future__ import annotations

from collections.abc import Callable
from functools import partial
from typing import Any, NamedTuple

import jax
import jax.numpy as jnp
from jax import Array

from fugacio.thermo.implicit import _residual_linearization

ArrayLike = Array | float


class EnergyFlashResult(NamedTuple):
    """Result of an energy-specified flash (PH or PS).

    Attributes:
        t: Solved temperature (K).
        beta: Vapor molar fraction.
        x: Liquid-phase mole fractions.
        y: Vapor-phase mole fractions.
        k: Equilibrium ratios at the solution.
    """

    t: Array
    beta: Array
    x: Array
    y: Array
    k: Array


class _Search(NamedTuple):
    """State of the bracketed temperature search."""

    lo: Array
    hi: Array
    t: Array  # next trial
    t_ok: Array  # last trial with a finite residual, and that residual
    r_ok: Array  # (zero before the first one)
    step: Array
    step_before: Array
    i: Array


@partial(jax.custom_jvp, nondiff_argnums=(0, 3, 4, 5, 6))
def _implicit_temperature(
    residual: Callable[[Array, Any], Array],
    params: Any,
    t_init: ArrayLike,
    t_min: float,
    t_max: float,
    tol: float,
    max_iter: int,
) -> Array:
    """Solve ``residual(T, params) = 0`` for the temperature ``T`` in ``[t_min, t_max]``.

    ``residual`` is a smooth, monotonically *increasing* energy residual (enthalpy
    or entropy minus a specification, since both rise with temperature); ``params``
    is the differentiable pytree it depends on.

    The forward pass is a secant iteration inside a bracket ``[lo, hi]`` (initialized
    to ``[t_min, t_max]``) that always contains the root. It uses only residual
    *values*, one per step, because a trial can cross a phase boundary where the
    flash gradient is undefined (``NaN``). As in Brent's method, a secant step has to
    stay inside the bracket and be less than half of the step before last;
    otherwise the step bisects. A trial where the residual is ``NaN`` (outside the
    model's domain, such as above a gamma-phi component's critical temperature) is
    excluded by moving the bracket end on its side of the last finite trial, so
    the search converges from any starting point without propagating a ``NaN``.

    The converged temperature is differentiated by the implicit function theorem
    in the ``custom_jvp`` rule below: ``dT* = -(dr/dparams . dparams) / (dr/dT)``,
    using only *first-order* sensitivities of the residual at the solution (so the
    flash's own implicit rules handle them and nothing differentiates through the
    iteration itself).
    """

    def cond(carry: _Search) -> Array:
        return (carry.step > tol) & (carry.i < max_iter)

    def body(carry: _Search) -> _Search:
        t, known = carry.t, carry.r_ok != 0.0
        r = residual(t, params)
        # The residual increases with T, so the sign of r tells us which side of
        # the root we are on; tighten the bracket accordingly.
        lo = jnp.where(r <= 0.0, t, carry.lo)
        hi = jnp.where(r > 0.0, t, carry.hi)
        # An undefined residual excludes the trial's side of the last finite one.
        defined = jnp.isfinite(r)
        hi = jnp.where(~defined & (t >= carry.t_ok), t, hi)
        lo = jnp.where(~defined & (t < carry.t_ok), t, lo)
        # The first step has no slope yet, so it moves a little toward the root.
        run = t - carry.t_ok
        slope = (r - carry.r_ok) / jnp.where(run == 0.0, 1.0, run)
        secant = jnp.where(known, t - r / slope, t - 0.03 * t * jnp.sign(r))
        inside = jnp.isfinite(secant) & (secant > lo) & (secant < hi) & (~known | (slope > 0.0))
        shrinking = jnp.abs(secant - t) < 0.5 * carry.step_before
        t_next = jnp.where(inside & shrinking, secant, 0.5 * (lo + hi))
        return _Search(
            lo,
            hi,
            jnp.where(r == 0.0, t, t_next),
            jnp.where(defined, t, carry.t_ok),
            jnp.where(defined, r, carry.r_ok),
            jnp.where(r == 0.0, 0.0, jnp.abs(t_next - t)),
            carry.step,
            carry.i + 1,
        )

    lo0 = jnp.asarray(t_min, dtype=float)
    hi0 = jnp.asarray(t_max, dtype=float)
    t0 = jnp.clip(jnp.asarray(t_init, dtype=float), lo0, hi0)
    far = jnp.asarray(jnp.inf)
    start = _Search(lo0, hi0, t0, t0, jnp.asarray(0.0), far, far, jnp.asarray(0))
    return jax.lax.while_loop(cond, body, start).t


@partial(_implicit_temperature.defjvp, symbolic_zeros=True)
def _implicit_temperature_jvp(
    residual: Callable[[Array, Any], Array],
    t_min: float,
    t_max: float,
    tol: float,
    max_iter: int,
    primals: tuple[Any, ArrayLike],
    tangents: tuple[Any, Any],
) -> tuple[Array, Array]:
    params, t_init = primals
    params_dot, _ = tangents
    t_star = _implicit_temperature(residual, params, t_init, t_min, t_max, tol, max_iter)
    value, push, r_dot = _residual_linearization(residual, t_star, params, params_dot)
    r_t = push(jnp.ones_like(t_star))
    error = jnp.abs(value)
    valid = jnp.isfinite(error) & (error <= jnp.maximum(4 * tol * jnp.abs(r_t), 1e-6))
    t_dot = (-r_dot / r_t) * jnp.where(valid, 1.0, jnp.nan)
    return t_star, t_dot


def locate_temperature(
    evaluate: Callable[[Array], tuple[Array, Any]],
    t_init: ArrayLike,
    t_min: ArrayLike,
    t_max: ArrayLike,
    *,
    tol: float,
    max_iter: int,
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
