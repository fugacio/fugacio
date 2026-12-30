"""Shortcut distillation design: Fenske-Underwood-Gilliland (FUG).

The FUG method gives the minimum stages at total reflux
(`fenske_min_stages`), the minimum reflux (`underwood_min_reflux`), the actual
stage count at a working reflux (`gilliland_stages`), and the feed-stage
location (`kirkbride_feed_stage`), tied together by `shortcut_column`. It is
cheap, robust, and ideal for screening or for initializing the rigorous MESH
column (`fugacio.sim.distillation.rigorous_column`). Every output is exactly
differentiable with respect to the design variables, so a shortcut design can
be embedded in a gradient-based optimization alongside the rest of a flowsheet.

Component ordering convention: relative volatilities ``alpha`` are given relative
to a common reference (any component); the *light key* ``lk`` is more volatile
than the *heavy key* ``hk`` (``alpha[lk] > alpha[hk]``). Components can have a
volatility between the keys and distribute to both products.
"""

from __future__ import annotations

from functools import partial
from typing import NamedTuple

import jax
import jax.numpy as jnp
from jax import Array

from fugacio.sim import unit_limits as limits
from fugacio.sim.stream import component_index
from fugacio.thermo import PropertyPackage
from fugacio.thermo._kernel import compile_kernel
from fugacio.thermo.implicit import bracketed_root_with_info, gate_tree

ArrayLike = Array | float


def relative_volatility(
    model: PropertyPackage, t: ArrayLike, p: ArrayLike, z: Array, *, ref: str | int
) -> Array:
    """Relative volatilities ``alpha_i = K_i / K_ref`` at ``(T, P, z)``.

    K-values are the package's ``phi_i^L(z) / phi_i^V(z)`` at the given
    composition, a standard shortcut estimate that is well defined whether or
    not the feed is two-phase. Differentiable in ``(T, P, z)`` and the package
    parameters.

    Args:
        model: Property package.
        t: Temperature (K).
        p: Pressure (Pa).
        z: Mole fractions.
        ref: Reference component, by name or index.

    Returns:
        The volatilities, shape ``(n,)``.
    """
    z = jnp.asarray(z)
    k = model.k_values(t, p, z, z)
    names = getattr(model, "component_names", ()) or tuple(map(str, range(z.size)))
    return k / k[component_index(names, ref)]


def _require_keys(alpha: Array, lk: int, hk: int) -> None:
    limits.require(
        alpha[lk] > alpha[hk],
        "the light key must be more volatile than the heavy key (alpha[lk] > alpha[hk])",
    )


def fenske_min_stages(d: Array, b: Array, lk: int, hk: int, alpha: Array) -> Array:
    """Fenske minimum number of equilibrium stages at total reflux.

    ``N_min = ln[(d_LK/d_HK)(b_HK/b_LK)] / ln(alpha_LK/alpha_HK)`` where ``d`` and
    ``b`` are the distillate and bottoms component molar flows. Includes the
    reboiler as a stage (the classic Fenske count). The count is infinite if a product
    has none of a key.

    Args:
        d: Component flows of the distillate (mol/s).
        b: Component flows of the bottoms (mol/s).
        lk: Index of the light key component.
        hk: Index of the heavy key component.
        alpha: Relative volatility of each component.

    Returns:
        Minimum number of stages.

    Raises:
        ValueError: If the light key isn't the more volatile one.
    """
    alpha, d, b = jnp.asarray(alpha), jnp.asarray(d), jnp.asarray(b)
    _require_keys(alpha, lk, hk)
    alpha_lk_hk = alpha[lk] / alpha[hk]
    separation = (d[lk] / d[hk]) * (b[hk] / b[lk])
    return jnp.log(separation) / jnp.log(alpha_lk_hk)


def underwood_min_reflux(
    z: Array,
    x_d: Array,
    alpha: Array,
    q: ArrayLike,
    lk: int,
    hk: int,
    *,
    tol: float = 1e-12,
    max_iter: int = 200,
) -> tuple[Array, Array]:
    """Underwood minimum reflux ratio ``R_min`` (constant relative volatility).

    The first Underwood equation, ``sum_i alpha_i z_i / (alpha_i - theta) = 1 - q``, has
    one root ``theta`` between each two neighboring volatilities. The second,
    ``R_min + 1 = sum_i alpha_i x_{i,D} / (alpha_i - theta)``, gives the reflux that each
    root needs. A component between the keys adds a root, and the split needs the largest
    of these refluxes.

    Args:
        z: Feed mole fractions.
        x_d: Distillate mole fractions.
        alpha: Relative volatilities.
        q: Feed thermal quality (1 = saturated liquid, 0 = saturated vapor).
        lk: Light-key component index.
        hk: Heavy-key component index.
        tol: Tolerance on ``theta``, relative to the volatility gap around it.
        max_iter: Iteration cap.

    Returns:
        ``(R_min, theta)``, with the root that sets ``R_min``. Both are differentiable in
        ``(z, x_d, alpha, q)``, and NaN if the feed holds none of a key. A negative
        ``R_min`` means that the split needs no reflux.

    Raises:
        ValueError: If the light key isn't the more volatile one.
    """
    z = jnp.asarray(z, dtype=float)
    x_d = jnp.asarray(x_d, dtype=float)
    alpha = jnp.asarray(alpha, dtype=float)
    _require_keys(alpha, lk, hk)
    quality = jnp.asarray(q, dtype=float)
    return _underwood(z, x_d, alpha, quality, lk, hk, float(tol), int(max_iter))


@partial(compile_kernel, static_argnames=("lk", "hk", "tol", "max_iter"))
def _underwood(
    z: Array, x_d: Array, alpha: Array, quality: Array, lk: int, hk: int, tol: float, max_iter: int
) -> tuple[Array, Array]:
    def equation(s: Array, params: tuple[Array, ...]) -> Array:
        """The first equation at ``lo + s * gap``, multiplied by its two poles.

        The product is finite on the closed interval, negative at 0, and positive at 1.
        """
        z_, alpha_, q_, lo, hi = params
        left, right = s, 1.0 - s
        distance = alpha_ - lo - s * (hi - lo)
        apart = distance != 0.0
        # Only at an end of the interval, at its own pole, does the limit take over.
        factor = jnp.where(
            apart,
            (hi - lo) * left * right / jnp.where(apart, distance, 1.0),
            jnp.where(alpha_ == lo, -right, left),
        )
        return jnp.sum(alpha_ * z_ * factor) - (1.0 - q_) * (hi - lo) * left * right

    present = z > 0.0
    low, high = alpha[hk], alpha[lk]

    def reflux(lo: Array, fed: Array) -> tuple[Array, Array, Array]:
        """The root between ``lo`` and the next volatility, and the reflux it needs."""
        hi = jnp.min(jnp.where(present & (alpha > lo), alpha, jnp.inf))
        used = fed & (lo >= low) & (lo < high) & (hi <= high)
        # An interval that isn't used solves the one above the heavy key instead.
        lo = jnp.where(used, lo, low)
        hi = jnp.where(used, hi, jnp.min(jnp.where(present & (alpha > low), alpha, jnp.inf)))
        solved = bracketed_root_with_info(
            equation,
            (z, alpha, quality, lo, hi),
            jnp.asarray(0.0),
            jnp.asarray(1.0),
            tol,
            max_iter,
        )
        theta = lo + solved.value * (hi - lo)
        away = jnp.where(x_d > 0.0, alpha - theta, 1.0)
        needed = jnp.sum(alpha * x_d / away) - 1.0
        return jnp.where(used, needed, -jnp.inf), theta, solved.report.converged | ~used

    needed, thetas, converged = jax.vmap(reflux)(alpha, present)
    worst = jnp.argmax(needed)
    ok = jnp.all(converged) & present[lk] & present[hk]
    # Mask before gating: a mask on top would discard the gate's derivative.
    r_min, theta = (jnp.where(ok, v[worst], jnp.nan) for v in (needed, thetas))
    r_min, theta = gate_tree((r_min, theta), ok, (z, x_d, alpha, quality))
    return r_min, theta


def gilliland_stages(n_min: ArrayLike, r_min: ArrayLike, r: ArrayLike) -> Array:
    """Actual equilibrium-stage count from Molokanov's fit of the Gilliland correlation.

    With ``X = (R - R_min)/(R + 1)``,

    ``Y = (N - N_min)/(N + 1) = 1 - exp[(1 + 54.4 X)/(11 + 117.2 X) (X - 1)/X^0.5]``

    and ``N = (N_min + Y)/(1 - Y)``. The count grows without limit as ``R`` approaches
    ``R_min``, and approaches ``N_min`` at total reflux.

    Args:
        n_min: Minimum stages (Fenske).
        r_min: Minimum reflux ratio (Underwood).
        r: Reflux ratio.

    Returns:
        The number of equilibrium stages: infinite at ``R_min``, and NaN below it or for a
        negative reflux, where the split can't be made.
    """
    r, r_min, n_min = jnp.asarray(r), jnp.asarray(r_min), jnp.asarray(n_min)
    excess = r - r_min
    inside = (excess > 0.0) & (r >= 0.0)
    x = jnp.where(inside, excess, 1.0) / (r + 1.0)
    # 1 - Y, which vanishes at the minimum reflux.
    rest = jnp.exp((1.0 + 54.4 * x) / (11.0 + 117.2 * x) * (x - 1.0) / jnp.sqrt(x))
    stages = (n_min + 1.0) / rest - 1.0
    return jnp.where(inside, stages, jnp.where((excess == 0.0) & (r >= 0.0), jnp.inf, jnp.nan))


def kirkbride_feed_stage(
    n: ArrayLike,
    z: Array,
    x_d: Array,
    x_b: Array,
    d_total: ArrayLike,
    b_total: ArrayLike,
    lk: int,
    hk: int,
) -> Array:
    """Kirkbride correlation for the number of stages *above* the feed.

    ``log10(N_R/N_S) = 0.206 log10[(z_HK/z_LK)(x_{LK,B}/x_{HK,D})^2 (B/D)]``;
    returns ``N_R`` given the total stage count ``N = N_R + N_S``.

    Args:
        n: Total number of stages.
        z: Mole fractions of the feed.
        x_d: Mole fractions of the distillate.
        x_b: Mole fractions of the bottoms.
        d_total: Distillate flow (mol/s).
        b_total: Bottoms flow (mol/s).
        lk: Index of the light key component.
        hk: Index of the heavy key component.

    Returns:
        Number of stages above the feed.
    """
    flow_ratio = jnp.asarray(b_total) / jnp.asarray(d_total)
    ratio = (z[hk] / z[lk]) * (x_b[lk] / x_d[hk]) ** 2 * flow_ratio
    nr_over_ns = ratio**0.206
    n_s = jnp.asarray(n) / (1.0 + nr_over_ns)
    return jnp.asarray(n) - n_s


class ShortcutResult(NamedTuple):
    """Summary of a Fenske-Underwood-Gilliland shortcut design.

    Attributes:
        n_min: Minimum equilibrium stages at total reflux (Fenske).
        r_min: Minimum reflux ratio (Underwood).
        theta: Underwood common root.
        r: Working reflux ratio used for the Gilliland step.
        n_stages: Actual equilibrium stages (Gilliland).
        feed_stage: Number of stages above the feed (Kirkbride).
    """

    n_min: Array
    r_min: Array
    theta: Array
    r: Array
    n_stages: Array
    feed_stage: Array


def shortcut_column(
    z: Array,
    d: Array,
    b: Array,
    alpha: Array,
    q: ArrayLike,
    lk: int,
    hk: int,
    *,
    reflux: ArrayLike | None = None,
    reflux_factor: ArrayLike = 1.3,
) -> ShortcutResult:
    """Full FUG shortcut design from a feed and a specified product split.

    Args:
        z: Feed mole fractions.
        d: Distillate component molar flows (the chosen split of the feed).
        b: Bottoms component molar flows (``z * F - d`` on a consistent basis).
        alpha: Relative volatilities (to any common reference).
        q: Feed thermal quality (1 = saturated liquid, 0 = saturated vapor).
        lk: Light-key component index.
        hk: Heavy-key component index.
        reflux: Working reflux ratio. If ``None``, ``reflux_factor * R_min`` is used.
        reflux_factor: Multiplier on ``R_min`` when ``reflux`` isn't given.

    Returns:
        A `ShortcutResult`; every field is differentiable in the inputs. The stage counts
        are infinite at the minimum reflux and NaN below it.

    Raises:
        ValueError: If ``d`` and ``b`` don't add up to a feed of composition ``z``, or if
            the light key isn't the more volatile one.
    """
    z = jnp.asarray(z, dtype=float)
    d = jnp.asarray(d, dtype=float)
    b = jnp.asarray(b, dtype=float)
    d_total = jnp.sum(d)
    b_total = jnp.sum(b)
    made = (d + b) / (d_total + b_total)
    limits.require(
        jnp.all((d >= 0.0) & (b >= 0.0)) & jnp.all(jnp.abs(made - z) <= 1e-3),
        "the distillate and bottoms flows must be positive and add up to a feed of composition z",
    )
    x_d = d / d_total
    x_b = b / b_total
    n_min = fenske_min_stages(d, b, lk, hk, alpha)
    r_min, theta = underwood_min_reflux(z, x_d, alpha, q, lk, hk)
    r = reflux_factor * r_min if reflux is None else jnp.asarray(reflux)
    n_stages = gilliland_stages(n_min, r_min, r)
    feed_stage = kirkbride_feed_stage(n_stages, z, x_d, x_b, d_total, b_total, lk, hk)
    return ShortcutResult(
        n_min=n_min,
        r_min=r_min,
        theta=theta,
        r=jnp.asarray(r),
        n_stages=n_stages,
        feed_stage=feed_stage,
    )
