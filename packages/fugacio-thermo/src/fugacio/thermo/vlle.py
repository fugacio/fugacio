"""Three-phase vapor-liquid-liquid equilibrium (VLLE).

When a vapor coexists with two partially miscible liquids (the heterogeneous
azeotropes that make water/organic distillation and decantation work), neither a
two-phase VLE flash nor an LLE flash alone suffices. VLLE couples them: a vapor
``V`` and two liquids ``I`` and ``II`` all at equal temperature, pressure, and
component fugacity.

Following Michelsen, both non-reference phases are referred to liquid ``I`` through
two sets of K-values,

    K_i^V = y_i / x_i^I = gamma_i^I f_i^{0,L} / (phi_i^V P),
    K_i^L = x_i^II / x_i^I = gamma_i^I / gamma_i^II,

so the material balance gives ``x_i^I = z_i / D_i`` with
``D_i = 1 + beta_V (K_i^V - 1) + beta_II (K_i^L - 1)``. The two phase fractions
``(beta_V, beta_II)`` solve the pair of Rachford-Rice equations
``sum_i z_i (K_i^V - 1)/D_i = 0`` and ``sum_i z_i (K_i^L - 1)/D_i = 0`` (a small
2x2 Newton with an analytic Jacobian), and the K-values are updated from the
fugacity equalities until consistent.

The flash is seeded from a VLE flash followed by a stability-driven split of its
liquid. When no three-phase solution exists (the Rachford-Rice root leaves the
phase-fraction simplex) the flash reports ``INFEASIBLE`` rather than clipping
phase fractions away from their compositions: use the two-phase VLE or LLE
flash there. A converged three-phase state is differentiable through the fixed
point.
"""

from __future__ import annotations

from collections.abc import Callable
from functools import partial
from typing import TYPE_CHECKING, Any, NamedTuple

import jax
import jax.numpy as jnp
from jax import Array

from fugacio.thermo._kernel import compile_function, compile_kernel
from fugacio.thermo.activity.models import ActivityModel
from fugacio.thermo.diagnostics import (
    SolveReport,
    SolveStatus,
    nan_unless_converged,
    residual_report,
    with_status,
)
from fugacio.thermo.eos import PR, CubicEOS
from fugacio.thermo.equilibrium import input_report, rachford_rice
from fugacio.thermo.gammaphi import (
    flash_pt_gamma_with_info,
    gamma_phi_k_values,
    reference_domain,
)
from fugacio.thermo.implicit import (
    fixed_point_with_info,
    gate_tree,
    implicit_solution,
    scanned_root_with_info,
)
from fugacio.thermo.lle import flash_lle_with_info, unstable_composition
from fugacio.thermo.stability import StabilityResult
from fugacio.thermo.vapor_pressure import VaporPressure, given_or_estimated, settle_vapor_pressure

if TYPE_CHECKING:
    from fugacio.thermo.package import PropertyPackage

ArrayLike = Array | float


class HeterogeneousAzeotrope(NamedTuple):
    """A binary heterogeneous (two-liquid) azeotrope at fixed pressure.

    Attributes:
        t: Azeotrope temperature (K).
        x_i: Composition of liquid ``I``, which has less of component 1.
        x_ii: Composition of liquid ``II``.
        y: Common vapor composition in equilibrium with *both* liquids.
    """

    t: Array
    x_i: Array
    x_ii: Array
    y: Array


class VLLEResult(NamedTuple):
    """Result of a three-phase vapor-liquid-liquid flash.

    Attributes:
        beta_v: Vapor mole fraction of the feed.
        beta_l1: Mole fraction in liquid ``I`` (the reference liquid).
        beta_l2: Mole fraction in liquid ``II``.
        y: Vapor composition.
        x_i: Liquid ``I`` composition.
        x_ii: Liquid ``II`` composition.
        three_phase: ``True`` when all three phase fractions are strictly positive.
    """

    beta_v: Array
    beta_l1: Array
    beta_l2: Array
    y: Array
    x_i: Array
    x_ii: Array
    three_phase: Array


class VLLESolveResult(NamedTuple):
    """Three-phase flash and its report."""

    value: VLLEResult
    report: SolveReport


def _two_phase_rr(z: Array, kv: Array, kl: Array, iters: int = 80) -> Array:
    """Solve the 2x2 Rachford-Rice system for ``(beta_V, beta_II)`` robustly.

    The pair ``(f1, f2)`` is the gradient of the convex Michelsen objective
    ``Q = -sum_i z_i ln D_i`` on the polytope ``{D_i > 0}``, so a Newton step in the
    *descent* direction, capped to keep every ``D_i`` strictly positive, converges
    globally without the overshoot that plagues an unguarded Newton. Starts from
    the feasible origin ``(0, 0)`` where ``D_i = 1``.
    """
    cv = kv - 1.0
    cl = kl - 1.0

    def body(_: int, beta: Array) -> Array:
        d = 1.0 + beta[0] * cv + beta[1] * cl
        d = jnp.maximum(d, 1e-300)
        f1 = jnp.sum(z * cv / d)
        f2 = jnp.sum(z * cl / d)
        h11 = jnp.sum(z * cv * cv / d**2) + 1e-12
        h12 = jnp.sum(z * cv * cl / d**2)
        h22 = jnp.sum(z * cl * cl / d**2) + 1e-12
        det = h11 * h22 - h12 * h12
        det = jnp.where(jnp.abs(det) < 1e-30, 1e-30, det)
        # Newton step on the convex objective: H delta = (f1, f2).
        dv = (h22 * f1 - h12 * f2) / det
        d2 = (-h12 * f1 + h11 * f2) / det
        # Cap the step so no D_i crosses zero (feasibility line search, closed form).
        c_dir = dv * cv + d2 * cl
        ratio = jnp.where(c_dir < 0.0, -d / c_dir, jnp.inf)
        lam = jnp.minimum(1.0, 0.99 * jnp.min(ratio))
        return beta + lam * jnp.array([dv, d2])

    return jax.lax.fori_loop(0, iters, body, jnp.zeros(2))


def _two_phases(z: Array, ln_k: Array) -> tuple[Array, Array]:
    """The normalized compositions that ``ln K`` splits the feed into."""
    k = jnp.exp(ln_k)
    first = z / (1.0 + rachford_rice(z, k) * (k - 1.0))
    return first / jnp.sum(first), k * first / jnp.sum(k * first)


def _solve_three_phases(
    k_values: Callable[[Any, Array, Array, Array], tuple[Array, Array]],
    theta: Any,
    z: Array,
    seed: Array,
    tol: float,
    max_iter: int,
) -> tuple[VLLEResult, SolveReport]:
    """Three phases that satisfy ``k_values``, from the seed ``(ln K^V, ln K^L)``.

    ``k_values(theta, x_i, x_ii, y)`` gives both sets of ``ln K``. The solution is
    differentiable in ``theta``, whose fourth item is the feed.
    """

    def phases(z_: Array, kv: Array, kl: Array) -> tuple[Array, Array, Array, Array, Array]:
        beta = _two_phase_rr(z_, kv, kl)
        d = 1.0 + beta[0] * (kv - 1.0) + beta[1] * (kl - 1.0)
        return beta[0], beta[1], z_ / d, kl * z_ / d, kv * z_ / d

    def g(state: Array, theta: Any) -> Array:
        _, _, x_i, x_ii, y = phases(theta[3], jnp.exp(state[0]), jnp.exp(state[1]))
        return jnp.stack(k_values(theta, x_i / jnp.sum(x_i), x_ii / jnp.sum(x_ii), y / jnp.sum(y)))

    solved = fixed_point_with_info(g, theta, jnp.nan_to_num(seed), tol, max_iter)
    bv, b2, x_i, x_ii, y = phases(z, jnp.exp(solved.value[0]), jnp.exp(solved.value[1]))
    b1 = 1.0 - bv - b2
    # The unclipped root: every phase fraction must be a fraction.
    three_phase = (bv > 1e-9) & (b1 > 1e-9) & (b2 > 1e-9)
    # Material balance and normalization of every phase (the inner 2x2
    # Rachford-Rice solve must have converged for the phases to be fractions).
    closure = residual_report(
        jnp.concatenate(
            (
                b1 * x_i + b2 * x_ii + bv * y - z,
                jnp.stack([jnp.sum(x_i) - 1.0, jnp.sum(x_ii) - 1.0, jnp.sum(y) - 1.0]),
            )
        ),
        1e-9,
    )
    report = with_status(solved.report, ~closure.converged, SolveStatus.MAX_ITERATIONS)
    report = with_status(report, ~three_phase, SolveStatus.INFEASIBLE)
    value = VLLEResult(
        beta_v=bv, beta_l1=b1, beta_l2=b2, y=y, x_i=x_i, x_ii=x_ii, three_phase=three_phase
    )
    return value, report


@compile_function(
    "eos", "vapor", "poynting", "phi_saturation", "tol", "max_iter", prepare=settle_vapor_pressure
)
def flash_vlle_with_info(
    model: ActivityModel,
    t: ArrayLike,
    p: ArrayLike,
    z: Array,
    tc: Array,
    pc: Array,
    omega: Array,
    *,
    eos: CubicEOS = PR,
    kij: Array | None = None,
    vapor: str = "ideal",
    poynting: bool = False,
    phi_saturation: bool = False,
    vapor_pressure: VaporPressure | None = None,
    tol: float = 1e-11,
    max_iter: int = 300,
) -> VLLESolveResult:
    """Isothermal-isobaric three-phase (V-L-L) flash of feed ``z`` at ``(T, P)``.

    Seeds a vapor/liquid split from the gamma-phi VLE flash and a
    liquid/liquid split of its liquid from `fugacio.thermo.lle.flash_lle_with_info`,
    then drives both K-value sets to consistency with a 2x2 Rachford-Rice inner
    solve. Phase fractions and compositions come from the same root, so the
    returned state always closes the material balance.

    Args:
        model: Liquid activity model.
        t: Temperature (K).
        p: Pressure (Pa).
        z: Overall mole fractions, shape ``(n,)``.
        tc: Critical temperatures (K).
        pc: Critical pressures (Pa).
        omega: Acentric factors.
        eos: Cubic equation of state, such as `fugacio.thermo.PR`.
        kij: Binary interaction matrix of an EOS vapor.
        vapor: ``"ideal"`` for an ideal-gas vapor, or ``"eos"`` for one from ``eos``.
        poynting: Whether to correct the liquid for pressures above its vapor pressure.
        phi_saturation: Whether to correct the liquid for its vapor's nonideality at saturation.
        vapor_pressure: Vapor pressures of the components. ``None`` estimates them from the
            critical constants, with a warning.
        tol: Convergence tolerance.
        max_iter: Largest number of iterations.

    Returns:
        The state and its report. The report is ``INFEASIBLE`` (and the value
        must not be used) when the converged root has a phase fraction outside
        ``[0, 1]``, i.e., the feed isn't three-phase at ``(T, P)``.
    """
    z = jnp.asarray(z)
    source = given_or_estimated(vapor_pressure, tc, pc, omega)
    options: dict[str, Any] = {
        "eos": eos,
        "kij": kij,
        "vapor": vapor,
        "poynting": poynting,
        "phi_saturation": phi_saturation,
    }
    vle = flash_pt_gamma_with_info(
        model, t, p, z, tc, pc, omega, vapor_pressure=source, **options
    ).value
    x_bulk = jnp.where(vle.beta < 1.0, vle.x, z)
    split = flash_lle_with_info(model, t, x_bulk).value
    kv0 = jax.lax.stop_gradient(vle.y / jnp.clip(split.x_i, 1e-12, None))
    kl0 = jax.lax.stop_gradient(split.k)
    theta = (
        model,
        jnp.asarray(t, dtype=float),
        jnp.asarray(p, dtype=float),
        z,
        tc,
        pc,
        omega,
        source,
    )

    def k_values(theta: Any, x_i: Array, x_ii: Array, y: Array) -> tuple[Array, Array]:
        model_, t_, p_, _, tc_, pc_, omega_, source_ = theta
        kv = gamma_phi_k_values(
            model_, t_, p_, x_i, y, tc_, pc_, omega_, vapor_pressure=source_, **options
        )
        return jnp.log(kv), model_.ln_gamma(x_i, t_) - model_.ln_gamma(x_ii, t_)

    seed = jnp.stack([jnp.log(jnp.clip(kv0, 1e-10, 1e10)), jnp.log(jnp.clip(kl0, 1e-10, 1e10))])
    value, report = _solve_three_phases(k_values, theta, z, seed, tol, max_iter)
    report = with_status(report, ~reference_domain(t, z, source), SolveStatus.OUT_OF_DOMAIN)
    report = with_status(report, ~input_report(t, p, z), SolveStatus.INVALID_INPUT)
    return VLLESolveResult(gate_tree(value, report.converged, theta), report)


def _by_volume(value: VLLEResult, pkg: PropertyPackage, t: Array, p: Array) -> VLLEResult:
    """The same phases, with the one of the largest molar volume as the vapor.

    The iteration can move the phases past each other. A phase with a single density root
    satisfies the equations under any label.
    """

    def volume(w: Array) -> Array:
        w = jax.lax.stop_gradient(w)
        both = jnp.stack([pkg.volume(t, p, w, phase=b) for b in ("liquid", "vapor")])
        gibbs = jnp.stack([pkg.ln_phi(t, p, w, phase=b) @ w for b in ("liquid", "vapor")])
        return both[jnp.argmin(jnp.where(jnp.isfinite(gibbs), gibbs, jnp.inf))]

    phases = jnp.stack([value.y, value.x_i, value.x_ii])
    amounts = jnp.stack([value.beta_v, value.beta_l1, value.beta_l2])
    vapor = jnp.argmax(jax.vmap(volume)(phases))
    order = jnp.stack([vapor, jnp.where(vapor == 1, 0, 1), jnp.where(vapor == 2, 0, 2)])
    phases, amounts = phases[order], amounts[order]
    return VLLEResult(
        beta_v=amounts[0],
        beta_l1=amounts[1],
        beta_l2=amounts[2],
        y=phases[0],
        x_i=phases[1],
        x_ii=phases[2],
        three_phase=value.three_phase,
    )


@compile_function("tol", "max_iter")
def flash_vlle_package_with_info(
    pkg: PropertyPackage,
    t: ArrayLike,
    p: ArrayLike,
    z: Array,
    *,
    tol: float = 1e-11,
    max_iter: int = 300,
) -> VLLESolveResult:
    """Three-phase flash with any property package, such as Peng-Robinson for wet gas.

    One model describes all three phases, so a component can be above its critical
    temperature. The two-phase flash gives two of the phases, and the stability search
    on them gives the third. If that flash finds only one phase and it's unstable, it's
    split in two first. The phase with the largest molar volume is the vapor.

    Args:
        pkg: Property package.
        t: Temperature (K).
        p: Pressure (Pa).
        z: Overall mole fractions, shape ``(n,)``.
        tol: Convergence tolerance on the logarithms of the K-values.
        max_iter: Largest number of iterations.

    Returns:
        The state and its report. The report is ``INFEASIBLE``, as in
        `flash_vlle_with_info`, if the feed isn't three-phase at ``(T, P)``.
    """
    z = jnp.asarray(z, dtype=float)
    t, p = jnp.asarray(t, dtype=float), jnp.asarray(p, dtype=float)
    theta = (pkg, t, p, z)
    fixed, t0, p0, z0 = jax.lax.stop_gradient(theta)

    def lowest(w: Array) -> tuple[Array, Array]:
        """``ln phi`` and volume of a composition on its branch with the lower Gibbs energy."""
        ln_phi, volume = (
            jnp.stack(pair)
            for pair in zip(
                *(
                    (fixed.ln_phi(t0, p0, w, phase=b), fixed.volume(t0, p0, w, phase=b))
                    for b in ("liquid", "vapor")
                ),
                strict=True,
            )
        )
        gibbs = ln_phi @ w
        best = jnp.argmin(jnp.where(jnp.isfinite(gibbs), gibbs, jnp.inf))
        return ln_phi[best], volume[best]

    def ln_ratio(a: Array, b: Array) -> Array:
        return jnp.log(jnp.maximum(a, 1e-30)) - jnp.log(jnp.maximum(b, 1e-30))

    def split(pair: Array) -> Array:
        """Two phases of the feed, by substitution from a phase and an unstable trial."""

        def proceed(carry: tuple[Array, Array, Array]) -> Array:
            _, change, i = carry
            return (change > 1e-6) & (i < 200)

        def substitute(carry: tuple[Array, Array, Array]) -> tuple[Array, Array, Array]:
            ln_k, _, i = carry
            a, b = _two_phases(z0, ln_k)
            following = lowest(a)[0] - lowest(b)[0]
            return following, jnp.max(jnp.abs(following - ln_k)), i + 1

        first = (ln_ratio(pair[1], pair[0]), jnp.asarray(jnp.inf), jnp.asarray(0))
        return jnp.stack(_two_phases(z0, jax.lax.while_loop(proceed, substitute, first)[0]))

    def search(carry: tuple[Array, Array], _: None) -> tuple[tuple[Array, Array], StabilityResult]:
        """Test both phases. A single unstable phase is split for the next test."""
        pair, single = carry
        trials = jax.vmap(lambda w: fixed.stability(t0, p0, w))(pair)
        worst = jax.tree_util.tree_map(lambda v: v[jnp.argmin(trials.tpd)], trials)
        worst = worst._replace(converged=jnp.all(trials.converged))
        seeds = jnp.stack([pair[0], worst.trial])
        pair = jax.lax.cond(single & ~worst.stable, split, lambda _: pair, seeds)
        return (pair, jnp.asarray(False)), worst

    two = fixed.flash_pt(t0, p0, z0)
    present = jnp.stack(
        [jnp.where(two.beta < 1.0, two.x, z0), jnp.where(two.beta > 0.0, two.y, z0)]
    )
    single = (two.beta <= 0.0) | (two.beta >= 1.0)
    (pair, _), tests = jax.lax.scan(search, (present, single), None, length=2)
    third = jax.tree_util.tree_map(lambda v: v[-1], tests)

    # The branch of a phase with a single root says nothing about what it is.
    candidates = jnp.concatenate([pair, third.trial[None]])
    vapor = jnp.argmax(jax.vmap(lambda w: lowest(w)[1])(candidates))
    y, *liquids = candidates[(vapor + jnp.arange(3)) % 3]
    # Refer the K-values to the liquid that keeps them small, such as the oil beside water.
    reach = [jnp.maximum(jnp.max(ln_ratio(y, b)), jnp.max(ln_ratio(a, b))) for a, b in
             (liquids[::-1], liquids)]  # fmt: skip
    first, second = (jnp.where(reach[0] <= reach[1], a, b) for a, b in (liquids, liquids[::-1]))
    kv0, kl0 = ln_ratio(y, first), ln_ratio(second, first)

    def k_values(theta: Any, x_i: Array, x_ii: Array, y: Array) -> tuple[Array, Array]:
        pkg_, t_, p_, _ = theta
        reference = pkg_.ln_phi(t_, p_, x_i, phase="liquid")
        return (
            reference - pkg_.ln_phi(t_, p_, y, phase="vapor"),
            reference - pkg_.ln_phi(t_, p_, x_ii, phase="liquid"),
        )

    value, report = _solve_three_phases(k_values, theta, z, jnp.stack([kv0, kl0]), tol, max_iter)
    value = _by_volume(value, pkg, t0, p0)
    # Two copies of one phase also balance, and so do phases that would rather merge.
    found = jnp.stack([value.y, value.x_i, value.x_ii])
    apart = jnp.min(jnp.max(jnp.abs(found - jnp.roll(found, 1, axis=0)), axis=1))
    report = with_status(report, ~(apart > 1e-6), SolveStatus.INFEASIBLE)
    settled = jnp.where(third.converged, SolveStatus.INFEASIBLE, SolveStatus.MAX_ITERATIONS)
    report = with_status(report, third.stable, settled)
    report = with_status(report, ~pkg.in_domain(t, p, z), SolveStatus.OUT_OF_DOMAIN)
    report = with_status(report, ~input_report(t, p, z), SolveStatus.INVALID_INPUT)
    return VLLESolveResult(gate_tree(value, report.converged, theta), report)


def flash_vlle(
    model: ActivityModel,
    t: ArrayLike,
    p: ArrayLike,
    z: Array,
    tc: Array,
    pc: Array,
    omega: Array,
    **options: Any,
) -> VLLEResult:
    """Three-phase flash value; NaN when `flash_vlle_with_info` reports failure.

    Args:
        model: Liquid activity model.
        t: Temperature (K).
        p: Pressure (Pa).
        z: Overall mole fractions, shape ``(n,)``.
        tc: Critical temperatures (K).
        pc: Critical pressures (Pa).
        omega: Acentric factors.
        **options: Options of `flash_vlle_with_info`.

    Returns:
        The fractions and compositions of the three phases.
    """
    solved = flash_vlle_with_info(model, t, p, z, tc, pc, omega, **options)
    return nan_unless_converged(solved.value, solved.report)


def heterogeneous_azeotrope(
    model: ActivityModel,
    p: ArrayLike,
    tc: Array,
    pc: Array,
    omega: Array,
    *,
    vapor_pressure: VaporPressure | None = None,
    feed: ArrayLike | None = None,
    t_min: float = 250.0,
    t_max: float = 500.0,
    tol: float = 1e-9,
    max_iter: int = 200,
) -> HeterogeneousAzeotrope:
    """Binary heterogeneous azeotrope: the boiling temperature of two conjugate liquids.

    Inside a miscibility gap the two conjugate liquids have equal component
    activities (``a_i = x_i gamma_i`` matches across the LLE tie-line), so they
    necessarily boil to the *same* vapor ``y_i = a_i Psat_i / P``. The
    heterogeneous azeotrope is the temperature at which that shared vapor's total
    pressure ``sum_i a_i Psat_i`` reaches the system pressure ``P``, a single,
    well-posed scalar root, located on a scanned bracket and
    differentiable in ``P`` and the model parameters.

    Args:
        model: Liquid activity model.
        p: Pressure (Pa).
        tc: Critical temperatures (K).
        pc: Critical pressures (Pa).
        omega: Acentric factors.
        vapor_pressure: Vapor pressures of the components. ``None`` estimates them from the
            critical constants, with a warning.
        feed: Mole fraction of component 1 in a feed inside the miscibility gap. ``None`` finds one
            at every temperature.
        t_min: Lower end of the search (K).
        t_max: Upper end of the search (K).
        tol: Convergence tolerance.
        max_iter: Largest number of iterations.

    Returns:
        A `HeterogeneousAzeotrope` (the temperature, both liquid
        compositions, and the common vapor), or NaN when no two-liquid boiling
        point exists on ``[t_min, t_max]``.
    """
    source = given_or_estimated(vapor_pressure, tc, pc, omega)
    return _heterogeneous_azeotrope(model, p, source, feed, t_min, t_max, tol, max_iter)


#: Temperatures in each pass of the search for a heterogeneous azeotrope, and passes. The
#: last ones are less than 0.02 K apart.
_POINTS, _NARROWINGS = 12, 4


@partial(compile_kernel, static_argnames=("tol", "max_iter"))
def _heterogeneous_azeotrope(
    model: ActivityModel,
    p: ArrayLike,
    source: VaporPressure,
    feed: ArrayLike | None,
    t_min: ArrayLike,
    t_max: ArrayLike,
    tol: float,
    max_iter: int,
) -> HeterogeneousAzeotrope:
    """`heterogeneous_azeotrope` with the vapor pressures at hand."""

    def activities(t: Array, model_: ActivityModel) -> tuple[Array, Array, Array]:
        x1 = unstable_composition(model_, t) if feed is None else feed
        split = flash_lle_with_info(model_, t, jnp.asarray([x1, 1.0 - x1]))
        # Only a genuine two-liquid split defines a heterogeneous azeotrope.
        ok = split.report.converged & (split.value.psi > 0) & (split.value.psi < 1)
        a = split.value.x_i * jnp.exp(model_.ln_gamma(split.value.x_i, t))
        return jnp.where(ok, a, jnp.nan), split.value.x_i, split.value.x_ii

    def residual(t: Array, params: Any) -> Array:
        p_, model_, source_ = params
        a, _, _ = activities(t, model_)
        psat = source_.pressure(t)
        valid = reference_domain(t, jnp.full(2, 0.5), source_)
        return jnp.where(valid, jnp.log(jnp.sum(a * psat) / p_), jnp.nan)

    params = (jnp.asarray(p, dtype=float), model, source)
    searched = jax.lax.stop_gradient(params)

    def narrow(ends: Array, _: None) -> tuple[Array, None]:
        """Close in on the first cell whose left end doesn't boil yet, and whose right end may.

        The gap can end inside the cell, and the right end then has no pressure.
        """
        grid = jnp.linspace(ends[0], ends[1], _POINTS)
        excess = jax.vmap(lambda t: residual(t, searched))(grid)
        found = (excess[:-1] <= 0.0) & ~(excess[1:] <= 0.0)
        cell = jnp.argmax(found)
        inside = jnp.stack([grid[cell], grid[cell + 1]])
        return jnp.where(jnp.any(found), inside, ends), None

    ends = jnp.stack([jnp.asarray(t_min, dtype=float), jnp.asarray(t_max, dtype=float)])
    ends, _ = jax.lax.scan(narrow, ends, None, length=_NARROWINGS)
    solved = scanned_root_with_info(residual, searched, ends[0], ends[1], tol, max_iter, points=2)
    _, x_i, x_ii = activities(solved.value, searched[1])

    def equilibrium(state: Array, params_: Any) -> Array:
        """Equal activities in both liquids, whose vapor has the system pressure."""
        p_, model_, source_ = params_
        t, first, second = state
        a, b = jnp.stack([first, 1.0 - first]), jnp.stack([second, 1.0 - second])
        ln_a = jnp.log(a) + model_.ln_gamma(a, t)
        psat = source_.pressure(t)
        gap = ln_a - jnp.log(b) - model_.ln_gamma(b, t)
        return jnp.append(gap, jnp.log(jnp.sum(jnp.exp(ln_a) * psat) / p_))

    # The nested search needs no derivative: the equations at its root have one.
    liquids = jnp.sort(jnp.stack([x_i[0], x_ii[0]]))
    root = jax.lax.stop_gradient(jnp.concatenate([solved.value[None], liquids]))
    t_star, first, second = implicit_solution(equilibrium, root, params, solved.report.converged)
    x_i = jnp.stack([first, 1.0 - first])
    x_ii = jnp.stack([second, 1.0 - second])
    psat = source.pressure(t_star)
    y = x_i * jnp.exp(model.ln_gamma(x_i, t_star)) * psat
    result = HeterogeneousAzeotrope(t=t_star, x_i=x_i, x_ii=x_ii, y=y / jnp.sum(y))
    return nan_unless_converged(result, solved.report)
