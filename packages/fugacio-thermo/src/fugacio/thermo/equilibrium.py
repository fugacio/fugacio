"""Phase equilibrium on a cubic equation of state: flash and saturation.

This module turns the cubic equation of state (`fugacio.thermo.eos`) into
the equilibrium calculations a process simulator calls:

* `wilson_k`: the classic K-value initial guess;
* `rachford_rice`: the material-balance root for the vapor fraction;
* `flash_pt_with_info`: an isothermal-isobaric vapor-liquid flash;
* `psat_eos_with_info`: pure-component saturation pressure by equifugacity;
* `bubble_pressure_eos_with_info` / `dew_pressure_eos_with_info`: mixture
  saturation pressures and incipient-phase compositions.

Every calculation has a checked ``_with_info`` form that returns its best state
together with a `fugacio.thermo.diagnostics.SolveReport`, and a value-only form
that returns NaN whenever that report fails. A failed solve therefore never
returns a finite number. Converged results carry implicit-function-theorem
derivatives with respect to temperature, pressure, composition, and the model
constants; failed results have nonfinite derivatives.

A two-phase flash can't detect a second liquid. Whether a feed splits at all is
answered by the tangent-plane search in `fugacio.thermo.stability`, which every
property package exposes as ``stability``.
"""

from __future__ import annotations

from collections.abc import Callable
from functools import partial
from typing import Any, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array

from fugacio.thermo._kernel import compile_function, compile_kernel
from fugacio.thermo._saturation import SaturationSeed, solve_saturation
from fugacio.thermo._shapes import checks_fractions
from fugacio.thermo.constants import R
from fugacio.thermo.diagnostics import (
    SolveReport,
    SolveResult,
    SolveStatus,
    nan_unless_converged,
    residual_report,
    with_status,
)
from fugacio.thermo.eos import CubicEOS, ln_phi_mixture, ln_phi_pure, pressure
from fugacio.thermo.implicit import (
    Substitution,
    _parameter_direction,
    attach_rule,
    gate_tree,
    implicit_solution,
    iterate_fixed_point,
)

ArrayLike = Array | float


class FlashResult(NamedTuple):
    """Result of an isothermal-isobaric flash.

    Attributes:
        beta: Vapor molar fraction (mol vapor / mol feed).
        x: Liquid-phase mole fractions (the incipient liquid when ``beta == 1``).
        y: Vapor-phase mole fractions (the incipient vapor when ``beta == 0``).
        k: Equilibrium ratios ``K_i = y_i / x_i`` at the solution.
    """

    beta: Array
    x: Array
    y: Array
    k: Array


class FlashSolveResult(NamedTuple):
    """PT flash and the report of its fixed-point iteration."""

    value: FlashResult
    report: SolveReport


class SaturationResult(NamedTuple):
    """A saturation point and the composition of the incipient phase.

    Attributes:
        value: Saturation pressure (Pa) or temperature (K).
        composition: Incipient-phase mole fractions: the vapor of a bubble
            point or the liquid of a dew point.
    """

    value: Array
    composition: Array


class SaturationSolveResult(NamedTuple):
    """A saturation point and its solve report."""

    value: SaturationResult
    report: SolveReport


def wilson_k(t: ArrayLike, p: ArrayLike, tc: Array, pc: Array, omega: Array) -> Array:
    """Wilson correlation for initial K-values ``K_i = y_i / x_i``.

    ``K_i = (Pc_i / P) * exp[5.373 (1 + omega_i)(1 - Tc_i / T)]``.

    Args:
        t: Temperature (K).
        p: Pressure (Pa).
        tc: Critical temperatures (K).
        pc: Critical pressures (Pa).
        omega: Acentric factors.

    Returns:
        K-values, shape ``(n,)``.
    """
    t = jnp.asarray(t)
    p = jnp.asarray(p)
    return (pc / p) * jnp.exp(5.373 * (1.0 + omega) * (1.0 - tc / t))


def wilson_psat(t: ArrayLike, tc: ArrayLike, pc: ArrayLike, omega: ArrayLike) -> Array:
    """Wilson's vapor-pressure estimate (Pa), an initialization only.

    Args:
        t: Temperature (K).
        tc: Critical temperatures (K).
        pc: Critical pressures (Pa).
        omega: Acentric factors.

    Returns:
        Vapor pressures (Pa).
    """
    t = jnp.asarray(t, dtype=float)
    return jnp.asarray(pc) * jnp.exp(5.373 * (1.0 + jnp.asarray(omega)) * (1.0 - tc / t))


def _rr_residual(beta: Array, z: Array, k: Array) -> Array:
    return jnp.sum(z * (k - 1.0) / (1.0 + beta * (k - 1.0)))


@compile_function()
def rachford_rice(z: Array, k: Array) -> Array:
    """Solve the Rachford-Rice equation for the vapor fraction ``beta``.

    Returns ``beta`` clamped to ``[0, 1]``: ``0`` for a subcooled liquid, ``1``
    for a superheated vapor, and the interior root otherwise. The residual
    ``sum_i z_i (K_i - 1) / (1 + beta (K_i - 1))`` is monotonically decreasing in
    ``beta`` on ``(0, 1)``, so a bisection is used for the interior root.

    Args:
        z: Overall mole fractions, shape ``(n,)``.
        k: K-values ``y_i / x_i``, shape ``(n,)``.

    Returns:
        Molar vapor fraction, from 0 to 1.
    """
    z = jnp.asarray(z)
    k = jnp.asarray(k)
    beta = _bisect_rachford_rice(*jax.lax.stop_gradient((z, k)))
    return attach_rule(_rachford_rice_rule, beta, (z, k))


def _bisect_rachford_rice(z: Array, k: Array) -> Array:
    f0 = _rr_residual(jnp.asarray(0.0), z, k)
    f1 = _rr_residual(jnp.asarray(1.0), z, k)

    def body(carry: tuple[Array, Array, Array]) -> tuple[Array, Array, Array]:
        lo, hi, i = carry
        mid = 0.5 * (lo + hi)
        f_mid = _rr_residual(mid, z, k)
        lo_new = jnp.where(f_mid > 0.0, mid, lo)
        hi_new = jnp.where(f_mid > 0.0, hi, mid)
        return lo_new, hi_new, i + 1

    lo, hi, _ = jax.lax.while_loop(
        lambda c: c[2] < 80,
        body,
        (jnp.asarray(0.0), jnp.asarray(1.0), jnp.asarray(0)),
    )
    beta_interior = jnp.where(jnp.any(jnp.isnan(z) | jnp.isnan(k)), jnp.nan, 0.5 * (lo + hi))
    return jnp.where(f0 <= 0.0, 0.0, jnp.where(f1 >= 0.0, 1.0, beta_interior))


def _rachford_rice_rule(beta: Array, inputs: tuple[Array, Array], directions: Any) -> Array:
    z, k = inputs
    f0 = _rr_residual(jnp.asarray(0.0), z, k)
    f1 = _rr_residual(jnp.asarray(1.0), z, k)
    interior = (f0 > 0.0) & (f1 < 0.0)
    # With every K at one, any fraction solves the equation and this slope is zero.
    f_beta = jnp.where(interior, jax.grad(_rr_residual, argnums=0)(beta, z, k), 1.0)
    direction = _parameter_direction(
        lambda b, both: _rr_residual(b, *both), beta, inputs, directions
    )
    return jnp.where(interior, -direction / f_beta, 0.0)


#: ``max |ln K|`` below which a converged K-iteration is the trivial solution.
_TRIVIAL_LN_K = 1.0e-6


def classify_single_phase(z: Array, k_wilson: Array, z_factor: Array) -> Array:
    """Vapor fraction, 0 or 1, of a feed whose K-values collapsed onto one.

    The Rachford-Rice residual at ``K = 1`` is zero on both ends, so ``beta`` alone
    can't tell a superheated vapor from a subcooled liquid. The Wilson K-values decide
    instead: the feed is a vapor if it lies below its Wilson dew pressure
    (``sum z_i (K_i - 1) / K_i >= 0``) and a liquid if above its Wilson bubble
    pressure (``sum z_i (K_i - 1) <= 0``). If Wilson claims two phases where
    the rigorous iteration found one, the compressibility factor of the single
    root decides (``Z > 0.5`` is vapor-like).

    Args:
        z: Overall mole fractions, shape ``(n,)``.
        k_wilson: Wilson's K-values at the state, shape ``(n,)``.
        z_factor: Compressibility factor of the feed.

    Returns:
        1 for a vapor, 0 for a liquid.
    """
    f0 = jnp.sum(z * (k_wilson - 1.0))
    f1 = jnp.sum(z * (k_wilson - 1.0) / k_wilson)
    return jnp.where(f1 >= 0.0, 1.0, jnp.where(f0 <= 0.0, 0.0, jnp.where(z_factor > 0.5, 1.0, 0.0)))


def phase_compositions(z: Array, k: Array, beta: Array) -> tuple[Array, Array]:
    """Liquid and vapor compositions from the material balance at ``(K, beta)``.

    A present phase's composition follows from Rachford-Rice. An absent phase
    is the incipient trial phase, normalized so both are mole fractions.

    Args:
        z: Overall mole fractions, shape ``(n,)``.
        k: K-values ``y_i / x_i``, shape ``(n,)``.
        beta: Molar vapor fraction.

    Returns:
        ``(x, y)``, each of shape ``(n,)``.
    """
    denom = 1.0 + beta * (k - 1.0)
    x = z / denom
    y = k * x
    x = jnp.where(beta >= 1.0, x / jnp.sum(x), x)
    y = jnp.where(beta <= 0.0, y / jnp.sum(y), y)
    return x, y


#: How far the sum of a composition may be from one. It's wide enough for rounded
#: fractions and finite differences, and narrow enough to catch flows or percentages.
COMPOSITION_TOLERANCE = 1e-3


def input_report(t: ArrayLike, p: ArrayLike, z: Array) -> Array:
    """Whether ``(T, P, z)`` is a physical state specification.

    Mole fractions must add up to one within `COMPOSITION_TOLERANCE`.

    Args:
        t: Temperature (K).
        p: Pressure (Pa).
        z: Overall mole fractions, shape ``(n,)``.

    Returns:
        Whether it is.
    """
    t = jnp.asarray(t)
    p = jnp.asarray(p)
    z = jnp.asarray(z)
    return (
        jnp.isfinite(t)
        & jnp.isfinite(p)
        & (t > 0)
        & (p > 0)
        & jnp.all(jnp.isfinite(z))
        & jnp.all(z >= 0)
        & (jnp.abs(jnp.sum(z) - 1.0) <= COMPOSITION_TOLERANCE)
    )


#: Compressibility factor below which a "vapor" is really a second liquid.
_LIQUID_LIKE_Z = 0.3
#: Purity of the liquid that a restarted flash begins with.
_RESTART_PURITY = 0.95

#: ``(theta, x, y) -> (ln phi of the liquid, ln phi and Z of the vapor)`` for a trial
#: liquid ``x`` and a trial vapor ``y``.
PhaseFn = Callable[[Any, Array, Array], tuple[Array, Array, Array]]


class _Trial(NamedTuple):
    """What a flash learns from one evaluation of its two trial phases."""

    beta: Array
    liquid: Array  # molar Gibbs energy over RT, without the pure ideal gases
    vapor: Array
    z_vapor: Array
    potential: Array  # chemical potential of each component in the liquid, likewise

    @property
    def gibbs(self) -> Array:
        return (1.0 - self.beta) * self.liquid + self.beta * self.vapor


def solve_flash(
    phases: PhaseFn,
    theta: Any,
    z: Array,
    k0: Array,
    single_phase: Callable[[Array, Array], Array],
    *,
    tol: float,
    max_iter: int,
) -> FlashSolveResult:
    """Vapor-liquid flash by successive substitution, for any pair of phase models.

    A substitution from one estimate can end in a single phase although the feed
    splits, above all where the liquid is very nonideal. So a single-phase end isn't
    accepted at once: the flash starts again from a liquid close to each pure
    component. A split is accepted if it has a lower Gibbs energy than the feed as one
    phase, and the feed is one phase if no start finds such a split.

    A split can also have the wrong liquid, such as an organic one where an aqueous one
    is more stable. So a liquid close to each pure component is held against it, and if
    that one lowers the Gibbs energy, the flash starts from there too, and keeps the
    better split. An end with two liquids isn't accepted from a restart, because this
    flash has no name for the second one.

    Args:
        phases: Fugacity coefficients of the two trial phases (`PhaseFn`).
        theta: Differentiable parameters of ``phases``.
        z: Overall mole fractions, which must also be the last entry of ``theta``.
        k0: First estimate of the K-values.
        single_phase: Gives the vapor fraction of a feed whose two trial phases became
            identical, from the one that the K-values gave and the ``Z`` of the trial vapor.
        tol: Largest residual in ``ln K``.
        max_iter: Largest number of substitutions per start.

    Returns:
        The split and its report. The derivative comes from the converged equations.
    """

    def g(ln_k: Array, parameters: Any) -> tuple[Array, _Trial]:
        feed = parameters[-1]
        k = jnp.exp(ln_k)
        # Normalized trial phases: a no-op at an interior Rachford-Rice root, and
        # the incipient phase of a single-phase feed (where the unnormalized
        # ``z / K`` would make a phase model see a non-composition).
        beta = rachford_rice(feed, k)
        x, y = phase_compositions(feed, k, beta)
        x, y = x / jnp.sum(x), y / jnp.sum(y)
        ln_phi_l, ln_phi_v, z_vapor = phases(parameters, x, y)

        def gibbs(w: Array, ln_phi: Array) -> Array:
            present = w > 0.0
            return jnp.sum(
                jnp.where(present, w * (jnp.log(jnp.where(present, w, 1.0)) + ln_phi), 0)
            )

        potential = ln_phi_l + jnp.log(jnp.where(x > 0.0, x, 1.0))
        trial = _Trial(beta, gibbs(x, ln_phi_l), gibbs(y, ln_phi_v), z_vapor, potential)
        return ln_phi_l - ln_phi_v, trial

    frozen = jax.lax.stop_gradient(theta)
    feed = frozen[-1]
    n = feed.shape[0]
    starts = jax.lax.stop_gradient(jnp.log(k0))[None]
    if n > 1:
        liquids = _RESTART_PURITY * jnp.eye(n) + (1.0 - _RESTART_PURITY) * feed
        restarts = jnp.log(jnp.clip(feed / liquids, 1e-10, 1e10))
        # An absent component can't form a liquid, so its start repeats the first one.
        restarts = jnp.where((feed > 0.0)[:, None], restarts, starts)
        starts = jnp.concatenate([starts, restarts])

    def trivial(ln_k: Array) -> Array:
        return jnp.max(jnp.where(feed > 0.0, jnp.abs(ln_k), 0.0)) < _TRIVIAL_LN_K

    def splits(end: Substitution, index: Array, feed_phases: _Trial) -> Array:
        trial = end.aux
        converged = jnp.max(jnp.abs(end.residual)) <= tol
        interior = (trial.beta > 0.0) & (trial.beta < 1.0) & ~trivial(end.x)
        one_phase = jnp.fmin(feed_phases.liquid, feed_phases.vapor)
        lower = ~(trial.gibbs > one_phase + 1e-10 * (1.0 + jnp.abs(one_phase)))
        vapor = (index == 0) | (trial.z_vapor > _LIQUID_LIKE_Z)
        return converged & interior & lower & vapor

    def unstable(start: Substitution, best: Substitution) -> Array:
        """Whether the liquid of a start lowers the Gibbs energy of the best split."""
        k = jnp.exp(start.x)
        w = phase_compositions(feed, k, start.aux.beta)[0]
        return start.aux.liquid - w @ best.aux.potential / jnp.sum(w) < -1e-7

    def lower_energy(new: Substitution, best: Substitution) -> Array:
        return new.aux.gibbs < best.aux.gibbs - 1e-10 * (1.0 + jnp.abs(best.aux.gibbs))

    end, split, feed_phases = iterate_fixed_point(
        lambda ln_k: g(ln_k, frozen),
        starts,
        splits,
        tol=tol,
        max_iter=max_iter,
        probe=jnp.zeros_like(feed),
        challenge=unstable,
        better=lower_energy,
    )
    beta = end.aux.beta
    unresolved = jnp.max(jnp.abs(end.residual)) > tol
    inside = (beta > 0.0) & (beta < 1.0)
    # The trial composition of an absent phase can alternate between two density branches
    # forever. The feed is one phase all the same, and its K-values don't matter. The
    # same holds for a split that the Gibbs energy rules out.
    k_next = jnp.exp(end.x + end.residual)
    same = jnp.where(
        beta <= 0.0,
        _rr_residual(jnp.asarray(0.0), feed, k_next) <= 0.0,
        _rr_residual(jnp.asarray(1.0), feed, k_next) >= 0.0,
    )
    alternating = unresolved & ~inside & same
    ruled_out = ~unresolved & inside & ~split & ~trivial(end.x)
    lowest = jnp.where(feed_phases.liquid <= feed_phases.vapor, 0.0, 1.0)
    beta = jnp.where(ruled_out, lowest, beta)
    single = alternating | ruled_out
    ln_k = jnp.where(single, 0.0, end.x)
    residual = jnp.where(single, 0.0, end.residual)
    report = residual_report(residual, tol, iterations=end.iterations, step_norm=end.step_norm)

    k = jnp.exp(implicit_solution(lambda u, th: g(u, th)[0] - u, ln_k, theta, report.converged))
    collapsed = jnp.where(single, beta, single_phase(beta, end.aux.z_vapor))
    beta = jnp.where(trivial(ln_k), collapsed, rachford_rice(z, k))
    x, y = phase_compositions(z, k, beta)
    value = gate_tree(FlashResult(beta=beta, x=x, y=y, k=k), report.converged, theta)
    return FlashSolveResult(value, report)


_LIQUID_VAPOR = np.array([False, True])


def _cubic_fugacities(
    eos: CubicEOS, state: tuple[Any, ...], w: Array, vapor: np.ndarray
) -> tuple[Array, Array]:
    """``ln phi`` and ``Z`` of several phases, one per row, from one compiled copy.

    ``state`` is ``(T, P, Tc, Pc, omega, kij)``.
    """
    t, p, tc, pc, omega, kij = state

    def one(x: Array, gas: Array) -> tuple[Array, Array]:
        return ln_phi_mixture(eos, t, p, x, tc, pc, omega, phase=gas, kij=kij)

    return jax.vmap(one)(w, jnp.asarray(vapor))


def flash_pt(
    eos: CubicEOS,
    t: ArrayLike,
    p: ArrayLike,
    z: Array,
    tc: Array,
    pc: Array,
    omega: Array,
    *,
    kij: Array | None = None,
    tol: float = 1e-12,
    max_iter: int = 300,
) -> FlashResult:
    """Isothermal flash value; NaN when `flash_pt_with_info` reports failure.

    Args:
        eos: Cubic equation of state, such as `fugacio.thermo.PR`.
        t: Temperature (K).
        p: Pressure (Pa).
        z: Overall mole fractions, shape ``(n,)``.
        tc: Critical temperatures (K).
        pc: Critical pressures (Pa).
        omega: Acentric factors.
        kij: Binary interaction matrix of the cubic equation, shape ``(n, n)``. ``None``
            means zeros.
        tol: Largest residual in ``ln K``, or in the logarithm of the pressure.
        max_iter: Largest number of iterations.

    Returns:
        The vapor fraction, the phase compositions, and the K-values.
    """
    solved = flash_pt_with_info(eos, t, p, z, tc, pc, omega, kij=kij, tol=tol, max_iter=max_iter)
    return nan_unless_converged(solved.value, solved.report)


@compile_function("eos", "tol", "max_iter")
def flash_pt_with_info(
    eos: CubicEOS,
    t: ArrayLike,
    p: ArrayLike,
    z: Array,
    tc: Array,
    pc: Array,
    omega: Array,
    *,
    kij: Array | None = None,
    tol: float = 1e-12,
    max_iter: int = 300,
) -> FlashSolveResult:
    """Isothermal-isobaric vapor-liquid flash by successive substitution.

    Solves the equal-fugacity conditions ``phi_i^L x_i = phi_i^V y_i`` together
    with the Rachford-Rice material balance, starting from Wilson K-values and, before
    it settles for one phase, from other liquids (`solve_flash`). The phase of a feed
    whose K-values collapse onto one is decided by `classify_single_phase`. The
    converged state is differentiable with
    respect to ``(T, P, z, ...)`` via implicit differentiation of the fixed point.
    This flash considers one liquid and one vapor; test the result's stability
    when a second liquid can form.

    Args:
        eos: Cubic equation of state, such as `fugacio.thermo.PR`.
        t: Temperature (K).
        p: Pressure (Pa).
        z: Overall mole fractions, shape ``(n,)``.
        tc: Critical temperatures (K).
        pc: Critical pressures (Pa).
        omega: Acentric factors.
        kij: Binary interaction matrix of the cubic equation, shape ``(n, n)``. ``None``
            means zeros.
        tol: Largest residual in ``ln K``, or in the logarithm of the pressure.
        max_iter: Largest number of iterations.

    Returns:
        The split and its report.
    """
    z = jnp.asarray(z)
    tc = jnp.asarray(tc)
    pc = jnp.asarray(pc)
    omega = jnp.asarray(omega)
    n = z.shape[0]
    kij_arr = jnp.zeros((n, n)) if kij is None else jnp.asarray(kij)
    k0 = wilson_k(t, p, tc, pc, omega)
    theta = (jnp.asarray(t, dtype=float), jnp.asarray(p, dtype=float), tc, pc, omega, kij_arr, z)

    def phases(theta: Any, x: Array, y: Array) -> tuple[Array, Array, Array]:
        ln_phi, z_ = _cubic_fugacities(eos, theta[:-1], jnp.stack([x, y]), _LIQUID_VAPOR)
        return ln_phi[0], ln_phi[1], z_[1]

    def single_phase(_: Array, z_vapor: Array) -> Array:
        return classify_single_phase(z, k0, z_vapor)

    solved = solve_flash(phases, theta, z, k0, single_phase, tol=tol, max_iter=max_iter)
    report = with_status(solved.report, ~input_report(t, p, z), SolveStatus.INVALID_INPUT)
    return FlashSolveResult(gate_tree(solved.value, report.converged, theta), report)


# --------------------------------------------------------------------------- #
# Pure-component saturation
# --------------------------------------------------------------------------- #


def _psat_terms(eos: CubicEOS, ln_p: Array, theta: Any) -> tuple[Array, tuple[Array, Array]]:
    """Equifugacity residual in ``ln P``, whether the roots coincide, and ``Z^V``."""
    t, tc, pc, omega = theta
    p = jnp.exp(ln_p)
    ln_phi_l, z_l = ln_phi_pure(eos, t, p, tc, pc, omega, phase="liquid")
    ln_phi_v, z_v = ln_phi_pure(eos, t, p, tc, pc, omega, phase="vapor")
    single = jnp.abs(z_v - z_l) <= 1e-9 * jnp.maximum(jnp.abs(z_v), 1e-12)
    return ln_phi_l - ln_phi_v, (single, z_v)


#: Distances from the critical temperature, over it, below which the pressure on the critical
#: isochore starts the search for a saturation pressure, and below which it is that pressure.
_NEAR_CRITICAL, _AT_CRITICAL = 1e-2, 1e-6


def _critical_volume(eos: CubicEOS, tc: Array, pc: Array) -> Array:
    """Molar volume (m^3/mol) at the critical point of the equation."""
    return (1.0 + (1.0 - eos.u) * eos.omega_b) / 3.0 * R * tc / pc


def _critical_isochore(eos: CubicEOS, t: Array, tc: Array, pc: Array, omega: Array) -> Array:
    """Pressure (Pa) at the critical volume, which ``Psat`` approaches as ``(1 - T/Tc)**2``."""
    volume = _critical_volume(eos, tc, pc)
    return pressure(eos, t, volume, jnp.ones(1), tc[None], pc[None], omega[None])


@compile_function("eos")
def psat_eos_with_info(
    eos: CubicEOS,
    t: ArrayLike,
    tc: ArrayLike,
    pc: ArrayLike,
    omega: ArrayLike,
    *,
    tol: float = 1e-10,
    max_iter: int = 100,
) -> SolveResult:
    """Pure-component saturation pressure (Pa) from the EOS by equifugacity.

    Solves ``ln phi^L(T, P) = ln phi^V(T, P)`` for ``ln P`` by Newton's method
    from the Wilson estimate. A trial pressure outside the three-root region has
    coincident liquid and vapor roots, where the residual vanishes trivially;
    such a step is redirected toward the coexistence region instead of being
    accepted. Close to the critical temperature, that region is too narrow for the
    Wilson estimate to hit, and the search starts from the pressure on the critical
    isochore. Within a millionth of ``tc``, the two agree to ten digits, and that
    pressure is the answer. The loop stops on its own recorded convergence flag, so
    scalar and vectorized evaluations follow identical arithmetic.

    At or above the critical temperature no saturation pressure exists: the
    report is ``OUT_OF_DOMAIN`` and the value is the (differentiable) Wilson
    extrapolation, a usable initialization but not a property. Keeping that
    value finite lets a mixture model carry an absent supercritical component
    without poisoning derivatives. A converged value is differentiable in ``T``
    and the critical constants (Clapeyron's implicit derivative); failures
    inside the domain have nonfinite derivatives.

    Args:
        eos: Cubic equation of state.
        t: Temperature (K).
        tc: Critical temperature (K).
        pc: Critical pressure (Pa).
        omega: Acentric factor.
        tol: Residual tolerance on ``ln phi^L - ln phi^V``.
        max_iter: Newton iteration cap.

    Returns:
        The saturation pressure and its report.
    """
    t = jnp.asarray(t, dtype=float)
    tc = jnp.asarray(tc, dtype=float)
    pc = jnp.asarray(pc, dtype=float)
    omega = jnp.asarray(omega, dtype=float)
    in_domain = (t > 0.0) & (t < tc) & jnp.isfinite(t)
    # Every lane (including vectorized supercritical ones) solves inside the
    # domain, so a discarded solve never contributes a nonfinite derivative.
    distance = 1.0 - jax.lax.stop_gradient(t / tc)
    at_critical = in_domain & (distance < _AT_CRITICAL)
    params = (jnp.where(in_domain & ~at_critical, t, 0.9 * tc), tc, pc, omega)
    theta = jax.lax.stop_gradient(params)
    isochore = _critical_isochore(eos, t, tc, pc, omega)
    near = in_domain & ~at_critical & (distance < _NEAR_CRITICAL)
    start = jnp.where(near, isochore, wilson_psat(*params))
    ln_p0 = jnp.log(jax.lax.stop_gradient(start))
    critical_volume = _critical_volume(eos, *theta[1:3])

    # The first pass (``i < 0``) evaluates the estimate, so the model is compiled once.
    def cond(carry: tuple) -> Array:
        *_, i, done = carry
        return (i < 0) | (~done & (i < max_iter))

    def body(carry: tuple) -> tuple:
        ln_p, r, slope, single, z_v, below, above, i, _ = carry
        newton = jnp.clip(-r / jnp.where(jnp.abs(slope) > 1e-300, slope, -1.0), -3.0, 3.0)
        # One real root: a vapor-like volume means P is below the coexistence
        # window, a liquid-like one that it's above it. Between the two, bisect.
        low = z_v * R * theta[0] / jnp.exp(ln_p) > critical_volume
        below = jnp.where(single & low, jnp.maximum(below, ln_p), below)
        above = jnp.where(single & ~low, jnp.minimum(above, ln_p), above)
        escape = jnp.where(low, 0.7, -0.7)
        escape = jnp.where(jnp.isfinite(above - below), 0.5 * (below + above) - ln_p, escape)
        step = jnp.where(single | ~jnp.isfinite(newton), escape, newton)
        ln_p = ln_p + jnp.where(i < 0, 0.0, step)
        (r, (single, z_v)), slope = jax.value_and_grad(
            lambda x: _psat_terms(eos, x, theta), has_aux=True
        )(ln_p)
        done = ((jnp.abs(r) <= tol) & ~single) | ~jnp.isfinite(r)
        return ln_p, r, slope, single, z_v, below, above, i + 1, done

    zero, no = jnp.zeros_like(ln_p0), jnp.asarray(False)
    unknown = jnp.full_like(ln_p0, jnp.inf)
    ln_p, r, _, single, *_, iterations, _ = jax.lax.while_loop(
        cond, body, (ln_p0, zero, zero, no, zero, -unknown, unknown, jnp.asarray(-1), no)
    )
    solve = residual_report(jnp.atleast_1d(r), tol, iterations=iterations)
    solve = with_status(solve, single, SolveStatus.TRIVIAL)
    ln_psat = implicit_solution(
        lambda x, th: jnp.atleast_1d(_psat_terms(eos, x[0], th)[0]),
        jnp.atleast_1d(ln_p),
        params,
        solve.converged,
    )[0]
    value = jnp.where(at_critical, isochore, jnp.exp(ln_psat))
    value = jnp.where(in_domain, value, wilson_psat(t, tc, pc, omega))
    report = with_status(solve, ~in_domain, SolveStatus.OUT_OF_DOMAIN)
    return SolveResult(value, report)


def psat_eos(
    eos: CubicEOS,
    t: ArrayLike,
    tc: ArrayLike,
    pc: ArrayLike,
    omega: ArrayLike,
    *,
    tol: float = 1e-10,
    max_iter: int = 100,
) -> Array:
    """Saturation pressure (Pa); NaN when `psat_eos_with_info` reports failure.

    Args:
        eos: Cubic equation of state, such as `fugacio.thermo.PR`.
        t: Temperature (K).
        tc: Critical temperatures (K).
        pc: Critical pressures (Pa).
        omega: Acentric factors.
        tol: Largest residual in ``ln K``, or in the logarithm of the pressure.
        max_iter: Largest number of iterations.

    Returns:
        Vapor pressure (Pa).
    """
    solved = psat_eos_with_info(eos, t, tc, pc, omega, tol=tol, max_iter=max_iter)
    return nan_unless_converged(solved.value, solved.report)


# --------------------------------------------------------------------------- #
# Mixture saturation points
# --------------------------------------------------------------------------- #


def saturation_seed(
    given: ArrayLike,
    feed: Array,
    tc: Array,
    pc: Array,
    omega: Array,
    *,
    bubble: bool,
    pressure: bool,
    bracket: tuple[ArrayLike, ArrayLike] | None = None,
) -> SaturationSeed:
    """Wilson's estimate of a saturation point, to start `solve_saturation`.

    Args:
        given: The given temperature (K) or pressure (Pa).
        feed: Mole fractions of the saturated phase.
        tc: Critical temperatures (K).
        pc: Critical pressures (Pa).
        omega: Acentric factors.
        bubble: Whether ``feed`` is a liquid at its bubble point, rather than a
            vapor at its dew point.
        pressure: Whether to estimate the pressure, rather than the temperature.
        bracket: Temperature range (K) to search; only for a temperature.

    Returns:
        The estimate, and the limits of the search.
    """

    def excess(t: Array, p: ArrayLike) -> Array:
        """``ln sum K x`` of a liquid or ``-ln sum y / K`` of a vapor; it rises with ``t``."""
        k = wilson_k(t, p, tc, pc, omega)
        return jnp.log(jnp.sum(feed * k)) if bubble else -jnp.log(jnp.sum(feed / k))

    if pressure:
        t = jnp.asarray(given, dtype=float)
        p = 1e5 * jnp.exp(excess(t, 1e5))
        return SaturationSeed(
            p, wilson_k(t, p, tc, pc, omega), jnp.minimum(1e3, 0.1 * p), jnp.asarray(5e8)
        )
    assert bracket is not None
    p = jnp.asarray(given, dtype=float)
    lower, upper = (jnp.asarray(end, dtype=float) for end in bracket)

    def halve(_: int, ends: tuple[Array, Array]) -> tuple[Array, Array]:
        middle = 0.5 * (ends[0] + ends[1])
        above = excess(middle, p) > 0.0
        return jnp.where(above, ends[0], middle), jnp.where(above, middle, ends[1])

    left, right = jax.lax.fori_loop(0, 40, halve, (lower, upper))
    t = 0.5 * (left + right)
    return SaturationSeed(t, wilson_k(t, p, tc, pc, omega), lower, upper)


@partial(compile_kernel, static_argnames=("eos", "bubble"))
def _eos_saturation_pressure(
    eos: CubicEOS,
    t: ArrayLike,
    feed: Array,
    tc: Array,
    pc: Array,
    omega: Array,
    kij: Array | None,
    *,
    bubble: bool,
) -> SaturationSolveResult:
    t = jnp.asarray(t, dtype=float)
    feed, tc, pc, omega = (jnp.asarray(v, dtype=float) for v in (feed, tc, pc, omega))

    def fugacity(
        params: Any, t_: Array, p_: Array, w: Array, vapor: np.ndarray
    ) -> tuple[Array, Array]:
        return _cubic_fugacities(eos, (t_, p_, *params), w, vapor)

    seed = saturation_seed(t, feed, tc, pc, omega, bubble=bubble, pressure=True)
    params = (tc, pc, omega, kij)
    p, other, report = solve_saturation(
        fugacity, params, t, feed, seed, bubble=bubble, pressure=True
    )
    report = with_status(report, ~input_report(t, 1.0, feed), SolveStatus.INVALID_INPUT)
    value = gate_tree(SaturationResult(p, other), report.converged, (params, t, feed))
    return SaturationSolveResult(value, report)


@checks_fractions
def bubble_pressure_eos_with_info(
    eos: CubicEOS,
    t: ArrayLike,
    x: Array,
    tc: Array,
    pc: Array,
    omega: Array,
    *,
    kij: Array | None = None,
) -> SaturationSolveResult:
    """Bubble-point pressure and incipient vapor composition at fixed ``T``, ``x``.

    Successive substitution and Newton's method from Wilson's estimate, with a
    search for the two-phase envelope if they don't reach a genuine bubble point.
    Above the mixture's critical temperature, no bubble point exists: the report
    is ``TRIVIAL`` where the liquid and vapor become identical, or ``INFEASIBLE``
    where the envelope has only dew points.

    Args:
        eos: Cubic equation of state, such as `fugacio.thermo.PR`.
        t: Temperature (K).
        x: Liquid mole fractions, shape ``(n,)``.
        tc: Critical temperatures (K).
        pc: Critical pressures (Pa).
        omega: Acentric factors.
        kij: Binary interaction matrix of the cubic equation, shape ``(n, n)``. ``None``
            means zeros.

    Returns:
        The pressure (Pa) and the incipient composition, with a report.
    """
    return _eos_saturation_pressure(eos, t, x, tc, pc, omega, kij, bubble=True)


def bubble_pressure_eos(
    eos: CubicEOS,
    t: ArrayLike,
    x: Array,
    tc: Array,
    pc: Array,
    omega: Array,
    *,
    kij: Array | None = None,
) -> SaturationResult:
    """Bubble pressure and incipient vapor ``(P, y)``; NaN on failure.

    Args:
        eos: Cubic equation of state, such as `fugacio.thermo.PR`.
        t: Temperature (K).
        x: Liquid mole fractions, shape ``(n,)``.
        tc: Critical temperatures (K).
        pc: Critical pressures (Pa).
        omega: Acentric factors.
        kij: Binary interaction matrix of the cubic equation, shape ``(n, n)``. ``None``
            means zeros.

    Returns:
        The pressure (Pa) and the incipient composition.
    """
    solved = bubble_pressure_eos_with_info(eos, t, x, tc, pc, omega, kij=kij)
    return nan_unless_converged(solved.value, solved.report)


@checks_fractions
def dew_pressure_eos_with_info(
    eos: CubicEOS,
    t: ArrayLike,
    y: Array,
    tc: Array,
    pc: Array,
    omega: Array,
    *,
    kij: Array | None = None,
) -> SaturationSolveResult:
    """Dew-point pressure and incipient liquid composition at fixed ``T``, ``y``.

    The dew-point counterpart of `bubble_pressure_eos_with_info`. Between the
    critical temperature and the cricondentherm, a mixture has two dew
    pressures, and this is the lower one.

    Args:
        eos: Cubic equation of state, such as `fugacio.thermo.PR`.
        t: Temperature (K).
        y: Vapor mole fractions, shape ``(n,)``.
        tc: Critical temperatures (K).
        pc: Critical pressures (Pa).
        omega: Acentric factors.
        kij: Binary interaction matrix of the cubic equation, shape ``(n, n)``. ``None``
            means zeros.

    Returns:
        The pressure (Pa) and the incipient composition, with a report.
    """
    return _eos_saturation_pressure(eos, t, y, tc, pc, omega, kij, bubble=False)


def dew_pressure_eos(
    eos: CubicEOS,
    t: ArrayLike,
    y: Array,
    tc: Array,
    pc: Array,
    omega: Array,
    *,
    kij: Array | None = None,
) -> SaturationResult:
    """Dew pressure and incipient liquid ``(P, x)``; NaN on failure.

    Args:
        eos: Cubic equation of state, such as `fugacio.thermo.PR`.
        t: Temperature (K).
        y: Vapor mole fractions, shape ``(n,)``.
        tc: Critical temperatures (K).
        pc: Critical pressures (Pa).
        omega: Acentric factors.
        kij: Binary interaction matrix of the cubic equation, shape ``(n, n)``. ``None``
            means zeros.

    Returns:
        The pressure (Pa) and the incipient composition.
    """
    solved = dew_pressure_eos_with_info(eos, t, y, tc, pc, omega, kij=kij)
    return nan_unless_converged(solved.value, solved.report)
