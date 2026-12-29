"""PC-SAFT phase equilibrium: flash, bubble/dew points, and saturation.

These routines mirror the cubic-EOS equilibrium layer
(`fugacio.thermo.equilibrium`) one-for-one, swapping the cubic fugacity
coefficient for the PC-SAFT one (`fugacio.thermo.saft.properties`). Each has a
checked ``_with_info`` form returning a `fugacio.thermo.diagnostics.SolveReport`
and a value-only form that returns NaN when the report fails. Converged results
are differentiable, by the implicit function theorem, with respect to
temperature, pressure, composition, *and* the PC-SAFT parameters, which is
what lets `fugacio.thermo.saft.regression` fit a binary ``k_ij`` to VLE data by
gradient descent.

Wilson K-values seed the flashes, so the routines accept the critical constants
``(tc, pc, omega)`` for the seed only; the equilibrium itself is entirely
PC-SAFT. Phase stability is tested by every property package's ``stability``
method (`fugacio.thermo.stability`).
"""

from __future__ import annotations

from typing import Any

import jax.numpy as jnp
from jax import Array

from fugacio.thermo._saturation import solve_saturation
from fugacio.thermo.constants import R
from fugacio.thermo.diagnostics import (
    SolveResult,
    SolveStatus,
    nan_unless_converged,
    with_status,
)
from fugacio.thermo.equilibrium import (
    FlashResult,
    FlashSolveResult,
    SaturationResult,
    SaturationSolveResult,
    classify_trivial,
    input_report,
    phase_compositions,
    rachford_rice,
    saturation_seed,
    wilson_k,
)
from fugacio.thermo.implicit import fixed_point_with_info, gate_tree, newton_root_with_info
from fugacio.thermo.saft.parameters import SaftParameters
from fugacio.thermo.saft.properties import (
    ln_fugacity_coefficients,
    ln_fugacity_coefficients_at,
    molar_density,
)

ArrayLike = Array | float


def flash_pt_saft(
    params: SaftParameters,
    t: ArrayLike,
    p: ArrayLike,
    z: Array,
    tc: Array,
    pc: Array,
    omega: Array,
    *,
    tol: float = 1e-12,
    max_iter: int = 300,
) -> FlashResult:
    """Isothermal flash value; NaN when `flash_pt_saft_with_info` reports failure."""
    solved = flash_pt_saft_with_info(params, t, p, z, tc, pc, omega, tol=tol, max_iter=max_iter)
    return nan_unless_converged(solved.value, solved.report)


def flash_pt_saft_with_info(
    params: SaftParameters,
    t: ArrayLike,
    p: ArrayLike,
    z: Array,
    tc: Array,
    pc: Array,
    omega: Array,
    *,
    tol: float = 1e-12,
    max_iter: int = 300,
) -> FlashSolveResult:
    """Isothermal-isobaric vapor-liquid flash on PC-SAFT by successive substitution.

    Solves the equal-fugacity conditions ``phi_i^L x_i = phi_i^V y_i`` with the
    Rachford-Rice material balance, seeded from Wilson K-values. The converged
    ``(beta, x, y)`` is differentiable in ``(T, P, z)`` and the PC-SAFT
    parameters through implicit differentiation of the fixed point.
    """
    z = jnp.asarray(z, dtype=float)
    k0 = wilson_k(t, p, tc, pc, omega)
    theta = (params, jnp.asarray(t, dtype=float), jnp.asarray(p, dtype=float), z)

    def g(ln_k: Array, theta: Any) -> Array:
        params_, t_, p_, z_ = theta
        k = jnp.exp(ln_k)
        beta = rachford_rice(z_, k)
        denom = 1.0 + beta * (k - 1.0)
        x = z_ / denom
        y = k * x
        # Normalize the trial phases before the (composition-sensitive) PC-SAFT
        # density solve. At the interior Rachford-Rice root both phases already
        # sum to one, so this is a no-op there; it only regularizes the
        # incipient phase when the feed is single-phase (beta pinned at 0 or 1),
        # where the unnormalized ``z / K`` would otherwise drive the density
        # root - and the K-iteration - to diverge.
        x = x / jnp.sum(x)
        y = y / jnp.sum(y)
        ln_phi_l = ln_fugacity_coefficients(params_, t_, p_, x, phase="liquid")
        ln_phi_v = ln_fugacity_coefficients(params_, t_, p_, y, phase="vapor")
        return ln_phi_l - ln_phi_v

    solved = fixed_point_with_info(g, jnp.log(k0), theta, tol, max_iter)
    k = jnp.exp(solved.value)
    beta = rachford_rice(z, k)
    t_arr, p_arr = theta[1], theta[2]
    z_single = p_arr / (molar_density(params, t_arr, p_arr, z, phase="vapor") * R * t_arr)
    beta = classify_trivial(z, k, beta, k0, z_single)
    x, y = phase_compositions(z, k, beta)
    report = with_status(solved.report, ~input_report(t, p, z), SolveStatus.INVALID_INPUT)
    value = gate_tree(FlashResult(beta=beta, x=x, y=y, k=k), report.converged, theta)
    return FlashSolveResult(value, report)


def fugacity_and_z(
    params: SaftParameters, t: Array, p: Array, x: Array, phase: str
) -> tuple[Array, Array]:
    """``(ln phi, Z)`` on a density branch, for the shared saturation solver."""
    rho = molar_density(params, t, p, x, phase=phase)
    return ln_fugacity_coefficients_at(params, rho, t, p, x), p / (rho * R * t)


def _saturation_pressure(
    params: SaftParameters,
    t: ArrayLike,
    feed: Array,
    tc: Array,
    pc: Array,
    omega: Array,
    *,
    bubble: bool,
) -> SaturationSolveResult:
    t, feed = jnp.asarray(t, dtype=float), jnp.asarray(feed, dtype=float)
    seed = saturation_seed(t, feed, tc, pc, omega, bubble=bubble, pressure=True)
    p, other, report = solve_saturation(
        fugacity_and_z, params, t, feed, seed, bubble=bubble, pressure=True
    )
    report = with_status(report, ~input_report(t, 1.0, feed), SolveStatus.INVALID_INPUT)
    value = gate_tree(SaturationResult(p, other), report.converged, (params, t, feed))
    return SaturationSolveResult(value, report)


def bubble_pressure_saft_with_info(
    params: SaftParameters, t: ArrayLike, x: Array, tc: Array, pc: Array, omega: Array
) -> SaturationSolveResult:
    """Bubble-point pressure and incipient vapor at fixed ``T``, ``x``.

    The method and the failure reports are those of
    `fugacio.thermo.equilibrium.bubble_pressure_eos_with_info`.
    """
    return _saturation_pressure(params, t, x, tc, pc, omega, bubble=True)


def bubble_pressure_saft(
    params: SaftParameters, t: ArrayLike, x: Array, tc: Array, pc: Array, omega: Array
) -> SaturationResult:
    """Bubble pressure and incipient vapor ``(P, y)``; NaN on failure."""
    solved = bubble_pressure_saft_with_info(params, t, x, tc, pc, omega)
    return nan_unless_converged(solved.value, solved.report)


def dew_pressure_saft_with_info(
    params: SaftParameters, t: ArrayLike, y: Array, tc: Array, pc: Array, omega: Array
) -> SaturationSolveResult:
    """Dew-point pressure and incipient liquid at fixed ``T``, ``y``.

    The method and the failure reports are those of
    `fugacio.thermo.equilibrium.dew_pressure_eos_with_info`.
    """
    return _saturation_pressure(params, t, y, tc, pc, omega, bubble=False)


def dew_pressure_saft(
    params: SaftParameters, t: ArrayLike, y: Array, tc: Array, pc: Array, omega: Array
) -> SaturationResult:
    """Dew pressure and incipient liquid ``(P, x)``; NaN on failure."""
    solved = dew_pressure_saft_with_info(params, t, y, tc, pc, omega)
    return nan_unless_converged(solved.value, solved.report)


def _psat_residual(params: SaftParameters, t: Array, p: Array) -> Array:
    x = jnp.ones(1)
    ln_phi_l = ln_fugacity_coefficients(params, t, p, x, phase="liquid")[0]
    ln_phi_v = ln_fugacity_coefficients(params, t, p, x, phase="vapor")[0]
    return ln_phi_l - ln_phi_v


def psat_saft_with_info(
    params: SaftParameters,
    t: ArrayLike,
    p_guess: ArrayLike,
    *,
    tol: float = 1e-11,
    max_iter: int = 100,
) -> SolveResult:
    """Pure-component saturation pressure (Pa) by equifugacity, from a guess ``p_guess``.

    Solves ``ln phi^L(T, P) = ln phi^V(T, P)`` for ``P`` with a checked Newton
    iteration in ``ln P``. ``params`` must hold a *single* component. A pressure
    where the liquid and vapor density branches coincide satisfies the
    residual trivially and is reported as ``TRIVIAL``, not as a saturation
    point. Converged values are differentiable in ``T`` and the PC-SAFT
    parameters through the Clapeyron-like implicit derivative.

    Args:
        params: Single-component PC-SAFT parameter set.
        t: Temperature (K).
        p_guess: Initial pressure estimate (Pa); a Wilson/Antoine value is fine.
        tol: Residual tolerance on ``ln phi^L - ln phi^V``.
        max_iter: Newton iteration cap.

    Returns:
        The saturation pressure and its report.
    """
    t = jnp.asarray(t, dtype=float)

    def residual(ln_p: Array, theta: tuple[SaftParameters, Array]) -> Array:
        params_, t_ = theta
        return _psat_residual(params_, t_, jnp.exp(ln_p))

    solved = newton_root_with_info(
        residual, (params, t), jnp.log(jnp.asarray(p_guess, dtype=float)), tol, max_iter
    )
    p = jnp.exp(solved.value)
    one = jnp.ones(1)
    rho_l = molar_density(params, t, p, one, phase="liquid")
    rho_v = molar_density(params, t, p, one, phase="vapor")
    trivial = jnp.abs(rho_l - rho_v) <= 1e-6 * jnp.abs(rho_l)
    report = with_status(solved.report, trivial, SolveStatus.TRIVIAL)
    return SolveResult(gate_tree(p, report.converged, (params, t)), report)


def psat_saft(
    params: SaftParameters,
    t: ArrayLike,
    p_guess: ArrayLike,
    *,
    tol: float = 1e-11,
    max_iter: int = 100,
) -> Array:
    """Saturation pressure (Pa); NaN when `psat_saft_with_info` reports failure."""
    solved = psat_saft_with_info(params, t, p_guess, tol=tol, max_iter=max_iter)
    return nan_unless_converged(solved.value, solved.report)


__all__ = [
    "bubble_pressure_saft",
    "bubble_pressure_saft_with_info",
    "dew_pressure_saft",
    "dew_pressure_saft_with_info",
    "flash_pt_saft",
    "flash_pt_saft_with_info",
    "psat_saft",
    "psat_saft_with_info",
]
