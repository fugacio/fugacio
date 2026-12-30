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

from functools import partial
from typing import Any

import jax.numpy as jnp
from jax import Array

from fugacio.thermo._kernel import compile_kernel
from fugacio.thermo._saturation import SaturationSeed, solve_saturation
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
    classify_single_phase,
    input_report,
    saturation_seed,
    solve_flash,
    wilson_k,
)
from fugacio.thermo.implicit import gate_tree
from fugacio.thermo.saft.parameters import SaftParameters
from fugacio.thermo.saft.properties import (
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
    """Isothermal flash value; NaN when `flash_pt_saft_with_info` reports failure.

    Args:
        params: PC-SAFT parameters.
        t: Temperature (K).
        p: Pressure (Pa).
        z: Overall mole fractions, shape ``(n,)``.
        tc: Critical temperatures (K), for the first estimate only.
        pc: Critical pressures (Pa), for the first estimate only.
        omega: Acentric factors, for the first estimate only.
        tol: Largest residual in ``ln K``.
        max_iter: Largest number of iterations.

    Returns:
        The vapor fraction, the phase compositions, and the K-values.
    """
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
    Rachford-Rice material balance, seeded from Wilson K-values (`solve_flash`). The converged
    ``(beta, x, y)`` is differentiable in ``(T, P, z)`` and the PC-SAFT
    parameters through implicit differentiation of the fixed point.

    Args:
        params: PC-SAFT parameters.
        t: Temperature (K).
        p: Pressure (Pa).
        z: Overall mole fractions, shape ``(n,)``.
        tc: Critical temperatures (K), for the first estimate only.
        pc: Critical pressures (Pa), for the first estimate only.
        omega: Acentric factors, for the first estimate only.
        tol: Largest residual in ``ln K``.
        max_iter: Largest number of iterations.

    Returns:
        The split and its report.
    """
    z = jnp.asarray(z, dtype=float)
    k0 = wilson_k(t, p, tc, pc, omega)
    theta = (params, jnp.asarray(t, dtype=float), jnp.asarray(p, dtype=float), z)

    def phases(theta: Any, x: Array, y: Array) -> tuple[Array, Array, Array]:
        params_, t_, p_, _ = theta
        ln_phi_l, _ = fugacity_and_z(params_, t_, p_, x, "liquid")
        ln_phi_v, z_v = fugacity_and_z(params_, t_, p_, y, "vapor")
        return ln_phi_l, ln_phi_v, z_v

    def single_phase(_: Array) -> Array:
        rho = molar_density(params, theta[1], theta[2], z, phase="vapor")
        return classify_single_phase(z, k0, theta[2] / (rho * R * theta[1]))

    solved = solve_flash(phases, theta, z, k0, single_phase, tol=tol, max_iter=max_iter)
    report = with_status(solved.report, ~input_report(t, p, z), SolveStatus.INVALID_INPUT)
    return FlashSolveResult(gate_tree(solved.value, report.converged, theta), report)


def fugacity_and_z(
    params: SaftParameters, t: Array, p: Array, x: Array, phase: str
) -> tuple[Array, Array]:
    """``(ln phi, Z)`` on a density branch, for the shared saturation solver.

    Args:
        params: PC-SAFT parameters.
        t: Temperature (K).
        p: Pressure (Pa).
        x: Mole fractions, shape ``(n,)``.
        phase: ``"liquid"`` or ``"vapor"``.

    Returns:
        ``(ln phi, Z)``.
    """
    rho = molar_density(params, t, p, x, phase=phase)
    return ln_fugacity_coefficients_at(params, rho, t, p, x), p / (rho * R * t)


@partial(compile_kernel, static_argnames=("bubble",))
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

    Args:
        params: PC-SAFT parameters.
        t: Temperature (K).
        x: Liquid mole fractions, shape ``(n,)``.
        tc: Critical temperatures (K), for the first estimate only.
        pc: Critical pressures (Pa), for the first estimate only.
        omega: Acentric factors, for the first estimate only.

    Returns:
        The pressure (Pa) and the incipient composition, with a report.
    """
    return _saturation_pressure(params, t, x, tc, pc, omega, bubble=True)


def bubble_pressure_saft(
    params: SaftParameters, t: ArrayLike, x: Array, tc: Array, pc: Array, omega: Array
) -> SaturationResult:
    """Bubble pressure and incipient vapor ``(P, y)``; NaN on failure.

    Args:
        params: PC-SAFT parameters.
        t: Temperature (K).
        x: Liquid mole fractions, shape ``(n,)``.
        tc: Critical temperatures (K), for the first estimate only.
        pc: Critical pressures (Pa), for the first estimate only.
        omega: Acentric factors, for the first estimate only.

    Returns:
        The pressure (Pa) and the incipient composition.
    """
    solved = bubble_pressure_saft_with_info(params, t, x, tc, pc, omega)
    return nan_unless_converged(solved.value, solved.report)


def dew_pressure_saft_with_info(
    params: SaftParameters, t: ArrayLike, y: Array, tc: Array, pc: Array, omega: Array
) -> SaturationSolveResult:
    """Dew-point pressure and incipient liquid at fixed ``T``, ``y``.

    The method and the failure reports are those of
    `fugacio.thermo.equilibrium.dew_pressure_eos_with_info`.

    Args:
        params: PC-SAFT parameters.
        t: Temperature (K).
        y: Vapor mole fractions, shape ``(n,)``.
        tc: Critical temperatures (K), for the first estimate only.
        pc: Critical pressures (Pa), for the first estimate only.
        omega: Acentric factors, for the first estimate only.

    Returns:
        The pressure (Pa) and the incipient composition, with a report.
    """
    return _saturation_pressure(params, t, y, tc, pc, omega, bubble=False)


def dew_pressure_saft(
    params: SaftParameters, t: ArrayLike, y: Array, tc: Array, pc: Array, omega: Array
) -> SaturationResult:
    """Dew pressure and incipient liquid ``(P, x)``; NaN on failure.

    Args:
        params: PC-SAFT parameters.
        t: Temperature (K).
        y: Vapor mole fractions, shape ``(n,)``.
        tc: Critical temperatures (K), for the first estimate only.
        pc: Critical pressures (Pa), for the first estimate only.
        omega: Acentric factors, for the first estimate only.

    Returns:
        The pressure (Pa) and the incipient composition.
    """
    solved = dew_pressure_saft_with_info(params, t, y, tc, pc, omega)
    return nan_unless_converged(solved.value, solved.report)


@compile_kernel
def psat_saft_with_info(params: SaftParameters, t: ArrayLike, p_guess: ArrayLike) -> SolveResult:
    """Pure-component saturation pressure (Pa) by equifugacity, from a guess ``p_guess``.

    This is the bubble pressure of a pure feed. It searches from a hundredth to a
    hundred times the guess if Newton's method doesn't converge from the guess
    itself, which is common near the critical point, where a liquid and a vapor
    coexist only in a narrow range of pressures. Above the model's critical
    temperature, the report is ``TRIVIAL``. Converged values are differentiable in
    ``T`` and the PC-SAFT parameters.

    Args:
        params: Single-component PC-SAFT parameter set.
        t: Temperature (K).
        p_guess: Initial pressure estimate (Pa); a Wilson/Antoine value is fine.

    Returns:
        The saturation pressure and its report.

    Raises:
        ValueError: If ``params`` holds more than one component.
    """
    if params.n_components != 1:
        raise ValueError(f"psat_saft needs a single component, not {params.n_components}")
    t, guess = jnp.asarray(t, dtype=float), jnp.asarray(p_guess, dtype=float)
    seed = SaturationSeed(guess, jnp.ones(1), 0.01 * guess, 100.0 * guess)
    p, _, report = solve_saturation(
        fugacity_and_z, params, t, jnp.ones(1), seed, bubble=True, pressure=True
    )
    report = with_status(report, ~((t > 0.0) & (guess > 0.0)), SolveStatus.INVALID_INPUT)
    return SolveResult(gate_tree(p, report.converged, (params, t)), report)


def psat_saft(params: SaftParameters, t: ArrayLike, p_guess: ArrayLike) -> Array:
    """Saturation pressure (Pa); NaN when `psat_saft_with_info` reports failure.

    Args:
        params: PC-SAFT parameters.
        t: Temperature (K).
        p_guess: First estimate of the pressure (Pa).

    Returns:
        Vapor pressure (Pa).
    """
    solved = psat_saft_with_info(params, t, p_guess)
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
