"""Vapor-liquid saturation of a reference Helmholtz EOS (Maxwell construction).

At saturation the two coexisting densities satisfy mechanical and chemical
equilibrium:

    P(rho_liquid, T) = P(rho_vapor, T)      and
    g(rho_liquid, T) = g(rho_vapor, T),

a 2x2 root problem in ``(ln delta_liquid, ln delta_vapor)`` solved by the
damped Newton of `fugacio.thermo.implicit` and seeded by the published
saturation ancillary equations. Because the solve is wrapped in an implicit
``custom_vjp``, the saturation line is *differentiable*: ``d(psat)/dT``
computed by `jax.grad` through this solve reproduces the
Clausius-Clapeyron relation ``dP/dT = h_vap / (T dv)`` to machine precision,
one of the consistency oracles in the test suite.

``saturation_state`` evaluates the full coexistence state (densities,
enthalpies, entropies); ``saturation_temperature`` inverts the line at a given
pressure with a three-unknown Newton seeded by an ancillary bisection.
"""

from __future__ import annotations

from dataclasses import dataclass

import jax
import jax.numpy as jnp
from jax import Array

from fugacio.thermo._gating import gate_derivative
from fugacio.thermo._kernel import compile_kernel
from fugacio.thermo._shapes import checks_scalars
from fugacio.thermo.diagnostics import SolveResult, SolveStatus, nan_unless_converged, with_status
from fugacio.thermo.helmholtz.fluids import Ancillary, HelmholtzFluid, in_published_range
from fugacio.thermo.helmholtz.props import PhaseProperties, phase_properties, pressure
from fugacio.thermo.implicit import bracketed_root, newton_system_with_info

ArrayLike = Array | float

#: Fraction of ``t_critical`` beyond which the two-density Newton is considered
#: degenerate (the Jacobian is singular at the critical point itself).
T_SAT_MAX_FRACTION = 0.99999

#: Coexistence residuals subtract large Helmholtz terms, so their floating-point
#: floor can sit just above a strict tolerance. A Newton iteration that can no
#: longer reduce a residual below this is at that floor, not diverging.
_ROUNDOFF_FLOOR = 1e-9


def _evaluate_ancillary(anc: Ancillary, t: ArrayLike) -> Array:
    """Evaluate one saturation ancillary at ``t`` (K)."""
    t = jnp.asarray(t, dtype=float)
    theta = jnp.clip(1.0 - t / anc.t_reducing, 0.0, 1.0)
    # theta**t has an unbounded theta-gradient at the critical point for
    # fractional exponents < 1; the double where keeps it finite there.
    positive = theta > 0.0
    powered = jnp.where(positive, theta, 1.0) ** anc.t
    total = jnp.sum(anc.n * jnp.where(positive, powered, 0.0))
    if anc.noexp:
        return anc.reducing * (1.0 + total)
    factor = anc.t_reducing / t if anc.using_tau_r else jnp.asarray(1.0)
    return anc.reducing * jnp.exp(factor * total)


def psat_ancillary(fluid: HelmholtzFluid, t: ArrayLike) -> Array:
    """Ancillary (initial-guess) saturation pressure (Pa).

    Args:
        fluid: Reference fluid (`fugacio.thermo.helmholtz.reference_fluid`).
        t: Temperature (K).

    Returns:
        Pressure (Pa).
    """
    return _evaluate_ancillary(fluid.anc_psat, t)


def rho_liquid_ancillary(fluid: HelmholtzFluid, t: ArrayLike) -> Array:
    """Ancillary saturated-liquid molar density (mol/m^3).

    Args:
        fluid: Reference fluid (`fugacio.thermo.helmholtz.reference_fluid`).
        t: Temperature (K).

    Returns:
        Molar density (mol/m^3).
    """
    return _evaluate_ancillary(fluid.anc_rho_liquid, t)


def rho_vapor_ancillary(fluid: HelmholtzFluid, t: ArrayLike) -> Array:
    """Ancillary saturated-vapor molar density (mol/m^3).

    Args:
        fluid: Reference fluid (`fugacio.thermo.helmholtz.reference_fluid`).
        t: Temperature (K).

    Returns:
        Molar density (mol/m^3).
    """
    return _evaluate_ancillary(fluid.anc_rho_vapor, t)


def both_phases(fluid: HelmholtzFluid, rho: Array, t: Array) -> PhaseProperties:
    """Properties of two phases at one temperature, from one batched evaluation.

    Args:
        fluid: Reference fluid (`fugacio.thermo.helmholtz.reference_fluid`).
        rho: Molar densities of the liquid and the vapor (mol/m^3), shape ``(2,)``.
        t: Temperature (K).

    Returns:
        The properties, each with shape ``(2,)``.
    """
    return jax.vmap(lambda r: phase_properties(fluid, r, t))(rho)


def _coexistence_residual(x: Array, params: tuple[HelmholtzFluid, Array]) -> Array:
    """Equal-pressure / equal-Gibbs residual in ``(ln delta_liquid, ln delta_vapor)``."""
    fluid, t = params
    phase = both_phases(fluid, jnp.exp(x) * fluid.rho_reducing, t)
    # Dense-liquid pressure subtracts large Helmholtz terms. Normalizing its
    # roundoff by a small vapor pressure demands sub-nanopascal accuracy at
    # ambient water conditions. A 1 MPa floor permits 1 microPa at tol=1e-12
    # while retaining a strict chemical-potential residual.
    p_scale = jnp.maximum(psat_ancillary(fluid, t), 1e6)
    r_mech = (phase.p[0] - phase.p[1]) / p_scale
    r_chem = (phase.g[0] - phase.g[1]) / (fluid.gas_constant * t)
    return jnp.stack([r_mech, r_chem])


@checks_scalars
@compile_kernel
def saturation_densities_with_info(fluid: HelmholtzFluid, t: ArrayLike) -> SolveResult:
    """Coexisting molar densities ``[rho_liquid, rho_vapor]`` at ``t`` (K), with a report.

    The report is ``OUT_OF_DOMAIN`` unless ``t_triple <= t < t_critical``. The
    Newton Jacobian degenerates at the critical point, where both densities
    merge. A converged value is differentiable in ``t`` and the EOS coefficients.

    Args:
        fluid: Reference fluid (`fugacio.thermo.helmholtz.reference_fluid`).
        t: Temperature (K).

    Returns:
        The two densities (mol/m^3) and the report.
    """
    t = jnp.asarray(t, dtype=float)
    x0 = jnp.stack(
        [
            jnp.log(rho_liquid_ancillary(fluid, t) / fluid.rho_reducing),
            jnp.log(rho_vapor_ancillary(fluid, t) / fluid.rho_reducing),
        ]
    )
    solved = newton_system_with_info(
        _coexistence_residual, (fluid, t), x0, 1e-12, 60, stall_tol=_ROUNDOFF_FLOOR
    )
    # Slack: a saturation temperature at the triple-point pressure can round below it.
    domain = in_published_range(fluid, t) & (t < fluid.t_critical)
    report = with_status(solved.report, ~domain, SolveStatus.OUT_OF_DOMAIN)
    value = jnp.exp(solved.value) * fluid.rho_reducing
    return SolveResult(gate_derivative(value, report.converged, (fluid, t)), report)


@checks_scalars
def saturation_densities(fluid: HelmholtzFluid, t: ArrayLike) -> tuple[Array, Array]:
    """Coexisting molar densities ``(rho_liquid, rho_vapor)`` at ``t`` (K).

    Both are NaN when `saturation_densities_with_info` reports failure.

    Args:
        fluid: Reference fluid (`fugacio.thermo.helmholtz.reference_fluid`).
        t: Temperature (K).

    Returns:
        ``(rho_liquid, rho_vapor)`` (mol/m^3).
    """
    solved = saturation_densities_with_info(fluid, t)
    rho = nan_unless_converged(solved.value, solved.report)
    return rho[0], rho[1]


@checks_scalars
@compile_kernel
def saturation_pressure_with_info(fluid: HelmholtzFluid, t: ArrayLike) -> SolveResult:
    """Saturation pressure (Pa) from the Maxwell construction at ``t`` (K), with a report.

    Args:
        fluid: Reference fluid (`fugacio.thermo.helmholtz.reference_fluid`).
        t: Temperature (K).

    Returns:
        The pressure (Pa) and the report.
    """
    t = jnp.asarray(t, dtype=float)
    solved = saturation_densities_with_info(fluid, t)
    p = jax.vmap(lambda rho: pressure(fluid, rho, t))(solved.value)
    return SolveResult(0.5 * (p[0] + p[1]), solved.report)


@checks_scalars
def saturation_pressure(fluid: HelmholtzFluid, t: ArrayLike) -> Array:
    """Saturation pressure (Pa) at ``t`` (K); NaN outside the saturation line's range.

    Args:
        fluid: Reference fluid (`fugacio.thermo.helmholtz.reference_fluid`).
        t: Temperature (K).

    Returns:
        Pressure (Pa).
    """
    solved = saturation_pressure_with_info(fluid, t)
    return nan_unless_converged(solved.value, solved.report)


def _tsat_seed(fluid: HelmholtzFluid, p: ArrayLike) -> Array:
    """Invert the *ancillary* saturation line for an initial temperature."""

    def residual(t: Array, params: tuple[HelmholtzFluid, Array]) -> Array:
        anc_fluid, target = params
        return jnp.log(psat_ancillary(anc_fluid, t) / target)

    lo = jnp.asarray(fluid.t_triple)
    hi = jnp.asarray(T_SAT_MAX_FRACTION * fluid.t_critical)
    return bracketed_root(residual, (fluid, jnp.asarray(p, dtype=float)), lo, hi, 1e-9, 200)


def _boiling_residual(x: Array, params: tuple[HelmholtzFluid, Array]) -> Array:
    """Three-unknown residual ``(ln delta_l, ln delta_v, T/t_critical)`` at fixed ``p``."""
    fluid, p = params
    t = x[2] * fluid.t_critical
    phase = both_phases(fluid, jnp.exp(x[:2]) * fluid.rho_reducing, t)
    r_liquid = (phase.p[0] - p) / jnp.maximum(p, 1e6)
    r_vapor = phase.p[1] / p - 1.0
    r_chem = (phase.g[0] - phase.g[1]) / (fluid.gas_constant * t)
    return jnp.stack([r_liquid, r_vapor, r_chem])


@checks_scalars
@compile_kernel
def boiling_state_with_info(fluid: HelmholtzFluid, p: ArrayLike) -> SolveResult:
    """The coexisting densities and the temperature at pressure ``p`` (Pa), with a report.

    Args:
        fluid: Reference fluid (`fugacio.thermo.helmholtz.reference_fluid`).
        p: Pressure (Pa).

    Returns:
        ``[rho_liquid, rho_vapor, t]`` (mol/m^3 and K) and the report, which is
        ``OUT_OF_DOMAIN`` unless ``p_triple <= p < p_critical``.
    """
    p = jnp.asarray(p, dtype=float)
    t0 = jax.lax.stop_gradient(_tsat_seed(fluid, p))
    x0 = jnp.stack(
        [
            jnp.log(rho_liquid_ancillary(fluid, t0) / fluid.rho_reducing),
            jnp.log(rho_vapor_ancillary(fluid, t0) / fluid.rho_reducing),
            t0 / fluid.t_critical,
        ]
    )
    solved = newton_system_with_info(
        _boiling_residual, (fluid, p), x0, 1e-12, 60, stall_tol=_ROUNDOFF_FLOOR
    )
    domain = (p >= fluid.p_triple) & (p < fluid.p_critical)
    report = with_status(solved.report, ~domain, SolveStatus.OUT_OF_DOMAIN)
    densities = jnp.exp(solved.value[:2]) * fluid.rho_reducing
    value = jnp.append(densities, solved.value[2] * fluid.t_critical)
    return SolveResult(gate_derivative(value, report.converged, (fluid, p)), report)


@checks_scalars
def saturation_temperature_with_info(fluid: HelmholtzFluid, p: ArrayLike) -> SolveResult:
    """Saturation (boiling) temperature (K) at pressure ``p`` (Pa), with a report.

    The report is ``OUT_OF_DOMAIN`` unless ``p_triple <= p < p_critical``. A
    converged value is differentiable in ``p`` and the EOS coefficients.

    Args:
        fluid: Reference fluid (`fugacio.thermo.helmholtz.reference_fluid`).
        p: Pressure (Pa).

    Returns:
        The temperature (K) and the report.
    """
    solved = boiling_state_with_info(fluid, p)
    return SolveResult(solved.value[2], solved.report)


@checks_scalars
def saturation_temperature(fluid: HelmholtzFluid, p: ArrayLike) -> Array:
    """Saturation temperature (K) at ``p`` (Pa); NaN outside the saturation line's range.

    Args:
        fluid: Reference fluid (`fugacio.thermo.helmholtz.reference_fluid`).
        p: Pressure (Pa).

    Returns:
        Temperature (K).
    """
    solved = saturation_temperature_with_info(fluid, p)
    return nan_unless_converged(solved.value, solved.report)


@dataclass(frozen=True)
class SaturationState:
    """The full vapor-liquid coexistence state of a pure fluid.

    Attributes:
        t: Saturation temperature (K).
        p: Saturation pressure (Pa).
        rho_liquid: Saturated-liquid molar density (mol/m^3).
        rho_vapor: Saturated-vapor molar density (mol/m^3).
        h_liquid: Saturated-liquid molar enthalpy (J/mol).
        h_vapor: Saturated-vapor molar enthalpy (J/mol).
        s_liquid: Saturated-liquid molar entropy (J/mol/K).
        s_vapor: Saturated-vapor molar entropy (J/mol/K).
        h_vaporization: Latent heat of vaporization (J/mol).
    """

    t: Array
    p: Array
    rho_liquid: Array
    rho_vapor: Array
    h_liquid: Array
    h_vapor: Array
    s_liquid: Array
    s_vapor: Array
    h_vaporization: Array


jax.tree_util.register_dataclass(
    SaturationState,
    data_fields=[
        "t",
        "p",
        "rho_liquid",
        "rho_vapor",
        "h_liquid",
        "h_vapor",
        "s_liquid",
        "s_vapor",
        "h_vaporization",
    ],
    meta_fields=[],
)


@checks_scalars
def saturation_state(
    fluid: HelmholtzFluid, *, t: ArrayLike | None = None, p: ArrayLike | None = None
) -> SaturationState:
    """The coexistence state at a given temperature *or* pressure.

    Exactly one of ``t`` (K) or ``p`` (Pa) must be supplied; the other is
    solved from the Maxwell construction. All returned fields are
    differentiable with respect to the given specification. They're NaN where no
    coexistence state exists: below the triple point, and at or above the critical
    point.

    Args:
        fluid: Reference fluid (`fugacio.thermo.helmholtz.reference_fluid`).
        t: Temperature (K), unless ``p`` is given.
        p: Pressure (Pa), unless ``t`` is given.

    Returns:
        The temperature, the pressure, and the properties of both phases.
    """
    if (t is None) == (p is None):
        raise ValueError("specify exactly one of t or p")
    if t is None:
        solved = boiling_state_with_info(fluid, p)
        state = nan_unless_converged(solved.value, solved.report)
        return _coexistence(fluid, state[:2], state[2])
    t = jnp.asarray(t, dtype=float)
    return _coexistence(fluid, jnp.stack(saturation_densities(fluid, t)), t)


@compile_kernel
def _coexistence(fluid: HelmholtzFluid, rho: Array, t: Array) -> SaturationState:
    phase = both_phases(fluid, rho, t)
    return SaturationState(
        t=t,
        p=0.5 * (phase.p[0] + phase.p[1]),
        rho_liquid=rho[0],
        rho_vapor=rho[1],
        h_liquid=phase.h[0],
        h_vapor=phase.h[1],
        s_liquid=phase.s[0],
        s_vapor=phase.s[1],
        h_vaporization=phase.h[1] - phase.h[0],
    )


__all__ = [
    "T_SAT_MAX_FRACTION",
    "SaturationState",
    "boiling_state_with_info",
    "both_phases",
    "psat_ancillary",
    "rho_liquid_ancillary",
    "rho_vapor_ancillary",
    "saturation_densities",
    "saturation_densities_with_info",
    "saturation_pressure",
    "saturation_pressure_with_info",
    "saturation_state",
    "saturation_temperature",
    "saturation_temperature_with_info",
]
