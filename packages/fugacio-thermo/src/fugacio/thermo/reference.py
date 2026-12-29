"""Pure-component liquid reference fugacity for the gamma-phi approach.

In the *gamma-phi* (activity-coefficient) description of vapor-liquid
equilibrium the liquid-phase fugacity of component ``i`` is written

    f_i^L = x_i * gamma_i(x, T) * f_i^{0,L}(T, P)

where ``f_i^{0,L}`` is the fugacity of *pure liquid* ``i`` at the mixture ``T, P``.
That reference fugacity is

    f_i^{0,L}(T, P) = phi_i^sat(T) * Psat_i(T) * Poynting_i(T, P)

with the saturation fugacity coefficient ``phi_i^sat`` (vapor non-ideality at the
pure saturation point), the saturation pressure ``Psat_i`` and the Poynting factor

    Poynting_i = exp[ v_i^L (P - Psat_i) / (R T) ]

correcting the liquid fugacity from ``Psat_i`` up to the system pressure ``P``. At
low pressure ``phi_i^sat -> 1`` and ``Poynting -> 1``, recovering the familiar
modified Raoult's law ``p_i = x_i gamma_i Psat_i``. ``Psat_i`` is a measured vapor
pressure (`fugacio.thermo.vapor_pressure`), because the parameters of an activity
model were fitted along with one. A cubic EOS supplies only the two corrections.
This module also has the saturation pressures of the EOS itself and Henry's-law
constants for non-condensable gases, all differentiable in temperature, pressure, and
the underlying parameters.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
from jax import Array

from fugacio.thermo.constants import BAR, R
from fugacio.thermo.eos import PR, CubicEOS, ln_phi_pure, molar_volume
from fugacio.thermo.equilibrium import psat_eos, psat_eos_with_info
from fugacio.thermo.vapor_pressure import VaporPressure

ArrayLike = Array | float


def saturation_pressures_with_info(
    eos: CubicEOS, t: ArrayLike, tc: Array, pc: Array, omega: Array
) -> tuple[Array, Array]:
    """Pure-component saturation pressures (Pa) and per-component convergence.

    Maps `fugacio.thermo.equilibrium.psat_eos_with_info` over the components.
    Values are always finite: a supercritical component carries its Wilson
    extrapolation with a finite derivative, so a mixture model can hold an
    absent supercritical component. Callers must reject states in which an
    unconverged component is present.

    Args:
        eos: Cubic equation of state, such as `fugacio.thermo.PR`.
        t: Temperature (K).
        tc: Critical temperatures (K).
        pc: Critical pressures (Pa).
        omega: Acentric factors.

    Returns:
        ``(psat, converged)``, each aligned with ``tc``.
    """
    tc = jnp.asarray(tc)
    pc = jnp.asarray(pc)
    omega = jnp.asarray(omega)
    solved = jax.vmap(lambda a, b, c: psat_eos_with_info(eos, t, a, b, c))(tc, pc, omega)
    return solved.value, solved.report.converged


def saturation_pressures(eos: CubicEOS, t: ArrayLike, tc: Array, pc: Array, omega: Array) -> Array:
    """Pure-component saturation pressures ``Psat_i(T)`` (Pa); NaN where none exists.

    The value-only form of `saturation_pressures_with_info`: each entry carries
    Clapeyron ``dPsat/dT`` derivatives, and a component above its critical
    temperature (or whose solve failed) is NaN.

    Args:
        eos: Cubic equation of state, such as `fugacio.thermo.PR`.
        t: Temperature (K).
        tc: Critical temperatures (K).
        pc: Critical pressures (Pa).
        omega: Acentric factors.

    Returns:
        Vapor pressures (Pa), shape ``(n,)``.
    """
    return jax.vmap(lambda a, b, c: psat_eos(eos, t, a, b, c))(
        jnp.asarray(tc), jnp.asarray(pc), jnp.asarray(omega)
    )


def antoine_psat(t: ArrayLike, a: ArrayLike, b: ArrayLike, c: ArrayLike) -> Array:
    """Saturation pressure (Pa) from NIST-form Antoine ``log10(P/bar) = a - b/(T + c)``.

    Args:
        t: Temperature (K).
        a: Coefficient ``a``.
        b: Coefficient ``b`` (K).
        c: Coefficient ``c`` (K).

    Returns:
        Vapor pressure (Pa).
    """
    t = jnp.asarray(t)
    return BAR * jnp.power(10.0, a - b / (t + c))


def saturation_fugacity_coefficient(
    eos: CubicEOS, t: ArrayLike, psat: ArrayLike, tc: ArrayLike, pc: ArrayLike, omega: ArrayLike
) -> Array:
    """Saturation fugacity coefficient ``phi_i^sat`` of pure ``i`` (vapor root at ``Psat``).

    Args:
        eos: Cubic equation of state, such as `fugacio.thermo.PR`.
        t: Temperature (K).
        psat: Vapor pressure (Pa).
        tc: Critical temperatures (K).
        pc: Critical pressures (Pa).
        omega: Acentric factors.

    Returns:
        Fugacity coefficient.
    """
    ln_phi, _ = ln_phi_pure(eos, t, psat, tc, pc, omega, phase="vapor")
    return jnp.exp(ln_phi)


def poynting_factor(v_liquid: Array, p: ArrayLike, psat: Array, t: ArrayLike) -> Array:
    """Poynting correction ``exp[v_L (P - Psat) / (R T)]`` (per component).

    Args:
        v_liquid: Pure-liquid molar volumes ``v_i^L`` (m^3/mol), shape ``(n,)``.
        p: System pressure (Pa).
        psat: Saturation pressures ``Psat_i`` (Pa), shape ``(n,)``.
        t: Temperature (K).

    Returns:
        The factors, shape ``(n,)``.
    """
    v_liquid = jnp.asarray(v_liquid)
    psat = jnp.asarray(psat)
    return jnp.exp(v_liquid * (jnp.asarray(p) - psat) / (R * jnp.asarray(t)))


def pure_liquid_volumes(
    eos: CubicEOS, t: ArrayLike, psat: Array, tc: Array, pc: Array, omega: Array
) -> Array:
    """Pure-liquid molar volumes ``v_i^L`` at each component's saturation point (m^3/mol).

    Args:
        eos: Cubic equation of state, such as `fugacio.thermo.PR`.
        t: Temperature (K).
        psat: Vapor pressures (Pa), shape ``(n,)``.
        tc: Critical temperatures (K).
        pc: Critical pressures (Pa).
        omega: Acentric factors.

    Returns:
        Molar volumes (m^3/mol), shape ``(n,)``.
    """
    tc = jnp.asarray(tc)
    pc = jnp.asarray(pc)
    omega = jnp.asarray(omega)
    psat = jnp.asarray(psat)

    def one(ps: Array, a: Array, b: Array, c: Array) -> Array:
        return molar_volume(
            eos, t, ps, jnp.asarray([1.0]), a[None], b[None], c[None], phase="liquid"
        )

    return jax.vmap(one)(psat, tc, pc, omega)


def ln_liquid_reference_fugacity(
    vapor_pressure: VaporPressure,
    t: ArrayLike,
    p: ArrayLike,
    omega: Array,
    *,
    eos: CubicEOS = PR,
    poynting: bool = True,
    phi_saturation: bool = True,
) -> Array:
    """``ln f_i^{0,L}(T, P)`` (of Pa) of every pure liquid: the one source of its properties.

    Assembles ``phi^sat * Psat * Poynting``. The pure liquid's enthalpy and entropy are
    temperature derivatives of this function (see
    `fugacio.thermo.package.GammaPhiPackage`). Disable ``phi_saturation`` and
    ``poynting`` to recover the plain ``Psat`` reference of modified Raoult's law.

    Supercritical components carry extrapolated values; gamma-phi callers reject
    states in which such a component is present.

    Args:
        vapor_pressure: Vapor pressures and critical constants of the components.
        t: Temperature (K).
        p: Pressure (Pa).
        omega: Acentric factors, for the two corrections.
        eos: Cubic EOS that supplies the corrections.
        poynting: Include the Poynting factor.
        phi_saturation: Include the saturation fugacity coefficient.

    Returns:
        ``ln f`` of each pure liquid, with ``f`` in Pa, shape ``(n,)``.
    """
    ln_f = vapor_pressure.ln_pressure(t)
    if not (poynting or phi_saturation):
        return ln_f
    psat, tc, pc = jnp.exp(ln_f), vapor_pressure.tc, vapor_pressure.pc
    omega = jnp.asarray(omega, dtype=float)
    if phi_saturation:
        ln_phi = jax.vmap(lambda ps, a, b, c: ln_phi_pure(eos, t, ps, a, b, c, phase="vapor")[0])
        ln_f = ln_f + ln_phi(psat, tc, pc, omega)
    if poynting:
        v_l = pure_liquid_volumes(eos, t, psat, tc, pc, omega)
        ln_f = ln_f + v_l * (jnp.asarray(p) - psat) / (R * jnp.asarray(t))
    return ln_f


def henry_constant(t: ArrayLike, a: ArrayLike, b: ArrayLike, c: ArrayLike, d: ArrayLike) -> Array:
    """Henry's-law constant ``H(T) = exp(a + b/T + c ln T + d T)`` (Pa).

    The standard four-parameter correlation for the solubility of a
    non-condensable gas in a solvent; the liquid fugacity of a Henry component is
    ``f_i^L = x_i H_i(T)`` (an unsymmetric reference), replacing the
    saturation-based reference that doesn't exist above the gas's critical
    temperature.

    Args:
        t: Temperature (K).
        a: Constant term.
        b: Coefficient of ``1/T`` (K).
        c: Coefficient of ``ln T``.
        d: Coefficient of ``T`` (1/K).

    Returns:
        Henry's constant (Pa).
    """
    t = jnp.asarray(t)
    return jnp.exp(a + b / t + c * jnp.log(t) + d * t)
