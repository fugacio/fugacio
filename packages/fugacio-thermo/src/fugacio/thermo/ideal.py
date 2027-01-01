"""Ideal-gas thermodynamic properties from heat-capacity correlations.

These functions integrate the correlation of `fugacio.thermo.components.CpIdeal`,

``Cp/R = a + b*T + c*T**2 + d/T**2 + e*T**3 + sum_k g_k E(theta_k / T)``,

into the ideal-gas enthalpy, entropy, and Gibbs energy. They are the
temperature-dependent backbone that the equation-of-state *departure functions*
are added to in order to obtain real-fluid properties::

    H_real(T, P) = H_ideal(T) + H_departure(T, P)

`ideal_gas_coeffs` stacks the coefficients of several components into a
`CpCoefficients` tuple, which every function here takes unpacked:
``enthalpy_ig_mixture(t, x, *coefficients)``. A plain ``(a, b, c, d, e)`` tuple
works too. Everything is written in `jax.numpy`, so the coefficients may
themselves be differentiated through (useful when regressing Cp data).
"""

from __future__ import annotations

from typing import NamedTuple

import jax.numpy as jnp
from jax import Array

from fugacio.thermo.components import Component, resolve
from fugacio.thermo.constants import P_REF, T_REF, R

ArrayLike = Array | float

#: Heat-capacity coefficients in the order of `CpCoefficients`; the last two may be missing.
CpCoeffs = tuple[Array, ...]


class CpCoefficients(NamedTuple):
    """Heat-capacity coefficients of ``n`` components.

    Attributes:
        a: Constant term, shape ``(n,)``.
        b: Coefficient of ``T`` (1/K).
        c: Coefficient of ``T**2`` (1/K^2).
        d: Coefficient of ``1/T**2`` (K^2).
        e: Coefficient of ``T**3`` (1/K^3).
        g: Weight of each vibration, shape ``(n, k)``.
        theta: Characteristic temperature of each vibration (K), shape ``(n, k)``.
    """

    a: Array
    b: Array
    c: Array
    d: Array
    e: Array
    g: Array
    theta: Array


def cp_ig(
    t: ArrayLike,
    a: ArrayLike,
    b: ArrayLike = 0.0,
    c: ArrayLike = 0.0,
    d: ArrayLike = 0.0,
    e: ArrayLike = 0.0,
    g: ArrayLike | tuple[()] = (),
    theta: ArrayLike | tuple[()] = (),
) -> Array:
    """Ideal-gas molar heat capacity ``Cp`` (J/mol/K).

    The last axis of ``g`` and ``theta`` runs over the vibrations of a component.

    Args:
        t: Temperature (K).
        a: Constant term of ``Cp/R``.
        b: Coefficient of ``T`` (1/K).
        c: Coefficient of ``T**2`` (1/K^2).
        d: Coefficient of ``T**-2`` (K^2).
        e: Coefficient of ``T**3`` (1/K^3).
        g: Weights of the molecular vibrations, last axis.
        theta: Characteristic temperatures (K) of the vibrations, last axis.

    Returns:
        Heat capacity (J/mol/K).
    """
    t, g = jnp.asarray(t), jnp.asarray(g)
    x = jnp.asarray(theta) / t[..., None]
    vibration = jnp.sum(g * x**2 * jnp.exp(-x) / jnp.expm1(-x) ** 2, axis=-1)
    return R * (a + b * t + c * t**2 + d / t**2 + e * t**3 + vibration)


def enthalpy_ig(
    t: ArrayLike,
    a: ArrayLike,
    b: ArrayLike = 0.0,
    c: ArrayLike = 0.0,
    d: ArrayLike = 0.0,
    e: ArrayLike = 0.0,
    g: ArrayLike | tuple[()] = (),
    theta: ArrayLike | tuple[()] = (),
    *,
    t_ref: float = T_REF,
) -> Array:
    """Ideal-gas molar enthalpy relative to ``t_ref`` (J/mol).

    Analytic integral ``integral_{t_ref}^{t} Cp dT``.

    Args:
        t: Temperature (K).
        a: Constant term of ``Cp/R``.
        b: Coefficient of ``T`` (1/K).
        c: Coefficient of ``T**2`` (1/K^2).
        d: Coefficient of ``T**-2`` (K^2).
        e: Coefficient of ``T**3`` (1/K^3).
        g: Weights of the molecular vibrations, last axis.
        theta: Characteristic temperatures (K) of the vibrations, last axis.
        t_ref: Reference temperature (K).

    Returns:
        Enthalpy (J/mol).
    """
    t, g, theta = jnp.asarray(t), jnp.asarray(g), jnp.asarray(theta)
    occupation = -1.0 / jnp.expm1(-theta / t[..., None]) + 1.0 / jnp.expm1(-theta / t_ref)
    return R * (
        a * (t - t_ref)
        + b / 2.0 * (t**2 - t_ref**2)
        + c / 3.0 * (t**3 - t_ref**3)
        - d * (1.0 / t - 1.0 / t_ref)
        + e / 4.0 * (t**4 - t_ref**4)
        + jnp.sum(g * theta * occupation, axis=-1)
    )


def entropy_ig(
    t: ArrayLike,
    p: ArrayLike,
    a: ArrayLike,
    b: ArrayLike = 0.0,
    c: ArrayLike = 0.0,
    d: ArrayLike = 0.0,
    e: ArrayLike = 0.0,
    g: ArrayLike | tuple[()] = (),
    theta: ArrayLike | tuple[()] = (),
    *,
    t_ref: float = T_REF,
    p_ref: float = P_REF,
) -> Array:
    """Ideal-gas molar entropy relative to ``(t_ref, p_ref)`` (J/mol/K).

    Analytic integral ``integral Cp/T dT`` minus the pressure term
    ``R * ln(P / p_ref)``.

    Args:
        t: Temperature (K).
        p: Pressure (Pa).
        a: Constant term of ``Cp/R``.
        b: Coefficient of ``T`` (1/K).
        c: Coefficient of ``T**2`` (1/K^2).
        d: Coefficient of ``T**-2`` (K^2).
        e: Coefficient of ``T**3`` (1/K^3).
        g: Weights of the molecular vibrations, last axis.
        theta: Characteristic temperatures (K) of the vibrations, last axis.
        t_ref: Reference temperature (K).
        p_ref: Reference pressure (Pa).

    Returns:
        Entropy (J/mol/K).
    """
    t, g, theta = jnp.asarray(t), jnp.asarray(g), jnp.asarray(theta)

    def oscillator(x: Array) -> Array:
        """Entropy of a harmonic oscillator over ``R``."""
        excited = -jnp.expm1(-x)
        return x * jnp.exp(-x) / excited - jnp.log(excited)

    s_temperature = R * (
        a * jnp.log(t / t_ref)
        + b * (t - t_ref)
        + c / 2.0 * (t**2 - t_ref**2)
        - d / 2.0 * (1.0 / t**2 - 1.0 / t_ref**2)
        + e / 3.0 * (t**3 - t_ref**3)
        + jnp.sum(g * (oscillator(theta / t[..., None]) - oscillator(theta / t_ref)), axis=-1)
    )
    return s_temperature - R * jnp.log(jnp.asarray(p) / p_ref)


def gibbs_ig(
    t: ArrayLike,
    p: ArrayLike,
    *coefficients: ArrayLike,
    t_ref: float = T_REF,
    p_ref: float = P_REF,
) -> Array:
    """Ideal-gas molar Gibbs energy ``G = H - T*S`` relative to the reference state.

    Args:
        t: Temperature (K).
        p: Pressure (Pa).
        *coefficients: The seven arrays of `CpCoefficients`, unpacked.
        t_ref: Reference temperature (K).
        p_ref: Reference pressure (Pa).

    Returns:
        Gibbs energy (J/mol).
    """
    h = enthalpy_ig(t, *coefficients, t_ref=t_ref)
    s = entropy_ig(t, p, *coefficients, t_ref=t_ref, p_ref=p_ref)
    return h - jnp.asarray(t) * s


def enthalpy_ig_mixture(
    t: ArrayLike, x: Array, *coefficients: ArrayLike, t_ref: float = T_REF
) -> Array:
    """Ideal-gas molar enthalpy of a mixture relative to ``t_ref`` (J/mol).

    Ideal-gas enthalpy is independent of pressure and of mixing, so the mixture
    value is just the mole-fraction average of the component enthalpies. The
    ``coefficients`` are aligned with ``x`` (see `ideal_gas_coeffs`).

    Args:
        t: Temperature (K).
        x: Mole fractions, shape ``(n,)``.
        *coefficients: The seven arrays of `CpCoefficients`, unpacked.
        t_ref: Reference temperature (K).

    Returns:
        Enthalpy (J/mol).
    """
    return jnp.sum(jnp.asarray(x) * enthalpy_ig(t, *coefficients, t_ref=t_ref))


def entropy_ig_mixture(
    t: ArrayLike,
    p: ArrayLike,
    x: Array,
    *coefficients: ArrayLike,
    t_ref: float = T_REF,
    p_ref: float = P_REF,
) -> Array:
    """Ideal-gas molar entropy of a mixture relative to ``(t_ref, p_ref)`` (J/mol/K).

    Includes the ideal entropy of mixing ``-R sum_i x_i ln x_i`` (equivalently,
    each component is evaluated at its partial pressure ``x_i P``).

    The slope toward an absent component is infinite. Its logarithm is left out, so that
    the other derivatives stay finite: the reported slope is that component's own
    entropy at ``P``, not the slope of the mixture's.

    Args:
        t: Temperature (K).
        p: Pressure (Pa).
        x: Mole fractions, shape ``(n,)``.
        *coefficients: The seven arrays of `CpCoefficients`, unpacked.
        t_ref: Reference temperature (K).
        p_ref: Reference pressure (Pa).

    Returns:
        Entropy (J/mol/K).
    """
    x = jnp.asarray(x)
    pure = jnp.sum(x * entropy_ig(t, p, *coefficients, t_ref=t_ref, p_ref=p_ref))
    x_ln_x = jnp.where(x > 0.0, x * jnp.log(jnp.where(x > 0.0, x, 1.0)), 0.0)
    return pure - R * jnp.sum(x_ln_x)


def gibbs_ig_mixture(
    t: ArrayLike,
    p: ArrayLike,
    x: Array,
    *coefficients: ArrayLike,
    t_ref: float = T_REF,
    p_ref: float = P_REF,
) -> Array:
    """Ideal-gas molar Gibbs energy of a mixture ``G = H - T S`` (J/mol).

    Args:
        t: Temperature (K).
        p: Pressure (Pa).
        x: Mole fractions, shape ``(n,)``.
        *coefficients: The seven arrays of `CpCoefficients`, unpacked.
        t_ref: Reference temperature (K).
        p_ref: Reference pressure (Pa).

    Returns:
        Gibbs energy (J/mol).
    """
    h = enthalpy_ig_mixture(t, x, *coefficients, t_ref=t_ref)
    s = entropy_ig_mixture(t, p, x, *coefficients, t_ref=t_ref, p_ref=p_ref)
    return h - jnp.asarray(t) * s


def ideal_gas_coeffs(components: list[str] | list[Component]) -> CpCoefficients:
    """Stack the ``Cp`` coefficients of several components.

    Args:
        components: Component names, or `Component` records.

    Returns:
        The seven arrays, each with one entry (or row) per component.

    Raises:
        ValueError: if any component lacks ideal-gas heat-capacity data.
    """
    resolved = resolve(components)
    missing = [c.name for c in resolved if c.cp_ig is None]
    if missing:
        raise ValueError(f"missing ideal-gas Cp data for: {missing}")
    cps = [c.cp_ig for c in resolved if c.cp_ig is not None]
    count = max((len(cp.vibrations) for cp in cps), default=0)
    # A vibration of zero weight completes a shorter list; its temperature is arbitrary.
    rows = [(*cp.vibrations, *(((0.0, 1000.0),) * (count - len(cp.vibrations)))) for cp in cps]
    pairs = jnp.asarray(rows, dtype=float).reshape(len(cps), count, 2)
    a, b, c, d, e = jnp.asarray([(cp.a, cp.b, cp.c, cp.d, cp.e) for cp in cps]).T
    return CpCoefficients(a, b, c, d, e, g=pairs[..., 0], theta=pairs[..., 1])
