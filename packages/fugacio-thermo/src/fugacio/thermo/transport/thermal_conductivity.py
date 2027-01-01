"""Thermal conductivity: dilute-gas and liquid, pure components and mixtures.

The same two-route dispatch as `fugacio.thermo.transport.viscosity`:

* **curated fits**: DIPPR-102 (dilute gas) and DIPPR-100 (liquid) coefficients
  from `fugacio.thermo._property_data`;
* **corresponding states**: the Chung et al. dilute-gas method
  (`chung_thermal_conductivity_gas`, built on the Chung viscosity and the
  ideal-gas heat capacity) and Sato-Riedel for liquids
  (`sato_riedel_thermal_conductivity`).

Mixtures use Wassiljewa's equation with the Mason-Saxena weights for gases
(`wassiljewa_mixture`) and the DIPPR9H mass-fraction power law for liquids
(`dippr9h_mixture`).

All conductivities are in W/m/K.
"""

from __future__ import annotations

import jax.numpy as jnp
import numpy as np
from jax import Array

from fugacio.thermo._gating import fading_power
from fugacio.thermo._property_data import K_GAS_DIPPR102, K_LIQUID_DIPPR100
from fugacio.thermo._shapes import checks_fractions
from fugacio.thermo.components import Component, resolve
from fugacio.thermo.constants import R
from fugacio.thermo.correlations import (
    dippr100,
    dippr102,
    liquid_mixture_temperatures,
    only_below,
    per_component,
)
from fugacio.thermo.ideal import cp_ig, ideal_gas_coeffs
from fugacio.thermo.transport.viscosity import gas_viscosities

ArrayLike = Array | float


# --- Corresponding-states estimators ----------------------------------------------


def chung_thermal_conductivity_gas(
    t: ArrayLike,
    tc: ArrayLike,
    omega: ArrayLike,
    mw: ArrayLike,
    mu_gas: ArrayLike,
    cp_ideal: ArrayLike,
) -> Array:
    """Chung et al. dilute-gas thermal conductivity (W/m/K).

    ``k = 3.75 * Psi * eta * R / M`` with the internal-degrees-of-freedom factor::

        Psi = 1 + alpha * (0.215 + 0.28288*alpha - 1.061*beta + 0.26665*Z)
                      / (0.6366 + beta*Z + 1.061*alpha*beta)

    where ``alpha = Cv_ig/R - 3/2``, ``beta = 0.7862 - 0.7109*omega
    + 1.3168*omega^2`` and ``Z = 2.0 + 10.5*Tr^2`` (Chung et al. 1984; Poling et
    al., 5th ed., eq. 10-3.14). ``mu_gas`` is the dilute-gas viscosity (Pa*s),
    ``cp_ideal`` the ideal-gas heat capacity (J/mol/K), ``mw`` in g/mol.

    Args:
        t: Temperature (K).
        tc: Critical temperatures (K).
        omega: Acentric factors.
        mw: Molar masses (g/mol).
        mu_gas: Viscosity of the gas (Pa*s).
        cp_ideal: Ideal-gas heat capacity at ``t`` (J/mol/K).

    Returns:
        Thermal conductivity (W/m/K).
    """
    tr = jnp.asarray(t) / jnp.asarray(tc)
    alpha = (jnp.asarray(cp_ideal) - R) / R - 1.5
    omega = jnp.asarray(omega)
    beta = 0.7862 - 0.7109 * omega + 1.3168 * omega**2
    z = 2.0 + 10.5 * tr**2
    psi = 1.0 + alpha * (
        (0.215 + 0.28288 * alpha - 1.061 * beta + 0.26665 * z)
        / (0.6366 + beta * z + 1.061 * alpha * beta)
    )
    m_kg = jnp.asarray(mw) * 1.0e-3
    return 3.75 * psi * jnp.asarray(mu_gas) * R / m_kg


def sato_riedel_thermal_conductivity(
    t: ArrayLike, tc: ArrayLike, tb: ArrayLike, mw: ArrayLike
) -> Array:
    """Sato-Riedel liquid thermal conductivity (W/m/K).

    ``k = (1.1053 / sqrt(MW)) * (3 + 20*(1-Tr)^(2/3)) / (3 + 20*(1-Tbr)^(2/3))``
    (Poling et al., 5th ed., eq. 10-9.2); a rough but robust estimate, typically
    within ~15-25% for organic liquids. ``mw`` in g/mol.

    Args:
        t: Temperature (K).
        tc: Critical temperatures (K).
        tb: Normal boiling points (K).
        mw: Molar masses (g/mol).

    Returns:
        Thermal conductivity (W/m/K).
    """
    tc = jnp.asarray(tc)
    tr = jnp.clip(jnp.asarray(t) / tc, 0.0, 1.0)
    tbr = jnp.clip(jnp.asarray(tb) / tc, 0.0, 1.0)
    return (
        1.1053
        / jnp.sqrt(jnp.asarray(mw))
        * (3.0 + 20.0 * fading_power(1.0 - tr, 2.0 / 3.0))
        / (3.0 + 20.0 * fading_power(1.0 - tbr, 2.0 / 3.0))
    )


# --- Mixture combination rules ----------------------------------------------------


def wassiljewa_mixture(y: Array, k: Array, mu: Array, mw: Array) -> Array:
    """Wassiljewa gas-mixture conductivity with Mason-Saxena weights (W/m/K).

    ``k_m = sum_i y_i k_i / sum_j y_j A_ij`` where ``A_ij`` is the Wilke
    ``phi_ij`` evaluated from the dilute-gas *viscosities* (the Mason-Saxena
    recommendation with the proportionality constant at one).

    Args:
        y: Vapor mole fractions, shape ``(n,)``.
        k: Conductivities of the pure gases (W/m/K), shape ``(n,)``.
        mu: Viscosities of the pure gases (Pa*s), shape ``(n,)``.
        mw: Molar masses (g/mol).

    Returns:
        Thermal conductivity (W/m/K).
    """
    y = jnp.asarray(y)
    k = jnp.asarray(k)
    mu = jnp.asarray(mu)
    mw = jnp.asarray(mw)
    ratio_mu = mu[:, None] / mu[None, :]
    ratio_mw = mw[None, :] / mw[:, None]
    a = (1.0 + jnp.sqrt(ratio_mu) * ratio_mw**0.25) ** 2 / jnp.sqrt(8.0 * (1.0 + 1.0 / ratio_mw))
    denom = a @ y
    return jnp.sum(y * k / denom)


@checks_fractions
def dippr9h_mixture(w: Array, k: Array) -> Array:
    """DIPPR9H (Li-style) liquid-mixture conductivity power law (W/m/K).

    ``k_m = (sum_i w_i * k_i^-2)^(-1/2)`` with *mass* fractions ``w``: the
    standard recommendation for nonaqueous liquid mixtures (Poling et al., 5th
    ed., eq. 10-12.4).

    Args:
        w: Mass fractions, shape ``(n,)``.
        k: Conductivities of the pure liquids (W/m/K), shape ``(n,)``.

    Returns:
        Thermal conductivity (W/m/K).
    """
    w = jnp.asarray(w)
    k = jnp.asarray(k)
    return jnp.sum(w / k**2) ** -0.5


# --- Name-based dispatchers -------------------------------------------------------


def _chung_pure(comp: Component, t: ArrayLike, mu: Array) -> Array:
    if comp.cp_ig is None:
        raise ValueError(
            f"component {comp.name!r} lacks ideal-gas Cp needed for the Chung estimate"
        )
    cp_id = cp_ig(t, *ideal_gas_coeffs([comp]))[0]
    return chung_thermal_conductivity_gas(t, comp.tc, comp.omega, comp.mw, mu, cp_id)


def gas_thermal_conductivities(components: list[str] | list[Component], t: ArrayLike) -> Array:
    """Per-component dilute-gas thermal conductivities ``k_i(T)`` (W/m/K).

    Curated DIPPR-102 fit where available, Chung corresponding states otherwise.

    Args:
        components: Component names, or `Component` records.
        t: Temperature (K).

    Returns:
        Thermal conductivities (W/m/K), shape ``(n,)``.

    Raises:
        ValueError: For a component with neither a fit nor an ideal-gas ``Cp``.
    """
    resolved = resolve(components)
    mu = gas_viscosities(resolved, t)
    values: list[Array] = []
    for i, comp in enumerate(resolved):
        fit = K_GAS_DIPPR102.get(comp.name)
        if fit is not None:
            c1, c2, c3, c4, tmin, _tmax = fit
            # A fit whose denominator can reach zero holds only from its lowest temperature.
            root = max(np.roots([1.0, c3, c4]).real)
            t_fit = jnp.maximum(t, tmin) if 0.5 * tmin < root < tmin else t
            values.append(dippr102(t_fit, c1, c2, c3, c4))
        else:
            values.append(_chung_pure(comp, t, mu[i]))
    return jnp.stack(values)


def liquid_thermal_conductivities(components: list[str] | list[Component], t: ArrayLike) -> Array:
    """Per-component saturated-liquid thermal conductivities ``k_i(T)`` (W/m/K).

    Curated DIPPR-100 fit where available, Sato-Riedel otherwise (which needs a
    normal boiling point; components lacking ``tb`` raise). NaN at or above a
    component's critical temperature, where it isn't a liquid.

    Args:
        components: Component names or records.
        t: Temperature (K), one for all components or one for each.

    Returns:
        Thermal conductivities (W/m/K), shape ``(n,)``.
    """
    resolved = resolve(components)
    values: list[Array] = []
    for comp, t_i in zip(resolved, per_component(resolved, t), strict=True):
        fit = K_LIQUID_DIPPR100.get(comp.name)
        if fit is not None:
            c1, c2, c3, c4, c5, _tmin, _tmax = fit
            k = dippr100(t_i, c1, c2, c3, c4, c5)
        elif comp.tb is not None:
            k = sato_riedel_thermal_conductivity(t_i, comp.tc, comp.tb, comp.mw)
        else:
            raise ValueError(
                f"component {comp.name!r} has neither a liquid-conductivity fit nor a "
                f"boiling point for the Sato-Riedel estimate"
            )
        values.append(only_below(t_i, comp.tc, k))
    return jnp.stack(values)


@checks_fractions
def gas_mixture_thermal_conductivity(
    components: list[str] | list[Component], t: ArrayLike, y: Array
) -> Array:
    """Dilute-gas mixture conductivity by Wassiljewa / Mason-Saxena (W/m/K).

    Args:
        components: Component names, or `Component` records.
        t: Temperature (K).
        y: Vapor mole fractions, shape ``(n,)``.

    Returns:
        Thermal conductivity (W/m/K).
    """
    resolved = resolve(components)
    k = gas_thermal_conductivities(resolved, t)
    mu = gas_viscosities(resolved, t)
    mw = jnp.asarray([c.mw for c in resolved])
    return wassiljewa_mixture(jnp.asarray(y), k, mu, mw)


@checks_fractions
def liquid_mixture_thermal_conductivity(
    components: list[str] | list[Component], t: ArrayLike, x: Array
) -> Array:
    """Liquid mixture conductivity by the DIPPR9H mass-fraction rule (W/m/K).

    A dissolved gas counts with the conductivity of its liquid at a lower
    temperature (`fugacio.thermo.correlations.liquid_mixture_temperatures`).

    Args:
        components: Component names, or `Component` records.
        t: Temperature (K).
        x: Liquid mole fractions, shape ``(n,)``.

    Returns:
        Thermal conductivity (W/m/K).
    """
    resolved = resolve(components)
    k = liquid_thermal_conductivities(resolved, liquid_mixture_temperatures(resolved, t, x))
    x = jnp.asarray(x)
    mw = jnp.asarray([c.mw for c in resolved])
    w = x * mw / jnp.sum(x * mw)
    return dippr9h_mixture(w, k)
