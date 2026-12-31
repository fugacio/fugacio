"""Surface tension of pure liquids and mixtures.

Pure components dispatch between the curated Mulero-Cachadina fits (REFPROP-grade
multi-term ``(1-Tr)^n`` expansions transcribed/refitted from open data) and the
Brock-Bird corresponding-states estimate (`brock_bird_surface_tension`)
when no fit exists. Mixtures use the Winterfeld-Scriven-Davis combination rule
(`winterfeld_scriven_davis`), which weights component tensions by their
liquid molar volumes.

All tensions are in N/m. Tension vanishes at the (mixture) critical point by
construction of both routes.
"""

from __future__ import annotations

import jax.numpy as jnp
from jax import Array

from fugacio.thermo._gating import fading_power
from fugacio.thermo._property_data import SIGMA_MULERO_CACHADINA
from fugacio.thermo._shapes import checks_fractions
from fugacio.thermo.components import Component, resolve
from fugacio.thermo.correlations import (
    liquid_mixture_temperatures,
    mulero_cachadina,
    per_component,
)
from fugacio.thermo.volumetric import liquid_molar_volumes

ArrayLike = Array | float


def brock_bird_surface_tension(t: ArrayLike, tb: ArrayLike, tc: ArrayLike, pc: ArrayLike) -> Array:
    """Brock-Bird corresponding-states surface tension (N/m).

    ``sigma = Pc^(2/3) * Tc^(1/3) * Q * (1 - Tr)^(11/9)`` with the Miller
    factor::

        Q = 0.1196 * (1 + Tbr * ln(Pc/1 atm) / (1 - Tbr)) - 0.279

    where ``Pc`` enters the prefactor in bar and ``sigma`` emerges in mN/m
    (converted to N/m here); typical accuracy is ~5% for non-polar and weakly
    polar liquids, worse for alcohols and water (Poling et al., 5th ed.,
    eq. 12-3.5).

    Args:
        t: Temperature (K).
        tb: Normal boiling points (K).
        tc: Critical temperatures (K).
        pc: Critical pressures (Pa).

    Returns:
        Surface tension (N/m).
    """
    tc = jnp.asarray(tc)
    pc = jnp.asarray(pc)
    tr = jnp.clip(jnp.asarray(t) / tc, 0.0, 1.0)
    tbr = jnp.asarray(tb) / tc
    q = 0.1196 * (1.0 + tbr * jnp.log(pc / 101325.0) / (1.0 - tbr)) - 0.279
    pc_bar = pc * 1.0e-5
    sigma_mn_per_m = pc_bar ** (2.0 / 3.0) * tc ** (1.0 / 3.0) * q * (1.0 - tr) ** (11.0 / 9.0)
    return sigma_mn_per_m * 1.0e-3


def winterfeld_scriven_davis(x: Array, sigma: Array, v_liquid: Array) -> Array:
    """Winterfeld-Scriven-Davis mixture surface tension (N/m).

    ``sigma_m = sum_i sum_j x_i x_j V_i V_j sqrt(sigma_i sigma_j)
    / (sum_i x_i V_i)^2``: volume-fraction-squared weighting of the geometric
    pair means (Winterfeld, Scriven and Davis 1978). Exact in the pure limits.

    Args:
        x: Liquid mole fractions, shape ``(n,)``.
        sigma: Surface tensions of the pure liquids (N/m), shape ``(n,)``.
        v_liquid: Molar volumes of the pure liquids (m^3/mol), shape ``(n,)``.

    Returns:
        Surface tension (N/m).
    """
    x = jnp.asarray(x)
    sigma = jnp.asarray(sigma)
    v = jnp.asarray(v_liquid)
    # The double sum factors. A component above its critical temperature has no tension.
    return (jnp.sum(x * v * fading_power(sigma, 0.5)) / jnp.sum(x * v)) ** 2


# --- Name-based dispatchers -------------------------------------------------------


def surface_tensions(components: list[str] | list[Component], t: ArrayLike) -> Array:
    """Per-component surface tensions ``sigma_i(T)`` (N/m).

    Curated Mulero-Cachadina fit where available; Brock-Bird otherwise (which
    needs a normal boiling point; components lacking ``tb`` raise). Zero at or
    above a component's critical temperature.

    Args:
        components: Component names or records.
        t: Temperature (K), one for all components or one for each.

    Returns:
        Surface tensions (N/m), shape ``(n,)``.
    """
    resolved = resolve(components)
    values: list[Array] = []
    for comp, t_i in zip(resolved, per_component(resolved, t), strict=True):
        fit = SIGMA_MULERO_CACHADINA.get(comp.name)
        if fit is not None:
            tc_fit, s0, n0, s1, n1, s2, n2, _tmin, _tmax = fit
            values.append(mulero_cachadina(t_i, tc_fit, s0, n0, s1, n1, s2, n2))
        elif comp.tb is not None:
            values.append(brock_bird_surface_tension(t_i, comp.tb, comp.tc, comp.pc))
        else:
            raise ValueError(
                f"component {comp.name!r} has neither a surface-tension fit nor a "
                f"boiling point for the Brock-Bird estimate"
            )
    return jnp.stack(values)


@checks_fractions
def liquid_mixture_surface_tension(
    components: list[str] | list[Component], t: ArrayLike, x: Array
) -> Array:
    """Liquid-mixture surface tension by Winterfeld-Scriven-Davis (N/m).

    A dissolved gas counts with the properties of its liquid at a lower temperature
    (`fugacio.thermo.correlations.liquid_mixture_temperatures`).

    Args:
        components: Component names, or `Component` records.
        t: Temperature (K).
        x: Liquid mole fractions, shape ``(n,)``.

    Returns:
        Surface tension (N/m).
    """
    resolved = resolve(components)
    t = liquid_mixture_temperatures(resolved, t, x)
    sigma = surface_tensions(resolved, t)
    v = liquid_molar_volumes(resolved, t)
    return winterfeld_scriven_davis(jnp.asarray(x), sigma, v)
