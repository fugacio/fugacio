"""Temperature-dependent pure-component property correlations.

Two layers live here:

* **Correlation kernels**: the classic DIPPR-numbered functional forms
  (`dippr100`, `dippr101`, `dippr102`, `dippr105`,
  `dippr106`) plus the REFPROP-style `mulero_cachadina` surface-tension
  expansion. These are plain `jax.numpy` functions of temperature and their
  coefficients, so they are differentiable in both (handy when regressing
  coefficients to data).
* **Corresponding-states estimators and dispatchers**: enthalpy of vaporization
  (curated DIPPR-106 table, else `pitzer_hvap`; rescaled between
  temperatures by `watson_hvap`) and liquid heat capacity (curated DIPPR-100
  table, else `rowlinson_bondi_cp` on top of the ideal-gas ``Cp``). The name-based
  dispatchers (`heat_of_vaporization`, `liquid_heat_capacity`) pull
  per-component coefficients from the generated
  `fugacio.thermo._property_data` tables and fall back to the
  corresponding-states estimate when no curated fit exists.

Coefficient tables are transcribed (or least-squares refitted onto these forms)
from the open ``chemicals`` dataset by ``scripts/gen_property_data.py``; the
companion oracle tests grade both the tables and the estimators against
CoolProp's multiparameter reference fluids.
"""

from __future__ import annotations

import jax.numpy as jnp
from jax import Array

from fugacio.thermo._gating import fading_power, gate_derivative, within
from fugacio.thermo._property_data import CP_LIQUID_DIPPR100, HVAP_DIPPR106
from fugacio.thermo.components import Component, resolve
from fugacio.thermo.constants import R
from fugacio.thermo.ideal import cp_ig, ideal_gas_coeffs

ArrayLike = Array | float


# --- DIPPR-form correlation kernels ---------------------------------------------


def dippr100(
    t: ArrayLike,
    c1: ArrayLike,
    c2: ArrayLike = 0.0,
    c3: ArrayLike = 0.0,
    c4: ArrayLike = 0.0,
    c5: ArrayLike = 0.0,
) -> Array:
    """DIPPR equation 100: plain polynomial ``c1 + c2*T + c3*T^2 + c4*T^3 + c5*T^4``.

    Args:
        t: Temperature (K).
        c1: Coefficient ``c1`` of the equation.
        c2: Coefficient ``c2`` of the equation.
        c3: Coefficient ``c3`` of the equation.
        c4: Coefficient ``c4`` of the equation.
        c5: Coefficient ``c5`` of the equation.

    Returns:
        The property, in the units of the coefficients.
    """
    t = jnp.asarray(t)
    return c1 + c2 * t + c3 * t**2 + c4 * t**3 + c5 * t**4


def dippr101(
    t: ArrayLike,
    c1: ArrayLike,
    c2: ArrayLike,
    c3: ArrayLike = 0.0,
    c4: ArrayLike = 0.0,
    c5: ArrayLike = 1.0,
) -> Array:
    """DIPPR equation 101: ``exp(c1 + c2/T + c3*ln(T) + c4*T^c5)``.

    The workhorse form for liquid viscosity (and vapor pressure). ``c5`` is a
    fixed exponent from the source table, not usually a regression variable.

    Args:
        t: Temperature (K).
        c1: Coefficient ``c1`` of the equation.
        c2: Coefficient ``c2`` of the equation.
        c3: Coefficient ``c3`` of the equation.
        c4: Coefficient ``c4`` of the equation.
        c5: Coefficient ``c5`` of the equation.

    Returns:
        The property, in the units of the coefficients.
    """
    t = jnp.asarray(t)
    return jnp.exp(c1 + c2 / t + c3 * jnp.log(t) + c4 * t ** jnp.asarray(c5))


def dippr102(
    t: ArrayLike,
    c1: ArrayLike,
    c2: ArrayLike,
    c3: ArrayLike = 0.0,
    c4: ArrayLike = 0.0,
) -> Array:
    """DIPPR equation 102: ``c1*T^c2 / (1 + c3/T + c4/T^2)``.

    The standard form for dilute-gas viscosity and thermal conductivity.

    Args:
        t: Temperature (K).
        c1: Coefficient ``c1`` of the equation.
        c2: Coefficient ``c2`` of the equation.
        c3: Coefficient ``c3`` of the equation.
        c4: Coefficient ``c4`` of the equation.

    Returns:
        The property, in the units of the coefficients.
    """
    t = jnp.asarray(t)
    return c1 * t ** jnp.asarray(c2) / (1.0 + c3 / t + c4 / t**2)


def dippr105(
    t: ArrayLike,
    c1: ArrayLike,
    c2: ArrayLike,
    c3: ArrayLike,
    c4: ArrayLike,
) -> Array:
    """DIPPR equation 105: ``c1 / c2^(1 + (1 - T/c3)^c4)``.

    The Rackett-shaped form used for saturated-liquid molar density; the units of
    the result are the units of ``c1`` (mol/m^3 in Fugacio's tables).

    Args:
        t: Temperature (K).
        c1: Coefficient ``c1`` of the equation.
        c2: Coefficient ``c2`` of the equation.
        c3: Coefficient ``c3`` of the equation.
        c4: Coefficient ``c4`` of the equation.

    Returns:
        The property, in the units of the coefficients.
    """
    t = jnp.asarray(t)
    return c1 / c2 ** (1.0 + (1.0 - t / c3) ** jnp.asarray(c4))


def dippr106(
    t: ArrayLike,
    tc: ArrayLike,
    c1: ArrayLike,
    c2: ArrayLike,
    c3: ArrayLike = 0.0,
    c4: ArrayLike = 0.0,
    c5: ArrayLike = 0.0,
) -> Array:
    """DIPPR equation 106: ``c1 * (1-Tr)^(c2 + c3*Tr + c4*Tr^2 + c5*Tr^3)``.

    Used for enthalpy of vaporization and surface tension; vanishes at the
    critical point by construction. ``Tr = T/tc`` is clipped just below one so
    the expression (and its temperature derivative) stays finite under autodiff.

    Args:
        t: Temperature (K).
        tc: Critical temperatures (K).
        c1: Coefficient ``c1`` of the equation.
        c2: Coefficient ``c2`` of the equation.
        c3: Coefficient ``c3`` of the equation.
        c4: Coefficient ``c4`` of the equation.
        c5: Coefficient ``c5`` of the equation.

    Returns:
        The property, in the units of the coefficients. It's zero at ``tc``.
    """
    tr = within(jnp.asarray(t) / tc, 0.0, 1.0 - 1e-12)
    tau = 1.0 - tr
    return c1 * tau ** (c2 + c3 * tr + c4 * tr**2 + c5 * tr**3)


def mulero_cachadina(
    t: ArrayLike,
    tc: ArrayLike,
    s0: ArrayLike,
    n0: ArrayLike,
    s1: ArrayLike = 0.0,
    n1: ArrayLike = 1.0,
    s2: ArrayLike = 0.0,
    n2: ArrayLike = 1.0,
) -> Array:
    """Mulero-Cachadina surface tension ``sum_k s_k * (1 - T/tc)^n_k`` (N/m).

    The three-term REFPROP fit of Mulero, Cachadina, and Parra (J. Phys. Chem. Ref.
    Data, 2012). With a single term it reduces to the van der Waals-Guggenheim
    form ``sigma0 * (1-Tr)^1.26``. The tension is zero (not NaN) above the critical
    point, and also just below it for the few fits that would turn negative there.

    Args:
        t: Temperature (K).
        tc: Critical temperatures (K).
        s0: Coefficient (N/m) of term 1.
        n0: Exponent of term 1.
        s1: Coefficient (N/m) of term 2.
        n1: Exponent of term 2.
        s2: Coefficient (N/m) of term 3.
        n2: Exponent of term 3.

    Returns:
        Surface tension (N/m).
    """
    tau = jnp.clip(1.0 - jnp.asarray(t) / tc, 0.0, 1.0)
    total = s0 * fading_power(tau, n0) + s1 * fading_power(tau, n1) + s2 * fading_power(tau, n2)
    return jnp.maximum(total, 0.0)


# --- Corresponding-states estimators --------------------------------------------


def pitzer_hvap(t: ArrayLike, tc: ArrayLike, omega: ArrayLike) -> Array:
    """Pitzer acentric-factor enthalpy of vaporization (J/mol).

    ``Hvap / (R*Tc) = 7.08*(1-Tr)^0.354 + 10.95*omega*(1-Tr)^0.456``, the
    three-parameter corresponding-states correlation recommended by Poling et al.
    (5th ed., eq. 7-9.4), good to a few percent for normal fluids over
    ``0.6 < Tr < 1``. Clipped to zero above the critical temperature.

    Args:
        t: Temperature (K).
        tc: Critical temperatures (K).
        omega: Acentric factors.

    Returns:
        Enthalpy of vaporization (J/mol).
    """
    tr = jnp.clip(jnp.asarray(t) / tc, 0.0, 1.0)
    tau = 1.0 - tr
    return (
        R
        * jnp.asarray(tc)
        * (7.08 * fading_power(tau, 0.354) + 10.95 * omega * fading_power(tau, 0.456))
    )


def watson_hvap(
    hvap_ref: ArrayLike, t_ref: ArrayLike, t: ArrayLike, tc: ArrayLike, n: float = 0.38
) -> Array:
    """Watson rescaling of a known enthalpy of vaporization to another temperature.

    ``Hvap(T) = Hvap(T_ref) * ((1-Tr) / (1-Tr_ref))^n`` with the classic
    ``n = 0.38`` exponent. Use when a single measured point (say at the normal
    boiling temperature) is available.

    Args:
        hvap_ref: Known enthalpy of vaporization (J/mol).
        t_ref: Temperature (K) at which it's known.
        t: Temperature (K).
        tc: Critical temperatures (K).
        n: Watson's exponent.

    Returns:
        Enthalpy of vaporization at ``t`` (J/mol).
    """
    tc = jnp.asarray(tc)
    tau = jnp.clip(1.0 - jnp.asarray(t) / tc, 0.0, 1.0)
    tau_ref = jnp.clip(1.0 - jnp.asarray(t_ref) / tc, 1e-12, 1.0)
    return jnp.asarray(hvap_ref) * fading_power(tau / tau_ref, n)


def rowlinson_bondi_cp(t: ArrayLike, tc: ArrayLike, omega: ArrayLike, cp_ideal: ArrayLike) -> Array:
    """Rowlinson-Bondi saturated-liquid heat capacity (J/mol/K).

    ``(Cp_L - Cp_ig)/R = 1.45 + 0.45/(1-Tr) + 0.25*omega*(17.11
    + 25.2*(1-Tr)^(1/3)/Tr + 1.742/(1-Tr))`` (Poling et al., 5th ed.,
    eq. 6-6.1). Diverges at the critical point, as the physical ``Cp`` does;
    ``Tr`` is clipped just below one to keep autodiff finite.

    Args:
        t: Temperature (K).
        tc: Critical temperatures (K).
        omega: Acentric factors.
        cp_ideal: Ideal-gas heat capacity at ``t`` (J/mol/K).

    Returns:
        Heat capacity of the liquid (J/mol/K).
    """
    tr = within(jnp.asarray(t) / tc, 1e-6, 1.0 - 1e-9)
    tau = 1.0 - tr
    bracket = 17.11 + 25.2 * tau ** (1.0 / 3.0) / tr + 1.742 / tau
    return jnp.asarray(cp_ideal) + R * (1.45 + 0.45 / tau + 0.25 * omega * bracket)


# --- Name-based dispatchers over the curated tables ------------------------------

#: Reduced temperature that stands in for a dissolved gas's own, at the least.
_DISSOLVED_TR = 0.9


def per_component(components: list[Component], t: ArrayLike) -> Array:
    """Broadcast ``t`` (K) to one temperature per component.

    Args:
        components: Component names, or `Component` records.
        t: Temperature (K).

    Returns:
        Temperatures (K), shape ``(n,)``.
    """
    return jnp.broadcast_to(jnp.asarray(t, dtype=float), (len(components),))


def only_below(t: Array, t_limit: ArrayLike, value: Array) -> Array:
    """``value`` below ``t_limit`` (K), a critical temperature; NaN above it.

    A liquid correlation continues past the critical point, but the liquid
    doesn't.

    Args:
        t: Temperature (K).
        t_limit: Temperature (K) at which the property ends.
        value: The property below it.

    Returns:
        The value, or NaN.
    """
    ok = t < t_limit
    return gate_derivative(jnp.where(ok, value, jnp.nan), ok, t)


def liquid_mixture_temperatures(components: list[Component], t: ArrayLike, x: Array) -> Array:
    """Temperatures (K) at which to evaluate the pure liquids of a liquid mixture.

    That's the mixture temperature itself, except for a component near or above
    its critical temperature, such as a dissolved gas. It has no liquid of its own
    at ``t``, so it's represented by its saturated liquid at a reduced temperature
    of 0.9, or at the mixture's reduced temperature if that's higher. The rule is
    continuous, leaves a pure liquid unchanged, and gives a molar volume close to
    the partial molar volume of a typical dissolved gas.

    The mixture's critical temperature is the volume-fraction average of Li
    (1971). Where it lies below ``t``, there's no liquid, and components above
    their critical temperature keep a temperature at which their liquid properties
    are NaN.

    Args:
        components: Component names, or `Component` records.
        t: Temperature (K).
        x: Mole fractions, shape ``(n,)``.

    Returns:
        One temperature (K) per component.
    """
    x = jnp.asarray(x)
    tc = jnp.asarray([c.tc for c in components])
    # Zc is about 0.27, which is close enough for a weight.
    vc = jnp.asarray([c.vc if c.vc is not None else 0.27 * R * c.tc / c.pc for c in components])
    tc_mixture = jnp.sum(x * vc * tc) / jnp.sum(x * vc)
    reduced = jnp.maximum(_DISSOLVED_TR, jnp.asarray(t, dtype=float) / tc_mixture)
    return jnp.minimum(per_component(components, t), tc * reduced)


def heat_of_vaporization(components: list[str] | list[Component], t: ArrayLike) -> Array:
    """Per-component enthalpy of vaporization ``Hvap_i(T)`` (J/mol).

    Uses the curated DIPPR-106 fit where one exists and the Pitzer
    corresponding-states correlation (`pitzer_hvap`) otherwise, so the
    result is defined for every database component. Values go to zero toward each
    component's critical temperature, where the liquid and the vapor become one.

    Args:
        components: Component names, or `Component` records.
        t: Temperature (K).

    Returns:
        Enthalpies of vaporization (J/mol), shape ``(n,)``, NaN above a critical temperature.
    """
    values: list[Array] = []
    for comp in resolve(components):
        row = HVAP_DIPPR106.get(comp.name)
        if row is not None:
            tc_fit, c1, c2, c3, c4, _tmin, _tmax = row
            value, limit = dippr106(t, tc_fit, c1, c2, c3, c4), max(tc_fit, comp.tc)
        else:
            value, limit = pitzer_hvap(t, comp.tc, comp.omega), comp.tc
        values.append(jnp.where(jnp.asarray(t) > limit, jnp.nan, value))
    return jnp.stack(values)


def liquid_heat_capacity(components: list[str] | list[Component], t: ArrayLike) -> Array:
    """Per-component saturated-liquid heat capacity ``Cp_L_i(T)`` (J/mol/K).

    Uses the curated DIPPR-100 fit within its temperature range. Outside it, the
    Rowlinson-Bondi corresponding-states estimate (`rowlinson_bondi_cp`) is scaled
    to match the nearest end of the fit, which may be a single measured value at
    298.15 K. A component without a fit uses the estimate as it is, which can be 40%
    high for a polar one. NaN at or above a component's critical temperature.

    Args:
        components: Component names, or `Component` records.
        t: Temperature (K).

    Returns:
        Heat capacities (J/mol/K), shape ``(n,)``, NaN above a critical temperature.

    Raises:
        ValueError: If a component has neither a fit nor ideal-gas heat-capacity data.
    """
    resolved = resolve(components)
    missing = [c.name for c in resolved if c.cp_ig is None and c.name not in CP_LIQUID_DIPPR100]
    if missing:
        raise ValueError(f"no liquid or ideal-gas heat capacity data for: {missing}")
    t = jnp.asarray(t, dtype=float)

    def estimate(comp: Component, at: ArrayLike) -> Array:
        if comp.cp_ig is None:
            return jnp.ones_like(t)
        ideal = cp_ig(at, *ideal_gas_coeffs([comp]))[0]
        return rowlinson_bondi_cp(at, comp.tc, comp.omega, ideal)

    values: list[Array] = []
    for comp in resolved:
        value = estimate(comp, t)
        row = CP_LIQUID_DIPPR100.get(comp.name)
        if row is not None:
            *coefficients, t_min, t_max = row
            nearest = within(t, t_min, t_max)
            value = dippr100(nearest, *coefficients) * value / estimate(comp, nearest)
        values.append(only_below(t, comp.tc, value))
    return jnp.stack(values)
