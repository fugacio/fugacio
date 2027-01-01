"""Differentiable equipment sizing, capital/operating costing, and economics.

To *optimize* a process you need an objective with units of money, and that means
sizing equipment and costing it. This module supplies smooth, differentiable
correlations for both, so a total-annual-cost or net-present-value objective
plugs straight into the gradient-based optimizers in
`fugacio.sim.optimize`: you can take the derivative of installed cost with
respect to a reflux ratio or a heat-exchanger approach temperature.

Sizing
------
Physically grounded sizing from process quantities: heat-exchanger area from duty
and a log-mean temperature difference, column diameter from the Souders-Brown
flooding velocity, vessel volume from a residence time, and so on.

Costing
-------
The **Turton** correlations (Turton et al., *Analysis, Synthesis and Design of
Chemical Processes*) for purchased and bare-module cost:

* purchased cost ``log10 Cp0 = K1 + K2 log10 A + K3 (log10 A)^2`` in the size
  attribute ``A``;
* a pressure factor ``log10 F_P = C1 + C2 log10 P + C3 (log10 P)^2``, or for a vessel
  one that follows from the wall thickness;
* the bare-module cost ``C_BM = Cp0 (B1 + B2 F_M F_P)`` with a material factor
  ``F_M`` for exchangers, pumps, and vessels, and ``C_BM = Cp0 F_BM F_P`` with a single
  bare-module factor ``F_BM`` for compressors, trays, and fired heaters;
* escalation from the correlation basis (CEPCI 397, year 2001) to a target CEPCI.

These are smooth in the size and pressure, hence differentiable. The coefficients were
checked against several open implementations of the method, not against the book itself.
They're for screening-level estimates, not a substitute for a vendor quote.

Operating cost and finance
------------------------
Utility pricing on an energy basis, the capital-recovery factor, total annual
cost, net present value, and discounted payback, all differentiable.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import NamedTuple

import jax.numpy as jnp
from jax import Array

from fugacio.sim.numerics import clamp, only_if
from fugacio.thermo._iteration import is_traced
from fugacio.thermo.constants import R
from fugacio.thermo.implicit import gate_tree

ArrayLike = Array | float

#: Reference Chemical Engineering Plant Cost Index of the Turton correlations
#: (year 2001). Escalate to a target year by the ratio of indices.
CEPCI_REF = 397.0
#: A recent CEPCI value (2018) used as the default target.
CEPCI_DEFAULT = 603.1
#: Default operating hours per year (~91 % stream factor).
HOURS_PER_YEAR = 8000.0


# --------------------------------------------------------------------------- #
# Turton cost-correlation coefficients (representative screening values)
# --------------------------------------------------------------------------- #
class _Turton(NamedTuple):
    """Cost coefficients for one equipment type.

    ``materials`` holds ``F_M`` for each construction material where ``b1`` is above
    zero, and the whole bare-module factor ``F_BM`` where ``b1`` is zero and ``b2`` one.
    The pressure factor is 1 up to ``p_min`` (barg), where its correlation starts, and
    the correlation was fitted up to ``p_max``.
    """

    k1: float
    k2: float
    k3: float
    b1: float
    b2: float
    size_min: float
    size_max: float
    materials: dict[str, float]
    c1: float = 0.0
    c2: float = 0.0
    c3: float = 0.0
    p_min: float = float("inf")
    p_max: float = float("inf")


#: What each kind's size means and which sizes and pressures its cost covers.
COST_COVERAGE: dict[str, str] = {
    "heat_exchanger": "area of 10 to 1000 m^2, up to 140 barg",
    "pump": "shaft power of 1 to 300 kW, up to 100 barg",
    "compressor": "fluid power of 450 to 3000 kW",
    "vessel": "volume of 0.3 to 520 m^3, up to 320 barg",
    "tray": "area of one tray of 0.07 to 12.3 m^2",
    "fired_heater": "duty of 1000 to 100,000 kW, up to 200 barg",
}

#: Coefficients by equipment kind. The comments name the size attribute. The materials
#: are carbon steel (CS), stainless steel (SS), nickel alloy (Ni), and titanium (Ti).
_TURTON: dict[str, _Turton] = {
    # Floating-head shell-and-tube exchanger; area [m^2]. Both sides are of the material,
    # and the pressure is on the tube side.
    "heat_exchanger": _Turton(
        4.8306,
        -0.8509,
        0.3187,
        1.63,
        1.66,
        10.0,
        1000.0,
        {"CS": 1.0, "SS": 2.73, "Ni": 3.73, "Ti": 11.4},
        -0.00164,
        -0.00627,
        0.0123,
        5.0,
        140.0,
    ),
    # Centrifugal pump; shaft power [kW]. The basis for F_M is cast iron.
    "pump": _Turton(
        3.3892,
        0.0536,
        0.1538,
        1.89,
        1.35,
        1.0,
        300.0,
        {"CS": 1.55, "SS": 2.28, "Ni": 4.36},
        -0.3935,
        0.3957,
        -0.00226,
        10.0,
        100.0,
    ),
    # Centrifugal compressor; fluid power [kW].
    "compressor": _Turton(
        2.2897,
        1.3604,
        -0.1027,
        0.0,
        1.0,
        450.0,
        3000.0,
        {"CS": 2.7, "SS": 5.8, "Ni": 11.5},
    ),
    # Vertical process vessel or column shell; volume [m^3]. See `_vessel_pressure_factor`.
    "vessel": _Turton(
        3.4974,
        0.4485,
        0.1074,
        2.25,
        1.82,
        0.3,
        520.0,
        {"CS": 1.0, "SS": 3.11, "Ni": 7.07, "Ti": 9.4},
        p_max=320.0,
    ),
    # One sieve tray; area [m^2]. Added on top of the shell.
    "tray": _Turton(
        2.9949,
        0.4465,
        0.3961,
        0.0,
        1.0,
        0.07,
        12.3,
        {"CS": 1.0, "SS": 1.83, "Ni": 5.58},
    ),
    # Fired heater for a process stream that doesn't react; duty [kW].
    "fired_heater": _Turton(
        7.3488,
        -1.1666,
        0.2028,
        0.0,
        1.0,
        1000.0,
        100000.0,
        {"CS": 2.13, "SS": 2.81},
        0.1347,
        -0.2368,
        0.1021,
        10.0,
        200.0,
    ),
}


class EquipmentCost(NamedTuple):
    """Costed equipment item.

    Attributes:
        kind: Equipment kind (key into the Turton table).
        size: The sizing attribute used (area m^2, power kW, or volume m^3).
        purchased: Purchased cost ``Cp0`` escalated to the target CEPCI ($).
        bare_module: Installed bare-module cost ``C_BM`` ($).
        in_range: Whether the size and the pressure are within the correlations. If not,
            treat the cost as a rough bound.
    """

    kind: str
    size: Array
    purchased: Array
    bare_module: Array
    in_range: Array


# --------------------------------------------------------------------------- #
# Equipment sizing
# --------------------------------------------------------------------------- #
def lmtd(dt1: ArrayLike, dt2: ArrayLike) -> Array:
    """Log-mean temperature difference of the two terminal approaches.

    Smooth everywhere for positive approaches: near ``dt1 = dt2``, a series replaces the
    logarithm, so the first two derivatives stay right. The result is zero if one
    approach is, with NaN derivatives, because the slope is infinite there. It's NaN if
    one is negative, because the temperatures cross.

    Args:
        dt1: Temperature difference at one end (K).
        dt2: Temperature difference at the other end (K).

    Returns:
        Temperature difference (K).
    """
    d1 = jnp.asarray(dt1, dtype=float)
    d2 = jnp.asarray(dt2, dtype=float)
    apart = (d1 > 0.0) & (d2 > 0.0)
    a, b = jnp.where(apart, d1, 1.0), jnp.where(apart, d2, 1.0)
    mean = 0.5 * (a + b)
    x = (a - b) / (a + b)
    near = jnp.abs(x) < 1e-3
    logarithm = jnp.log(jnp.where(near, 2.0, a / b))
    value = jnp.where(near, mean * (1.0 - x**2 / 3.0 - 4.0 * x**4 / 45.0), (a - b) / logarithm)
    crossed = (d1 < 0.0) | (d2 < 0.0) | jnp.isnan(d1 + d2)
    value = jnp.where(apart, value, jnp.where(crossed, jnp.nan, 0.0))
    return gate_tree(value, apart, (d1, d2))


def heat_exchanger_area(
    duty: ArrayLike, u: ArrayLike, dt_hot: ArrayLike, dt_cold: ArrayLike
) -> Array:
    """Required heat-transfer area ``A = |Q| / (U * LMTD)`` (m^2).

    Args:
        duty: Heat duty ``Q`` (W); the magnitude is used.
        u: Overall heat-transfer coefficient (W/m^2/K).
        dt_hot: Terminal temperature approach at the hot end (K).
        dt_cold: Terminal temperature approach at the cold end (K).

    Returns:
        Area (m^2), or NaN if ``u`` isn't above zero or the temperatures cross.
    """
    u = jnp.asarray(u, dtype=float)
    area = jnp.abs(jnp.asarray(duty, dtype=float)) / (u * lmtd(dt_hot, dt_cold))
    return only_if(u > 0.0, area, duty, u, dt_hot, dt_cold)


def vapor_molar_volume_ideal(t: ArrayLike, p: ArrayLike) -> Array:
    """Ideal-gas molar volume ``V = R T / P`` (m^3/mol), a sizing convenience.

    Args:
        t: Temperature (K).
        p: Pressure (Pa).

    Returns:
        Molar volume (m^3/mol).
    """
    return R * jnp.asarray(t) / jnp.asarray(p)


def column_diameter(
    vapor_molar_flow: ArrayLike,
    vapor_density: ArrayLike,
    liquid_density: ArrayLike,
    *,
    molar_mass: ArrayLike,
    k_drum: ArrayLike = 0.07,
    flooding: ArrayLike = 0.8,
) -> Array:
    """Column (or knock-out drum) diameter from the Souders-Brown flooding velocity.

    The maximum vapor velocity is ``u_max = k sqrt((rho_L - rho_V)/rho_V)``; the
    diameter follows from the volumetric vapor load at the design fraction of
    flooding.

    Args:
        vapor_molar_flow: Vapor molar flow (mol/s).
        vapor_density: Vapor mass density (kg/m^3).
        liquid_density: Liquid mass density (kg/m^3).
        molar_mass: Molar mass of the vapor (g/mol), as from `fugacio.sim.molar_mass`.
        k_drum: Souders-Brown coefficient (m/s).
        flooding: Design fraction of the flooding velocity.

    Returns:
        Diameter (m), or NaN if the vapor isn't lighter than the liquid, its molar mass
        is below 1 g/mol, which suggests a value in kg/mol, or ``flooding`` isn't a
        fraction between 0 and 1.
    """
    rho_v = jnp.asarray(vapor_density)
    rho_l = jnp.asarray(liquid_density)
    fraction = jnp.asarray(flooding, dtype=float)
    separates = (rho_l > rho_v) & (jnp.asarray(molar_mass) >= 1.0)
    separates = separates & (fraction > 0.0) & (fraction <= 1.0)
    u_max = jnp.asarray(k_drum) * jnp.sqrt(jnp.where(separates, rho_l - rho_v, 1.0) / rho_v)
    u_design = fraction * u_max
    mass_flow = jnp.asarray(vapor_molar_flow) * jnp.asarray(molar_mass) * 1e-3  # kg/s
    volumetric = mass_flow / rho_v  # m^3/s
    area = volumetric / u_design
    diameter = jnp.sqrt(4.0 * area / jnp.pi)
    return only_if(separates, diameter, vapor_molar_flow, rho_v, rho_l, k_drum, fraction)


def column_height(
    n_stages: ArrayLike, *, tray_spacing: ArrayLike = 0.6, extra: ArrayLike = 4.0
) -> Array:
    """Tangent-to-tangent column height from the stage count and tray spacing (m).

    ``extra`` (m) is the added height for the sump, disengagement, and nozzles.

    Args:
        n_stages: Number of trays.
        tray_spacing: Distance between trays (m).
        extra: Added height (m).

    Returns:
        Height (m).
    """
    return jnp.asarray(n_stages) * jnp.asarray(tray_spacing) + jnp.asarray(extra)


def vessel_volume(
    volumetric_flow: ArrayLike, *, residence_time: ArrayLike = 300.0, fill: ArrayLike = 0.5
) -> Array:
    """Vessel volume (m^3) from a volumetric flow (m^3/s) and liquid residence time (s).

    ``fill`` is the fraction of the vessel that the liquid takes up (0 to 1).

    Args:
        volumetric_flow: Liquid flow (m^3/s).
        residence_time: Time that the liquid spends in the vessel (s).
        fill: Fraction of the vessel that's liquid.

    Returns:
        Volume (m^3), or NaN if ``fill`` isn't above zero and at most one.
    """
    fill = jnp.asarray(fill, dtype=float)
    volume = jnp.asarray(volumetric_flow) * jnp.asarray(residence_time) / fill
    return only_if((fill > 0.0) & (fill <= 1.0), volume, volumetric_flow, residence_time, fill)


def cylinder_volume(diameter: ArrayLike, height: ArrayLike) -> Array:
    """Volume of a vertical cylinder (m^3), a column shell from its size.

    Args:
        diameter: Inside diameter (m).
        height: Height of the straight side (m).

    Returns:
        Volume (m^3).
    """
    d = jnp.asarray(diameter)
    return jnp.pi * d**2 / 4.0 * jnp.asarray(height)


# --------------------------------------------------------------------------- #
# Turton costing
# --------------------------------------------------------------------------- #
def purchased_cost(kind: str, size: ArrayLike) -> Array:
    """Purchased equipment cost ``Cp0`` at the correlation basis (CEPCI 397), in $.

    Args:
        kind: Equipment kind (see `bare_module_cost`).
        size: Capacity in the unit of that kind. Outside the correlation's range, the
            cost stays at its value at the limit.

    Returns:
        The cost, or NaN if ``size`` isn't above zero.

    Raises:
        KeyError: For an unknown ``kind``.
    """
    c = _coeffs(kind)
    a = jnp.asarray(size, dtype=float)
    log_a = jnp.log10(clamp(a, c.size_min, c.size_max))
    cost = 10.0 ** (c.k1 + c.k2 * log_a + c.k3 * log_a**2)
    return only_if(a > 0.0, cost, a)


def _vessel_pressure_factor(pressure_barg: Array, diameter: Array) -> Array:
    """Cost factor for the wall of a carbon-steel vessel, from the ASME thickness.

    The basis is a wall of 6.3 mm, which includes 3.15 mm for corrosion. A vessel under a
    vacuum below -0.5 barg needs stiffening, which counts as 1.25. The formula is for walls
    that are thin next to the radius. No wall of this steel holds 850/0.6 bar.
    """
    p = pressure_barg + 1.0
    strength = 850.0 - 0.6 * p
    holds = strength > 0.0
    wall = p * diameter / (2.0 * jnp.where(holds, strength, 1.0)) + 0.00315
    factor = jnp.where(pressure_barg < -0.5, 1.25, clamp(wall / 0.0063, 1.0))
    return only_if(holds, factor, pressure_barg, diameter)


def pressure_factor(
    kind: str, pressure_barg: ArrayLike, *, diameter: ArrayLike | None = None
) -> Array:
    """Turton pressure factor ``F_P`` (>= 1) for the equipment at gauge pressure (barg).

    It's 1 up to the pressure where each correlation starts: 5 barg for an exchanger, and
    10 barg for a pump or a fired heater. It's always 1 for a compressor or a tray.

    Args:
        kind: Equipment kind (see `bare_module_cost`).
        pressure_barg: Design gauge pressure (barg).
        diameter: Diameter of a vessel (m), which its pressure factor needs.

    Returns:
        The factor.

    Raises:
        KeyError: For an unknown ``kind``.
        ValueError: For a vessel without a ``diameter``.
    """
    c = _coeffs(kind)
    p = jnp.asarray(pressure_barg, dtype=float)
    if kind == "vessel":
        if diameter is None:
            raise ValueError("the pressure factor of a vessel depends on its diameter")
        return _vessel_pressure_factor(p, jnp.asarray(diameter, dtype=float))
    applies = p > c.p_min
    log_p = jnp.log10(jnp.where(applies, p, 1.0))
    fp = 10.0 ** (c.c1 + c.c2 * log_p + c.c3 * log_p**2)
    return jnp.where(applies, clamp(fp, 1.0), 1.0)


def tray_quantity_factor(n_trays: ArrayLike) -> Array:
    """Turton quantity factor ``F_q`` that multiplies the cost of each of ``n_trays`` trays.

    Small orders cost more per tray: the factor is 3 for a single tray and falls to 1 at
    20 trays.

    Args:
        n_trays: Number of trays.

    Returns:
        The factor.
    """
    log_n = jnp.log10(clamp(jnp.asarray(n_trays, dtype=float), 1.0, 20.0))
    return clamp(10.0 ** (0.4771 + 0.08516 * log_n - 0.3473 * log_n**2), 1.0)


def bare_module_cost(
    kind: str,
    size: ArrayLike,
    *,
    pressure_barg: ArrayLike = 0.0,
    material: str = "CS",
    diameter: ArrayLike | None = None,
    cepci: ArrayLike = CEPCI_DEFAULT,
) -> EquipmentCost:
    """Installed (bare-module) cost ``C_BM`` escalated to the target CEPCI.

    Args:
        kind: Equipment kind, which also sets the meaning of ``size``:
            ``"heat_exchanger"`` (area, 10 to 1000 m^2), ``"pump"`` (shaft power, 1 to
            300 kW), ``"compressor"`` (fluid power, 450 to 3000 kW), ``"vessel"``
            (volume, 0.3 to 520 m^3), ``"tray"`` (area of one tray, 0.07 to 12.3 m^2;
            multiply by `tray_quantity_factor` for fewer than 20), or
            ``"fired_heater"`` (duty, 1000 to 100,000 kW).
        size: Capacity in the unit above. Outside the range, the cost stays constant
            and its gradient is zero, so split larger equipment into several units.
        pressure_barg: Design gauge pressure (barg), on the tube side of an exchanger. It
            has no effect on compressors or trays.
        material: ``"CS"`` (carbon steel), ``"SS"`` (stainless steel), ``"Ni"`` (nickel
            alloy), or ``"Ti"`` (titanium). Exchangers and vessels come in all four;
            pumps, compressors, and trays not in titanium; and fired heaters only in
            carbon or stainless steel.
        diameter: Diameter of a vessel (m), for the effect of pressure on its wall. The
            default is that of a cylinder three times as long as it's wide.
        cepci: Target cost index.

    Returns:
        An `EquipmentCost`. Its costs are NaN if ``size`` isn't above zero.

    Raises:
        KeyError: For an unknown ``kind``, or a ``material`` that the kind doesn't come in.
    """
    c = _coeffs(kind)
    if material not in c.materials:
        raise KeyError(f"unknown material {material!r} for {kind}; known: {sorted(c.materials)}")
    a = jnp.asarray(size, dtype=float)
    p = jnp.asarray(pressure_barg, dtype=float)
    if kind == "vessel" and diameter is None:
        # The clip keeps the gradient finite at an impossible size.
        diameter = (4.0 * jnp.maximum(a, 1e-9) / (3.0 * jnp.pi)) ** (1.0 / 3.0)
    fp = pressure_factor(kind, p, diameter=diameter)
    purchased = purchased_cost(kind, a) * jnp.asarray(cepci) / CEPCI_REF
    return EquipmentCost(
        kind=kind,
        size=a,
        purchased=purchased,
        bare_module=only_if(
            a > 0.0, purchased * (c.b1 + c.b2 * c.materials[material] * fp), a, p, diameter, cepci
        ),
        in_range=(a >= c.size_min) & (a <= c.size_max) & (p <= c.p_max),
    )


def _coeffs(kind: str) -> _Turton:
    if kind not in _TURTON:
        raise KeyError(f"unknown equipment kind {kind!r}; known: {sorted(_TURTON)}")
    return _TURTON[kind]


# --------------------------------------------------------------------------- #
# Utilities (operating cost)
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class Utility:
    """A priced utility on an energy basis.

    Attributes:
        name: Utility name.
        price_per_gj: Price ($/GJ of heating or cooling delivered).
        heats: Whether it heats (``True``) or cools (``False``), or ``None`` for either.
        temperature: Temperature (K) at which it condenses or is supplied, or ``None`` if it
            has no fixed one.
    """

    name: str
    price_per_gj: ArrayLike
    heats: bool | None = None
    temperature: float | None = None


#: Representative utility prices ($/GJ); screening-level values. The steam condenses at the
#: pressures in `STEAM_LEVELS`.
UTILITIES: dict[str, Utility] = {
    "cooling_water": Utility("cooling water", 0.35, False, 303.15),
    "chilled_water": Utility("chilled water", 4.5, False, 278.15),
    "refrigeration": Utility("refrigeration", 7.9, False, 253.15),
    "lp_steam": Utility("low-pressure steam", 13.3, True, 424.9),
    "mp_steam": Utility("medium-pressure steam", 14.2, True, 457.2),
    "hp_steam": Utility("high-pressure steam", 17.7, True, 526.4),
    "fired_heat": Utility("fired heat", 11.1, True, None),
    "electricity": Utility("electricity", 18.7, True, None),
}


def utility_cost(
    duty: ArrayLike, kind: str | Utility, *, hours_per_year: ArrayLike = HOURS_PER_YEAR
) -> Array:
    """Annual cost of a utility duty ($/yr) from its energy price.

    Args:
        duty: Duty (W); the magnitude is used (heating or cooling alike).
        kind: Utility key in `UTILITIES`, or a `Utility` with your own price.
        hours_per_year: Operating hours per year.

    Returns:
        Cost ($/yr).

    Raises:
        KeyError: For an unknown ``kind``.
    """
    energy_gj = jnp.abs(jnp.asarray(duty)) * jnp.asarray(hours_per_year) * 3600.0 / 1e9
    return energy_gj * _priced(kind).price_per_gj


def _priced(kind: str | Utility) -> Utility:
    if isinstance(kind, Utility):
        return kind
    if kind not in UTILITIES:
        raise KeyError(f"unknown utility {kind!r}; known: {sorted(UTILITIES)}")
    return UTILITIES[kind]


# --------------------------------------------------------------------------- #
# Financial metrics
# --------------------------------------------------------------------------- #
#: Interest rate below which the formulas switch to their expansion around zero.
_SMALL_RATE = 1e-7

#: What to say about an interest rate that looks like a percentage.
PERCENT_RATE = "an interest rate is a fraction per year, at most 1; give 0.1 for 10%, not {:g}"


def capital_recovery_factor(interest_rate: ArrayLike, years: ArrayLike) -> Array:
    """Capital-recovery factor ``i(1+i)^n / ((1+i)^n - 1)`` for interest ``i`` over ``n`` years.

    Without interest, it's ``1 / n``.

    Args:
        interest_rate: Interest rate per year, as a fraction.
        years: Life of the plant (years).

    Returns:
        The factor (1/yr), or NaN if ``years`` isn't above zero.

    Raises:
        ValueError: If a concrete rate is above 1, which is 100% per year.
    """
    i = jnp.asarray(interest_rate, dtype=float)
    n = jnp.asarray(years, dtype=float)
    if not is_traced(i) and bool(jnp.any(i > 1.0)):
        raise ValueError(PERCENT_RATE.format(float(jnp.max(i))))
    small = jnp.abs(i) < _SMALL_RATE
    gain = jnp.expm1(n * jnp.log1p(jnp.where(small, 0.1, i)))
    series = (1.0 + i * (n + 1.0) / 2.0 + i**2 * (n**2 - 1.0) / 12.0) / n
    return only_if(n > 0.0, jnp.where(small, series, i * (1.0 + gain) / gain), i, n)


def annualized_capital(
    capex: ArrayLike, *, interest_rate: ArrayLike = 0.1, years: ArrayLike = 10.0
) -> Array:
    """Annualized capital charge ``CRF * CAPEX`` ($/yr).

    Args:
        capex: Installed capital ($).
        interest_rate: Interest rate per year, as a fraction.
        years: Life of the plant (years).

    Returns:
        Cost ($/yr).
    """
    return capital_recovery_factor(interest_rate, years) * jnp.asarray(capex)


def total_annual_cost(
    capex: ArrayLike, opex: ArrayLike, *, interest_rate: ArrayLike = 0.1, years: ArrayLike = 10.0
) -> Array:
    """Total annual cost ``TAC = CRF * CAPEX + OPEX`` ($/yr), the screening objective.

    Args:
        capex: Installed capital ($).
        opex: Operating cost ($/yr).
        interest_rate: Interest rate per year, as a fraction.
        years: Life of the plant (years).

    Returns:
        Cost ($/yr).
    """
    return annualized_capital(capex, interest_rate=interest_rate, years=years) + jnp.asarray(opex)


def npv(cash_flows: Array, *, discount_rate: ArrayLike = 0.1) -> Array:
    """Net present value of a cash-flow stream (index 0 is now), discounted at ``discount_rate``.

    Args:
        cash_flows: Net cash flow of each year ($), starting now.
        discount_rate: Discount rate per year, as a fraction.

    Returns:
        Net present value ($).
    """
    cf = jnp.asarray(cash_flows, dtype=float)
    periods = jnp.arange(cf.shape[0])
    return jnp.sum(cf / (1.0 + jnp.asarray(discount_rate)) ** periods)


def discounted_payback(
    capex: ArrayLike, annual_cash: ArrayLike, *, discount_rate: ArrayLike = 0.1
) -> Array:
    """Discounted payback period (years) for a uniform annual cash inflow.

    Solves ``CAPEX = annual_cash * (1 - (1+i)^-n) / i`` for ``n`` in closed form;
    differentiable in all arguments. Without interest, it's ``capex / annual_cash``. The
    result is ``nan`` when the project never pays back, that is, when
    ``capex * discount_rate >= annual_cash``.

    Args:
        capex: Capital cost ($).
        annual_cash: Cash inflow per year ($/yr).
        discount_rate: Discount rate per year, as a fraction.

    Returns:
        Time (years).
    """
    i = jnp.asarray(discount_rate, dtype=float)
    a = jnp.asarray(annual_cash, dtype=float)
    c = jnp.asarray(capex, dtype=float)
    simple = c / a
    small = jnp.abs(i) < _SMALL_RATE
    pays_back = (a > 0.0) & (simple * i < 1.0)
    paid = jnp.where(pays_back & ~small, simple * i, 0.5)
    years = -jnp.log1p(-paid) / jnp.log1p(jnp.where(small, 0.1, i))
    curvature = simple**2 / 3.0 + simple / 4.0 - 1.0 / 12.0
    series = simple * (1.0 + 0.5 * i * (simple + 1.0) + i**2 * curvature)
    years = jnp.where(small, series, years)
    return only_if(pays_back, years, c, a, i)


def installed_capital(items: list[EquipmentCost], *, lang_factor: ArrayLike = 1.0) -> Array:
    """Total installed capital from a list of costed items (optionally Lang-scaled).

    Args:
        items: Costed equipment, from `bare_module_cost`.
        lang_factor: Multiplier on the total.

    Returns:
        Cost ($).
    """
    total = sum((it.bare_module for it in items), jnp.asarray(0.0))
    return jnp.asarray(lang_factor) * total
