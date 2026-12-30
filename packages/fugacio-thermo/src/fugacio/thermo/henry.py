"""Gases dissolved in water, by Henry's law.

An activity-coefficient model refers each component to its pure liquid. Above its critical
temperature, a gas has none, so its fugacity in the liquid is written with Henry's constant
instead:

``f_i^L = x_i H_i(T)``, with ``H_i = lim f_i / x_i`` as ``x_i`` goes to zero in water.

The constants of 14 gases come from the IAPWS guideline G7-04, which fits

``ln(H / p_w) = A / Tr + B tau**0.355 / Tr + C Tr**(-0.41) exp(tau)``

to measurements between the freezing point and at least 473 K. Here ``p_w`` is the vapor
pressure of water, ``Tr = T / Tc`` with the critical temperature of water, and
``tau = 1 - Tr``.

`HenryReferences` puts these constants in the place of the gases' vapor pressures, and
`SolventActivity` applies an activity model to the rest of the liquid. Together they make a
`fugacio.thermo.GammaPhiPackage` for a mixture with dissolved gases, and the heat of solution
follows from the temperature dependence of ``H``. ``package_for(..., henry=...)`` in
`fugacio.sim` builds one.

The constants apply at the vapor pressure of water. With ``poynting=True``, a higher pressure
raises them by the Krichevsky-Kasarnovsky factor ``exp(v (p - p_w) / (R T))``, where ``v`` is the
partial molar volume of the gas at 25 °C (`PARTIAL_VOLUMES`): 7% for 50 bar at room
temperature. Interactions between dissolved gases are left out, and so are reactions in the
liquid, such as the ionization of hydrogen sulfide in a caustic solution.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import jax
import jax.numpy as jnp
from jax import Array

from fugacio.thermo.activity.models import ActivityModel
from fugacio.thermo.components import Component, get, resolve
from fugacio.thermo.vapor_pressure import VaporPressure, vapor_pressures_for

ArrayLike = Array | float

#: ``(A, B, C, lowest, highest temperature)`` of each gas in water, from IAPWS G7-04, Table 2.
HENRY_WATER: dict[str, tuple[float, float, float, float, float]] = {
    "helium": (-3.52839, 7.12983, 4.47770, 273.21, 553.18),
    "neon": (-3.18301, 5.31448, 5.43774, 273.20, 543.36),
    "argon": (-8.40954, 4.29587, 10.52779, 273.19, 568.36),
    "krypton": (-8.97358, 3.61508, 11.29963, 273.19, 525.56),
    "xenon": (-14.21635, 4.00041, 15.60999, 273.22, 574.85),
    "hydrogen": (-4.73284, 6.08954, 6.06066, 273.15, 636.09),
    "nitrogen": (-9.67578, 4.72162, 11.70585, 278.12, 636.46),
    "oxygen": (-9.44833, 4.43822, 11.42005, 274.15, 616.52),
    "carbon monoxide": (-10.52862, 5.13259, 12.01421, 278.15, 588.67),
    "carbon dioxide": (-8.55445, 4.01195, 9.52345, 274.19, 642.66),
    "hydrogen sulfide": (-4.51499, 5.23538, 4.42126, 273.15, 533.09),
    "methane": (-10.44708, 4.66491, 12.12986, 275.46, 633.11),
    "ethane": (-19.67563, 4.51222, 20.62567, 275.44, 473.46),
    "sulfur hexafluoride": (-16.56118, 2.15289, 20.35440, 283.14, 505.55),
}

#: Partial molar volumes at infinite dilution in water, at 25 °C (m^3/mol). They're the standard
#: volumes of Shock, Helgeson, and Sverjensky (1989), Shock and Helgeson (1990), Shock and
#: McKinnon (1993), and Plyasunov and Shock (2001). That of sulfur hexafluoride is an estimate,
#: ``0.1 R Tc / Pc``, a rule that reproduces those of methane and ethane within 5%.
PARTIAL_VOLUMES: dict[str, float] = {
    "helium": 13.0e-6,
    "neon": 20.4e-6,
    "argon": 32.6e-6,
    "krypton": 33.5e-6,
    "xenon": 42.5e-6,
    "hydrogen": 25.2e-6,
    "nitrogen": 33.3e-6,
    "oxygen": 30.38e-6,
    "carbon monoxide": 33.8e-6,
    "carbon dioxide": 33.5e-6,
    "hydrogen sulfide": 34.92e-6,
    "methane": 36.0e-6,
    "ethane": 51.3e-6,
    "sulfur hexafluoride": 70.5e-6,
}

SOURCE = "IAPWS G7-04"
#: The guideline's own vapor pressure of water: ``Tr ln(p_w / pc) = sum(k * tau**power)``.
_WATER_TC, _WATER_PC = 647.096, 22.064e6
_WATER_TERMS = (
    (-7.85951783, 1.0),
    (1.84408259, 1.5),
    (-11.7866497, 3.0),
    (22.6807411, 3.5),
    (-15.9618719, 4.0),
    (1.80122502, 7.5),
)


def henry_gases() -> tuple[str, ...]:
    """Names of the gases whose Henry's constant in water is known, sorted.

    Returns:
        The names.
    """
    return tuple(sorted(HENRY_WATER))


def _coefficients(gas: str | Component) -> tuple[float, float, float, float, float]:
    name = gas.name if isinstance(gas, Component) else get(gas).name
    if name not in HENRY_WATER:
        raise KeyError(
            f"no Henry's constant for {name!r} in water; available: {', '.join(henry_gases())}"
        )
    return HENRY_WATER[name]


def _ln_henry(rows: Array, t: ArrayLike) -> Array:
    """``ln(H/Pa)`` for every row of coefficients.

    Beyond the measured range, ``ln H`` continues as a straight line in ``1/T``.
    """
    a, b, c, low, high = jnp.moveaxis(rows, -1, 0)
    inverse = 1.0 / jnp.asarray(t, dtype=float)
    bounded = jnp.where(
        inverse > 1.0 / low, 1.0 / low, jnp.where(inverse < 1.0 / high, 1.0 / high, inverse)
    )

    def curve(u: Array) -> Array:
        tr = 1.0 / (u * _WATER_TC)
        tau = 1.0 - tr
        water = sum(k * tau**power for k, power in _WATER_TERMS)
        return jnp.log(_WATER_PC) + (water + a + b * tau**0.355) / tr + c * tr**-0.41 * jnp.exp(tau)

    value, slope = jax.jvp(curve, (bounded,), (jnp.ones_like(bounded),))
    return value + slope * (inverse - bounded)


def henry_constant(gas: str | Component, t: ArrayLike) -> Array:
    """Henry's constant of a gas in water, ``lim f / x`` as ``x`` goes to zero.

    At low pressure, the mole fraction of the gas in the water is its partial pressure
    divided by this. The constant applies at the vapor pressure of water.

    Args:
        gas: One of `henry_gases`, or a synonym or formula.
        t: Temperature (K). Outside the measured range, the result is an extrapolation.

    Returns:
        The constant (Pa), in the shape of ``t``.

    Raises:
        KeyError: If the gas has no constant.
    """
    return jnp.exp(_ln_henry(jnp.asarray(_coefficients(gas)), t))


@dataclass(frozen=True)
class HenryReferences(VaporPressure):
    """Vapor pressures of the solvents, and Henry's constants of the gases dissolved in them.

    It takes the place of a `VaporPressure` in a gamma-phi calculation. The constants are
    those in water, whatever else the liquid contains.

    Attributes:
        henry: Coefficients of the gases, shape ``(m, 5)``.
        volumes: Partial molar volumes of the gases in water (m^3/mol), shape ``(m,)``.
        gases: Positions of the gases among the components.
        water: Position of water.
    """

    henry: Array | None = None
    volumes: Array | None = None
    gases: tuple[int, ...] = ()
    water: int = 0

    def ln_pressure(self, t: ArrayLike) -> Array:
        """``ln(P/Pa)`` of each solvent, and ``ln(H/Pa)`` of each gas, at ``t`` (K)."""
        solvents = super().ln_pressure(t)
        assert self.henry is not None
        return solvents.at[jnp.asarray(self.gases)].set(_ln_henry(self.henry, t))

    def exists(self, t: ArrayLike) -> Array:
        """Whether each component has a reference at ``t`` (K): a gas does wherever water does."""
        found = super().exists(t)
        return found.at[jnp.asarray(self.gases)].set(found[self.water])

    @property
    def condensable(self) -> Array:
        """Which components are referred to a pure liquid."""
        return jnp.ones(self.tc.shape, dtype=bool).at[jnp.asarray(self.gases)].set(False)

    def reference_pressure(self, t: ArrayLike) -> Array:
        """Pressure (Pa) at which each reference applies: for a gas, water's vapor pressure."""
        saturation = jnp.exp(super().ln_pressure(t))
        return saturation.at[jnp.asarray(self.gases)].set(saturation[self.water])

    def liquid_volumes(self, pure: Array) -> Array:
        """Molar volumes (m^3/mol) of the solvents, and partial ones of the gases."""
        assert self.volumes is not None
        return pure.at[jnp.asarray(self.gases)].set(self.volumes)


jax.tree_util.register_dataclass(
    HenryReferences,
    data_fields=["tc", "pc", "coefficients", "t_min", "henry", "volumes"],
    meta_fields=["sources", "gases", "water"],
)


def henry_references(
    components: Sequence[str] | Sequence[Component], gases: Sequence[str]
) -> HenryReferences:
    """References for a liquid of water, other solvents, and dissolved gases.

    Args:
        components: Component names, or `Component` records.
        gases: Names of the components to treat by Henry's law.

    Returns:
        The references, with the source of each.

    Raises:
        KeyError: If a gas has no constant.
        ValueError: If there's no gas, one isn't a component, or there's no water.
    """
    names = [c.name for c in resolve(components)]
    chosen = {get(gas).name for gas in gases}
    unknown = sorted(chosen - set(names))
    if unknown:
        raise ValueError(f"dissolved gases that aren't components: {', '.join(unknown)}")
    if not chosen:
        raise ValueError("name at least one dissolved gas")
    positions = tuple(i for i, name in enumerate(names) if name in chosen)
    rows = [_coefficients(names[i]) for i in positions]
    if "water" not in names:
        raise ValueError("Henry's constants are those in water, so water must be a component")
    curves = vapor_pressures_for(components)
    sources = list(curves.sources)
    for i, row in zip(positions, rows, strict=True):
        sources[i] = f"{SOURCE} Henry's constant in water, {row[3]:g} to {row[4]:g} K"
    return HenryReferences(
        curves.tc,
        curves.pc,
        curves.coefficients,
        curves.t_min,
        tuple(sources),
        jnp.asarray(rows),
        jnp.asarray([PARTIAL_VOLUMES[names[i]] for i in positions]),
        positions,
        names.index("water"),
    )


@dataclass(frozen=True)
class SolventActivity:
    """An `ActivityModel` of the solvents, extended to the gases dissolved in them.

    The gases dilute the liquid without interacting with it, so the solvents have the activity
    coefficients of the liquid without gas, and those of the gases, relative to Henry's law,
    are 1. That satisfies the Gibbs-Duhem equation.

    Attributes:
        activity: Activity model of the solvents alone, in their order.
        solvents: Positions of the solvents among the components.
    """

    activity: ActivityModel
    solvents: tuple[int, ...]

    def ln_gamma(self, x: Array, t: ArrayLike) -> Array:
        """Log activity coefficients; zero for a gas."""
        x = jnp.asarray(x, dtype=float)
        where = jnp.asarray(self.solvents)
        amounts = x[where]
        total = jnp.sum(amounts)
        some = total > 0.0
        shares = jnp.where(some, amounts / jnp.where(some, total, 1.0), 1.0 / len(self.solvents))
        return jnp.zeros_like(x).at[where].set(self.activity.ln_gamma(shares, t))


jax.tree_util.register_dataclass(
    SolventActivity, data_fields=["activity"], meta_fields=["solvents"]
)


__all__ = [
    "HENRY_WATER",
    "PARTIAL_VOLUMES",
    "HenryReferences",
    "SolventActivity",
    "henry_constant",
    "henry_gases",
    "henry_references",
]
