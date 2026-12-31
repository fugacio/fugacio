"""Pure-component vapor pressures from measurements, in one closed form.

An activity-coefficient model describes how a liquid mixture differs from its pure
components, so its parameters mean something only next to the measured vapor
pressures of those components. This module supplies them to every gamma-phi
calculation, as the Wagner equation

``ln(P / Pc) = (a tau + b tau**1.5 + c tau**2.5 + d tau**5) / Tr``,

with ``Tr = T / Tc`` and ``tau = 1 - Tr``. It passes through the critical point
exactly. Below ``t_min`` and above ``Tc``, ``ln P`` continues as a straight line in
``1/T`` with the slope that it has there, so it's finite, smooth, and increasing at
any temperature. The line above ``Tc`` isn't a property of anything: it lets a
mixture model carry an absent or a trial supercritical component.

`vapor_pressures_for` looks up the coefficients of named components, which
``scripts/gen_property_data.py`` fits to published correlations. For the rest,
`ambrose_walton` gives the corresponding-states estimate of the same form.
"""

from __future__ import annotations

import math
import sys
import warnings
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import jax
import jax.numpy as jnp
from jax import Array

from fugacio.thermo._property_data import PSAT_WAGNER
from fugacio.thermo.components import Component, resolve
from fugacio.thermo.constants import ATM

ArrayLike = Array | float

#: Coefficients ``(a, b, c, d)`` of Ambrose and Walton (1989): the terms in 1, ``omega``,
#: and ``omega**2``.
_AMBROSE_WALTON = (
    (-5.97616, 1.29874, -0.60394, -1.06841),
    (-5.03365, 1.11505, -5.41217, -7.46628),
    (-0.64771, 2.41539, -4.26979, 3.25259),
)
#: Reduced temperature at which the estimate starts to be extrapolated.
_ESTIMATE_TR_MIN = 0.4


@dataclass(frozen=True)
class VaporPressure:
    """Vapor-pressure coefficients of ``n`` components, a differentiable pytree.

    Attributes:
        tc: Critical temperatures (K), shape ``(n,)``.
        pc: Critical pressures (Pa), shape ``(n,)``.
        coefficients: Wagner coefficients ``(a, b, c, d)``, shape ``(n, 4)``.
        t_min: Temperatures (K) below which the curve is extrapolated, shape ``(n,)``.
        sources: Origin of each row, if it's known.
    """

    tc: Array
    pc: Array
    coefficients: Array
    t_min: Array
    sources: tuple[str, ...] = ()

    def ln_pressure(self, t: ArrayLike) -> Array:
        """``ln(P/Pa)`` of every component at ``t`` (K)."""
        t = jnp.asarray(t, dtype=float)
        # `jax.numpy.clip` halves the slope at an end of its range; the slope is continuous here.
        bounded = jnp.where(t < self.tc, jnp.where(t > self.t_min, t, self.t_min), self.tc)
        tr = bounded / self.tc
        # A square root of zero has an infinite derivative, so ``tau`` stays above it.
        tau = jnp.maximum(1.0 - tr, 1e-14)
        root = jnp.sqrt(tau)
        a, b, c, d = jnp.moveaxis(self.coefficients, -1, 0)
        series = tau * (a + root * (b + tau * (c + tau**2 * root * d)))
        # The derivative of the series with respect to ``tau``, and of ``ln P`` to ``1/Tr``.
        slope = a + root * (1.5 * b + tau * (2.5 * c + 5.0 * d * tau**2 * root))
        per_inverse = series + tr * slope
        return jnp.log(self.pc) + series / tr + per_inverse * (self.tc / t - 1.0 / tr)

    def pressure(self, t: ArrayLike) -> Array:
        """Vapor pressure (Pa) of every component at ``t`` (K)."""
        return jnp.exp(self.ln_pressure(t))

    def exists(self, t: ArrayLike) -> Array:
        """Whether each component has a vapor pressure at ``t`` (K): it's below ``Tc``."""
        t = jnp.asarray(t, dtype=float)
        return (t > 0.0) & (t < self.tc)

    @property
    def condensable(self) -> Array:
        """Which components are referred to a pure liquid: all, unless some are dissolved gases."""
        return jnp.ones(self.tc.shape, dtype=bool)

    def reference_pressure(self, t: ArrayLike) -> Array:
        """Pressure (Pa) at which each reference applies: the component's vapor pressure."""
        return self.pressure(t)

    def liquid_volumes(self, pure: Array) -> Array:
        """Molar volumes (m^3/mol) in the liquid, given those of the pure liquids."""
        return pure


jax.tree_util.register_dataclass(
    VaporPressure,
    data_fields=["tc", "pc", "coefficients", "t_min"],
    meta_fields=["sources"],
)


def ambrose_walton(tc: Array, pc: Array, omega: Array) -> VaporPressure:
    """Corresponding-states estimate from critical constants and acentric factors.

    It's typically within 2% for a normal fluid, and up to 10% off for an alcohol. Use
    measured data where they exist (`vapor_pressures_for`).

    Args:
        tc: Critical temperatures (K).
        pc: Critical pressures (Pa).
        omega: Acentric factors.

    Returns:
        The curves.
    """
    tc, pc, omega = (jnp.asarray(v, dtype=float) for v in (tc, pc, omega))
    terms = jnp.asarray(_AMBROSE_WALTON)
    coefficients = jnp.stack([jnp.ones_like(omega), omega, omega**2], axis=-1) @ terms
    return VaporPressure(tc, pc, coefficients, _ESTIMATE_TR_MIN * tc)


def boiling_point_omega(tc: float, pc: float, omega: float, tb: float) -> float:
    """The acentric factor whose Ambrose-Walton curve passes 1 atm at ``tb`` (K).

    The curve is quadratic in the acentric factor. ``omega`` selects the root, and is
    the answer if there is none.

    Args:
        tc: Critical temperature (K).
        pc: Critical pressure (Pa).
        omega: First estimate of the acentric factor.
        tb: Normal boiling point (K).

    Returns:
        Acentric factor.
    """
    tr = tb / tc
    tau = 1.0 - tr
    powers = (tau, tau**1.5, tau**2.5, tau**5)
    f0, f1, f2 = (
        sum(c * p for c, p in zip(row, powers, strict=True)) / tr for row in _AMBROSE_WALTON
    )
    f0 -= math.log(ATM / pc)
    discriminant = f1**2 - 4.0 * f2 * f0
    if discriminant < 0.0:
        return omega
    # The root that stays finite as the quadratic term vanishes.
    return -2.0 * f0 / (f1 + math.copysign(math.sqrt(discriminant), f1))


def vapor_pressures_for(components: Sequence[str] | Sequence[Component]) -> VaporPressure:
    """Vapor pressures of database components, or of `Component` records.

    A component without fitted coefficients gets the Ambrose-Walton estimate, scaled
    through its normal boiling point if that's known.

    Args:
        components: Component names, or `Component` records.

    Returns:
        The curves, with the source of each.
    """
    records = resolve(components)
    rows, lows, sources = [], [], []
    for c in records:
        row = PSAT_WAGNER.get(c.name)
        if row is None:
            anchored = c.tb is not None and c.tb < c.tc
            omega = c.omega
            if anchored:
                assert c.tb is not None
                omega = boiling_point_omega(c.tc, c.pc, c.omega, c.tb)
            rows.append(
                [p + omega * (q + omega * r) for p, q, r in zip(*_AMBROSE_WALTON, strict=True)]
            )
            lows.append(_ESTIMATE_TR_MIN * c.tc)
            sources.append("Ambrose-Walton estimate" + (" through Tb" if anchored else ""))
        else:
            *coefficients, t_min, t_max, source = row
            rows.append(coefficients)
            lows.append(t_min)
            sources.append(f"{source}, {t_min:g} to {t_max:g} K")
    return VaporPressure(
        tc=jnp.asarray([c.tc for c in records]),
        pc=jnp.asarray([c.pc for c in records]),
        coefficients=jnp.asarray(rows),
        t_min=jnp.asarray(lows),
        sources=tuple(sources),
    )


def _warn(message: str) -> None:
    """Warn at the line that called into Fugacio, past its own frames and those of JAX."""
    level, frame = 1, sys._getframe()
    while frame.f_back and frame.f_globals.get("__name__", "").startswith(("fugacio.", "jax.")):
        level, frame = level + 1, frame.f_back
    warnings.warn(message, UserWarning, stacklevel=level)


def warn_of_estimates(names: Sequence[str], curves: VaporPressure, t: Array) -> None:
    """Warn if a fit rests on a vapor pressure that nobody measured.

    Args:
        names: Component names.
        curves: Their vapor pressures, from `vapor_pressures_for`.
        t: Temperatures of the data (K).
    """
    coldest = float(jnp.min(t))
    doubts = []
    for name, source, low in zip(names, curves.sources, curves.t_min, strict=True):
        if source.startswith("Ambrose-Walton"):
            doubts.append(f"the vapor pressure of {name} is an estimate ({source})")
        elif coldest < float(low):
            doubts.append(
                f"the vapor pressure of {name} is extrapolated to {coldest:g} K from its curve "
                f"({source})"
            )
    if doubts:
        _warn(f"{'; '.join(doubts)}. Its error ends up in the fitted parameters")


def given_or_estimated(
    vapor_pressure: VaporPressure | None, tc: Array, pc: Array, omega: Array
) -> VaporPressure:
    """The given curves, or else the Ambrose-Walton estimate, with a warning.

    Args:
        vapor_pressure: Vapor pressures of the components, if the caller gave any.
        tc: Critical temperatures (K).
        pc: Critical pressures (Pa).
        omega: Acentric factors.

    Returns:
        The curves.
    """
    if vapor_pressure is not None:
        return vapor_pressure
    _warn(
        "the vapor pressures are estimates from the critical constants, up to 10% off. Pass "
        "vapor_pressure=vapor_pressures_for(names) for measured ones, or "
        "vapor_pressure=ambrose_walton(tc, pc, omega) to accept the estimates"
    )
    return ambrose_walton(tc, pc, omega)


def settle_vapor_pressure(arguments: dict[str, Any]) -> None:
    """Fill in the ``vapor_pressure`` of a call, so that a compiled function warns every time.

    Args:
        arguments: Arguments of the call by name, which this function updates in place.
    """
    arguments["vapor_pressure"] = given_or_estimated(
        *(arguments[name] for name in ("vapor_pressure", "tc", "pc", "omega"))
    )


__all__ = [
    "VaporPressure",
    "ambrose_walton",
    "boiling_point_omega",
    "given_or_estimated",
    "settle_vapor_pressure",
    "vapor_pressures_for",
    "warn_of_estimates",
]
