"""Steam-table style state functions for reference fluids.

Process specifications arrive as ``(T, P)``, ``(P, h)``, ``(P, s)`` or a
saturation quality, not as the ``(rho, T)`` a Helmholtz EOS natively speaks.
This module resolves those specifications into a `FluidState` snapshot
of every property, handling the two-phase dome:

* `state_tp`: single-phase states (a ``(T, P)`` specification only
  pins a two-phase mixture on the saturation line itself, a measure-zero set);
* `state_ph` / `state_ps`: the energy-balance workhorses; inside
  the dome they return the saturation temperature and vapor quality ``q``
  (this is exactly the "steam tables" calculation, e.g., finding the wetness at
  a steam-turbine exhaust);
* `state_tq` / `state_pq`: states on the dome by quality.

All solves are wrapped in implicit-differentiation rules, so the returned
state is exactly differentiable with respect to the specification: the
gradient of `state_ph` temperature with respect to pressure inside the
dome *is* the Clausius-Clapeyron slope, with no finite differencing anywhere.

In a two-phase state the bulk ``cp``, ``cv`` and speed of sound are undefined
(the mixture isn't a single thermodynamic phase); those fields are ``nan`` by
construction there, while ``t``, ``p``, ``rho``, ``u``, ``h``, ``s``, ``g``
and ``q`` remain well-defined mixture values.

Because every state function embeds Newton/bisection solver loops whose eager
re-tracing would dwarf the numerical work, the public functions here (and the
solver-backed functions in the sibling modules) are jit-compiled with the
fluid as a pytree argument: the first call for a given fluid pays a one-time
compilation, after which calls cost microseconds and remain fully
differentiable and jit/vmap-composable.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import partial
from typing import Any

import jax
import jax.numpy as jnp
from jax import Array

from fugacio.thermo._gating import gate_tree
from fugacio.thermo.helmholtz import props
from fugacio.thermo.helmholtz.density import density_root
from fugacio.thermo.helmholtz.fluids import HelmholtzFluid, in_published_range
from fugacio.thermo.helmholtz.saturation import (
    T_SAT_MAX_FRACTION,
    saturation_densities,
    saturation_pressure_with_info,
    saturation_temperature,
    saturation_temperature_with_info,
)
from fugacio.thermo.implicit import bracketed_root_with_info

ArrayLike = Array | float


@dataclass(frozen=True)
class FluidState:
    """A resolved thermodynamic state of a pure reference fluid.

    Attributes:
        t: Temperature (K).
        p: Pressure (Pa).
        rho: Bulk molar density (mol/m^3).
        z: Compressibility factor ``P/(rho R T)``.
        u: Molar internal energy (J/mol).
        h: Molar enthalpy (J/mol).
        s: Molar entropy (J/mol/K).
        g: Molar Gibbs energy (J/mol).
        cv: Molar isochoric heat capacity (J/mol/K); ``nan`` in the dome.
        cp: Molar isobaric heat capacity (J/mol/K); ``nan`` in the dome.
        w: Speed of sound (m/s); ``nan`` in the dome.
        q: Vapor quality (mole basis); ``nan`` for single-phase states.
        two_phase: Whether the state lies inside the vapor-liquid dome.
    """

    t: Array
    p: Array
    rho: Array
    z: Array
    u: Array
    h: Array
    s: Array
    g: Array
    cv: Array
    cp: Array
    w: Array
    q: Array
    two_phase: Array


jax.tree_util.register_dataclass(
    FluidState,
    data_fields=["t", "p", "rho", "z", "u", "h", "s", "g", "cv", "cp", "w", "q", "two_phase"],
    meta_fields=[],
)


def _single_phase_state(fluid: HelmholtzFluid, t: Array, p: Array, rho: Array) -> FluidState:
    return FluidState(
        t=t,
        p=p,
        rho=rho,
        z=p / (rho * fluid.gas_constant * t),
        u=props.internal_energy(fluid, rho, t),
        h=props.enthalpy(fluid, rho, t),
        s=props.entropy(fluid, rho, t),
        g=props.gibbs_energy(fluid, rho, t),
        cv=props.isochoric_heat_capacity(fluid, rho, t),
        cp=props.isobaric_heat_capacity(fluid, rho, t),
        w=props.speed_of_sound(fluid, rho, t),
        q=jnp.asarray(jnp.nan),
        two_phase=jnp.asarray(False),
    )


def _mixture_state(fluid: HelmholtzFluid, t: Array, p: Array, q: Array) -> FluidState:
    rho_liquid, rho_vapor = saturation_densities(fluid, t)
    volume = (1.0 - q) / rho_liquid + q / rho_vapor
    h = (1.0 - q) * props.enthalpy(fluid, rho_liquid, t) + q * props.enthalpy(fluid, rho_vapor, t)
    s = (1.0 - q) * props.entropy(fluid, rho_liquid, t) + q * props.entropy(fluid, rho_vapor, t)
    u = (1.0 - q) * props.internal_energy(fluid, rho_liquid, t) + q * props.internal_energy(
        fluid, rho_vapor, t
    )
    nan = jnp.asarray(jnp.nan)
    return FluidState(
        t=t,
        p=p,
        rho=1.0 / volume,
        z=p * volume / (fluid.gas_constant * t),
        u=u,
        h=h,
        s=s,
        g=h - t * s,
        cv=nan,
        cp=nan,
        w=nan,
        q=q,
        two_phase=jnp.asarray(True),
    )


def _select(two_phase: Array, mixture: FluidState, single: FluidState) -> FluidState:
    """Branch-free selection between a dome state and a single-phase state."""

    def pick(a: Array, b: Array) -> Array:
        return jnp.where(two_phase, a, b)

    return FluidState(
        t=pick(mixture.t, single.t),
        p=pick(mixture.p, single.p),
        rho=pick(mixture.rho, single.rho),
        z=pick(mixture.z, single.z),
        u=pick(mixture.u, single.u),
        h=pick(mixture.h, single.h),
        s=pick(mixture.s, single.s),
        g=pick(mixture.g, single.g),
        cv=pick(mixture.cv, single.cv),
        cp=pick(mixture.cp, single.cp),
        w=pick(mixture.w, single.w),
        q=pick(mixture.q, single.q),
        two_phase=two_phase,
    )


def _checked(state: FluidState, ok: Array, inputs: Any) -> FluidState:
    """The state itself, or NaN with NaN derivatives in every field when ``ok`` is false."""

    def mask(leaf: Array) -> Array:
        inexact = jnp.issubdtype(jnp.asarray(leaf).dtype, jnp.inexact)
        return jnp.where(ok, leaf, jnp.nan) if inexact else leaf

    return gate_tree(jax.tree_util.tree_map(mask, state), ok, inputs)


@partial(jax.jit, static_argnames=("phase",))
def _state_tp(fluid: HelmholtzFluid, t: Array, p: Array, phase: str) -> FluidState:
    subcritical = t < fluid.t_critical
    ok = in_published_range(fluid, t, p)
    if phase == "auto":
        # Stability against the solved saturation line. Above the critical
        # temperature there's one branch, so either side leads to the state.
        t_sat = jnp.clip(t, fluid.t_triple, T_SAT_MAX_FRACTION * fluid.t_critical)
        liquid = p > jax.lax.stop_gradient(saturation_pressure_with_info(fluid, t_sat).value)
    else:
        liquid = jnp.asarray(phase == "liquid")
        if phase == "supercritical":
            ok = ok & ~subcritical
    rho, found = density_root(fluid, t, p, liquid)
    return _checked(_single_phase_state(fluid, t, p, rho), ok & found, (fluid, t, p))


def state_tp(
    fluid: HelmholtzFluid, t: ArrayLike, p: ArrayLike, *, phase: str = "auto"
) -> FluidState:
    """The single-phase state at temperature ``t`` (K) and pressure ``p`` (Pa).

    With ``phase="auto"``, the stable branch is chosen by comparing ``p`` with the
    solved saturation pressure. Pass ``"liquid"`` or ``"vapor"`` to skip the
    saturation solve when the branch is known, or to evaluate a metastable state
    on purpose. ``"supercritical"`` requires a temperature at or above the critical
    one.

    Every field is NaN, with NaN derivatives, if the requested phase doesn't exist
    at ``(t, p)`` or the state is outside the published range of the equation:
    below the triple point's temperature, above ``fluid.t_max``, or above
    ``fluid.p_max``. The melting curve isn't checked, so a state where the solid
    is stable can still return a metastable liquid.

    Args:
        fluid: Reference fluid (`fugacio.thermo.helmholtz.reference_fluid`).
        t: Temperature (K).
        p: Pressure (Pa).
        phase: ``"liquid"`` or ``"vapor"``.

    Returns:
        The state and its properties. They're NaN if the solve failed or the state lies outside the
        fluid's range.
    """
    if phase not in ("auto", "liquid", "vapor", "supercritical"):
        raise ValueError(f"unknown phase {phase!r}")
    return _state_tp(fluid, jnp.asarray(t, dtype=float), jnp.asarray(p, dtype=float), phase)


@jax.jit
def _state_tq(fluid: HelmholtzFluid, t: Array, q: Array) -> FluidState:
    solved = saturation_pressure_with_info(fluid, t)
    ok = solved.report.converged & (q >= 0.0) & (q <= 1.0)
    return _checked(_mixture_state(fluid, t, solved.value, q), ok, (fluid, t, q))


def state_tq(fluid: HelmholtzFluid, t: ArrayLike, q: ArrayLike) -> FluidState:
    """The two-phase state at saturation temperature ``t`` (K) and quality ``q``.

    Every field is NaN if no saturation state exists at ``t`` or ``q`` isn't
    between 0 and 1.

    Args:
        fluid: Reference fluid (`fugacio.thermo.helmholtz.reference_fluid`).
        t: Temperature (K).
        q: Molar vapor fraction, from 0 to 1.

    Returns:
        The state and its properties. They're NaN if the solve failed or the state lies outside the
        fluid's range.
    """
    return _state_tq(fluid, jnp.asarray(t, dtype=float), jnp.asarray(q, dtype=float))


@jax.jit
def _state_pq(fluid: HelmholtzFluid, p: Array, q: Array) -> FluidState:
    solved = saturation_temperature_with_info(fluid, p)
    ok = solved.report.converged & (q >= 0.0) & (q <= 1.0)
    return _checked(_mixture_state(fluid, solved.value, p, q), ok, (fluid, p, q))


def state_pq(fluid: HelmholtzFluid, p: ArrayLike, q: ArrayLike) -> FluidState:
    """The two-phase state at saturation pressure ``p`` (Pa) and quality ``q``.

    Every field is NaN if no saturation state exists at ``p`` or ``q`` isn't
    between 0 and 1.

    Args:
        fluid: Reference fluid (`fugacio.thermo.helmholtz.reference_fluid`).
        p: Pressure (Pa).
        q: Molar vapor fraction, from 0 to 1.

    Returns:
        The state and its properties. They're NaN if the solve failed or the state lies outside the
        fluid's range.
    """
    return _state_pq(fluid, jnp.asarray(p, dtype=float), jnp.asarray(q, dtype=float))


def _inverse_state(fluid: HelmholtzFluid, p: Array, target: Array, prop: str) -> FluidState:
    """Shared ``(P, h)`` / ``(P, s)`` resolution; ``prop`` is ``"h"`` or ``"s"``."""
    value = props.enthalpy if prop == "h" else props.entropy

    # Saturation state at this pressure (clipped into the subcritical band; the
    # clipped solve also runs, and is discarded, for a supercritical pressure).
    p_sat = jnp.clip(p, fluid.p_triple, 0.9999 * fluid.p_critical)
    t_sat = saturation_temperature(fluid, p_sat)
    rho_liquid_sat, rho_vapor_sat = saturation_densities(fluid, t_sat)
    value_liquid = value(fluid, rho_liquid_sat, t_sat)
    value_vapor = value(fluid, rho_vapor_sat, t_sat)

    subcritical = p < fluid.p_critical
    two_phase = subcritical & (target >= value_liquid) & (target <= value_vapor)
    q = jnp.clip((target - value_liquid) / (value_vapor - value_liquid), 0.0, 1.0)

    # One side of the dome is known to hold a single-phase state, so one root
    # solve on one density branch covers every case. Above the critical pressure,
    # the branch changes from liquid to vapor at the critical temperature, where
    # both starts lead to the same density.
    liquid = target < value_liquid
    scale = fluid.gas_constant * (fluid.t_reducing if prop == "h" else 1.0)
    t_low = jnp.where(subcritical & ~liquid, t_sat, fluid.t_triple)
    t_high = jnp.where(subcritical & liquid, t_sat, fluid.t_max)
    dense = jax.lax.stop_gradient(jnp.where(subcritical, liquid, True))

    def residual(t: Array, params: tuple[HelmholtzFluid, Array, Array, Array]) -> Array:
        f, pp, tt, side = params
        rho, _ = density_root(f, t, pp, side)
        return (value(f, rho, t) - tt) / scale

    solved = bracketed_root_with_info(
        residual, (fluid, p, target, dense), t_low, t_high, 1e-9, 200, gate=False
    )
    rho, found = density_root(fluid, solved.value, p, dense)
    single_ok = solved.report.converged & found
    single = _single_phase_state(fluid, solved.value, p, rho)
    mixture = _mixture_state(fluid, t_sat, p, q)
    ok = (two_phase | single_ok) & (p >= fluid.p_triple) & (p <= fluid.p_max)
    return _checked(_select(two_phase, mixture, single), ok, (fluid, p, target))


@jax.jit
def _state_ph(fluid: HelmholtzFluid, p: Array, h: Array) -> FluidState:
    return _inverse_state(fluid, p, h, "h")


def state_ph(fluid: HelmholtzFluid, p: ArrayLike, h: ArrayLike) -> FluidState:
    """The state at pressure ``p`` (Pa) and molar enthalpy ``h`` (J/mol).

    Inside the vapor-liquid dome the result has ``two_phase=True``, the
    saturation temperature, and the vapor quality ``q = (h - h')/(h'' - h')``;
    outside it the temperature solves ``h(T, P) = h`` on the stable branch,
    where enthalpy always increases with ``T``. Every field is NaN if no state in
    the published range has this enthalpy.

    Args:
        fluid: Reference fluid (`fugacio.thermo.helmholtz.reference_fluid`).
        p: Pressure (Pa).
        h: Molar enthalpy (J/mol).

    Returns:
        The state and its properties. They're NaN if the solve failed or the state lies outside the
        fluid's range.
    """
    return _state_ph(fluid, jnp.asarray(p, dtype=float), jnp.asarray(h, dtype=float))


@jax.jit
def _state_ps(fluid: HelmholtzFluid, p: Array, s: Array) -> FluidState:
    return _inverse_state(fluid, p, s, "s")


def state_ps(fluid: HelmholtzFluid, p: ArrayLike, s: ArrayLike) -> FluidState:
    """The state at pressure ``p`` (Pa) and molar entropy ``s`` (J/mol/K).

    The isentropic twin of `state_ph`, the building block of ideal
    compressor/turbine outlets. Same dome semantics and limits.

    Args:
        fluid: Reference fluid (`fugacio.thermo.helmholtz.reference_fluid`).
        p: Pressure (Pa).
        s: Molar entropy (J/mol/K).

    Returns:
        The state and its properties. They're NaN if the solve failed or the state lies outside the
        fluid's range.
    """
    return _state_ps(fluid, jnp.asarray(p, dtype=float), jnp.asarray(s, dtype=float))


__all__ = [
    "FluidState",
    "state_ph",
    "state_pq",
    "state_ps",
    "state_tp",
    "state_tq",
]
