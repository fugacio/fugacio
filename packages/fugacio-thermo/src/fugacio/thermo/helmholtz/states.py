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

from dataclasses import dataclass, replace
from functools import partial
from typing import Any, NamedTuple

import jax
import jax.numpy as jnp
from jax import Array

from fugacio.thermo._gating import gate_tree
from fugacio.thermo._kernel import compile_kernel
from fugacio.thermo._shapes import checks_scalars
from fugacio.thermo.diagnostics import nan_unless_converged
from fugacio.thermo.helmholtz import props
from fugacio.thermo.helmholtz.density import density_root
from fugacio.thermo.helmholtz.fluids import HelmholtzFluid, in_published_range
from fugacio.thermo.helmholtz.saturation import (
    T_SAT_MAX_FRACTION,
    boiling_state_with_info,
    both_phases,
    saturation_densities_with_info,
    saturation_pressure_with_info,
)
from fugacio.thermo.implicit import bracketed_root_with_info, implicit_solution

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


def _bulk_state(
    fluid: HelmholtzFluid, t: Array, p: Array, rho: Array, q: Array, two_phase: Array | bool
) -> FluidState:
    """Every bulk property but ``cv``, ``cp``, and ``w`` of one or two phases.

    ``rho`` holds the densities of the liquid and the vapor (mol/m^3). A single-phase
    state has its own density in both places, and ``q`` is then ignored.
    """
    phase = both_phases(fluid, rho, t)
    two_phase = jnp.asarray(two_phase)
    vapor = jnp.where(two_phase, q, 0.0)

    def bulk(values: Array) -> Array:
        return (1.0 - vapor) * values[0] + vapor * values[1]

    volume = bulk(1.0 / rho)
    h, s = bulk(phase.h), bulk(phase.s)
    nan = jnp.asarray(jnp.nan)
    return FluidState(
        t=t,
        p=p,
        rho=1.0 / volume,
        z=p * volume / (fluid.gas_constant * t),
        u=bulk(phase.u),
        h=h,
        s=s,
        g=jnp.where(two_phase, h - t * s, phase.g[0]),
        cv=nan,
        cp=nan,
        w=nan,
        q=jnp.where(two_phase, q, jnp.nan),
        two_phase=two_phase,
    )


def _with_calorics(fluid: HelmholtzFluid, state: FluidState, rho: Array) -> FluidState:
    """Add ``cv``, ``cp``, and ``w``, which only a single phase of density ``rho`` has."""
    single = props.caloric_properties(fluid, rho, state.t)
    cv, cp, w = (jnp.where(state.two_phase, jnp.nan, value) for value in single)
    return replace(state, cv=cv, cp=cp, w=w)


def _checked(state: FluidState, ok: Array, inputs: Any) -> FluidState:
    """The state itself, or NaN with NaN derivatives in every field when ``ok`` is false."""

    def mask(leaf: Array) -> Array:
        inexact = jnp.issubdtype(jnp.asarray(leaf).dtype, jnp.inexact)
        return jnp.where(ok, leaf, jnp.nan) if inexact else leaf

    return gate_tree(jax.tree_util.tree_map(mask, state), ok, inputs)


@partial(compile_kernel, static_argnames=("phase",))
def density_tp(fluid: HelmholtzFluid, t: Array, p: Array, phase: str) -> tuple[Array, Array]:
    """The density behind `state_tp`, for a caller that needs few of the properties.

    Args:
        fluid: Reference fluid (`fugacio.thermo.helmholtz.reference_fluid`).
        t: Temperature (K).
        p: Pressure (Pa).
        phase: One of the phases of `state_tp`.

    Returns:
        The density (mol/m^3), and whether the state exists in the published range. Its
        value and derivative aren't gated, so the caller must act on the second result.
    """
    ok = in_published_range(fluid, t, p)
    if phase == "auto":
        # Stability against the solved saturation line. Above the critical
        # temperature there's one branch, so either side leads to the state.
        t_sat = jnp.clip(t, fluid.t_triple, T_SAT_MAX_FRACTION * fluid.t_critical)
        frozen, t_sat = jax.lax.stop_gradient((fluid, t_sat))
        liquid = p > saturation_pressure_with_info(frozen, t_sat).value
    else:
        liquid = jnp.asarray(phase == "liquid")
        if phase == "supercritical":
            ok = ok & (t >= fluid.t_critical)
    rho, found = density_root(fluid, t, p, liquid)
    return rho, ok & found


@partial(compile_kernel, static_argnames=("phase",))
def _state_tp(fluid: HelmholtzFluid, t: Array, p: Array, phase: str) -> FluidState:
    rho, ok = density_tp(fluid, t, p, phase)
    state = _bulk_state(fluid, t, p, jnp.stack([rho, rho]), jnp.asarray(0.0), False)
    return _checked(_with_calorics(fluid, state, rho), ok, (fluid, t, p))


@checks_scalars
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


@compile_kernel
def _state_tq(fluid: HelmholtzFluid, t: Array, q: Array) -> FluidState:
    solved = saturation_densities_with_info(fluid, t)
    pressures = both_phases(fluid, solved.value, t).p
    ok = solved.report.converged & (q >= 0.0) & (q <= 1.0)
    state = _bulk_state(fluid, t, 0.5 * (pressures[0] + pressures[1]), solved.value, q, True)
    return _checked(state, ok, (fluid, t, q))


@checks_scalars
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


@compile_kernel
def _state_pq(fluid: HelmholtzFluid, p: Array, q: Array) -> FluidState:
    solved = boiling_state_with_info(fluid, p)
    ok = solved.report.converged & (q >= 0.0) & (q <= 1.0)
    state = _bulk_state(fluid, solved.value[2], p, solved.value[:2], q, True)
    return _checked(state, ok, (fluid, p, q))


@checks_scalars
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


class InverseState(NamedTuple):
    """The solved variables of a ``(P, h)`` or ``(P, s)`` state.

    Attributes:
        t: Temperature (K).
        rho: Densities of the liquid and the vapor (mol/m^3), shape ``(2,)``. A
            single-phase state has its own density in both places.
        q: Vapor quality, which means nothing for a single-phase state.
        two_phase: Whether the state lies inside the vapor-liquid dome.
        ok: Whether the state exists in the published range. The other values and their
            derivatives aren't gated, so the caller must act on this.
    """

    t: Array
    rho: Array
    q: Array
    two_phase: Array
    ok: Array


@partial(jax.jit, static_argnames=("prop",))
def _search_inverse(fluid: HelmholtzFluid, p: Array, target: Array, prop: str) -> InverseState:
    """Find a ``(P, h)`` or ``(P, s)`` state. The inputs must be detached.

    It's compiled apart from the derivative, so that a gradient outside a larger compiled
    function doesn't compile the search again.
    """
    # Saturation state at this pressure (clipped into the subcritical band; the
    # clipped solve also runs, and is discarded, for a supercritical pressure).
    p_sat = jnp.clip(p, fluid.p_triple, 0.9999 * fluid.p_critical)
    boiling = boiling_state_with_info(fluid, p_sat)
    saturated = nan_unless_converged(boiling.value, boiling.report)
    rho_sat, t_sat = saturated[:2], saturated[2]
    value_liquid, value_vapor = getattr(both_phases(fluid, rho_sat, t_sat), prop)

    subcritical = p < fluid.p_critical
    two_phase = subcritical & (target >= value_liquid) & (target <= value_vapor)
    q = (target - value_liquid) / (value_vapor - value_liquid)

    # One side of the dome is known to hold a single-phase state, so one root
    # solve on one density branch covers every case. Above the critical pressure,
    # the branch changes from liquid to vapor at the critical temperature, where
    # both starts lead to the same density.
    liquid = target < value_liquid
    t_low = jnp.where(subcritical & ~liquid, t_sat, fluid.t_triple)
    t_high = jnp.where(subcritical & liquid, t_sat, fluid.t_max)
    dense = jnp.where(subcritical, liquid, True)

    def residual(t: Array, params: tuple[HelmholtzFluid, Array, Array, Array]) -> Array:
        f, pp, tt, side = params
        rho, _ = density_root(f, t, pp, side)
        return (getattr(props.phase_properties(f, rho, t), prop) - tt) / _scale(f, prop)

    solved = bracketed_root_with_info(
        residual, (fluid, p, target, dense), t_low, t_high, 1e-9, 200, gate=False
    )
    rho, found = density_root(fluid, solved.value, p, dense)
    in_range = (p >= fluid.p_triple) & (p <= fluid.p_max)
    return InverseState(
        t=jnp.where(two_phase, t_sat, solved.value),
        rho=jnp.where(two_phase, rho_sat, rho),
        q=jnp.where(two_phase, q, 0.0),
        two_phase=two_phase,
        ok=(two_phase | (solved.report.converged & found)) & in_range,
    )


def _scale(fluid: HelmholtzFluid, prop: str) -> float:
    return fluid.gas_constant * (fluid.t_reducing if prop == "h" else 1.0)


def _inverse_equations(x: Array, params: Any, *, prop: str) -> Array:
    """What a ``(P, h)`` or ``(P, s)`` state solves, in ``(ln delta_l, ln delta_v, T/Tc, q)``."""
    fluid, p, target, two_phase, quality = params
    t, q = x[2] * fluid.t_critical, x[3]
    phase = both_phases(fluid, jnp.exp(x[:2]) * fluid.rho_reducing, t)
    values = getattr(phase, prop)
    pressures = phase.p / p - 1.0
    chemical = (phase.g[0] - phase.g[1]) / (fluid.gas_constant * t)
    bulk = (1.0 - q) * values[0] + q * values[1]
    scale = _scale(fluid, prop)
    coexisting = jnp.stack([pressures[0], pressures[1], chemical, (bulk - target) / scale])
    single = jnp.stack([pressures[0], x[1] - x[0], (values[0] - target) / scale, q - quality])
    return jnp.where(two_phase, coexisting, single)


@partial(compile_kernel, static_argnames=("prop",))
def _attach_inverse(
    fluid: HelmholtzFluid, p: Array, target: Array, found: InverseState, prop: str
) -> InverseState:
    """Differentiate a state that `_search_inverse` found."""
    logs = jnp.log(found.rho / fluid.rho_reducing)
    x = implicit_solution(
        partial(_inverse_equations, prop=prop),
        jnp.concatenate([logs, jnp.stack([found.t / fluid.t_critical, found.q])]),
        (fluid, p, target, found.two_phase, found.q),
        jnp.asarray(True),
    )
    rho = jnp.exp(x[:2]) * fluid.rho_reducing
    return found._replace(t=x[2] * fluid.t_critical, rho=rho, q=x[3])


def inverse_state(fluid: HelmholtzFluid, p: Array, target: Array, prop: str) -> InverseState:
    """Solve for the state with a given pressure and enthalpy or entropy.

    The search is detached. Its result solves one small system of equations, which
    gives the derivative without differentiating the nested searches.

    Args:
        fluid: Reference fluid (`fugacio.thermo.helmholtz.reference_fluid`).
        p: Pressure (Pa).
        target: Molar enthalpy (J/mol) or entropy (J/mol/K).
        prop: ``"h"`` or ``"s"``.

    Returns:
        The state.
    """
    found = _search_inverse(*jax.lax.stop_gradient((fluid, p, target)), prop)
    return _attach_inverse(fluid, p, target, found, prop)


@compile_kernel
def _inverse_properties(
    fluid: HelmholtzFluid, p: Array, target: Array, found: InverseState
) -> FluidState:
    state = _bulk_state(fluid, found.t, p, found.rho, found.q, found.two_phase)
    return _checked(_with_calorics(fluid, state, found.rho[0]), found.ok, (fluid, p, target))


def _state_inverse(fluid: HelmholtzFluid, p: ArrayLike, target: ArrayLike, prop: str) -> FluidState:
    p, target = jnp.asarray(p, dtype=float), jnp.asarray(target, dtype=float)
    return _inverse_properties(fluid, p, target, inverse_state(fluid, p, target, prop))


@checks_scalars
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
    return _state_inverse(fluid, p, h, "h")


@checks_scalars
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
    return _state_inverse(fluid, p, s, "s")


__all__ = [
    "FluidState",
    "InverseState",
    "density_tp",
    "inverse_state",
    "state_ph",
    "state_pq",
    "state_ps",
    "state_tp",
    "state_tq",
]
