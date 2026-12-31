"""PC-SAFT properties at ``(rho, T, x)`` and ``(T, P, x)`` from ``alpha_res``.

The total residual energy of a mixture, ``A(n, V, T) = n alpha_res``, has every
property at hand in its first derivatives. The mole numbers give the residual chemical
potentials, and with them the pressure, because the energy is homogeneous::

    ln phi_i = dA/dn_i - ln Z,    Z = 1 + sum_i x_i dA/dn_i - alpha_res.

The temperature gives the residual enthalpy and entropy. So `phase_state` takes one
gradient, at one density, for all of them, and one linearization of it for their
derivatives with respect to ``T``, ``P``, composition, and the PC-SAFT parameters.

The density solves ``P(rho, T, x) = P`` on the requested branch, starting from the ideal
gas for the vapor and from a dense packing fraction for the liquid. The search carries
no derivative; that comes from the pressure in the same linearization.
"""

from __future__ import annotations

from typing import Any, NamedTuple

import jax
import jax.numpy as jnp
from jax import Array, lax
from jax.custom_derivatives import SymbolicZero

from fugacio.thermo._density import follow_branch
from fugacio.thermo._gating import gate_derivative
from fugacio.thermo._kernel import compile_function, compile_kernel
from fugacio.thermo.constants import R
from fugacio.thermo.implicit import _parameter_direction, attach_rule
from fugacio.thermo.saft.parameters import SaftParameters
from fugacio.thermo.saft.pcsaft import Mixture, alpha_at, free_sites, mixture

ArrayLike = Array | float

#: Packing-fraction ceiling used to bracket the density solve (face-centered close packing).
_ETA_MAX = 0.7405


def compressibility_factor(params: SaftParameters, rho: ArrayLike, t: ArrayLike, x: Array) -> Array:
    """Compressibility factor ``Z = 1 + rho (d alpha_res / d rho)`` at ``(rho, T, x)``.

    Args:
        params: PC-SAFT parameters.
        rho: Molar density (mol/m^3).
        t: Temperature (K).
        x: Mole fractions, shape ``(n,)``.

    Returns:
        Compressibility factor.
    """
    return 1.0 + _excess_pressure(mixture(params, t, x), jnp.asarray(rho, dtype=float))


def pressure(params: SaftParameters, rho: ArrayLike, t: ArrayLike, x: Array) -> Array:
    """Pressure (Pa) at molar density ``rho`` (mol/m^3), temperature ``t`` (K), comp. ``x``.

    Args:
        params: PC-SAFT parameters.
        rho: Molar density (mol/m^3).
        t: Temperature (K).
        x: Mole fractions, shape ``(n,)``.

    Returns:
        Pressure (Pa).
    """
    rho = jnp.asarray(rho, dtype=float)
    t = jnp.asarray(t, dtype=float)
    return compressibility_factor(params, rho, t, x) * rho * R * t


def _energy(params: SaftParameters, rho: Array, t: Array, x: Array) -> tuple[Array, Array, Array]:
    """``(alpha, mu, alpha_T)``: the energy and its slopes in the mole numbers and ``T``.

    The slopes are those of one mole in its own volume, over ``RT`` and ``R``.
    """
    free = free_sites(mixture(params, t, x), rho)

    def total(n: Array, t: Array) -> Array:
        amount = jnp.sum(n)
        return amount * alpha_at(mixture(params, t, n / amount), amount * rho, free)

    alpha, (mu, slope) = jax.value_and_grad(total, argnums=(0, 1))(x, t)
    return alpha, mu, slope


def _excess_pressure(mix: Mixture, rho: Array) -> Array:
    """``Z - 1 = rho (d alpha / d rho)`` of a mixture."""
    free = free_sites(mix, rho)
    return rho * jax.jvp(lambda r: alpha_at(mix, r, free), (rho,), (jnp.ones(()),))[1]


def _search_density(
    params: SaftParameters, t: Array, p: Array, x: Array, vapor: Array
) -> tuple[Array, Array]:
    """``ln rho`` on a branch, and whether it's a stable root. It carries no derivative."""
    mix = mixture(params, t, x)
    target = p / (R * t)

    def evaluate(ln_rho: Array) -> tuple[Array, Array]:
        def residual(v: Array) -> Array:
            rho = jnp.exp(v)
            return (1.0 + _excess_pressure(mix, rho)) * rho / target - 1.0

        return jax.jvp(residual, (ln_rho,), (jnp.ones(()),))

    dense, highest = (jnp.log(eta / mix.packing[3]) for eta in (0.5, _ETA_MAX))
    ideal = jnp.minimum(jnp.log(target), dense)
    # Where the requested branch doesn't exist on this isotherm (no vapor root in a
    # compressed liquid, no liquid root in a light gas), use the other branch's
    # root, as a cubic's single real root serves both phases.
    start, fallback = jnp.where(vapor, ideal, dense), jnp.where(vapor, dense, ideal)
    return follow_branch(evaluate, start, vapor, highest, fallback=fallback)


class PhaseState(NamedTuple):
    """One phase at ``(T, P, x)``: its density and residual properties.

    Attributes:
        rho: Molar density (mol/m^3).
        z: Compressibility factor.
        enthalpy: Residual molar enthalpy (J/mol).
        entropy: Residual molar entropy (J/mol/K).
        ln_phi: Log fugacity coefficients, shape ``(n,)``.
    """

    rho: Array
    z: Array
    enthalpy: Array
    entropy: Array
    ln_phi: Array


def _state_equations(ln_rho: Array, theta: tuple[SaftParameters, Array, Array, Array]) -> Array:
    """The pressure over its target, then the properties, at a density."""
    params, t, p, x = theta
    rho = jnp.exp(ln_rho)
    alpha, mu, slope = _energy(params, rho, t, x)
    z = p / (rho * R * t)
    ln_z = jnp.log(z)
    enthalpy = R * t * (z - 1.0 - t * slope)
    entropy = R * (ln_z - alpha - t * slope)
    pressure_ratio = (1.0 + x @ mu - alpha) / z
    return jnp.concatenate([jnp.stack([pressure_ratio, z, enthalpy, entropy]), mu - ln_z])


def _state_rule(value: Array, theta: Any, theta_dot: Any) -> Array:
    """Tangent of ``[ln rho, z, ...]`` at a constant pressure ratio.

    The few derivatives with respect to the density and ``(T, P, x)`` are worked out as a
    matrix. A gradient of anything that uses the state then transposes a matrix product
    instead of the Helmholtz energy.
    """
    params, *state = theta
    params_dot, *state_dot = theta_dot

    def equations(ln_rho: Array, *state: Array) -> Array:
        return _state_equations(ln_rho, (params, *state))

    along, *slopes = jax.jacfwd(equations, argnums=(0, 1, 2, 3))(value[0], *state)
    direct = _parameter_direction(
        lambda ln_rho, p: _state_equations(ln_rho, (p, *state)), value[0], params, params_dot
    )
    direct = jnp.broadcast_to(direct, along.shape)
    for slope, dot in zip(slopes, state_dot, strict=True):
        if not isinstance(dot, SymbolicZero):
            direct = direct + (slope @ dot if slope.ndim == 2 else slope * dot)
    ln_rho_dot = -direct[0] / along[0]
    return (direct + ln_rho_dot * along).at[0].set(ln_rho_dot)


@compile_kernel
def _phase_state(params: SaftParameters, t: Array, p: Array, x: Array, vapor: Array) -> PhaseState:
    # Only the ratios of the mole numbers count, as in a composition from a finite difference.
    theta = (params, t, p, x / jnp.sum(x))
    frozen = lax.stop_gradient(theta)
    ln_rho, ok = _search_density(*frozen, vapor)
    properties = _state_equations(ln_rho, frozen)
    value = attach_rule(_state_rule, properties.at[0].set(ln_rho), theta)
    value = gate_derivative(jnp.where(ok, value, jnp.nan), ok, theta)
    return PhaseState(jnp.exp(value[0]), value[1], value[2], value[3], value[4:])


def phase_state(
    params: SaftParameters, t: ArrayLike, p: ArrayLike, x: Array, *, vapor: Array | bool
) -> PhaseState:
    """Density, fugacities, and residual energies of a phase, from one density solve.

    Args:
        params: PC-SAFT parameters.
        t: Temperature (K).
        p: Pressure (Pa).
        x: Mole fractions, shape ``(n,)``.
        vapor: Whether the phase is a vapor. It can be a traced value, so that one compiled
            copy serves both phases. Where the requested branch doesn't exist, the other
            one is used.

    Returns:
        The state, differentiable in ``T``, ``P``, ``x``, and the parameters. It's NaN if no
        density below close packing gives the pressure.
    """
    t, p, x = (jnp.asarray(v, dtype=float) for v in (t, p, x))
    return _phase_state(params, t, p, x, jnp.asarray(vapor))


def _on_branch(params: SaftParameters, t: ArrayLike, p: ArrayLike, x: Array, phase: str) -> Any:
    """The state on a named branch. The stable one has the lower Gibbs energy."""
    if phase not in ("liquid", "vapor", "stable"):
        raise ValueError(f"unknown phase {phase!r}; use 'liquid', 'vapor' or 'stable'")
    if phase != "stable":
        return phase_state(params, t, p, x, vapor=phase == "vapor")
    liquid, vapor = (phase_state(params, t, p, x, vapor=v) for v in (False, True))
    x = jnp.asarray(x, dtype=float)
    first = x @ liquid.ln_phi <= x @ vapor.ln_phi
    return jax.tree_util.tree_map(lambda a, b: jnp.where(first, a, b), liquid, vapor)


def molar_density(
    params: SaftParameters, t: ArrayLike, p: ArrayLike, x: Array, *, phase: str = "liquid"
) -> Array:
    """Molar density ``rho(T, P, x)`` (mol/m^3) on the requested phase branch.

    Args:
        params: PC-SAFT parameter set.
        t: Temperature (K).
        p: Pressure (Pa).
        x: Mole fractions, shape ``(n,)``.
        phase: ``"liquid"`` or ``"vapor"`` start from a dense packing fraction or
            the ideal gas, and fall back to the other branch's root where the
            requested one doesn't exist; ``"stable"`` solves both branches and
            returns the root with the lower molar Gibbs energy.

    Returns:
        The molar density, differentiable in ``T``, ``P``, ``x``, and the PC-SAFT
        parameters. It's NaN if no density below close packing gives the pressure.
    """
    return _on_branch(params, t, p, x, phase).rho


def ln_fugacity_coefficients(
    params: SaftParameters, t: ArrayLike, p: ArrayLike, x: Array, *, phase: str = "liquid"
) -> Array:
    """Log fugacity coefficients ``ln phi_i`` of every component at ``(T, P, x)``.

    Args:
        params: PC-SAFT parameter set.
        t: Temperature (K).
        p: Pressure (Pa).
        x: Mole fractions, shape ``(n,)``.
        phase: Density branch (see `molar_density`).

    Returns:
        The vector of ``ln phi_i``, differentiable in ``(T, P, x)`` and the
        PC-SAFT parameters.
    """
    return _on_branch(params, t, p, x, phase).ln_phi


class ResidualProperties(NamedTuple):
    """Residual (departure) molar properties at ``(T, P)`` relative to the ideal gas.

    Attributes:
        z: Compressibility factor.
        enthalpy: Residual molar enthalpy ``H - H^ig`` (J/mol).
        entropy: Residual molar entropy ``S - S^ig`` (J/mol/K).
        gibbs: Residual molar Gibbs energy ``G - G^ig`` (J/mol).
        cp: Residual molar isobaric heat capacity ``cp - cp^ig`` (J/mol/K).
    """

    z: Array
    enthalpy: Array
    entropy: Array
    gibbs: Array
    cp: Array


@compile_function("phase")
def residual_properties(
    params: SaftParameters, t: ArrayLike, p: ArrayLike, x: Array, *, phase: str = "liquid"
) -> ResidualProperties:
    """All residual molar properties at ``(T, P, x)`` on a phase branch.

    Args:
        params: PC-SAFT parameter set.
        t: Temperature (K).
        p: Pressure (Pa).
        x: Mole fractions, shape ``(n,)``.
        phase: Density branch (see `molar_density`).

    Returns:
        A `ResidualProperties` of ``Z`` and the enthalpy/entropy/Gibbs/cp
        departures, each differentiable in ``(T, P, x)`` and the parameters.
    """
    state = _on_branch(params, t, p, x, phase)
    t, x = jnp.asarray(t, dtype=float), jnp.asarray(x, dtype=float)
    x, rho = x / jnp.sum(x), state.rho

    def slopes(rho: Array, t: Array) -> tuple[Array, Array]:
        alpha, mu, slope = _energy(params, rho, t, x)
        return slope, (1.0 + x @ mu - alpha) * rho * R * t

    (a_t, _), push = jax.linearize(slopes, rho, t)
    one, zero = jnp.ones(()), jnp.zeros(())
    (_, dp_drho), (a_tt, dp_dt) = push(one, zero), push(zero, one)
    cv = -R * t * (2.0 * a_t + t * a_tt)
    return ResidualProperties(
        z=state.z,
        enthalpy=state.enthalpy,
        entropy=state.entropy,
        gibbs=state.enthalpy - t * state.entropy,
        cp=cv - R + t * dp_dt**2 / (rho**2 * dp_drho),
    )


__all__ = [
    "PhaseState",
    "ResidualProperties",
    "compressibility_factor",
    "ln_fugacity_coefficients",
    "molar_density",
    "phase_state",
    "pressure",
    "residual_properties",
]
