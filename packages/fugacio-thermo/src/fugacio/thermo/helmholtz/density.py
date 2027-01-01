"""Density solves ``rho(T, P)`` for a reference Helmholtz EOS.

A Helmholtz EOS is explicit in ``(rho, T)``, so going from the process-side
specification ``(T, P)`` requires a root solve of ``P(rho, T) = P``. Below the
critical temperature, that equation has a liquid root, a vapor root, and any
number of meaningless ones between them, where the published equations oscillate.
The solver starts on the requested side, from the saturated-liquid ancillary or
from the ideal gas, and follows that branch. If the branch ends before it reaches
``P``, there's no such phase, and the result is NaN. Above the critical
temperature there's one branch, and both starts lead to it.

The solve runs in ``ln(delta)`` (scale-free, positivity-safe). The returned
density carries exact gradients with respect to ``T``, ``P``, and the EOS
coefficients through the implicit function theorem. The public solve is
jit-compiled with the fluid as a pytree argument (eager re-tracing of solver
loops would dwarf the numerical work); the first call per fluid pays a one-time
compilation.
"""

from __future__ import annotations

from functools import partial

import jax
import jax.numpy as jnp
from jax import Array, lax

from fugacio.thermo._density import follow_branch
from fugacio.thermo._gating import gate_derivative
from fugacio.thermo._kernel import compile_kernel
from fugacio.thermo.helmholtz.fluids import HelmholtzFluid
from fugacio.thermo.helmholtz.props import pressure
from fugacio.thermo.helmholtz.saturation import rho_liquid_ancillary
from fugacio.thermo.implicit import implicit_solution

ArrayLike = Array | float


def _log_delta_residual(x: Array, params: tuple[HelmholtzFluid, Array, Array]) -> Array:
    """Scaled pressure residual ``P(exp(x) * rho_reducing, T) / P_target - 1``."""
    fluid, t, p = params
    return pressure(fluid, jnp.exp(x) * fluid.rho_reducing, t) / p - 1.0


def density_root(
    fluid: HelmholtzFluid, t: Array, p: Array, liquid: Array | bool
) -> tuple[Array, Array]:
    """The density (mol/m^3) on one branch, and whether that branch reaches ``p``.

    The value is the closest point found if the branch doesn't reach ``p``, and its
    derivative isn't gated, so the caller must act on the second result.

    Args:
        fluid: Reference fluid (`fugacio.thermo.helmholtz.reference_fluid`).
        t: Temperature (K).
        p: Pressure (Pa).
        liquid: Whether to find the liquid root rather than the vapor root.

    Returns:
        The density (mol/m^3), and whether the branch reaches ``p``.
    """
    liquid = jnp.asarray(liquid)
    frozen, t_, p_ = lax.stop_gradient((fluid, t, p))
    subcritical = t_ < fluid.t_critical

    def evaluate(x: Array) -> tuple[Array, Array]:
        """``P / p - 1`` and its slope in ``x = ln delta``."""
        return jax.jvp(lambda v: _log_delta_residual(v, (frozen, t_, p_)), (x,), (jnp.ones(()),))

    # The dense start sits just above the saturated liquid, on the stable side.
    ideal = jnp.log(vapor_density_guess(frozen, t_, p_) / fluid.rho_reducing)
    dense = jnp.log(1.02 * liquid_density_guess(frozen, t_) / fluid.rho_reducing)
    critical = jnp.log(fluid.rho_critical / fluid.rho_reducing)
    # The equations turn over again somewhere beyond the published densities.
    densest = jnp.log(1.3 * fluid.rho_max / fluid.rho_reducing)
    start = jnp.where(liquid, dense, jnp.minimum(ideal, critical))

    x, found = follow_branch(evaluate, start, ~liquid, densest)
    same_side = jnp.where(liquid, x > critical, x < critical)
    ok = found & (same_side | ~subcritical)
    x = implicit_solution(_log_delta_residual, x, (fluid, t, p), jnp.asarray(True))
    return jnp.exp(x) * fluid.rho_reducing, ok


def vapor_density_guess(fluid: HelmholtzFluid, t: ArrayLike, p: ArrayLike) -> Array:
    """Ideal-gas molar density (mol/m^3), the vapor-branch seed.

    Args:
        fluid: Reference fluid (`fugacio.thermo.helmholtz.reference_fluid`).
        t: Temperature (K).
        p: Pressure (Pa).

    Returns:
        Molar density (mol/m^3).
    """
    return jnp.asarray(p, dtype=float) / (fluid.gas_constant * jnp.asarray(t, dtype=float))


def liquid_density_guess(fluid: HelmholtzFluid, t: ArrayLike) -> Array:
    """Saturated-liquid ancillary density (mol/m^3), the liquid-branch seed.

    Clipped to the subcritical range where the ancillary is defined; for
    ``t >= t_critical`` the isotherm has a single root anyway, so the seed only
    needs to be on the dense side.

    Args:
        fluid: Reference fluid (`fugacio.thermo.helmholtz.reference_fluid`).
        t: Temperature (K).

    Returns:
        Molar density (mol/m^3).
    """
    t_anc = jnp.clip(jnp.asarray(t, dtype=float), fluid.t_triple, 0.9999 * fluid.t_critical)
    return rho_liquid_ancillary(fluid, t_anc)


@partial(compile_kernel, static_argnames=("phase",))
def _molar_density(fluid: HelmholtzFluid, t: Array, p: Array, phase: str) -> Array:
    rho, ok = density_root(fluid, t, p, phase == "liquid")
    if phase == "supercritical":
        ok = ok & (t >= fluid.t_critical)
    return gate_derivative(jnp.where(ok, rho, jnp.nan), ok, (fluid, t, p))


def molar_density(
    fluid: HelmholtzFluid, t: ArrayLike, p: ArrayLike, *, phase: str = "supercritical"
) -> Array:
    """Molar density ``rho(T, P)`` (mol/m^3) on the requested branch.

    Args:
        fluid: Reference EOS.
        t: Temperature (K).
        p: Pressure (Pa).
        phase: ``"liquid"`` or ``"vapor"`` select a branch below the critical
            temperature, metastable states included. Above it they're the same.
            The default, ``"supercritical"``, accepts only temperatures at or
            above ``t_critical``.

    Returns:
        The molar density; differentiable in ``t``, ``p``, and the EOS
        coefficients via the implicit function theorem. It's NaN if the branch
        doesn't reach ``p``. The published temperature and pressure limits
        aren't checked here; `fugacio.thermo.helmholtz.states.state_tp` does that.
    """
    if phase not in ("liquid", "vapor", "supercritical"):
        raise ValueError(f"unknown phase {phase!r}; use 'liquid', 'vapor' or 'supercritical'")
    return _molar_density(fluid, jnp.asarray(t, dtype=float), jnp.asarray(p, dtype=float), phase)


__all__ = [
    "density_root",
    "liquid_density_guess",
    "molar_density",
    "vapor_density_guess",
]
