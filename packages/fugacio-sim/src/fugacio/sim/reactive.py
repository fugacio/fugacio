"""Reactive separations: simultaneous chemical reaction and phase equilibrium.

Real separation equipment often runs *with* a reaction happening inside it: the
whole point of reactive distillation is to push a reaction past its equilibrium
limit by continuously pulling products into a different phase. This module
provides the common-package units:

* `reactive_flash`: an isothermal flash in which the liquid simultaneously
  reaches **chemical** equilibrium (one or more reactions) and **phase**
  equilibrium (vapor-liquid). The extents of reaction and the V/L split are
  solved together, reusing the validated gamma-phi flash and the ideal-gas
  reaction thermochemistry. Works for any net mole change.

* `reactive_column`: energy-balanced MESH with a common property package and
  volumetric rates on a declared liquid or vapor phase.

The reaction equilibrium constant ``K(T)`` comes from the ideal-gas formation data
in `fugacio.thermo.reactions`; at vapor-liquid equilibrium the component
fugacities are equal across phases, so the ideal-gas-referenced equilibrium is
written consistently in terms of the liquid activities
``a_i = x_i gamma_i f_i^{0,L}/P_ref``. Every result is a differentiable
`Stream` (or profile of them): conversions, product
purities, and stage profiles carry gradients with respect to the feed, operating
conditions, the activity-model parameters, *and* the kinetic/thermochemical
parameters.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, Any, NamedTuple

import jax
import jax.numpy as jnp
from jax import Array

from fugacio.sim import unit_limits as limits
from fugacio.sim._reaction_equilibrium import chemical_equilibrium, temperature_range
from fugacio.sim.properties import (
    Model,
    _composition,
    _phase_enthalpy_flow,
    enthalpy_flow,
    resolve_package,
)
from fugacio.sim.reaction_units import (
    as_reaction_set,
    reaction_parameter_validity,
    require_reaction,
)
from fugacio.sim.stream import Stream
from fugacio.sim.units import _STABILITY_TOLERANCE, _f, _run, warn_if_unstable
from fugacio.thermo._kernel import compile_kernel
from fugacio.thermo.constants import P_REF
from fugacio.thermo.diagnostics import (
    SolveReport,
    SolveStatus,
    nan_unless_converged,
    with_status,
)
from fugacio.thermo.implicit import gate_tree
from fugacio.thermo.reaction_system import ReactionSet
from fugacio.thermo.reactions import Reaction

if TYPE_CHECKING:
    from fugacio.sim.distillation import ColumnFeed, RigorousColumnResult

ArrayLike = Array | float


class ReactiveFlashResult(NamedTuple):
    """Outcome of a simultaneous reaction + vapor-liquid flash.

    Attributes:
        vapor: Vapor product `Stream`.
        liquid: Liquid product `Stream`.
        beta: Vapor fraction (mol vapor / mol after reaction).
        extent: Equilibrium extent of each reaction (mol/s), shape ``(n_reactions,)``.
        duty: External heat input, including formation energy exactly once (W).
        generation: Component generation (mol/s).
        report: Chemical solve and final phase-solve acceptance.
        phase_report: Actual final PT flash iteration report.
    """

    vapor: Stream
    liquid: Stream
    beta: Array
    extent: Array
    duty: Array
    generation: Array
    report: SolveReport
    phase_report: SolveReport

    @property
    def outlets(self) -> tuple[Stream, Stream]:
        """``(vapor, liquid)``, as a flowsheet output tuple."""
        return self.vapor, self.liquid

    @property
    def heat(self) -> Array:
        """Heat into the fluid (W), including formation energy once."""
        return self.duty


def _reactive_flash_impl(
    feed: Stream, t: Array, p: Array, system: ReactionSet, pkg: Any, *, tol: float, max_iter: int
) -> ReactiveFlashResult:
    def ln_excess(z: Array, temperature: Array, th: Any) -> Array:
        """Log activity over overall mole fraction, from whichever phase is present."""
        package, pressure = th["package"], th["p"]
        phases = package.flash_pt(temperature, pressure, z)

        def of(phase: str, x: Array) -> Array:
            held = (z > 0.0) & (x > 0.0)
            ratio = jnp.where(held, x, 1.0) / jnp.where(held, z, 1.0)
            return jnp.log(ratio) + package.ln_phi(temperature, pressure, x, phase=phase)

        value = jax.lax.cond(
            phases.beta < 1.0,
            lambda _: of("liquid", phases.x),
            lambda _: of("vapor", phases.y),
            None,
        )
        return value + jnp.log(pressure / P_REF)

    def stable(z: Array, temperature: Array, th: Any) -> Array:
        """Whether the phase that the equilibrium holds in is stable."""
        package, pressure = th["package"], th["p"]
        phases = package.flash_pt(temperature, pressure, z)
        phase = jnp.where(phases.beta < 1.0, phases.x, phases.y)
        return package.stability(temperature, pressure, phase).tpd >= -_STABILITY_TOLERANCE

    n, extent, _, report = chemical_equilibrium(
        ln_excess,
        lambda temperature, th: th["system"].ln_equilibrium_constants(temperature),
        None,
        system.nu,
        feed.n,
        t,
        None,
        {"package": pkg, "system": system, "p": p},
        t_range=temperature_range(feed.components),
        tol=tol,
        max_iter=max_iter,
        acceptable=stable,
    )
    total = jnp.sum(n)
    z = _composition(n)
    solved = pkg.flash_pt_with_info(t, p, z)
    phases, phase_report = solved.value, solved.report
    nv = phases.y * phases.beta * total
    nl = phases.x * (1.0 - phases.beta) * total
    vapor = Stream(nv, t, p, feed.components, nv)
    liquid = Stream(nl, t, p, feed.components, jnp.zeros_like(nl))
    generation = extent @ system.nu

    duty = (
        _phase_enthalpy_flow(vapor, "vapor", pkg)
        + _phase_enthalpy_flow(liquid, "liquid", pkg)
        - enthalpy_flow(feed, model=pkg)
        + generation @ system.formation_enthalpy
    )
    report = report._replace(
        status=jnp.where(report.converged, phase_report.status, report.status),
        residual_norm=jnp.maximum(report.residual_norm, phase_report.residual_norm),
    )
    sound = vapor.report.converged & liquid.report.converged & jnp.isfinite(duty)
    report = with_status(report, report.converged & ~sound, SolveStatus.NONFINITE)
    lowest, highest = temperature_range(feed.components)
    report = with_status(report, (t < lowest) | (t > highest), SolveStatus.OUT_OF_DOMAIN)
    valid = (
        reaction_parameter_validity(system)
        & feed.report.converged
        & (feed.total > 0.0)
        & (t > 0.0)
        & (p > 0.0)
        & limits.pressure_not_raised(feed.p, p)
    )
    report = jax.lax.stop_gradient(with_status(report, ~valid, SolveStatus.INVALID_INPUT))
    return gate_tree(
        ReactiveFlashResult(
            vapor, liquid, phases.beta, extent, duty, generation, report, phase_report
        ),
        report.converged,
        (feed, t, p, system, pkg),
    )


_reactive_flash_kernel = compile_kernel(_reactive_flash_impl, static_argnames=("tol", "max_iter"))


def reactive_flash(
    feed: Stream,
    reactions: Reaction | Sequence[Reaction] | ReactionSet,
    t: ArrayLike,
    p: ArrayLike,
    *,
    model: Model = None,
    tol: float = 1e-9,
    max_iter: int = 100,
    check: bool = True,
) -> ReactiveFlashResult:
    """Solve isothermal chemical equilibrium coupled to a package PT flash.

    The reaction quotient uses the liquid fugacity when liquid is present, otherwise the
    vapor fugacity. Absent phases never determine chemical equilibrium. The feed can lack
    a reactant or a product, and a reaction can run to completion. Formation enthalpy is
    included once in the reported heat input (W).

    Args:
        feed: Inlet material and thermal state.
        reactions: One reaction, several sharing the feed's component order, or a
            validated `ReactionSet`.
        t: Drum temperature (K).
        p: Drum pressure (Pa), at most the feed's.
        model: Property package, or a method name such as ``"nrtl"``; defaults to
            Peng-Robinson over the feed.
        tol: Chemical-equilibrium residual tolerance.
        max_iter: Iteration cap.
        check: Raise for a failed concrete solve, and return NaN products for a traced
            one. ``False`` returns the best attempt with its report.

    Returns:
        Products preserving phase inventories, reaction extents, heat input,
        generation, and the actual chemical solve report. Process-case audits
        independently assess product equilibrium, stability, and balances.

    Raises:
        ValueError: If the reactions aren't over the feed's components, or ``p`` exceeds
            the feed pressure.
        ConvergenceError: If a concrete solve fails.

    Warns:
        PhysicalAcceptanceWarning: If an outlet is unstable, as for
            `fugacio.sim.flash_drum`: the liquid splits into two, which one
            vapor-liquid flash can't represent. Several extents can then balance the
            reactions, and the result is the one with the lowest Gibbs energy among those
            found.
    """
    system = as_reaction_set(reactions, feed.components)
    pkg = resolve_package(feed.components, model)
    system.check_package(pkg)
    if check:
        limits.require_state("reactive flash", feed.components, t=t, p=p)
    limits.require(
        limits.pressure_not_raised(feed.p, p), "reactive flash: " + limits.NO_PRESSURE_RISE
    )
    result = _run(
        _reactive_flash_kernel,
        _reactive_flash_impl,
        pkg,
        feed,
        _f(t),
        _f(p),
        system,
        tol=float(tol),
        max_iter=int(max_iter),
    )
    if not check:
        return result
    require_reaction(result.report, "reactive flash", feed.components)
    products = nan_unless_converged(result, result.report)
    warn_if_unstable(pkg, products.vapor, products.liquid)
    return products._replace(report=result.report, phase_report=result.phase_report)


def reactive_column(
    feeds: Sequence[ColumnFeed],
    n_stages: int,
    reactions: ReactionSet,
    reaction_volumes: ArrayLike,
    **kwargs: Any,
) -> RigorousColumnResult:
    """Solve reactive MESH distillation with formation-consistent stage energy.

    Arguments follow rigorous_column. Volumes are reacting-phase m^3; a scalar
    selects interior stages and a vector explicitly selects each stage. This
    rigorous entry point closes stage energy balances for any reaction
    stoichiometry.

    Args:
        feeds: Feeds and their stages.
        n_stages: Number of stages, with the condenser and the reboiler.
        reactions: The reactions and their rate laws.
        reaction_volumes: Volume of the reacting phase (m^3): one value for the interior
            stages, or one per stage.
        **kwargs: Other arguments of `rigorous_column`.

    Returns:
        The products, the duties, and the profiles of the column.
    """
    from fugacio.sim.distillation import rigorous_column

    return rigorous_column(
        feeds, n_stages, reactions=reactions, reaction_volumes=reaction_volumes, **kwargs
    )


__all__ = [
    "ReactiveFlashResult",
    "reactive_column",
    "reactive_flash",
]
