"""Reactor unit operations on a common property package.

These blocks turn the reaction thermochemistry and kinetics in `fugacio.thermo`
into flowsheet units that consume and produce `Stream` objects:

* `equilibrium_reactor`, `cstr`, and `pfr`: homogeneous reactors solved by the
  checked implementation in `fugacio.sim.reaction_units.reaction_reactor`, with
  phase-specific package properties, formation-consistent energy balances, and
  retained reports and profiles;
* `stoichiometric_reactor`: a specified extent or key-reactant conversion on
  the package's formation-consistent energy basis;
* `batch_reactor`: a closed batch at a constant volume or pressure, integrated in
  time.

Every reactor supports an energy specification: an outlet temperature (the heat to
hold it is returned, carrying the heat of reaction) or a heat duty (zero for
adiabatic operation, and the outlet temperature is then solved). Results are
differentiable in the feed, the operating conditions, *and* the reaction and
kinetic parameters.

Eager calls raise on failure, and a
traced failure has NaN products (outlet, duty, and extents) while its report,
balances, and profiles are kept for diagnosis. Pass ``check=False`` to get the
best iterate instead, with a failed report and nonfinite derivatives.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, NamedTuple

import jax
import jax.numpy as jnp
from jax import Array

from fugacio.sim.properties import Model, enthalpy_flow, resolve_package
from fugacio.sim.reaction_units import ReactionResult, batch_reaction, reaction_reactor
from fugacio.sim.stream import Stream, component_index
from fugacio.thermo.diagnostics import (
    SolveReport,
    SolveStatus,
    nan_unless_converged,
    require_converged,
    residual_report,
    with_status,
)
from fugacio.thermo.package import HelmholtzPackage
from fugacio.thermo.reaction_system import ReactionSet
from fugacio.thermo.reactions import Reaction, reaction_arrays

ArrayLike = Array | float


def _as_reactions(reactions: Reaction | Sequence[Reaction]) -> list[Reaction]:
    return [reactions] if isinstance(reactions, Reaction) else list(reactions)


def _stack_nu(reactions: Sequence[Reaction], components: tuple[str, ...]) -> Array:
    """Stack reaction stoichiometries into an ``(n_reactions, n_components)`` matrix."""
    rows = []
    for r in reactions:
        if tuple(r.components) != tuple(components):
            raise ValueError(
                "each reaction must be defined over the reactor feed's components in the same order"
            )
        rows.append(jnp.asarray(r.nu))
    return jnp.stack(rows)


def _system(
    reactions: Reaction | Sequence[Reaction] | ReactionSet,
    rate_laws: Any,
    phase: str,
    rate_basis: str,
) -> ReactionSet:
    if isinstance(reactions, ReactionSet):
        if rate_laws is not None:
            raise ValueError("a ReactionSet already supplies its rate laws")
        return reactions
    return ReactionSet.from_reactions(
        reactions, () if rate_laws is None else rate_laws, phase=phase, rate_basis=rate_basis
    )


def _nan_on_failure(result: ReactionResult, check: bool) -> ReactionResult:
    """With ``check``, NaN products for a failed reactor (report and profiles remain)."""
    if not check:
        return result
    outlet, duty, extent, generation = nan_unless_converged(
        (result.outlet, result.duty, result.extent, result.generation), result.report
    )
    return result._replace(outlet=outlet, duty=duty, extent=extent, generation=generation)


def equilibrium_reactor(
    feed: Stream,
    reactions: Reaction | Sequence[Reaction] | ReactionSet,
    *,
    model: Model = None,
    t_out: ArrayLike | None = None,
    duty: ArrayLike | None = None,
    dp: ArrayLike = 0.0,
    phase: str = "vapor",
    tol: float = 1e-10,
    max_iter: int = 100,
    check: bool = True,
) -> ReactionResult:
    """Reactor whose outlet is the homogeneous chemical-equilibrium composition.

    Args:
        feed: Inlet stream; reactions must be defined over ``feed.components``.
        reactions: One reaction, several sharing the feed's component order, or a
            validated `ReactionSet`.
        model: Property package; defaults to Peng-Robinson over the feed.
        t_out: Isothermal outlet temperature (K); the default is the feed's.
        duty: Heat added (W) instead of ``t_out``; zero is adiabatic.
        dp: Non-negative pressure drop (Pa).
        phase: Reacting phase, ``"vapor"`` or ``"liquid"``, for a newly constructed
            reaction set.
        tol: Scaled nonlinear residual tolerance.
        max_iter: Newton iteration cap.
        check: Raise on a rejected concrete result.

    Returns:
        A `fugacio.sim.reaction_units.ReactionResult` with the outlet, duty,
        extents, balances, and report.
    """
    return _nan_on_failure(
        reaction_reactor(
            feed,
            _system(reactions, None, phase, "concentration"),
            kind="equilibrium",
            model=model,
            t_out=t_out,
            duty=duty,
            dp=dp,
            tol=tol,
            max_iter=max_iter,
            check=check,
        ),
        check,
    )


def cstr(
    feed: Stream,
    reactions: Reaction | Sequence[Reaction] | ReactionSet,
    volume: ArrayLike,
    rate_laws: Any = None,
    *,
    model: Model = None,
    t_out: ArrayLike | None = None,
    duty: ArrayLike | None = None,
    t_init: ArrayLike | None = None,
    dp: ArrayLike = 0.0,
    phase: str = "vapor",
    rate_basis: str = "concentration",
    tol: float = 1e-10,
    max_iter: int = 500,
    check: bool = True,
) -> ReactionResult:
    """Continuous stirred-tank reactor (perfectly mixed) at steady state.

    Solves ``F_out = F_in + V (r . Nu)`` with outlet-condition rates on the
    package's phase concentrations, jointly with the energy balance when a
    ``duty`` is specified.

    A tank with an exothermic reaction can have several steady states. The solver
    starts the tank up, full of feed at ``t_init``, and follows it until it
    settles, so it returns the stable state that such a start reaches. Raise
    ``t_init`` to look for an ignited state.

    Args:
        feed: Inlet stream (``feed.n`` are molar flows, mol/s).
        reactions: Reaction(s) over ``feed.components``, or a `ReactionSet`.
        volume: Reacting-phase volume (m^3).
        rate_laws: One rate law per reaction; omit for a ReactionSet.
        model: Property package; defaults to Peng-Robinson over the feed.
        t_out: Isothermal temperature (K); the default is the feed's.
        duty: Heat added (W) instead of ``t_out``; zero is adiabatic.
        t_init: Starting temperature (K) for a specified ``duty``; the default is the
            feed's.
        dp: Non-negative pressure drop (Pa).
        phase: Reacting phase, ``"vapor"`` or ``"liquid"``, for a newly constructed
            reaction set.
        rate_basis: What the rate law receives: ``"concentration"`` (mol/m^3),
            ``"normalized_concentration"`` (``c / c_ref``), or ``"activity"`` (fugacity
            over 1 bar). A `ReferenceRate` needs one of the last two.
        tol: Tolerance on the relative correction to the extents and to T / 100.
        max_iter: Cap on the start-up steps.
        check: Raise on a rejected concrete result.

    Returns:
        A `fugacio.sim.reaction_units.ReactionResult`.
    """
    return _nan_on_failure(
        reaction_reactor(
            feed,
            _system(reactions, rate_laws, phase, rate_basis),
            kind="cstr",
            model=model,
            volume=volume,
            t_out=t_out,
            duty=duty,
            t_init=t_init,
            dp=dp,
            tol=tol,
            max_iter=max_iter,
            check=check,
        ),
        check,
    )


def pfr(
    feed: Stream,
    reactions: Reaction | Sequence[Reaction] | ReactionSet,
    volume: ArrayLike,
    rate_laws: Any = None,
    *,
    model: Model = None,
    t_out: ArrayLike | None = None,
    duty: ArrayLike | None = None,
    dp: ArrayLike = 0.0,
    phase: str = "vapor",
    rate_basis: str = "concentration",
    steps: int = 64,
    check: bool = True,
) -> ReactionResult:
    """Plug-flow reactor integrated along its volume with step-doubling error control.

    Args:
        feed: Inlet stream (``feed.n`` are molar flows, mol/s).
        reactions: Reaction(s) over ``feed.components``, or a `ReactionSet`.
        volume: Reacting-phase volume (m^3).
        rate_laws: One rate law per reaction; omit for a ReactionSet.
        model: Property package; defaults to Peng-Robinson over the feed.
        t_out: Isothermal temperature (K); the default is the feed's.
        duty: Heat added (W) instead of ``t_out``, distributed uniformly; zero
            is adiabatic.
        dp: Non-negative pressure drop (Pa), linear along the reactor.
        phase: Reacting phase, ``"vapor"`` or ``"liquid"``, for a newly constructed
            reaction set.
        rate_basis: What the rate law receives, as in `cstr`.
        steps: Mesh size of the explicit march; a mesh twice as fine estimates the
            integration error. Raise it when a fast reaction fails.
        check: Raise on a rejected concrete result.

    Returns:
        A `fugacio.sim.reaction_units.ReactionResult` with axial profiles.
    """
    return _nan_on_failure(
        reaction_reactor(
            feed,
            _system(reactions, rate_laws, phase, rate_basis),
            kind="pfr",
            model=model,
            volume=volume,
            t_out=t_out,
            duty=duty,
            dp=dp,
            steps=steps,
            check=check,
        ),
        check,
    )


class StoichiometricResult(NamedTuple):
    """Products of a specified-extent reactor.

    Attributes:
        outlet: Product `Stream`.
        duty: Heat added (W), positive into the fluid.
        extent: Extent of each reaction (mol/s).
        generation: Net component generation ``extent @ nu`` (mol/s).
        report: Specification and energy-solve report.
    """

    outlet: Stream
    duty: Array
    extent: Array
    generation: Array
    report: SolveReport

    @property
    def outlets(self) -> tuple[Stream]:
        """The single outlet, as a flowsheet output tuple."""
        return (self.outlet,)

    @property
    def heat(self) -> Array:
        """Heat into the fluid (W)."""
        return self.duty


def stoichiometric_reactor(
    feed: Stream,
    reactions: Reaction | Sequence[Reaction],
    *,
    extent: ArrayLike | None = None,
    conversion: ArrayLike | None = None,
    t_out: ArrayLike | None = None,
    duty: ArrayLike | None = None,
    dp: ArrayLike = 0.0,
    model: Model = None,
) -> StoichiometricResult:
    """Reactor with a *specified* extent or key-reactant conversion (no equilibrium).

    Provide exactly one of ``extent`` (per reaction, mol/s) or ``conversion`` (a
    single reaction's fractional conversion of its limiting reactant, in
    ``[0, 1]``). The outlet is ``n = n_feed + extent @ nu`` and every outlet flow
    must stay non-negative. Energy uses the package's sensible and residual
    enthalpies plus ideal-gas formation enthalpies: with ``t_out`` (default: the
    feed temperature) the duty follows; with ``duty`` (zero is adiabatic) the
    outlet temperature follows from a PH flash.

    Args:
        feed: Inlet stream.
        reactions: One reaction, or a sequence of them.
        extent: Extent of each reaction (mol/s).
        conversion: Fraction of the limiting reactant that reacts.
        t_out: Outlet temperature (K).
        duty: Heat added (W).
        dp: Pressure drop (Pa).
        model: Property package. ``None`` means Peng-Robinson over the stream's components.

    Returns:
        The outlet, the extents (mol/s), and the heat (W).

    Raises:
        ValueError: For conflicting or missing specifications, a conversion
            outside ``[0, 1]``, a negative outlet flow, or a reference-fluid package.
        ConvergenceError: If an eager adiabatic energy solve fails.
    """
    if (extent is None) == (conversion is None):
        raise ValueError("provide exactly one of 'extent' or 'conversion'")
    if t_out is not None and duty is not None:
        raise ValueError("provide at most one of 't_out' or 'duty'")
    comps = feed.components
    nu = _stack_nu(_as_reactions(reactions), comps)
    pkg = resolve_package(comps, model)
    if isinstance(pkg, HelmholtzPackage):
        raise ValueError("reaction energy requires the ideal-gas reference of a mixture package")
    hf, _gf, _coeffs = reaction_arrays(list(comps))
    n_feed = feed.n
    if conversion is not None:
        if nu.shape[0] != 1:
            raise ValueError("'conversion' is only defined for a single reaction")
        fraction = jnp.asarray(conversion, dtype=float)
        valid = (fraction >= 0.0) & (fraction <= 1.0)
        if not isinstance(valid, jax.core.Tracer) and not bool(valid):
            raise ValueError("conversion must lie in [0, 1]")
        row = nu[0]
        reactant = row < 0.0
        extent_max = jnp.min(jnp.where(reactant, n_feed / jnp.where(reactant, -row, 1.0), jnp.inf))
        extent_arr = jnp.reshape(fraction * extent_max, (1,))
    else:
        extent_arr = jnp.atleast_1d(jnp.asarray(extent, dtype=float))
        valid = jnp.asarray(True)
    generation = extent_arr @ nu
    n_out = n_feed + generation
    inventory = jnp.all(n_out >= -1e-12 * jnp.maximum(jnp.sum(n_feed), 1.0))
    if not isinstance(inventory, jax.core.Tracer) and not bool(inventory):
        raise ValueError("the specified extent consumes more of a reactant than the feed holds")
    p = jnp.asarray(feed.p - jnp.asarray(dp), dtype=float)
    h_in = enthalpy_flow(feed, model=pkg) + n_feed @ hf
    report = residual_report(jnp.zeros(1))
    if duty is None:
        t = jnp.asarray(feed.t if t_out is None else t_out, dtype=float)
        outlet = Stream(n_out, t, p, comps)
        heat = enthalpy_flow(outlet, model=pkg) + n_out @ hf - h_in
    else:
        heat = jnp.asarray(duty, dtype=float)
        flow = jnp.sum(n_out)
        target = (h_in + heat - n_out @ hf) / flow
        solved = pkg.flash_ph_with_info(p, target, n_out / flow, t_init=feed.t)
        state = solved.value
        report = solved.report
        outlet = Stream(n_out, state.t, p, comps, state.beta * flow * state.y)
    report = with_status(report, ~(valid & inventory), SolveStatus.INVALID_INPUT)
    report = with_status(report, report.converged & ~outlet.report.converged, SolveStatus.NONFINITE)
    require_converged(report, "stoichiometric reactor")
    outlet, heat, extent_arr, generation = nan_unless_converged(
        (outlet, heat, extent_arr, generation), report
    )
    return StoichiometricResult(outlet, heat, extent_arr, generation, report)


class BatchResult(NamedTuple):
    """Contents of a closed batch reactor after a reaction time.

    Attributes:
        contents: Final contents as a `Stream` of moles (mol) at the final
            temperature and pressure.
        heat: Total heat added (J), positive into the contents.
        extent: Extent of each reaction (mol).
        generation: Net component generation ``extent @ nu`` (mol).
        report: Combined integration, balance, and phase report.
        integration_error: Step-doubling error ratio, accepted at 1 or less.
        time: Times of the profile points (s), closer together where it's steep.
        component_profile: Moles of each component over time (mol).
        temperature_profile: Temperature over time (K).
        pressure_profile: Pressure over time (Pa).
    """

    contents: Stream
    heat: Array
    extent: Array
    generation: Array
    report: SolveReport
    integration_error: Array
    time: Array
    component_profile: Array
    temperature_profile: Array
    pressure_profile: Array

    @property
    def converged(self) -> Array:
        """Whether the integration, balances, and phase checks passed."""
        return self.report.converged


def batch_reactor(
    feed: Stream,
    reactions: Reaction | Sequence[Reaction] | ReactionSet,
    time: ArrayLike,
    rate_laws: Any = None,
    *,
    model: Model = None,
    volume: ArrayLike | None = None,
    t_out: ArrayLike | None = None,
    duty: ArrayLike | None = None,
    phase: str = "vapor",
    rate_basis: str = "concentration",
    steps: int = 64,
    check: bool = True,
) -> BatchResult:
    """Closed batch reactor integrated over time with step-doubling error control.

    With a ``volume``, the vessel is rigid and holds a vapor. Its pressure follows
    from the amount and temperature of the contents, and the first law conserves
    internal energy. Without one, the contents keep the pressure of the feed and
    their volume follows, which suits a liquid.

    Args:
        feed: Initial charge, with ``feed.n`` in mol. ``feed.p`` is ignored in a rigid
            vessel.
        reactions: Reaction(s) over ``feed.components``, or a `ReactionSet`.
        time: Batch time (s).
        rate_laws: One rate law per reaction; omit for a ReactionSet.
        model: Property package; defaults to Peng-Robinson over the feed.
        volume: Volume of a rigid vessel (m^3); omit it for a constant pressure.
        t_out: Isothermal temperature (K); the default is the feed's. The heat to
            bring the charge there is part of ``heat``.
        duty: Constant heating rate (W) instead of ``t_out``; zero is adiabatic.
        phase: Reacting phase, ``"vapor"`` or ``"liquid"``, for a newly constructed
            reaction set.
        rate_basis: What the rate law receives, as in `cstr`.
        steps: Mesh size of the march; a mesh twice as fine, packed where the profile
            is steep, supplies the solution. Raise it if the integration error is
            too large.
        check: Raise on a rejected concrete result.

    Returns:
        A `BatchResult`.
    """
    result = _nan_on_failure(
        batch_reaction(
            feed,
            _system(reactions, rate_laws, phase, rate_basis),
            time,
            model=model,
            volume=volume,
            t_out=t_out,
            duty=duty,
            steps=steps,
            check=check,
        ),
        check,
    )
    return BatchResult(
        result.outlet,
        result.duty,
        result.extent,
        result.generation,
        result.report,
        result.integration_error,
        result.coordinate,
        result.component_profile,
        result.temperature_profile,
        result.pressure_profile,
    )


def conversion(feed: Stream, outlet: Stream, component: int | str) -> Array:
    """Fractional conversion of a fed component, ``(n_in - n_out) / n_in``.

    Args:
        feed: Reactor feed.
        outlet: Reactor outlet on the same components.
        component: Name or index of the component.

    Returns:
        Fraction of the component that reacted.
    """
    i = component_index(feed.components, component)
    return (feed.n[i] - outlet.n[i]) / feed.n[i]


__all__ = [
    "BatchResult",
    "StoichiometricResult",
    "batch_reactor",
    "conversion",
    "cstr",
    "equilibrium_reactor",
    "pfr",
    "stoichiometric_reactor",
]
