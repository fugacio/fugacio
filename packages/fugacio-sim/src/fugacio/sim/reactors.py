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

from fugacio.sim import unit_limits as limits
from fugacio.sim._reaction_equilibrium import temperature_range
from fugacio.sim.properties import Model, enthalpy_flow, resolve_package
from fugacio.sim.reaction_units import (
    ReactionResult,
    as_reaction_set,
    batch_reaction,
    reaction_reactor,
    require_reaction,
)
from fugacio.sim.stream import Stream, component_index
from fugacio.sim.units import _f, _run
from fugacio.thermo.diagnostics import (
    SolveReport,
    SolveStatus,
    nan_unless_converged,
    residual_report,
    with_status,
)
from fugacio.thermo.implicit import gate_tree
from fugacio.thermo.reaction_system import ReactionSet
from fugacio.thermo.reactions import Reaction

ArrayLike = Array | float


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
        model: Property package, or a method name such as ``"nrtl"``; defaults to
            Peng-Robinson over the feed.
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
            as_reaction_set(reactions, feed.components, phase=phase),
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
        model: Property package, or a method name such as ``"nrtl"``; defaults to
            Peng-Robinson over the feed.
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
            as_reaction_set(
                reactions, feed.components, rate_laws, phase=phase, rate_basis=rate_basis
            ),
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
        model: Property package, or a method name such as ``"nrtl"``; defaults to
            Peng-Robinson over the feed.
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
            as_reaction_set(
                reactions, feed.components, rate_laws, phase=phase, rate_basis=rate_basis
            ),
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


def _stoichiometric_impl(
    feed: Stream,
    amount: Array,
    energy: Array | None,
    dp: Array,
    nu: Array,
    keys: Array,
    hf: Array,
    pkg: Any,
    *,
    by_conversion: bool,
    adiabatic: bool,
) -> StoichiometricResult:
    """``amount`` holds conversions of ``keys`` or extents; ``energy`` a duty or a temperature."""
    valid = jnp.all(jnp.isfinite(amount)) & (dp >= 0.0)
    if by_conversion:
        valid &= jnp.all((amount >= 0.0) & (amount <= 1.0))
        extent = amount * jnp.min(jnp.where(keys, feed.n / jnp.where(keys, -nu, 1.0), jnp.inf), 1)
    else:
        extent = amount
    generation = extent @ nu
    n_out = feed.n + generation
    slack = 1e-12 * jnp.maximum(feed.total, 1.0)
    highest = temperature_range(feed.components)[1]
    valid &= jnp.all(n_out >= -slack)
    n_out = jnp.maximum(n_out, 0.0)
    total = jnp.sum(n_out)
    p = feed.p - dp
    h_in = enthalpy_flow(feed, model=pkg) + feed.n @ hf
    report = residual_report(jnp.zeros(1))
    if adiabatic:
        assert energy is not None
        heat = energy
        flow = jnp.where(total > 0.0, total, 1.0)
        z = jnp.where(total > 0.0, n_out / flow, 1.0 / n_out.size)
        target = (h_in + heat - n_out @ hf) / flow
        solved = pkg.flash_ph_with_info(p, target, z, t_init=feed.t, t_max=highest)
        state = solved.value
        hot = ~solved.report.converged & (state.t >= highest - 1e-3)
        found = with_status(solved.report, hot, SolveStatus.OUT_OF_DOMAIN)
        # An empty feed has no temperature to find, and takes no heat.
        empty = total <= 0.0
        report = jax.tree_util.tree_map(lambda a, b: jnp.where(empty, a, b), report, found)
        report = with_status(report, empty & (heat != 0.0), SolveStatus.INFEASIBLE)
        t = jnp.where(empty, feed.t, state.t)
        outlet = Stream(n_out, t, p, feed.components, state.beta * total * state.y)
        outlet = jax.tree_util.tree_map(
            lambda a, b: jnp.where(empty, a, b), Stream(n_out, t, p, feed.components), outlet
        )
    else:
        t = feed.t if energy is None else energy
        outlet = Stream(n_out, t, p, feed.components)
        heat = enthalpy_flow(outlet, model=pkg) + n_out @ hf - h_in
        report = with_status(report, t > highest, SolveStatus.OUT_OF_DOMAIN)
    sound = outlet.report.converged & jnp.isfinite(heat)
    report = with_status(report, report.converged & ~sound, SolveStatus.NONFINITE)
    report = with_status(report, ~valid, SolveStatus.INVALID_INPUT)
    return gate_tree(
        StoichiometricResult(outlet, heat, extent, generation, report), report.converged
    )


_stoichiometric_kernel = jax.jit(
    _stoichiometric_impl, static_argnames=("by_conversion", "adiabatic")
)


def _key_reactants(system: ReactionSet, key: str | int | Sequence[str | int] | None) -> Array:
    """Mark the reactants that limit each reaction's conversion: its key, or all of them."""
    count = system.nu.shape[0]
    if key is None:
        if count != 1:
            raise ValueError(
                "conversion refers to one reactant of each reaction; name them with key, "
                "or define a single reaction"
            )
        return system.nu < 0.0
    names = [key] if isinstance(key, str | int) else list(key)
    if len(names) != count:
        raise ValueError(f"key needs one reactant per reaction ({count}), got {len(names)}")
    columns = jnp.asarray([component_index(system.components, name) for name in names])
    marks = columns[:, None] == jnp.arange(len(system.components))
    for j, name in enumerate(names):
        nu = system.nu[j, columns[j]]
        limits.require(nu < 0.0, f"key {name!r} isn't a reactant of reaction {j + 1}")
    return marks & (system.nu < 0.0)


def stoichiometric_reactor(
    feed: Stream,
    reactions: Reaction | Sequence[Reaction] | ReactionSet,
    *,
    extent: ArrayLike | None = None,
    conversion: ArrayLike | None = None,
    key: str | int | Sequence[str | int] | None = None,
    t_out: ArrayLike | None = None,
    duty: ArrayLike | None = None,
    dp: ArrayLike = 0.0,
    model: Model = None,
    check: bool = True,
) -> StoichiometricResult:
    """Reactor with a *specified* extent or key-reactant conversion (no equilibrium).

    The outlet is ``n = n_feed + extent @ nu``, and no outlet flow can be negative.
    Energy uses the package's sensible and residual enthalpies plus ideal-gas formation
    enthalpies. The outlet can be in any phase, or in two.

    Args:
        feed: Inlet stream; reactions must be defined over ``feed.components``.
        reactions: One reaction, several sharing the feed's component order, or a
            `ReactionSet`.
        extent: Extent of each reaction (mol/s).
        conversion: Instead of ``extent``, the fractional conversion of each reaction's
            key reactant, between 0 and 1: that reaction's extent, relative to the one
            that would use up what the feed holds.
        key: The key reactant of each reaction, by name or index. A single reaction's
            default is its limiting reactant; several reactions need it.
        t_out: Outlet temperature (K); the default is the feed's. The duty follows.
        duty: Heat added (W) instead of ``t_out``; zero is adiabatic. The outlet
            temperature follows from a PH flash.
        dp: Pressure drop (Pa), zero or more.
        model: Property package, or a method name such as ``"nrtl"``; defaults to
            Peng-Robinson over the feed.
        check: Raise for a failed concrete solve, and return NaN products for a traced
            one. ``False`` returns the best attempt with its report.

    Returns:
        A `StoichiometricResult`.

    Raises:
        ValueError: For conflicting or missing specifications, a conversion outside
            ``[0, 1]``, a negative pressure drop, more extent than a reactant allows, a
            reaction that doesn't conserve the elements, or a reference-fluid package.
        ConvergenceError: If an eager energy solve fails.
    """
    if (extent is None) == (conversion is None):
        raise ValueError("provide exactly one of 'extent' or 'conversion'")
    if t_out is not None and duty is not None:
        raise ValueError("provide at most one of 't_out' or 'duty'")
    system = as_reaction_set(reactions, feed.components)
    count = system.nu.shape[0]
    pkg = resolve_package(feed.components, model)
    system.check_package(pkg)
    if conversion is not None:
        keys = _key_reactants(system, key)
        amount = _f(conversion)
        if amount.shape not in ((), (1,), (count,)):
            raise ValueError(f"conversion needs one entry per reaction ({count})")
        amount = jnp.broadcast_to(amount, (count,))
    else:
        assert extent is not None
        if key is not None:
            raise ValueError("key applies to conversion, not to extent")
        keys = jnp.zeros(system.nu.shape, dtype=bool)
        amount = jnp.atleast_1d(_f(extent))
        if amount.shape != (count,):
            raise ValueError(f"extent needs one entry per reaction ({count}), got {amount.shape}")
    result = _run(
        _stoichiometric_kernel,
        _stoichiometric_impl,
        pkg,
        feed,
        amount,
        _f(duty) if duty is not None else (None if t_out is None else _f(t_out)),
        _f(dp),
        system.nu,
        keys,
        system.formation_enthalpy,
        by_conversion=conversion is not None,
        adiabatic=duty is not None,
    )
    if not check:
        return result
    status = result.report.status
    if not isinstance(status, jax.core.Tracer) and int(status) == int(SolveStatus.INVALID_INPUT):
        limits.require(jnp.asarray(dp) >= 0.0, "reactor: the pressure drop can't be negative")
        if conversion is not None:
            inside = jnp.all((amount >= 0.0) & (amount <= 1.0))
            limits.require(inside, "conversion must lie in [0, 1]")
        raise ValueError("the specified extent consumes more of a reactant than the feed holds")
    require_reaction(result.report, "stoichiometric reactor", feed.components)
    products = nan_unless_converged(result, result.report)
    return products._replace(report=result.report)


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
        model: Property package, or a method name such as ``"nrtl"``; defaults to
            Peng-Robinson over the feed.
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
            as_reaction_set(
                reactions, feed.components, rate_laws, phase=phase, rate_basis=rate_basis
            ),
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


def conversion(feed: Stream, outlet: Stream, component: str | int) -> Array:
    """Fractional conversion of a feed component, ``(n_in - n_out) / n_in``.

    ``component`` is a name or an index. The result is NaN if the feed has none of it.
    """
    index = component_index(feed.components, component)
    if outlet.components != feed.components:
        raise ValueError("the feed and the outlet have different components")
    n0 = feed.n[index]
    return jnp.where(n0 > 0.0, (n0 - outlet.n[index]) / jnp.where(n0 > 0.0, n0, 1.0), jnp.nan)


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
