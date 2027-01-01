"""Checked, property-package-consistent steady-state reaction calculations.

Reacting units use one declared homogeneous phase. Their energy includes
formation enthalpies exactly once. A phase change is a rejected homogeneous
reactor calculation; a reactive flash or reactive MESH column handles coupled
reaction and phase separation explicitly.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from typing import Any, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array

from fugacio.sim import unit_limits as limits
from fugacio.sim._reaction_equilibrium import chemical_equilibrium, temperature_range
from fugacio.sim._reaction_path import reaction_path
from fugacio.sim.numerics import clamp
from fugacio.sim.properties import Model, molar_enthalpy, resolve_package
from fugacio.sim.stream import Stream
from fugacio.thermo._iteration import primal_call
from fugacio.thermo._kernel import compile_kernel
from fugacio.thermo.constants import P_REF, R
from fugacio.thermo.diagnostics import (
    SolveReport,
    SolveResult,
    SolveStatus,
    require_converged,
    residual_report,
    with_status,
)
from fugacio.thermo.implicit import gate_tree, implicit_solution, newton_system_with_info
from fugacio.thermo.reaction_system import ReactionSet, ReferenceRate
from fugacio.thermo.reactions import Reaction

#: Fraction of a reactor's contents that may be in the wrong phase.
_PHASE_TOL = 1e-7


class ReactionResult(NamedTuple):
    """Reaction products, actual numerical reports, balances, and retained profiles.

    Extents and generation are in mol/s; duty is W, positive into the fluid.
    ``integration_error`` is a dimensionless step-doubling error ratio for
    PFRs (accepted at <= 1), zero for algebraic reactors. Profiles use the
    refined axial grid, including the inlet, whose points crowd where the profile
    is steep. Acceptance checks homogeneous phase compatibility in addition to
    balance closure, but a finite PT flash isn't an independent global
    phase-stability proof. Case runs add the existing stream stability audit.

    ``coordinate`` is reactor volume (m^3) for a CSTR or PFR and runs from 0 to 1 for an
    equilibrium reactor. The component, temperature, pressure, and rate profiles are in
    mol/s, K, Pa, and mol/m^3/s.
    """

    outlet: Stream
    duty: Array
    extent: Array
    generation: Array
    report: SolveReport
    material_error: Array
    element_error: Array
    energy_error: Array
    phase_error: Array
    integration_error: Array
    coordinate: Array
    component_profile: Array
    temperature_profile: Array
    pressure_profile: Array
    rate_profile: Array

    @property
    def outlets(self) -> tuple[Stream]:
        """The single outlet, as a flowsheet output tuple."""
        return (self.outlet,)

    @property
    def heat(self) -> Array:
        """Heat into the fluid (W)."""
        return self.duty

    @property
    def converged(self) -> Array:
        """Whether numerical, physical-domain, and integration checks passed."""
        return self.report.converged

    def check(self) -> None:
        """Raise with the retained report for a rejected concrete calculation."""
        context = "reactor"
        failed = self.report.status
        if (
            not isinstance(failed, jax.core.Tracer)
            and int(failed) == int(SolveStatus.INFEASIBLE)
            and float(self.phase_error) > _PHASE_TOL
        ):
            liquid = float(jnp.sum(jnp.asarray(self.outlet.vapor_n))) == 0.0
            wanted, change = (
                ("liquid", "lower the temperature, raise the pressure, or use phase='vapor'")
                if liquid
                else ("vapor", "raise the temperature, lower the pressure, or use phase='liquid'")
            )
            context += (
                f" (the reaction is set to take place in the {wanted}, but the contents aren't "
                f"all {wanted} at {float(self.outlet.t):g} K and {float(self.outlet.p) / 1e5:g} "
                f"bar; {change})"
            )
        context += _unresolved(self.report, self.integration_error, self.coordinate)
        require_reaction(self.report, context, self.outlet.components)


def _unresolved(report: SolveReport, error: Array, coordinate: Array) -> str:
    """What to do about a path whose steps are too long, for a concrete failed report."""
    if isinstance(report.status, jax.core.Tracer) or isinstance(error, jax.core.Tracer):
        return ""
    if not 1.0 < float(error) < float("inf"):
        return ""
    points = coordinate.shape[0] - 1
    return (
        f" (its {points // 2} steps don't follow the reaction closely enough; pass steps={points})"
    )


def require_reaction(report: SolveReport, context: str, components: tuple[str, ...]) -> None:
    """Raise for a concrete failed report, and explain a temperature out of range.

    Args:
        report: Report of the solve.
        context: Name of the unit, for the message.
        components: Component names, in order.

    Raises:
        ConvergenceError: If a concrete report indicates failure.
    """
    if not isinstance(report.status, jax.core.Tracer) and int(report.status) == int(
        SolveStatus.OUT_OF_DOMAIN
    ):
        low, high = temperature_range(components)
        context += (
            f" (it needs a temperature outside {low:g} to {high:g} K, where the heat "
            "capacities hold)"
        )
    require_converged(report, context)


#: Amount of an absent component that a rate law sees (mol/s or mol).
_TRACE = 1e-30


def _without_trace(n: Array) -> Array:
    """``n``, or zero with the same derivative where a reaction used up only a trace."""
    trace = (n < 0.0) & (n > -100.0 * _TRACE)
    return n - jnp.where(trace, jax.lax.stop_gradient(n), 0.0)


def _above_zero(n: Array) -> Array:
    """``n`` where it's positive, and a trace where it isn't, which rate laws can handle.

    An absent component keeps its derivative, because adding some of it starts reactions.
    """
    return clamp(_without_trace(n), 0.0) + _TRACE


def as_reaction_set(
    reactions: Reaction | Sequence[Reaction] | ReactionSet,
    components: tuple[str, ...],
    rate_laws: Any = None,
    *,
    phase: str = "vapor",
    rate_basis: str = "concentration",
) -> ReactionSet:
    """The reactions of a unit as a validated set over the feed's components.

    Args:
        reactions: One reaction, several, or a `ReactionSet`.
        components: The feed's component names, in order.
        rate_laws: One rate law per reaction, for a kinetic unit.
        phase: Phase that the reactions take place in, ``"vapor"`` or ``"liquid"``.
        rate_basis: Quantity that the rate laws depend on.

    Returns:
        The set.

    Raises:
        ValueError: If a `ReactionSet` comes with separate rate laws, or if the reactions
            don't share the feed's components in the same order.
    """
    several = [reactions] if isinstance(reactions, Reaction | ReactionSet) else list(reactions)
    for reaction in several:
        if reaction.components != tuple(components):
            raise ValueError(
                f"the reactions are over {reaction.components}, but the feed has "
                f"{tuple(components)}; both need the same components in the same order"
            )
    if isinstance(reactions, ReactionSet):
        if rate_laws is not None:
            raise ValueError("a ReactionSet already supplies its rate laws")
        return reactions
    return ReactionSet.from_reactions(
        reactions, () if rate_laws is None else rate_laws, phase=phase, rate_basis=rate_basis
    )


def reaction_parameter_validity(system: ReactionSet) -> Array:
    """Check finite reaction parameters and element conservation under JAX too.

    Args:
        system: The reactions.

    Returns:
        Whether they are.
    """
    valid = jnp.all(jnp.isfinite(system.nu)) & (
        jnp.max(jnp.abs(system.atoms @ system.nu.T)) <= 1e-9
    )
    valid &= jnp.isfinite(system.reference_concentration) & (system.reference_concentration > 0)
    for value in jax.tree_util.tree_leaves(system):
        valid &= jnp.all(jnp.isfinite(value))
    for i, law in enumerate(system.rate_laws):
        if isinstance(law, ReferenceRate):
            valid &= (law.k_forward >= 0) & (law.k_reverse >= 0) & (law.reference_temperature > 0)
            valid &= jnp.all(law.forward_orders >= 0) & jnp.all(law.reverse_orders >= 0)
            if law.detailed_balance:
                valid &= jnp.all(
                    jnp.abs(law.forward_orders - jnp.maximum(-system.nu[i], 0)) < 1e-12
                )
                valid &= jnp.all(jnp.abs(law.reverse_orders - jnp.maximum(system.nu[i], 0)) < 1e-12)
    return valid


def _enthalpy(n: Array, t: Array, p: Array, package: Any, system: ReactionSet) -> Array:
    total = jnp.sum(n)
    z = n / jnp.maximum(total, 1e-30)
    return total * system.enthalpy(package, t, p, z)


def _phase_error(n: Array, t: Array, p: Array, package: Any, system: ReactionSet) -> Array:
    z = n / jnp.maximum(jnp.sum(n), 1e-30)
    solved = package.flash_pt_with_info(t, p, z)
    return jnp.where(
        solved.report.converged,
        jnp.abs(solved.value.beta - (1.0 if system.phase == "vapor" else 0.0)),
        jnp.inf,
    )


def _complete(
    feed: Stream,
    package: Any,
    system: ReactionSet,
    n: Array,
    t: Array,
    p: Array,
    extent: Array,
    duty: Array,
    report: SolveReport,
    coordinate: Array,
    ns: Array,
    ts: Array,
    ps: Array,
    rates: Array,
    energy_gap: Array,
    energy_scale: Array,
    integration_error: Array,
    inputs: Any,
    *,
    known_phase: bool = True,
) -> ReactionResult:
    scale = jnp.where(feed.total > 0.0, feed.total, 1.0)
    generation = extent @ system.nu
    material = jnp.max(jnp.abs(n - feed.n - generation)) / scale
    elements = jnp.max(jnp.abs(system.atoms @ (n - feed.n))) / scale
    energy = jnp.abs(energy_gap) / jnp.maximum(energy_scale, scale * 1e4)
    # Detach audits before nested flashes so they never enlarge derivative graphs.
    detached = jax.lax.stop_gradient((ns, ts, ps, package, system))
    phase = jnp.max(
        jax.vmap(lambda ni, ti, pi: _phase_error(ni, ti, pi, detached[3], detached[4]))(
            *detached[:3]
        )
    )
    finite = jnp.all(jnp.isfinite(ns)) & jnp.all(jnp.isfinite(ts)) & jnp.all(jnp.isfinite(ps))
    domain = (
        finite
        & jnp.all(ns >= -1e-10 * jnp.minimum(scale, 1.0))
        & jnp.all(jnp.sum(ns, axis=1) > 0)
        & jnp.all(ts > 0)
        & jnp.all(ps > 0)
    )
    domain &= feed.report.converged & reaction_parameter_validity(system)
    if known_phase:
        vapor_n = jnp.asarray(feed.vapor_n)
        expected_vapor = feed.n if system.phase == "vapor" else jnp.zeros_like(feed.n)
        domain &= jnp.where(
            feed.phase_known, jnp.max(jnp.abs(vapor_n - expected_vapor)) <= 1e-7 * scale, True
        )
    acceptance = jnp.array(
        [
            material / 1e-7,
            elements / 1e-7,
            energy / 1e-6,
            phase / _PHASE_TOL,
            integration_error,
            jnp.where(domain, 0.0, 2.0),
        ]
    )
    audit = residual_report(acceptance, tol=1.0, failure=SolveStatus.INFEASIBLE)
    ok = report.converged & audit.converged
    final = report._replace(
        status=jnp.where(report.converged, audit.status, report.status),
        residual_norm=jnp.maximum(
            report.residual_norm, jnp.max(jnp.array([material, elements, energy, phase]))
        ),
    )
    lowest, highest = temperature_range(feed.components)
    beyond = finite & ((jnp.min(ts) < lowest) | (jnp.max(ts) > highest))
    final = with_status(final, beyond, SolveStatus.OUT_OF_DOMAIN)
    ok &= ~beyond
    final = jax.lax.stop_gradient(final)
    n, t, p, extent, duty, coordinate, ns, ts, ps, rates = gate_tree(
        (n, t, p, extent, duty, coordinate, ns, ts, ps, rates), ok, (feed, package, system, inputs)
    )
    outlet = Stream(n, t, p, feed.components, n if system.phase == "vapor" else jnp.zeros_like(n))
    return ReactionResult(
        outlet,
        duty,
        extent,
        extent @ system.nu,
        final,
        material,
        elements,
        energy,
        phase,
        integration_error,
        coordinate,
        ns,
        ts,
        ps,
        rates,
    )


def _within_inventory(extent: Array, feed: Array, nu: Array, margin: Array) -> Array:
    """Move extents by no more than an integration error to use up no more than there is.

    A component that runs out ends within roundoff or truncation of zero, on
    either side. Changing the extents, rather than the flows, keeps the elements
    balanced. A larger overdraft is left for the domain check to reject.
    """
    for i in range(feed.size):
        left = feed[i] + extent @ nu[:, i]
        # An absent component isn't short, and keeps its derivative.
        short = jnp.where(left < -100.0 * _TRACE, -left, 0.0)
        size = jnp.maximum(nu[:, i] @ nu[:, i], 1e-300)
        extent = extent + jnp.where(short <= margin, short, 0.0) * nu[:, i] / size
    return extent


def _start_up(
    balance: Callable[[Array, Any], Array],
    start: Array,
    theta: Any,
    *,
    thermal: bool,
    tol: float,
    max_iter: int,
) -> SolveResult:
    """Follow a stirred tank from its starting contents to a stable steady state.

    ``balance(state, theta)`` holds the scaled accumulation of each reaction
    extent and, last, of the energy, and is NaN outside the physical domain. The
    state is ``[extents, T / 100]``. Implicit Euler steps in residence times keep
    the tank's dynamics, so an ignition happens as it does in the vessel, where
    Newton's method would stall or could land on an unstable state. The step
    grows as the state settles, which turns the last steps into Newton steps.
    Convergence is judged by the size of the full Newton correction, since a fast
    reaction magnifies the roundoff of its own rate balance.
    """
    count = start.size
    identity = np.eye(count)
    material = np.arange(count) < (count - 1 if thermal else count)

    def size(change: Array) -> Array:
        return jnp.max(jnp.abs(change))

    def march(start: Array, theta: Any) -> tuple[Array, Array, Array]:
        def evaluate(y: Array) -> tuple[Array, Array, Array]:
            value, push = jax.linearize(lambda x: balance(x, theta), y)
            matrix = jax.vmap(push)(identity).T
            return value, matrix, jnp.linalg.solve(matrix, -value)

        def condition(state: tuple) -> Array:
            _, _, _, correction, _, i = state
            return ~(size(correction) <= tol) & (i < max_iter)

        def body(state: tuple) -> tuple:
            y, value, matrix, correction, dt, i = state
            # An extent accumulates on its own; enthalpy accumulates with every state.
            accumulation = jnp.where(material[:, None], identity, -matrix)
            delta = jnp.linalg.solve(accumulation / dt - matrix, value)
            largest = size(delta)
            trial = y + delta
            new = evaluate(trial)
            ok = (largest <= 0.5) & jnp.all(jnp.isfinite(new[0])) & jnp.all(jnp.isfinite(new[1]))
            growth = jnp.where(ok, jnp.clip(0.2 / jnp.maximum(largest, 1e-300), 0.3, 4.0), 0.2)
            accepted = jax.tree_util.tree_map(
                lambda a, b: jnp.where(ok, a, b), (trial, *new), (y, value, matrix, correction)
            )
            return *accepted, jnp.minimum(dt * growth, 1e12), i + 1

        state = (start, *evaluate(start), jnp.asarray(1e-3), jnp.asarray(0))
        y, _, _, correction, _, iterations = jax.lax.while_loop(condition, body, state)
        done = size(correction) <= tol
        return jnp.where(done, y + correction, y), size(correction), iterations

    y, correction, iterations = primal_call(march, (start, theta))
    report = residual_report(correction, tol, iterations=iterations)
    return SolveResult(implicit_solution(balance, y, theta, report.converged), report)


def _reactor_impl(
    feed: Stream,
    system: ReactionSet,
    package: Any,
    volume: Array,
    t_out: Array | None,
    duty: Array | None,
    t_init: Array | None,
    dp: Array,
    *,
    kind: str,
    steps: int,
    integration_rtol: float,
    integration_atol: float,
    tol: float,
    max_iter: int,
) -> ReactionResult:
    p = feed.p - dp
    thermal = duty is not None
    target_t = feed.t if t_out is None else t_out
    heat = jnp.asarray(0.0) if duty is None else duty
    scale = jnp.where(feed.total > 0, feed.total, 1.0)
    hin = feed.total * molar_enthalpy(feed, model=package) + feed.n @ system.formation_enthalpy
    # Every differentiated quantity, including kinetics and package coefficients,
    # travels through theta rather than a custom-derivative closure.
    theta: dict[str, Any] = {
        "package": package,
        "system": system,
        "feed": feed.n,
        "p": p,
        "p_in": feed.p,
        "volume": volume,
        "temperature": target_t,
        "heat": heat,
        "hin": hin,
        "scale": scale,
    }
    r = system.nu.shape[0]

    if kind == "cstr":

        def balance(y: Array, th: Any) -> Array:
            s, pkg = th["system"], th["package"]
            xi = y[:r] * th["scale"]
            t = y[-1] * 100.0 if thermal else th["temperature"]
            inventory = th["feed"] + xi @ s.nu
            valid = jnp.all(inventory >= -1e-12 * th["scale"]) & (t > 0)
            n, t = _above_zero(inventory), jnp.maximum(t, 1.0)
            made = th["volume"] * s.rates(pkg, t, th["p"], n / jnp.sum(n))
            terms = [(made - xi) / th["scale"]]
            if thermal:
                heating = th["hin"] + th["heat"] - _enthalpy(n, t, th["p"], pkg, s)
                terms.append(jnp.atleast_1d(heating / (th["scale"] * 1e4)))
            return jnp.where(valid, jnp.concatenate(terms), jnp.nan)

        start_t = target_t if t_init is None else t_init
        start = jnp.concatenate(
            [jnp.zeros(r), jnp.atleast_1d(start_t / 100) if thermal else jnp.zeros(0)]
        )
        solved = _start_up(balance, start, theta, thermal=thermal, tol=tol, max_iter=max_iter)
        extent = solved.value[:r] * scale
        t = solved.value[-1] * 100 if thermal else target_t
        n = _without_trace(feed.n + extent @ system.nu)
        report = solved.report
    elif kind == "equilibrium":

        def ln_excess(z: Array, t: Array, th: Any) -> Array:
            return th["package"].ln_phi(t, th["p"], z, phase=th["system"].phase) + jnp.log(
                th["p"] / P_REF
            )

        solved_equilibrium = chemical_equilibrium(
            ln_excess,
            lambda t, th: th["system"].ln_equilibrium_constants(t),
            (lambda n, t, th: _enthalpy(n, t, th["p"], th["package"], th["system"]))
            if thermal
            else None,
            system.nu,
            feed.n,
            target_t,
            (hin + heat) / scale if thermal else None,
            {"package": package, "system": system, "p": p},
            t_range=temperature_range(feed.components),
            tol=tol,
            max_iter=max_iter,
        )
        n, extent, t, report = solved_equilibrium
    else:

        def rhs(q: Array, state: Array, th: Any) -> Array:
            s, pkg = th["system"], th["package"]
            xi, t = state[:-1] * th["scale"], state[-1] * 100
            n = th["feed"] + xi @ s.nu
            # A stage may overdraw a component that runs out. Keep the constitutive
            # evaluations finite; the inventory of the solution is checked later.
            safe = _above_zero(n)
            pressure = th["p_in"] + q * (th["p"] - th["p_in"])
            rates = s.rates(pkg, t, pressure, safe / jnp.sum(safe))
            dn = th["volume"] * (rates @ s.nu)
            if thermal:
                hn, ht, hp = jax.grad(_enthalpy, argnums=(0, 1, 2))(safe, t, pressure, pkg, s)
                dt = (th["heat"] - hn @ dn - hp * (th["p"] - th["p_in"])) / ht
            else:
                dt = jnp.asarray(0.0)
            return jnp.concatenate([th["volume"] * rates / th["scale"], jnp.atleast_1d(dt / 100)])

        path = reaction_path(
            rhs,
            jnp.concatenate([jnp.zeros(r), jnp.atleast_1d(target_t / 100)]),
            theta,
            steps=steps,
            rtol=integration_rtol,
            atol=integration_atol,
        )
        integration_error = path.error
        margin = integration_atol + integration_rtol
        extents = jax.vmap(lambda xi: _within_inventory(xi, feed.n, system.nu, margin * scale))(
            path.states[:, :-1] * scale
        )
        coordinate = path.coordinate * volume
        ns = _without_trace(feed.n + extents @ system.nu)
        ts = path.states[:, -1] * 100
        ps = feed.p + path.coordinate * (p - feed.p)
        if thermal:
            # The first law is an invariant of the path that a Runge-Kutta step keeps
            # only to its own accuracy. Restore it, by no more than that accuracy.
            def on_first_law(ni: Array, ti: Array, pi: Array, q: Array) -> Array:
                value, slope = jax.value_and_grad(_enthalpy, argnums=1)(ni, ti, pi, package, system)
                drift = (value - hin - q * heat) / slope
                return ti - jnp.where(jnp.abs(drift) <= margin * jnp.maximum(ti, 100.0), drift, 0.0)

            ts = jax.vmap(on_first_law)(clamp(ns, 0.0), ts, ps, path.coordinate)
        extent, n, t = extents[-1], ns[-1], ts[-1]
        heat = heat if thermal else _enthalpy(n, t, p, package, system) - hin
        rates = jax.vmap(lambda ni, ti, pi: system.rates(package, ti, pi, ni / jnp.sum(ni)))(
            ns, ts, ps
        )
        report = residual_report(
            jnp.atleast_1d(jnp.where(integration_error <= 1.0, 0.0, integration_error)),
            iterations=2 * steps,
            failure=SolveStatus.MAX_ITERATIONS,
        )
    if kind != "pfr":
        heat = heat if thermal else _enthalpy(n, t, p, package, system) - hin
        coordinate = jnp.array([0.0, volume if kind == "cstr" else 1.0])
        ns, ts, ps = jnp.stack([feed.n, n]), jnp.stack([feed.t, t]), jnp.stack([feed.p, p])
        integration_error = jnp.asarray(0.0)
        rates = (
            jnp.stack(
                [
                    system.rates(package, feed.t, feed.p, feed.z),
                    system.rates(package, t, p, n / jnp.sum(n)),
                ]
            )
            if system.rate_laws
            else jnp.zeros((2, 0))
        )
    valid = jnp.isfinite(volume) & (volume > 0) & jnp.isfinite(dp) & (dp >= 0)
    report = report._replace(status=jnp.where(valid, report.status, SolveStatus.INVALID_INPUT))
    return _complete(
        feed,
        package,
        system,
        n,
        t,
        p,
        extent,
        heat,
        report,
        coordinate,
        ns,
        ts,
        ps,
        rates,
        _enthalpy(n, t, p, package, system) - hin - heat,
        jnp.abs(hin) + jnp.abs(heat),
        integration_error,
        (volume, t_out, duty, dp),
    )


_reactor_kernel = compile_kernel(
    _reactor_impl,
    static_argnames=("kind", "steps", "integration_rtol", "integration_atol", "tol", "max_iter"),
)


def _check_mesh(steps: int, rtol: float, atol: float) -> None:
    if not isinstance(steps, int) or isinstance(steps, bool) or steps < 1 or steps > 4096:
        raise ValueError("steps must be an integer in [1, 4096]")
    if any(not math.isfinite(v) or v <= 0 for v in (rtol, atol)):
        raise ValueError("integration tolerances must be finite and positive")


def reaction_reactor(
    feed: Stream,
    system: ReactionSet,
    *,
    kind: str = "equilibrium",
    model: Model = None,
    volume: float | Array = 1.0,
    t_out: float | Array | None = None,
    duty: float | Array | None = None,
    t_init: float | Array | None = None,
    dp: float | Array = 0.0,
    steps: int = 64,
    integration_rtol: float = 1e-5,
    integration_atol: float = 1e-8,
    tol: float = 1e-10,
    max_iter: int = 500,
    check: bool = True,
) -> ReactionResult:
    """Solve a homogeneous equilibrium reactor, CSTR, or PFR with a common package.

    Args:
        feed: Inlet material and phase state.
        system: Validated reactions, kinetic laws, phase, and rate basis.
        kind: ``equilibrium``, ``cstr``, or ``pfr``.
        model: Property package, or a method name such as ``"nrtl"``; defaults to
            Peng-Robinson.
        volume: Reacting-phase volume (m^3), required positive for kinetic units.
        t_out: Isothermal temperature (K). Omission retains inlet T if duty is omitted.
        duty: Specified heat input (W); zero selects adiabatic operation.
            Mutually exclusive with t_out. PFR heat is distributed uniformly.
        t_init: Temperature a CSTR with a specified duty starts up from (K);
            defaults to the feed's. It selects among multiple steady states.
        dp: Nonnegative pressure loss (Pa); PFR pressure decreases linearly.
        steps: Coarse PFR mesh size; the returned solution has 2*steps intervals,
            packed where the profile changes quickly.
        integration_rtol: Relative step-doubling and energy error scale.
        integration_atol: Absolute step-doubling scale in normalized coordinates.
        tol: Scaled nonlinear residual tolerance.
        max_iter: Iteration cap of an equilibrium reactor or CSTR.
        check: Raise on a rejected concrete result; traced callers inspect report.

    Returns:
        A ReactionResult retaining failed primals and nonfinite failed derivatives.
        PFRs compare coarse/refined extents and temperatures, independently audit
        energy, and reject an inventory that's negative beyond the integration error.
    """
    if kind not in ("equilibrium", "cstr", "pfr"):
        raise ValueError("kind must be equilibrium, cstr, or pfr")
    if t_out is not None and duty is not None:
        raise ValueError("specify t_out or duty, not both")
    if check:
        limits.require_state("reactor", feed.components, t=t_out)
    if t_init is not None and (kind != "cstr" or duty is None):
        raise ValueError("t_init is the starting temperature of a cstr with a specified duty")
    system = as_reaction_set(system, feed.components)
    if kind != "equilibrium" and not system.rate_laws:
        raise ValueError("kinetic reactors require rate laws")
    _check_mesh(steps, integration_rtol, integration_atol)
    limits.require(jnp.asarray(dp) >= 0.0, "reactor: the pressure drop can't be negative")
    if kind != "equilibrium":
        limits.require(jnp.asarray(volume) > 0.0, "reactor: the volume must be positive")
    package = resolve_package(feed.components, model)
    system.check_package(package)
    result = _reactor_kernel(
        feed,
        system,
        package,
        jnp.asarray(volume, dtype=float),
        None if t_out is None else jnp.asarray(t_out, dtype=float),
        None if duty is None else jnp.asarray(duty, dtype=float),
        None if t_init is None else jnp.asarray(t_init, dtype=float),
        jnp.asarray(dp, dtype=float),
        kind=kind,
        steps=steps,
        integration_rtol=float(integration_rtol),
        integration_atol=float(integration_atol),
        tol=float(tol),
        max_iter=int(max_iter),
    )
    if check:
        result.check()
    return result


def _volume(n: Array, t: Array, p: Array, package: Any, system: ReactionSet) -> Array:
    total = jnp.sum(n)
    return total * package.volume(t, p, n / total, phase=system.phase)


def _fill_pressure(
    n: Array, t: Array, volume: Array, package: Any, system: ReactionSet
) -> SolveResult:
    """Pressure at which the charge fills a rigid vessel as a vapor."""
    theta = (n, t, volume, package, system)

    def residual(u: Array, th: Any) -> Array:
        n, t, volume, package, system = th
        ideal = jnp.sum(n) * R * t / volume
        filled = _volume(n, t, ideal * jnp.exp(u[0]), package, system)
        return jnp.atleast_1d(jnp.log(filled / volume))

    solved = newton_system_with_info(residual, theta, jnp.zeros(1), 1e-12, 60, stall_tol=1e-10)
    return SolveResult(jnp.sum(n) * R * t / volume * jnp.exp(solved.value[0]), solved.report)


def _batch_impl(
    charge: Stream,
    system: ReactionSet,
    package: Any,
    time: Array,
    volume: Array | None,
    t_out: Array | None,
    duty: Array | None,
    *,
    steps: int,
    integration_rtol: float,
    integration_atol: float,
) -> ReactionResult:
    rigid, thermal = volume is not None, duty is not None
    t0 = charge.t if t_out is None else t_out
    power = jnp.asarray(0.0) if duty is None else duty
    scale = jnp.where(charge.total > 0, charge.total, 1.0)
    fill = None if volume is None else _fill_pressure(charge.n, t0, volume, package, system)
    p0 = charge.p if fill is None else fill.value
    space = jnp.asarray(0.0) if volume is None else volume
    theta = {
        "package": package,
        "system": system,
        "charge": charge.n,
        "p": p0,
        "time": time,
        "volume": space,
        "power": power,
        "scale": scale,
    }
    r = system.nu.shape[0]

    def rhs(q: Array, state: Array, th: Any) -> Array:
        del q
        s, pkg = th["system"], th["package"]
        n = _above_zero(th["charge"] + state[:r] * th["scale"] @ s.nu)
        t, p = state[r] * 100, state[r + 1] * th["p"]
        size = th["volume"] if rigid else _volume(n, t, p, pkg, s)
        rates = s.rates(pkg, t, p, n / jnp.sum(n))
        dn = th["time"] * size * (rates @ s.nu)
        heat = th["time"] * th["power"]
        dt = dp = jnp.asarray(0.0)
        if thermal:
            hn, ht, hp = jax.grad(_enthalpy, argnums=(0, 1, 2))(n, t, p, pkg, s)
        if rigid:
            vn, vt, vp = jax.grad(_volume, argnums=(0, 1, 2))(n, t, p, pkg, s)
            if thermal:
                # dU = dH - V dP = dQ at a constant volume.
                slope = ht - (hp - size) * vt / vp
                dt = (heat - hn @ dn + (hp - size) * (vn @ dn) / vp) / slope
            dp = -(vn @ dn + vt * dt) / vp
        elif thermal:
            dt = (heat - hn @ dn) / ht
        return jnp.concatenate(
            [th["time"] * size * rates / th["scale"], jnp.stack([dt / 100, dp / th["p"]])]
        )

    path = reaction_path(
        rhs,
        jnp.concatenate([jnp.zeros(r), jnp.stack([t0 / 100, jnp.asarray(1.0)])]),
        theta,
        steps=steps,
        rtol=integration_rtol,
        atol=integration_atol,
    )
    margin = integration_atol + integration_rtol
    extents = jax.vmap(lambda xi: _within_inventory(xi, charge.n, system.nu, margin * scale))(
        path.states[:, :r] * scale
    )
    ns = _without_trace(charge.n + extents @ system.nu)
    ts, ps = path.states[:, r] * 100, path.states[:, r + 1] * p0

    def energy(n: Array, t: Array, p: Array) -> Array:
        value = _enthalpy(n, t, p, package, system)
        return value - p * space if rigid else value

    start = energy(charge.n, t0, p0)

    def restore(ni: Array, ti: Array, pi: Array, q: Array) -> tuple[Array, Array]:
        # Restore the invariants that a step keeps only to its own accuracy.
        def drift(u: Array) -> Array:
            t, p = u[0] * 100, u[1] * p0
            held = energy(ni, t, p) - start - q * time * power if thermal else t - ti
            fit = _volume(ni, t, p, package, system) / space - 1 if rigid else p / p0 - 1
            return jnp.stack([held, fit])

        u = jnp.stack([ti / 100, pi / p0])
        change = jnp.linalg.solve(jax.jacfwd(drift)(u), drift(u))
        small = jnp.all(jnp.abs(change) <= margin * jnp.maximum(jnp.abs(u), 1.0))
        u = u - jnp.where(small, change, 0.0)
        return u[0] * 100, u[1] * p0

    ts, ps = jax.vmap(restore)(clamp(ns, 0.0), ts, ps, path.coordinate)
    extent, n, t, p = extents[-1], ns[-1], ts[-1], ps[-1]
    if thermal:
        heat = time * power
    else:
        # Heating the charge to the reaction temperature counts too.
        cold = p0
        if volume is not None and t_out is not None:
            cold = _fill_pressure(charge.n, charge.t, volume, package, system).value
        heat = energy(n, t, p) - energy(charge.n, charge.t, cold)
    rates = jax.vmap(lambda ni, ti, pi: system.rates(package, ti, pi, ni / jnp.sum(ni)))(ns, ts, ps)
    report = residual_report(
        jnp.atleast_1d(jnp.where(path.error <= 1.0, 0.0, path.error)),
        iterations=2 * steps,
        failure=SolveStatus.MAX_ITERATIONS,
    )
    if fill is not None:
        status = jnp.where(fill.report.converged, report.status, fill.report.status)
        report = report._replace(status=status)
    valid = jnp.isfinite(time) & (time >= 0)
    if volume is not None:
        valid &= jnp.isfinite(volume) & (volume > 0)
    report = report._replace(status=jnp.where(valid, report.status, SolveStatus.INVALID_INPUT))
    return _complete(
        charge,
        package,
        system,
        n,
        t,
        p,
        extent,
        heat,
        report,
        path.coordinate * time,
        ns,
        ts,
        ps,
        rates,
        energy(n, t, p) - start - heat if thermal else jnp.asarray(0.0),
        jnp.abs(start) + jnp.abs(heat),
        path.error,
        (time, volume, t_out, duty),
        known_phase=not rigid,
    )


_batch_kernel = compile_kernel(
    _batch_impl, static_argnames=("steps", "integration_rtol", "integration_atol")
)


def batch_reaction(
    charge: Stream,
    system: ReactionSet,
    time: float | Array,
    *,
    model: Model = None,
    volume: float | Array | None = None,
    t_out: float | Array | None = None,
    duty: float | Array | None = None,
    steps: int = 64,
    integration_rtol: float = 1e-5,
    integration_atol: float = 1e-8,
    check: bool = True,
) -> ReactionResult:
    """Integrate a closed homogeneous batch over time.

    The arguments are those of `fugacio.sim.reactors.batch_reactor`. The result
    counts mol where a flow reactor counts mol/s: its ``outlet`` holds the final
    contents, ``duty`` is the total heat added (J), and ``coordinate`` is the time
    (s).

    Args:
        charge: Contents at the start (mol), as a stream.
        system: The reactions and their rate laws.
        time: Duration (s).
        model: Property package. ``None`` means Peng-Robinson over the stream's components.
        volume: Volume of a rigid vessel (m^3). ``None`` keeps the pressure constant.
        t_out: Constant temperature (K).
        duty: Total heat added (J).
        steps: Number of points to record.
        integration_rtol: Relative tolerance of the integration.
        integration_atol: Absolute tolerance of the integration.
        check: Whether to raise if an eager solve fails.

    Returns:
        The final contents, the heat (J), and the path.
    """
    if t_out is not None and duty is not None:
        raise ValueError("specify t_out or duty, not both")
    if check:
        limits.require_state("reactor", charge.components, t=t_out)
    system = as_reaction_set(system, charge.components)
    if not system.rate_laws:
        raise ValueError("kinetic reactors require rate laws")
    if volume is not None and system.phase != "vapor":
        raise ValueError("a rigid vessel holds a vapor; omit volume for a liquid batch")
    _check_mesh(steps, integration_rtol, integration_atol)
    package = resolve_package(charge.components, model)
    system.check_package(package)
    result = _batch_kernel(
        charge,
        system,
        package,
        jnp.asarray(time, dtype=float),
        None if volume is None else jnp.asarray(volume, dtype=float),
        None if t_out is None else jnp.asarray(t_out, dtype=float),
        None if duty is None else jnp.asarray(duty, dtype=float),
        steps=steps,
        integration_rtol=float(integration_rtol),
        integration_atol=float(integration_atol),
    )
    if check:
        hint = _unresolved(result.report, result.integration_error, result.coordinate)
        require_reaction(result.report, "batch reactor" + hint, charge.components)
    return result
