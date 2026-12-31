"""Process acceptance using the thermodynamic package's physical criteria.

Audit stream phase inventories and unit/plant boundaries after solving. This
keeps stability searches out of recycle iterations while ensuring accepted
process results carry equilibrium, material, energy, and applicability evidence.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from typing import Any, NamedTuple

import jax
import jax.numpy as jnp
from jax import Array, lax

from fugacio.sim.properties import _composition, enthalpy_flow, resolve_package
from fugacio.sim.stream import Stream, flow_floor
from fugacio.sim.units import _run
from fugacio.thermo._kernel import compile_kernel
from fugacio.thermo.acceptance import (
    DEFAULT_POLICY,
    AcceptancePolicy,
    PhysicalAcceptanceWarning,
    PhysicalReport,
    assess_flash,
    require_accepted,
)
from fugacio.thermo.diagnostics import SolveReport, require_converged, residual_report
from fugacio.thermo.equilibrium import FlashResult
from fugacio.thermo.implicit import gate_derivative
from fugacio.thermo.package import PropertyPackage
from fugacio.thermo.provenance import PackageEvidence

#: Molar share of a stream below which a second phase is roundoff.
_TRACE_PHASE = 1e-9


def _audit_impl(
    stream: Stream, pkg: PropertyPackage, *, policy: AcceptancePolicy
) -> PhysicalReport:
    return _audited_split(stream, pkg, policy)[0]


def _audited_split(
    stream: Stream, pkg: PropertyPackage, policy: AcceptancePolicy
) -> tuple[PhysicalReport, Array]:
    """Audit a stream, and return the component flows of its vapor (mol/s) as well."""
    z = _composition(stream.n)

    def preserved(_: None) -> tuple[FlashResult, SolveReport]:
        vapor_n = jnp.asarray(stream.vapor_n)
        beta = jnp.sum(vapor_n) / jnp.maximum(stream.total, 1e-300)
        x, y = _composition(stream.n - vapor_n), _composition(vapor_n)
        # What roundoff leaves of a phase has no composition to check.
        beta = jnp.where(beta < _TRACE_PHASE, 0.0, jnp.where(1 - beta < _TRACE_PHASE, 1.0, beta))
        state = FlashResult(beta, x, y, y / jnp.maximum(x, 1e-300))
        return state, residual_report(jnp.zeros(1))

    def unspecified(_: None) -> tuple[FlashResult, SolveReport]:
        solved = pkg.flash_pt_with_info(stream.t, stream.p, z)
        return solved.value, solved.report

    known = stream.phase_known
    state, solve = lax.cond(known, preserved, unspecified, None)
    report = assess_flash(pkg, stream.t, stream.p, z, state, numerical=solve, policy=policy)
    # No solve stands behind a preserved inventory, so its own errors grade it.
    errors = jnp.array([report.material_error, report.phase_error, report.equilibrium_error])
    graded = residual_report(errors, policy.equilibrium_tolerance)
    numerical = jax.tree.map(
        lambda own, solved: jnp.where(known, own, solved), graded, report.numerical
    )
    valid = stream.report.converged & (stream.total > 0)
    report = report._replace(
        numerical=numerical,
        input_valid=report.input_valid & valid,
        accepted=report.accepted & valid & numerical.converged,
    )
    vapor_n = jnp.where(known, jnp.asarray(stream.vapor_n), state.beta * stream.total * state.y)
    return lax.stop_gradient(report), vapor_n


_audit_kernel = compile_kernel(_audit_impl, static_argnames=("policy",))


def audit_stream(
    stream: Stream, model: PropertyPackage, *, policy: AcceptancePolicy = DEFAULT_POLICY
) -> PhysicalReport:
    """Verify a stream's preserved phase inventory, or resolve an unspecified PT state.

    Empty streams have no meaningful equilibrium composition and are rejected by
    this physical audit. Their structural Stream.report remains available.

    Args:
        stream: The stream.
        model: Property package.
        policy: Tolerances, and which checks to make.

    Returns:
        The outcome of every check.
    """
    pkg = resolve_package(stream.components, model)
    return _run(_audit_kernel, _audit_impl, pkg, stream, policy=policy)


def audit_balance(
    inputs: tuple[Stream, ...],
    outputs: tuple[Stream, ...],
    model: PropertyPackage,
    *,
    heat: Array | float = 0.0,
    work: Array | float = 0.0,
    component_generation: Array | None = None,
    tolerance: float = 1e-7,
) -> SolveReport:
    """Check component and enthalpy flow closure at an explicit process boundary.

    Heat and shaft work are positive into the fluid (watts). Reactions must supply net
    component generation in mol/s. A package from `package_for` leaves out the
    enthalpies of formation, so with reactions, also subtract
    ``sum(h_formation * component_generation)`` from ``heat``. All streams must share
    package component order.

    Args:
        inputs: Streams into the boundary.
        outputs: Streams out of it.
        model: Property package.
        heat: Heat into the fluid (W).
        work: Shaft work into the fluid (W).
        component_generation: Net generation of each component by reactions (mol/s).
        tolerance: Largest scaled error that's accepted.

    Returns:
        A report whose residual is the largest scaled error.
    """
    if not inputs or not outputs:
        raise ValueError("balance requires input and output streams")
    for stream in (*inputs, *outputs):
        resolve_package(stream.components, model)
    inlet = sum((s.n for s in inputs), jnp.zeros_like(inputs[0].n))
    outlet = sum((s.n for s in outputs), jnp.zeros_like(inputs[0].n))
    generated = jnp.zeros_like(inlet) if component_generation is None else component_generation
    h_in = sum(enthalpy_flow(s, model=model) for s in inputs)
    h_out = sum(enthalpy_flow(s, model=model) for s in outputs)
    total = jnp.sum(jnp.abs(inlet))
    material_scale = jnp.where(total > 0.0, total, 1.0)
    least = 1e4 * flow_floor(total)
    energy_scale = jnp.maximum(jnp.abs(h_in) + jnp.abs(heat) + jnp.abs(work), least)
    errors = jnp.concatenate(
        (
            (outlet - inlet - generated) / material_scale,
            jnp.atleast_1d((h_out - h_in - heat - work) / energy_scale),
        )
    )
    return residual_report(errors, tolerance)


class CheckedUnit(NamedTuple):
    """Unit result, endpoint thermodynamic evidence, and an independent balance."""

    value: Any
    states: tuple[PhysicalReport, ...]
    balance: SolveReport

    @property
    def accepted(self) -> Array:
        """Whether all endpoint states and the process boundary passed."""
        return self.balance.converged & jnp.all(jnp.array([r.accepted for r in self.states]))

    def check(self) -> None:
        """Raise at a host boundary before a failed result is used downstream."""
        require_converged(self.balance, "unit component/energy balance")
        for i, report in enumerate(self.states):
            require_accepted(report, f"unit endpoint {i}")

    def to_dict(self) -> dict[str, Any]:
        """Serialize acceptance evidence independently of the unit's output type."""
        return {
            "accepted": bool(self.accepted),
            "balance": self.balance.to_dict(),
            "states": [r.to_dict() for r in self.states],
        }


def _checked_unit(
    value: Any,
    inputs: tuple[Stream, ...],
    outputs: tuple[Stream, ...],
    model: PropertyPackage,
    heat: Array | float,
    policy: AcceptancePolicy,
) -> CheckedUnit:
    states = tuple(audit_stream(s, model, policy=policy) for s in (*inputs, *outputs))
    balance = audit_balance(inputs, outputs, model, heat=heat)
    accepted = balance.converged & jnp.all(jnp.array([r.accepted for r in states]))
    guarded = jax.tree.map(lambda v: gate_derivative(v, accepted, (inputs, model)), value)
    return CheckedUnit(guarded, states, balance)


def heater_checked(
    feed: Stream,
    *,
    model: PropertyPackage,
    policy: AcceptancePolicy = DEFAULT_POLICY,
    **options: Any,
) -> CheckedUnit:
    """Run a heater, then verify both states and its component/energy balance.

    Args:
        feed: Inlet stream.
        model: Property package.
        policy: Tolerances, and which checks to make.
        **options: Other arguments of the unit.

    Returns:
        The unit's result, with the evidence for each check.
    """
    from fugacio.sim.units import heater

    options.setdefault("allow_extrapolation", policy.allow_extrapolation)

    result = heater(feed, model=model, **options)
    return _checked_unit(result, (feed,), (result.outlet,), model, result.duty, policy)


def valve_checked(
    feed: Stream,
    p_out: Array | float,
    *,
    model: PropertyPackage,
    policy: AcceptancePolicy = DEFAULT_POLICY,
    **options: Any,
) -> CheckedUnit:
    """Run an isenthalpic valve with independent endpoint and balance checks.

    Args:
        feed: Inlet stream.
        p_out: Outlet pressure (Pa).
        model: Property package.
        policy: Tolerances, and which checks to make.
        **options: Other arguments of the unit.

    Returns:
        The unit's result, with the evidence for each check.
    """
    from fugacio.sim.units import valve

    options.setdefault("allow_extrapolation", policy.allow_extrapolation)

    result = valve(feed, p_out, model=model, **options)
    return _checked_unit(result, (feed,), (result,), model, 0.0, policy)


def flash_drum_checked(
    feed: Stream,
    t: Array | float,
    p: Array | float,
    *,
    model: PropertyPackage,
    policy: AcceptancePolicy = DEFAULT_POLICY,
) -> CheckedUnit:
    """Run a flash drum, then verify both outlet states and its balance.

    Every outlet is audited for equilibrium, stability (including a second
    liquid), and applicability. Call ``.check()`` on the result to raise a
    `fugacio.thermo.acceptance.PhysicalAcceptanceError` naming the failed
    criterion; the returned values have nonfinite derivatives when rejected.

    Args:
        feed: Inlet stream.
        t: Drum temperature (K).
        p: Drum pressure (Pa).
        model: Property package.
        policy: Tolerances, and which checks to make.

    Returns:
        The unit's result, with the evidence for each check.
    """
    from fugacio.sim.units import flash_drum_with_info

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", PhysicalAcceptanceWarning)
        result = flash_drum_with_info(feed, t, p, model=model)
    require_converged(result.report, "flash drum", ("PT flash",))
    return _checked_unit(result, (feed,), result.outlets, model, result.duty, policy)


@dataclass(frozen=True)
class BalanceBoundary:
    """Named process boundary with its heat and shaft work into the fluid.

    The boundary's heat and work are the explicit ``heat`` and ``work`` plus the
    heat and work a solved `fugacio.sim.Flowsheet` retained for each unit named
    in ``units``.
    """

    inputs: tuple[str, ...]
    outputs: tuple[str, ...]
    heat: float = 0.0
    work: float = 0.0
    units: tuple[str, ...] = ()


def audit_flowsheet(
    result: Any,
    model: PropertyPackage,
    *,
    boundaries: dict[str, BalanceBoundary],
    policy: AcceptancePolicy = DEFAULT_POLICY,
) -> dict[str, Any]:
    """Audit a solved flowsheet's streams and explicitly declared process boundaries.

    ``result`` is a `fugacio.sim.flowsheet.FlowsheetResult` (from
    ``Flowsheet.solve_with_info``) or an equation-oriented solution. Boundary
    heat and work come from the solved units a boundary names (retained by the
    flowsheet result) plus its explicit values: a list of endpoints alone can't
    establish energy conservation. Numerical failures are retained, and no
    missing boundary is advertised as checked.

    Args:
        result: The solved flowsheet.
        model: Property package.
        boundaries: Process boundaries to check, by name.
        policy: Tolerances, and which checks to make.

    Returns:
        The outcome for each stream and boundary, as plain data.

    Raises:
        ValueError: With no boundaries, or for a boundary naming a unit whose
            heat and work the result didn't retain.
    """
    if not boundaries:
        raise ValueError("flowsheet acceptance requires explicit balance boundaries")
    records = getattr(result, "units", None) or {}
    missing = sorted({u for b in boundaries.values() for u in b.units if u not in records})
    if missing:
        raise ValueError(
            f"the result retains no heat or work for unit(s) {', '.join(missing)}; "
            "solve with Flowsheet.solve_with_info"
        )
    states = {name: audit_stream(s, model, policy=policy) for name, s in result.streams.items()}
    balances = {
        name: audit_balance(
            tuple(result.streams[k] for k in b.inputs),
            tuple(result.streams[k] for k in b.outputs),
            model,
            heat=b.heat + sum(float(records[u].heat) for u in b.units),
            work=b.work + sum(float(records[u].work) for u in b.units),
        )
        for name, b in boundaries.items()
    }
    reports = getattr(result, "reports", None) or {"solve": result.report}
    return {
        "accepted": bool(result.converged)
        and all(bool(r.accepted) for r in states.values())
        and all(bool(r.converged) for r in balances.values()),
        "numerical": {k: r.to_dict() for k, r in reports.items()},
        "streams": {k: r.to_dict() for k, r in states.items()},
        "boundaries": {k: r.to_dict() for k, r in balances.items()},
        "parameter_evidence": getattr(model, "evidence", PackageEvidence()).to_dict(),
    }
