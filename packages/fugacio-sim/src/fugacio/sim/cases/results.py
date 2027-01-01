"""Independent process acceptance and portable run artifacts."""

from __future__ import annotations

import math
import platform
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from fugacio.sim import unit_limits as limits
from fugacio.sim.acceptance import _audited_split
from fugacio.sim.cases.expressions import output_derived
from fugacio.sim.cases.jsonio import canonical_json, digest, loads, read_json, write_json
from fugacio.sim.cases.quantities import display_value
from fugacio.sim.cases.schema import resolve_value
from fugacio.sim.economics import COST_COVERAGE
from fugacio.sim.heat_exchanger import closest_approach, crossing
from fugacio.sim.properties import _split_property
from fugacio.sim.stream import Stream, flow_floor
from fugacio.thermo._kernel import compile_kernel
from fugacio.thermo.acceptance import AcceptancePolicy


def json_value(value: Any) -> Any:
    """Detach arrays into strict JSON; unavailable nonfinite diagnostics become null.

    Args:
        value: The value to convert.

    Returns:
        The plain data.
    """
    if isinstance(value, dict):
        return {k: json_value(v) for k, v in value.items()}
    if isinstance(value, tuple | list):
        return [json_value(v) for v in value]
    if hasattr(value, "tolist"):
        return json_value(value.tolist())
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


#: Case unit kinds with no pressure-raising work specification.
_NO_SHAFT_WORK = frozenset(
    {
        "valve",
        "flash",
        "mixer",
        "component_separator",
        "reactive_flash",
        "equilibrium_reactor",
        "cstr",
        "pfr",
        "stoichiometric_reactor",
    }
)


def sealed(kind: str, payload: dict[str, Any]) -> dict[str, Any]:
    """Create a content-addressed envelope with no timestamp-dependent identity.

    Args:
        kind: Kind of artifact.
        payload: Its contents.

    Returns:
        The envelope.
    """
    body = json_value({"schema_version": 1, "kind": kind, **payload})
    return {**body, "artifact_id": digest(body)}


def verify_artifact(value: Any, kind: str | None = None) -> dict[str, Any]:
    """Verify a strict JSON envelope's content integrity, not its external authenticity.

    Args:
        value: The envelope.
        kind: Kind that it must have, if it matters.

    Returns:
        The contents.
    """
    data = loads(canonical_json(value))
    if not isinstance(data, dict) or data.get("schema_version") != 1 or "artifact_id" not in data:
        raise ValueError("unsupported artifact envelope")
    identity = data.pop("artifact_id")
    if identity != digest(data) or (kind is not None and data.get("kind") != kind):
        raise ValueError("artifact content hash or kind mismatch")
    return {**data, "artifact_id": identity}


@dataclass(frozen=True)
class CaseRun:
    """Immutable audited result with its exact input case and numerical environment.

    The hash detects accidental alteration. It isn't a signature or a guarantee
    that an arbitrary external author actually ran the recorded calculation.
    """

    _json: str

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> CaseRun:
        """Verify an artifact before making it available to reporting clients."""
        d = verify_artifact(value, "run")
        from fugacio.sim.cases.schema import ProcessCase

        case = ProcessCase.from_dict(d["case"])
        if case.case_id != d["case_id"]:
            raise ValueError("run case identity mismatch")
        required = {
            "accepted",
            "parameters",
            "requested_parameters_si",
            "solver",
            "policy",
            "environment",
            "metrics",
            "streams",
            "units",
            "checks",
            "qualification",
            "parameter_evidence",
        }
        if not required <= d.keys() or not isinstance(d["accepted"], bool):
            raise ValueError("incomplete run artifact")
        return cls(canonical_json(d))

    @classmethod
    def load(cls, path: str | Path) -> CaseRun:
        """Read a content-verified saved run."""
        return cls.from_dict(read_json(path))

    def to_dict(self) -> dict[str, Any]:
        """Return a detached JSON report."""
        return loads(self._json)

    @property
    def run_id(self) -> str:
        """Identity of the complete result, including numerical and evidence settings."""
        return self.to_dict()["artifact_id"]

    @property
    def accepted(self) -> bool:
        """Whether the recorded numerical, physical, metric, and cost checks passed."""
        return self.to_dict()["accepted"]

    def check(self) -> None:
        """Raise with the failed run attached, preserving its diagnostic evidence."""
        if not self.accepted:
            raise CaseAcceptanceError(self)

    def save(self, path: str | Path) -> None:
        """Atomically save the complete strict-JSON result."""
        write_json(path, self.to_dict())

    def markdown(self) -> str:
        """Render a deterministic engineering report with explicit qualification scope."""
        from fugacio.sim.cases.reports import render_report

        return render_report(self)


class CaseAcceptanceError(RuntimeError):
    """A failed process run; inspect ``run`` for all independently graded criteria."""

    def __init__(self, run: CaseRun) -> None:
        self.run = run
        failed = [
            k
            for k, v in run.to_dict()["checks"].items()
            if isinstance(v, dict) and v.get("accepted") is False
        ]
        super().__init__(f"case run {run.run_id[:12]} failed: {', '.join(failed)}")


@partial(compile_kernel, static_argnames=("policy",))
def _audit(stream: Stream, package: Any, policy: AcceptancePolicy) -> dict[str, Any]:
    """Audit a stream, and give what a run records about its state."""
    report, vapor_n = _audited_split(stream, package, policy)
    return {
        "report": report,
        "stream": stream,
        "structure": stream.report,
        "total": stream.total,
        "z": stream.z,
        "phase_known": stream.phase_known,
        "enthalpy": stream.total * _split_property(stream, vapor_n, package, "enthalpy"),
        "vapor_fraction": jnp.sum(vapor_n) / stream.total,
    }


def _uncovered(name: str, item: dict[str, Any]) -> str:
    """Say how a piece of equipment falls outside its cost correlation."""
    kind = item["kind"]
    in_kilowatts = kind in ("pump", "compressor", "fired_heater")
    size = float(item["size_si"]) / (1000.0 if in_kilowatts else 1.0)
    unit = "kW" if in_kilowatts else "m^3" if kind == "vessel" else "m^2"
    return (
        f"{name} is outside the range of its cost correlation: its size is {size:.4g} {unit}, and "
        f"the correlation covers a {kind.replace('_', ' ')} with {COST_COVERAGE[kind]}"
    )


#: Issue of a unit that comes after a failed one.
NO_INLET = "an inlet stream has no valid state"


_PRESSURE_SETTINGS = ("p_out", "p", "top_p", "bottom_p", "p_top", "p_bottom")


def pressure_limits(
    definition: Any, streams: dict[str, Any], parameters: dict[str, Any]
) -> list[tuple[str, Any]]:
    """How far a unit with a set pressure is from each of its pressure limits.

    An optimizer can't see these limits in the results, because a unit that breaks one has
    no result. It can follow them as constraints.

    Args:
        definition: The compiled unit.
        streams: Every stream of the case.
        parameters: Parameter values in SI units, by name.

    Returns:
        Each rule with the pressure (Pa) that's left, which is negative if the rule is broken.
    """
    settings = definition.settings
    if not any(k in settings for k in _PRESSURE_SETTINGS):
        return []
    p_in = [streams[k].p for k in definition.inlets]
    p_out = streams[definition.outlets[0]].p
    if definition.kind in ("pump", "compressor"):
        return [(limits.NO_PRESSURE_DROP, p_out - p_in[0])]
    if definition.kind == "turbine":
        return [(limits.EXPANSION_ONLY, p_in[0] - p_out)]
    if definition.kind in _NO_SHAFT_WORK:
        return [(limits.NO_PRESSURE_RISE, p - p_out) for p in p_in]
    if definition.kind == "column":
        top, bottom = (
            resolve_value(settings[k if k in settings else "p"], parameters)
            for k in ("p_top", "p_bottom")
        )
        span = max(definition.structure["n_stages"] - 1, 1)
        return [
            (limits.FEED_BELOW_STAGE, p - (top + (bottom - top) * (j - 1) / span))
            for p, j in zip(p_in, definition.structure["feed_stages"], strict=True)
        ] + [(limits.COLUMN_PRESSURE_FALLS, bottom - top)]
    return []


def _limit_issues(
    definition: Any, evaluation: Any, streams: dict[str, Any], package: Any
) -> list[str]:
    """Name each operating limit that a unit breaks.

    A failed unit has no outlet state, so its settings stand in for the outlet pressure:
    they often hold the reason for the failure.
    """
    kind, settings = definition.kind, definition.settings
    p_in = [float(evaluation.streams[k].p) for k in definition.inlets]
    p_out = [float(evaluation.streams[k].p) for k in definition.outlets]
    given = {
        k: float(resolve_value(settings[k], evaluation.parameters))
        for k in ("p_out", "p", "top_p", "bottom_p", "p_top", "p_bottom", "dp")
        if k in settings
    }
    drop = given.pop("dp", 0.0)
    failed = not all(map(math.isfinite, p_out))
    if failed and kind != "column":
        p_out = list(given.values())
    if not all(map(math.isfinite, p_in)):
        return [NO_INLET]
    issues = []
    if min(p_in) <= drop:
        issues.append(limits.PRESSURE_LEFT)
    if kind in ("pump", "compressor") and not all(
        bool(limits.pressure_not_lowered(p_in[0], p)) for p in p_out
    ):
        issues.append(limits.NO_PRESSURE_DROP)
    if kind in _NO_SHAFT_WORK and not all(
        bool(limits.pressure_not_raised(min(p_in), p)) for p in p_out
    ):
        issues.append(limits.NO_PRESSURE_RISE)
    if kind == "column":
        top, bottom = (given[k if k in given else "p"] for k in ("p_top", "p_bottom"))
        profile = jnp.linspace(top, bottom, definition.structure["n_stages"])
        stages = definition.structure["feed_stages"]
        if not all(
            bool(limits.feed_enters(p, profile[j - 1])) for p, j in zip(p_in, stages, strict=True)
        ):
            issues.append(limits.FEED_BELOW_STAGE)
        if bottom < top:
            issues.append(limits.COLUMN_PRESSURE_FALLS)
        fed = sum(float(streams[k]["flow_mol_s"]) for k in definition.inlets)
        for spec in definition.structure["specs"]:
            rate = float(resolve_value(spec["value"], evaluation.parameters))
            if (
                spec["kind"] in ("distillate_rate", "bottoms_rate")
                and "reactions" not in definition.structure
                and rate >= fed
            ):
                name = spec["kind"].replace("_", " ")
                issues.append(f"the {name}, {rate:g} mol/s, must be below the {fed:g} mol/s fed")
    if kind == "turbine" and not all(bool(limits.pressure_not_raised(p_in[0], p)) for p in p_out):
        issues.append(limits.EXPANSION_ONLY)
    inlet = streams[definition.inlets[0]]
    # The pump decides, because it also takes a "vapor" that's as dense as a liquid.
    if kind == "pump" and failed and float(inlet["flow_mol_s"]) > 0:
        share = inlet["vapor_fraction"]
        if share is None or not bool(limits.liquid_inlet(share)):
            issues.append(limits.LIQUID_INLET)
    if kind == "heat_exchanger" and not failed:
        solved = evaluation.units[definition.name]
        closest = closest_approach(
            evaluation.streams[definition.inlets[0]],
            evaluation.streams[definition.inlets[1]],
            solved.outlets,
            solved.quantities["duty"],
            flow=definition.structure["flow"],
            zones=definition.structure["zones"],
            model_hot=package,
            model_cold=package,
        )
        if message := crossing(closest):
            issues.append(message)
    return issues


def build_run(
    runner: Any,
    evaluation: Any,
    requested: dict[str, Any],
    solver: dict[str, Any],
    policy: dict[str, Any],
) -> CaseRun:
    """Audit every unit boundary, the plant boundary, streams, and declared outputs.

    Args:
        runner: Runner of the case.
        evaluation: A solved case.
        requested: Parameter values that the user asked for.
        solver: Options of the solver, for the record.
        policy: Acceptance options, for the record.

    Returns:
        The run.
    """
    from fugacio.sim import __version__ as sim_version
    from fugacio.thermo import __version__ as thermo_version

    reports = jax.device_get(evaluation.reports)
    evaluation = evaluation._replace(
        **{
            k: jax.device_get(getattr(evaluation, k))
            for k in ("units", "parameters", "plant", "equipment", "metrics")
        },
        reports=reports,
    )
    numerical = {k: r.to_dict() for k, r in reports.items()}
    for name, reason in runner.refusals.items():
        numerical[f"unit:{name}"]["issues"] = [reason]
    numerical_ok = all(bool(r.converged) for r in evaluation.reports.values())
    streams, states, enthalpies, flows = {}, {}, {}, {}
    for name, stream in evaluation.streams.items():
        audit = jax.device_get(_audit(stream, runner.package, runner.policy))
        s, structure, known = audit["stream"], audit["structure"], bool(audit["phase_known"])
        structural = bool(structure.converged)
        empty = structural and float(audit["total"]) == 0
        if empty:
            state = {
                "accepted": True,
                "status": "empty",
                "equilibrium_checked": False,
                "scope": "Zero material inventory; no phase composition exists.",
            }
        elif structural:
            state = audit["report"].to_dict()
        else:
            state = {
                "accepted": False,
                "status": "invalid_stream",
                "structural": structure.to_dict(),
            }
        states[name] = state
        flows[name] = s.n
        h = 0.0 if empty else float(audit["enthalpy"]) if structural else math.nan
        enthalpies[name] = h
        streams[name] = {
            "component_flow_mol_s": s.n,
            "flow_mol_s": audit["total"],
            "temperature_k": s.t,
            "pressure_pa": s.p,
            "mole_fractions": audit["z"] if not empty else None,
            "vapor_component_flow_mol_s": s.vapor_n if known else None,
            "enthalpy_flow_w": h,
            "phase_inventory": "preserved" if known else "resolved_by_PT_audit",
            "vapor_fraction": audit["vapor_fraction"] if structural and not empty else None,
        }
    reactive = any(
        u.kind == "stoichiometric_reactor" or "reactions" in u.structure for u in runner.units
    )
    formation = np.zeros(len(runner.case.components))
    atom_matrix = None
    if reactive:
        from fugacio.sim.cases.registry import element_matrix
        from fugacio.thermo.reactions import reaction_arrays

        formation = np.asarray(reaction_arrays(list(runner.case.components))[0])
        _, rows = element_matrix(runner.case.components)
        atom_matrix = np.asarray(rows)

    # Errors count relative to the plant's own size, however small it is.
    floor = float(flow_floor(sum(float(np.sum(flows[f.name])) for f in runner.feeds)))

    def boundary(
        inputs: tuple[str, ...], outputs: tuple[str, ...], heat: Any, work: Any, generation: Any
    ) -> dict[str, Any]:
        n_in = sum((flows[k] for k in inputs), np.zeros_like(formation))
        n_out = sum((flows[k] for k in outputs), np.zeros_like(formation))
        hin = sum(enthalpies[k] for k in inputs) + float(n_in @ formation)
        hout = sum(enthalpies[k] for k in outputs) + float(n_out @ formation)
        flow = max(float(np.sum(np.abs(n_in))), floor)
        material = float(np.max(np.abs(n_out - n_in - generation))) / flow
        energy = abs(hout - hin - float(heat) - float(work)) / max(
            abs(hin) + abs(float(heat)) + abs(float(work)), 1e4 * floor
        )
        atoms = (
            float(np.max(np.abs(atom_matrix @ (n_out - n_in)))) / flow
            if atom_matrix is not None
            else None
        )
        accepted = (
            math.isfinite(material + energy)
            and material <= runner.policy.material_tolerance
            and energy <= runner.policy.energy_relative_tolerance
            and (atoms is None or atoms <= runner.policy.material_tolerance)
        )
        return {
            "accepted": accepted,
            "material_relative_error": material,
            "energy_relative_error": energy,
            "element_relative_error": atoms,
            "component_generation_mol_s": generation,
            "heat_w": heat,
            "work_w": work,
            "energy_reference": "package sensible/residual plus standard formation"
            if reactive
            else "property package datum",
        }

    balances, units = {}, {}
    generation = np.zeros_like(formation)
    for definition in runner.units:
        u = evaluation.units[definition.name]
        made = np.asarray(u.generation)
        generation = generation + made
        balances[definition.name] = boundary(
            definition.inlets, definition.outlets, u.heat, u.work, made
        )
        units[definition.name] = {
            "kind": definition.kind,
            "inlets": definition.inlets,
            "outlets": definition.outlets,
            "quantities_si": u.quantities,
            "profiles_si": u.profiles,
            "heat_w": u.heat,
            "work_w": u.work,
            "heating_w": u.heating,
            "cooling_w": u.cooling,
            "component_generation_mol_s": u.generation,
            "numerical": u.report.to_dict(),
        }
        if definition.kind == "column":
            stages = definition.structure["n_stages"]
            width = 2 * len(runner.case.components) + 1
            border = int(definition.structure["condenser"] is not None) + int(
                definition.structure["reboiler"] is not None
            )
            block = runner.options.column_solver == "block"
            units[definition.name]["linear_system"] = {
                "solver": runner.options.column_solver,
                "unknowns": stages * width + border,
                "stage_block_size": width,
                "border_size": border,
                "forward_directions": min(stages, 3) * width + border
                if block
                else stages * width + border,
                "border_reverse_directions": border if block else 0,
            }
        if definition.kind in ("flash", "component_separator") or (
            definition.kind == "mixer" and "t" in definition.settings
        ):
            units[definition.name]["assumption"] = (
                "Required external heat is inferred from the specified outlet "
                "states; this is not a predicted equipment duty capacity."
            )
    balances["plant"] = boundary(
        tuple(f.name for f in runner.feeds),
        runner.products,
        evaluation.plant["heat"],
        evaluation.plant["work"],
        generation,
    )
    metrics = {
        k: {
            "value_si": v,
            "value": display_value(v, runner.document["metrics"][k]["unit"]),
            "unit": runner.document["metrics"][k]["unit"],
            "finite": bool(np.isfinite(v)),
            "source": "process_expression"
            if output_derived(runner.document["metrics"][k]["expression"], runner.document)
            else "declared_input",
        }
        for k, v in evaluation.metrics.items()
    }
    parameters = {
        k: {
            "value_si": v,
            "value": display_value(v, runner.parameters[k].unit),
            "unit": runner.parameters[k].unit,
            "manipulated": k in runner.manipulated,
        }
        for k, v in evaluation.parameters.items()
    }
    try:
        runner.validate_values(evaluation.parameters)
        operating: dict[str, Any] = {"accepted": True}
    except ValueError as exc:
        operating = {"accepted": False, "error": str(exc)}
    specs = {}
    for s in runner.document["specifications"]:
        from fugacio.sim.cases.quantities import TEMPERATURE, quantity, unit_for

        dim = unit_for(runner.document["metrics"][s["metric"]]["unit"]).dimension
        target = quantity(
            s["target"],
            dim,
            "target",
            difference=runner.document["metrics"][s["metric"]]["unit"].startswith("delta_"),
        )
        tolerance = quantity(s["tolerance"], dim, "tolerance", difference=dim == TEMPERATURE)
        error = abs(float(evaluation.metrics[s["metric"]]) - target)
        specs[s["name"]] = {
            "accepted": math.isfinite(error) and error <= tolerance,
            "error_si": error,
            "target_si": target,
            "tolerance_si": tolerance,
        }
    unit_limits: dict[str, Any] = {}
    for definition in runner.units:
        issues = _limit_issues(definition, evaluation, streams, runner.package)
        unit_limits[definition.name] = {"accepted": not issues, "issues": issues}
    checks: dict[str, Any] = {
        "numerical": {
            "accepted": numerical_ok,
            "reports": numerical,
            "process_graph": runner._graph_diagnostics(),
        },
        "physical": {
            "accepted": all(s["accepted"] for s in states.values())
            and all(b["accepted"] for b in balances.values()),
            "streams": states,
            "boundaries": balances,
            "scope": (
                "Stream phase states and unit/plant component, element "
                "(reactive), and energy balances; finite-start stability search, "
                "no global proof."
            ),
        },
        "operating_bounds": operating,
        "unit_operating_limits": {
            "accepted": all(v["accepted"] for v in unit_limits.values()),
            "units": unit_limits,
        },
        "specifications": {
            "accepted": all(s["accepted"] for s in specs.values()),
            "results": specs,
        },
        "metrics": {
            "accepted": all(m["finite"] for m in metrics.values()),
            "issues": [f"{k} has no finite value" for k, m in metrics.items() if not m["finite"]],
        },
        "economics": {
            "accepted": bool(evaluation.plant.get("cost_valid", True)),
            "issues": [
                _uncovered(name, item)
                for name, item in evaluation.equipment.items()
                if not bool(item["in_range"])
            ],
            "evaluated": "economics" in runner.document,
            "scope": (
                "Screening correlations and explicitly supplied prices; no vendor "
                "quote or guaranteed market accuracy."
            ),
        },
    }
    payload = sealed(
        "run",
        {
            "case": runner.document,
            "case_id": runner.case.case_id,
            "accepted": all(c["accepted"] for c in checks.values()),
            "requested_parameters_si": requested,
            "parameters": parameters,
            "solver": solver,
            "policy": policy,
            "environment": {
                "fugacio_sim": sim_version,
                "fugacio_thermo": thermo_version,
                "jax": jax.__version__,
                "jax_backend": jax.default_backend(),
                "jax_x64": bool(jax.config.read("jax_enable_x64")),
                "python": platform.python_version(),
            },
            "streams": streams,
            "products": runner.products,
            "units": units,
            "metrics": metrics,
            "plant_si": evaluation.plant,
            "equipment": evaluation.equipment,
            "checks": checks,
            "parameter_evidence": runner.package.evidence.to_dict(),
            "qualification": runner.qualification,
            **(
                {
                    "reaction_evidence": {
                        "kinetic_qualification": "not_evaluated",
                        "thermochemical_reference": (
                            "ideal-gas formation data at 298.15 K and 1 bar"
                        ),
                        "scope": "Numerical closure and derivatives don't validate kinetics. "
                        "No measured catalyst or reaction-rate evidence has been supplied.",
                        "sets": {
                            name: {
                                "phase": source["phase"],
                                "rate_basis": source.get("rate_basis", "activity"),
                                "reactions": [r["name"] for r in source["reactions"]],
                            }
                            for name, source in runner.document.get("reaction_sets", {}).items()
                        },
                    }
                }
                if runner.document.get("reaction_sets")
                else {}
            ),
        },
    )
    return CaseRun.from_dict(payload)


def compare_runs(baseline: CaseRun, candidate: CaseRun) -> dict[str, Any]:
    """Compare compatible case metrics in SI, recording both acceptance states.

    Args:
        baseline: The run to compare against.
        candidate: The run to compare.

    Returns:
        The metrics of both runs and their differences.
    """
    from fugacio.sim.cases.quantities import is_temperature, unit_for

    a, b = baseline.to_dict(), candidate.to_dict()
    if a["case"]["components"] != b["case"]["components"]:
        raise ValueError("comparison requires the same ordered component basis")
    metrics = {}
    for name in sorted(a["metrics"].keys() & b["metrics"].keys()):
        x, y = a["metrics"][name], b["metrics"][name]
        if (
            a["case"]["metrics"][name]["expression"] != b["case"]["metrics"][name]["expression"]
            or unit_for(x["unit"]).dimension != unit_for(y["unit"]).dimension
        ):
            raise ValueError(f"metric {name!r} changed meaning or dimension")
        delta = y["value_si"] - x["value_si"] if x["finite"] and y["finite"] else None
        # A percentage of a temperature depends on where its scale starts.
        scalable = delta is not None and x["value_si"] != 0 and not is_temperature(x["unit"])
        metrics[name] = {
            "unit": x["unit"],
            "baseline": x["value"],
            "candidate": display_value(y["value_si"], x["unit"]) if y["finite"] else None,
            "baseline_si": x["value_si"],
            "candidate_si": y["value_si"],
            "delta_si": delta,
            "relative_change": delta / abs(x["value_si"]) if scalable else None,
        }
    if not metrics:
        raise ValueError("runs have no compatible named metrics")
    return sealed(
        "comparison",
        {
            "baseline_id": baseline.run_id,
            "candidate_id": candidate.run_id,
            "baseline_accepted": baseline.accepted,
            "candidate_accepted": candidate.accepted,
            "metrics": metrics,
            "parameters": {
                k: {
                    f"{run}{suffix}": record["parameters"].get(k, {}).get(field)
                    for run, record in (("baseline", a), ("candidate", b))
                    for suffix, field in (("", "value"), ("_unit", "unit"), ("_si", "value_si"))
                }
                for k in sorted(a["parameters"].keys() | b["parameters"].keys())
            },
            "package_changed": a["case"]["property_package"] != b["case"]["property_package"],
            "solver_changed": a["solver"] != b["solver"],
            "policy_changed": a["policy"] != b["policy"],
        },
    )
