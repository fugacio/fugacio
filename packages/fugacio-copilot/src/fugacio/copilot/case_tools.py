"""Case-building tools and accountable design submission over trusted run artifacts."""

from __future__ import annotations

import inspect
from typing import Any

from fugacio.copilot.registry import ToolSpec, choice, parameters
from fugacio.sim.cases import CaseRunner, CaseWorkspace, ProcessCase, SolverOptions, compare_runs
from fugacio.sim.cases.examples import EXAMPLES, example_case
from fugacio.sim.cases.profiling import profile
from fugacio.sim.cases.quantities import UNITS
from fugacio.sim.cases.registry import registry_schema
from fugacio.sim.cases.studies import optimize, sensitivities, sweep

_STUDIES: dict[str, Any] = {
    "sweep": sweep,
    "optimization": optimize,
    "sensitivities": sensitivities,
    "profile": profile,
}


def case_format() -> dict[str, Any]:
    """Return units, registry capabilities, and a complete editable example.

    Returns:
        The format, as plain data.
    """
    return {
        "schema_version": 1,
        "units": list(UNITS),
        "unit_types": registry_schema(),
        "example": example_case("heater").to_dict(),
        "examples": list(EXAMPLES),
        "reaction_example": example_case("reactive-recycle").to_dict(),
        "rules": [
            "Named reaction_sets declare phase and activity or normalized_concentration inputs. "
            "Kinetic coefficients use mol/(m3 s), activation energies J/mol, "
            "and explicit reference K.",
            "Extent metrics require a reaction name; generation metrics require a component. "
            "Column reaction_volumes declare one reacting-phase volume in m3 per stage.",
            "Kinetic assumptions aren't empirical qualification. Use the retained phase, balance, "
            "integration, and solver reports when assessing a reactive design.",
            "Dimensional values require {value, unit}; parameter references use {parameter: name}.",
            (
                "Feeds and unit outlets have one producer and at most one "
                "consumer. Use a splitter for branches."
            ),
            (
                "Metrics use dimension-checked arithmetic over streams, retained "
                "unit results, parameters, or plant totals."
            ),
            (
                "A case revision is immutable. Updating it creates a new case_id "
                "and makes prior runs stale for submission."
            ),
            (
                "Run acceptance and empirical qualification are separate. Unknown "
                "validation ranges remain unknown."
            ),
        ],
    }


def _validate(case: dict[str, Any]) -> dict[str, Any]:
    parsed = ProcessCase.from_dict(case)
    runner = CaseRunner(parsed)
    return {
        "valid": True,
        "case_id": parsed.case_id,
        "case": parsed.to_dict(),
        "parameter_evidence": runner.package.evidence.to_dict(),
        "qualification": runner.qualification,
    }


def _example(name: str) -> dict[str, Any]:
    case = example_case(name)
    return {"case_id": case.case_id, "case": case.to_dict()}


def _solve(
    case: dict[str, Any],
    overrides: dict[str, Any] | None = None,
    backend: str = "sequential",
    column_solver: str = "block",
    plant_solver: str = "sparse",
) -> dict[str, Any]:
    return (
        CaseRunner(
            ProcessCase.from_dict(case),
            options=SolverOptions(
                backend=backend,
                recycle_method="broyden",
                column_solver=column_solver,
                plant_solver=plant_solver,
            ),
        )
        .run(overrides)
        .to_dict()
    )


_CASE = {
    "type": "object",
    "description": "Complete process case, in the format that case_format describes",
}
_CASE_ID = {"type": "string", "description": "ID of the current case revision"}
_OVERRIDES = {
    "type": "object",
    "description": 'Parameter values by name, such as {"temperature": {"value": 360, "unit": "K"}}',
}
_STUDY_REQUEST = {
    "type": "object",
    "description": (
        "Arguments of the study. sweep: grid, a list of quantities for each parameter, such as "
        '{"grid": {"temperature": [{"value": 350, "unit": "K"}]}}. optimization: variables (a '
        "list of parameters), objective (a metric), and optionally sense (min or max) and "
        "constraints, a list of objects with metric, tolerance, and equal, or "
        "lower and upper (quantities). "
        "sensitivities: parameters and metrics, two lists of names. profile: nothing required. "
        "All but sweep also take overrides, derivative_mode (auto, forward, or reverse), and "
        "derivative_batch_size."
    ),
}
_SOLVER = {
    "backend": choice(
        ["sequential", "eo"],
        "Method: sequential (default), unit by unit, or eo, all equations at once",
    ),
    "column_solver": choice(["block", "dense"], "Linear solver of columns (default block)"),
    "plant_solver": choice(["sparse", "dense"], "Linear solver of the plant (default sparse)"),
}


def _reading_specs() -> list[ToolSpec]:
    """Tools that explain the case format and hand out examples."""
    return [
        ToolSpec(
            "case_format",
            "Get the portable case vocabulary, unit registry, and complete example.",
            parameters({}),
            case_format,
        ),
        ToolSpec(
            "case_example",
            "Get a complete editable example, including columns, recycles, and measured evidence.",
            parameters({"name": choice(list(EXAMPLES), "Example")}),
            _example,
        ),
    ]


def case_tool_specs() -> list[ToolSpec]:
    """Stateless schema, validation, and audited solve tools for the general copilot.

    Returns:
        The tools.
    """
    return [
        *_reading_specs(),
        ToolSpec(
            "validate_case",
            "Validate a complete process case and its property-package evidence.",
            parameters({"case": _CASE}),
            _validate,
        ),
        ToolSpec(
            "solve_case",
            "Run a complete process case. A failed run comes back with accepted=false and the "
            "reason, so check that field and the qualification before you use its numbers.",
            parameters({"case": _CASE}, {"overrides": _OVERRIDES} | _SOLVER),
            _solve,
        ),
    ]


class DesignSession:
    """Case revision and trusted run state for one accountable design-agent session.

    Disk artifacts are inspectable, but only runs computed in this session are
    eligible for submission. A hash verifies integrity, not authorship. The
    explicit workspace is the only storage surface exposed to model tools.
    """

    def __init__(self, workspace: CaseWorkspace) -> None:
        self.workspace = workspace
        self.current_case_id: str | None = None
        self.trusted_runs: set[str] = set()
        self.pending: dict[str, Any] | None = None
        self._runners: dict[tuple[str, str, str, str], CaseRunner] = {}

    def create_case(self, case: dict[str, Any]) -> dict[str, Any]:
        """Validate and select a new immutable case revision."""
        parsed = ProcessCase.from_dict(case)
        runner = CaseRunner(parsed, options=SolverOptions(recycle_method="broyden"))
        identity = self.workspace.save_case(parsed)
        self._runners[(identity, "sequential", "block", "sparse")] = runner
        self.current_case_id, self.pending = identity, None
        return {"case_id": identity, "case": parsed.to_dict(), "selected": True}

    def load_case(self, case_id: str) -> dict[str, Any]:
        """Select a verified saved revision; runs of other revisions can't be submitted."""
        return self.create_case(self.workspace.load_case(case_id).to_dict())

    def update_case(self, base_case_id: str, case: dict[str, Any]) -> dict[str, Any]:
        """Apply a complete reviewed replacement only to the current base revision."""
        if base_case_id != self.current_case_id:
            raise ValueError("stale base_case_id; inspect the current case before updating")
        result = self.create_case(case)
        result["previous_case_id"] = base_case_id
        return result

    def set_parameters(self, case_id: str, overrides: dict[str, Any]) -> dict[str, Any]:
        """Create a new revision with dimension-checked parameter defaults."""
        if case_id != self.current_case_id:
            raise ValueError("parameter update requires the current case revision")
        case = self.workspace.load_case(case_id).with_parameters(overrides)
        return self.update_case(case_id, case.to_dict())

    def _runner(
        self, case_id: str, backend: str, column_solver: str = "block", plant_solver: str = "sparse"
    ) -> CaseRunner:
        if case_id != self.current_case_id:
            raise ValueError("select the intended case before running or studying it")
        key = (case_id, backend, column_solver, plant_solver)
        if key not in self._runners:
            self._runners[key] = CaseRunner(
                self.workspace.load_case(case_id),
                options=SolverOptions(
                    backend=backend,
                    recycle_method="broyden",
                    column_solver=column_solver,
                    plant_solver=plant_solver,
                ),
            )
        return self._runners[key]

    def run_case(
        self,
        case_id: str,
        overrides: dict[str, Any] | None = None,
        backend: str = "sequential",
        column_solver: str = "block",
        plant_solver: str = "sparse",
    ) -> dict[str, Any]:
        """Compute, audit, and save a run, preserving failed calculation evidence."""
        run = self._runner(case_id, backend, column_solver, plant_solver).run(overrides)
        self.workspace.save_run(run)
        self.trusted_runs.add(run.run_id)
        self.pending = None
        return run.to_dict()

    def study_case(
        self,
        case_id: str,
        kind: str,
        request: dict[str, Any],
        backend: str = "sequential",
        column_solver: str = "block",
        plant_solver: str = "sparse",
    ) -> dict[str, Any]:
        """Run a bounded sweep, optimization, or independently checked sensitivity study."""
        study = _STUDIES[kind]
        accepted = [
            name
            for name in inspect.signature(study).parameters
            if name not in ("runner", "workspace", "recorder")
        ]
        unknown = sorted(request.keys() - set(accepted))
        if unknown:
            raise ValueError(
                f"a {kind} study doesn't take {', '.join(unknown)} in request; "
                f"accepted: {', '.join(accepted)}"
            )
        result = study(
            self._runner(case_id, backend, column_solver, plant_solver),
            workspace=self.workspace,
            **request,
        )
        self.trusted_runs.update(run.run_id for run in result.runs)
        self.pending = None
        return result.artifact

    def diagnose_case(self, case_id: str) -> dict[str, Any]:
        """Inspect topology and declared dependencies without granting run eligibility."""
        return self._runner(case_id, "sequential").diagnose_structure()

    def inspect(self, artifact_id: str) -> dict[str, Any]:
        """Inspect a verified artifact without granting it trusted execution status."""
        return {
            "artifact": self.workspace.load_artifact(artifact_id),
            "computed_in_session": artifact_id in self.trusted_runs,
            "current_case_id": self.current_case_id,
        }

    def submit_design(
        self, run_id: str, metrics: list[str], baseline_id: str | None = None
    ) -> dict[str, Any]:
        """Submit selected recorded metrics from an accepted current-case run.

        Model-authored numerical claims and prose aren't accepted as arguments.
        The report is generated deterministically from the stored artifact.
        """
        if run_id not in self.trusted_runs:
            raise ValueError(
                "submission requires a run computed in this session; rerun saved designs"
            )
        run = self.workspace.load_run(run_id)
        d = run.to_dict()
        if d["case_id"] != self.current_case_id:
            raise ValueError("run belongs to a stale or different case revision")
        run.check()
        if (
            not isinstance(metrics, list)
            or not metrics
            or not all(isinstance(k, str) and k in d["metrics"] for k in metrics)
            or len(set(metrics)) != len(metrics)
        ):
            raise ValueError("submit unique metric names recorded in this run")
        comparison = None
        if any(d["metrics"][k]["source"] != "process_expression" for k in metrics):
            raise ValueError(
                "submission metrics must measure the process; "
                "literal inputs aren't computed performance"
            )
        if baseline_id is not None:
            if baseline_id not in self.trusted_runs:
                raise ValueError("baseline must also be computed in this session")
            baseline = self.workspace.load_run(baseline_id)
            baseline.check()
            if baseline.to_dict()["case"]["name"] != d["case"]["name"]:
                raise ValueError("baseline belongs to a different named process")
            comparison = compare_runs(baseline, run)
        result = {
            "submitted": True,
            "case_id": d["case_id"],
            "run_id": run_id,
            "metrics": {k: d["metrics"][k] for k in metrics},
            "comparison": comparison,
            "qualification": d["qualification"],
            **({"reaction_evidence": d["reaction_evidence"]} if "reaction_evidence" in d else {}),
            "report": run.markdown(),
        }
        self.pending = result
        return result

    def registry(self) -> dict[str, Any]:
        """Create tools bound to this session's explicit workspace and revision state."""
        run_id = {"type": "string", "description": "ID of a run computed in this session"}
        specs = [
            *_reading_specs(),
            ToolSpec(
                "create_case",
                "Create and select a portable process case.",
                parameters({"case": _CASE}),
                self.create_case,
            ),
            ToolSpec(
                "load_case",
                "Select a saved case revision.",
                parameters({"case_id": {"type": "string", "description": "ID from list_cases"}}),
                self.load_case,
            ),
            ToolSpec(
                "list_cases",
                "List saved case revisions.",
                parameters({}),
                lambda: {
                    "cases": self.workspace.list_cases(),
                    "current_case_id": self.current_case_id,
                },
            ),
            ToolSpec(
                "update_case",
                "Replace the current revision with a complete validated case.",
                parameters({"base_case_id": _CASE_ID, "case": _CASE}),
                self.update_case,
            ),
            ToolSpec(
                "set_case_parameters",
                "Set explicit parameter quantities, creating a new case revision.",
                parameters({"case_id": _CASE_ID, "overrides": _OVERRIDES}),
                self.set_parameters,
            ),
            ToolSpec(
                "run_case",
                "Solve, audit, and save the current case.",
                parameters({"case_id": _CASE_ID}, {"overrides": _OVERRIDES} | _SOLVER),
                self.run_case,
            ),
            ToolSpec(
                "study_case",
                "Run a reproducible study of the current case.",
                parameters(
                    {
                        "case_id": _CASE_ID,
                        "kind": choice(list(_STUDIES), "Kind of study"),
                        "request": _STUDY_REQUEST,
                    },
                    _SOLVER,
                ),
                self.study_case,
            ),
            ToolSpec(
                "diagnose_case",
                "Inspect process topology, column sizes, and structural matching without solving.",
                parameters({"case_id": _CASE_ID}),
                self.diagnose_case,
            ),
            ToolSpec(
                "inspect_case_artifact",
                "Inspect an immutable run or study and its evidence.",
                parameters(
                    {"artifact_id": {"type": "string", "description": "ID of a run or study"}}
                ),
                self.inspect,
            ),
            ToolSpec(
                "submit_design",
                "Submit recorded metrics from an accepted current-case run; this is the only "
                "completion tool.",
                parameters(
                    {
                        "run_id": run_id,
                        "metrics": {
                            "type": "array",
                            "items": {"type": "string"},
                            "minItems": 1,
                            "description": "Names of metrics that the run recorded",
                        },
                    },
                    {"baseline_id": run_id | {"description": "Earlier run to compare with"}},
                ),
                self.submit_design,
            ),
        ]
        return {s.name: s for s in specs}
