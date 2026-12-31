"""Command-line interface for portable cases and reproducible design studies."""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import re
import sys
from importlib.metadata import version
from pathlib import Path
from typing import Any, NoReturn

import jax

from fugacio.sim.cases.examples import EXAMPLES, example_case
from fugacio.sim.cases.jsonio import read_json, write_json
from fugacio.sim.cases.profiling import profile
from fugacio.sim.cases.registry import registry_schema
from fugacio.sim.cases.reports import artifact_csv, render_artifact
from fugacio.sim.cases.results import compare_runs
from fugacio.sim.cases.runtime import CaseRunner, SolverOptions
from fugacio.sim.cases.schema import ProcessCase
from fugacio.sim.cases.studies import optimize, sensitivities, study_request, sweep
from fugacio.sim.cases.workspace import CaseWorkspace
from fugacio.sim.compilation import default_cache_directory, enable_compilation_cache

_CACHE_HELP = (
    "keep compiled kernels in this directory, so that later commands skip compilation, or "
    "off to keep none; the FUGACIO_JAX_CACHE environment variable sets the default, which is "
    "otherwise the user's cache directory"
)


_SOLVE_HELP = {
    "run": "solve a case, audit it, and save the run",
    "sweep": "run a case at every point of a parameter grid",
    "optimize": "minimize or maximize a metric over bounded parameters",
    "sensitivities": "differentiate metrics with respect to parameters, and check the result "
    "against finite differences",
    "profile": "record timings and peak memory for a run and its derivatives",
}
_STUDIES: dict[str, Any] = {
    "sweep": sweep,
    "optimize": optimize,
    "sensitivities": sensitivities,
    "profile": profile,
}
_WORKSPACE_HELP = "the directory that stores runs and studies"


def _enable_cache(directory: str | None) -> None:
    """Keep compiled kernels in a directory, by default in the user's cache directory."""
    if directory == "off":
        return
    # XLA logs an error, meant for its developers, for each kernel that it reads back.
    if hasattr(jax.config, "jax_logging_level"):  # JAX 0.4.34 doesn't have it.
        jax.config.update("jax_logging_level", "CRITICAL")
    if directory:
        enable_compilation_cache(directory)
    elif getattr(jax.config, "jax_compilation_cache_dir", None) is None:
        with contextlib.suppress(OSError):  # A home directory can be read-only.
            enable_compilation_cache(default_cache_directory())


def _note(message: str) -> None:
    """Tell a person at a terminal what's going on, and leave scripts and pipes alone."""
    if sys.stderr.isatty():
        print(message, file=sys.stderr)


def _settings(case: ProcessCase, assignments: list[str]) -> dict[str, dict[str, Any]]:
    """Parameter values from ``NAME=VALUE``, with an optional unit after the value."""
    values = {}
    for text in assignments:
        match = re.fullmatch(r"\s*([^=\s]+)\s*=\s*([-+.\d]+(?:[eE][-+]?\d+)?)\s*(\S.*)?", text)
        if match is None:
            raise ValueError(f"--set takes NAME=VALUE or 'NAME=VALUE UNIT', not {text!r}")
        name, number, unit = match.groups()
        if name not in case.parameters:
            known = ", ".join(case.parameters) or "none"
            raise ValueError(f"the case has no parameter {name!r}; it has {known}")
        try:
            value = float(number)
        except ValueError:
            raise ValueError(f"--set {name}: {number!r} isn't a number") from None
        values[name] = {"value": value, "unit": unit or case.parameters[name].unit}
    return values


class _Parser(argparse.ArgumentParser):
    """A parser that exits with 1 for a mistyped command, since 2 means failed checks."""

    def error(self, message: str) -> NoReturn:
        self.print_usage(sys.stderr)
        self.exit(1, f"{self.prog}: error: {message}\n")


def main(argv: list[str] | None = None) -> int:
    """Run a CLI command; return 0 on success, 1 for input errors, or 2 for failed checks.

    Args:
        argv: Arguments. ``None`` reads them from the command line.

    Returns:
        The exit code.
    """
    parser = _Parser(prog="fugacio", description=__doc__)
    parser.add_argument("--version", action="version", version=f"%(prog)s {version('fugacio-sim')}")
    commands = parser.add_subparsers(dest="command", required=True)
    example = commands.add_parser("example", help="export a built-in case as JSON")
    example.add_argument("name", choices=EXAMPLES, help="the example to export")
    example.add_argument("output", nargs="?", help="the file to write, NAME.json by default")
    commands.add_parser(
        "registry", help="print every unit kind a case can use, with its ports and settings"
    )
    validate = commands.add_parser(
        "validate", help="check a case and its property package without solving it"
    )
    validate.add_argument("case", help="the case file")
    diagnose = commands.add_parser(
        "diagnose",
        help="report the process structure (partitions, tears, and matrix sizes) "
        "without solving it",
    )
    diagnose.add_argument("case", help="the case file")
    for name, summary in _SOLVE_HELP.items():
        cmd = commands.add_parser(name, help=summary)
        cmd.add_argument("case", help="the case file")
        if name != "run":
            cmd.add_argument("request", help="a JSON file of study arguments")
        cmd.add_argument(
            "--backend",
            choices=("sequential", "eo"),
            default="sequential",
            help="how to solve the flowsheet: unit by unit, or as one system of equations",
        )
        cmd.add_argument(
            "--column-solver",
            choices=("block", "dense"),
            default="block",
            help="the linear solver inside rigorous columns",
        )
        cmd.add_argument(
            "--plant-solver",
            choices=("sparse", "dense"),
            default="sparse",
            help="the linear solver for the process Jacobian",
        )
        cmd.add_argument(
            "--recycle-method",
            choices=("wegstein", "anderson", "newton"),
            default="anderson",
            help="the method that converges recycle loops",
        )
        cmd.add_argument("--workspace", default=".fugacio-cases", help=_WORKSPACE_HELP)
        cmd.add_argument("--jax-cache", metavar="DIR", help=_CACHE_HELP)
        cmd.add_argument("--output", help="also write the result as JSON to this file")
        cmd.add_argument("--report", help="also write a report in Markdown to this file")
        if name == "run":
            cmd.add_argument(
                "--set",
                action="append",
                default=[],
                metavar="NAME=VALUE",
                help="change a parameter for this run, in its own unit or in one that follows "
                "the value, as in 'pressure=1.8 MPa'; can be repeated",
            )
            cmd.add_argument("--overrides", help="a JSON file of parameter values for this run")
        if name in ("run", "sweep"):
            table = "the streams" if name == "run" else "the points"
            cmd.add_argument("--csv", help=f"also write {table} to this file, for a spreadsheet")
    inspect = commands.add_parser(
        "inspect", help="verify a saved artifact's hash and print its report"
    )
    inspect.add_argument("artifact_id", help="its ID, or the first few characters of it")
    inspect.add_argument("--workspace", default=".fugacio-cases", help=_WORKSPACE_HELP)
    compare = commands.add_parser("compare", help="compare two saved runs, metric by metric")
    compare.add_argument("baseline_id", help="the ID of the run to compare against")
    compare.add_argument("candidate_id", help="the ID of the run to compare")
    compare.add_argument("--workspace", default=".fugacio-cases", help=_WORKSPACE_HELP)
    replay = commands.add_parser("replay", help="run a saved case again with its recorded settings")
    replay.add_argument("run_id", help="the ID of the run to repeat")
    replay.add_argument("--workspace", default=".fugacio-cases", help=_WORKSPACE_HELP)
    replay.add_argument("--jax-cache", metavar="DIR", help=_CACHE_HELP)
    for name in ("example", "validate", *_SOLVE_HELP, "inspect", "compare", "replay"):
        commands.choices[name].add_argument(
            "--json", action="store_true", help="print the complete result as JSON"
        )
    args = parser.parse_args(argv)
    # These two describe themselves only as data.
    as_json = getattr(args, "json", args.command in ("registry", "diagnose"))
    try:
        if Path(getattr(args, "csv", None) or "").suffix.lower() in (".xlsx", ".xls", ".ods"):
            raise ValueError(f"--csv writes text, so {args.csv} wouldn't open; name it .csv")
        if hasattr(args, "jax_cache"):
            _enable_cache(args.jax_cache or os.environ.get("FUGACIO_JAX_CACHE"))
        result: Any
        if args.command == "example":
            case = example_case(args.name)
            path = Path(args.output or f"{args.name}.json")
            if path.exists() and ProcessCase.load(path).case_id != case.case_id:
                raise ValueError(f"{path} has a different case; give another file name")
            case.save(path)
            result = {"case_id": case.case_id, "path": str(path.resolve())}
        elif args.command == "registry":
            result = registry_schema()
        elif args.command == "validate":
            case = ProcessCase.load(args.case)
            CaseRunner(case)  # Validate property-package capability and inline evidence too.
            result = {"valid": True, "case_id": case.case_id, "name": case.name}
        elif args.command == "diagnose":
            result = CaseRunner(ProcessCase.load(args.case)).diagnose_structure()
        elif args.command == "inspect":
            workspace = CaseWorkspace(args.workspace)
            result = workspace.load_artifact(workspace.find_artifact(args.artifact_id))
        elif args.command == "compare":
            workspace = CaseWorkspace(args.workspace)
            result = compare_runs(
                workspace.load_run(workspace.find_artifact(args.baseline_id)),
                workspace.load_run(workspace.find_artifact(args.candidate_id)),
            )
            workspace.save_artifact(result)
        elif args.command == "replay":
            workspace = CaseWorkspace(args.workspace)
            result = workspace.replay(workspace.find_artifact(args.run_id)).to_dict()
        else:
            workspace = CaseWorkspace(args.workspace)
            case = ProcessCase.load(args.case)
            _note(f"Solving {case.name}. The first time, compiling can take a minute or more.")
            runner = CaseRunner(
                case,
                options=SolverOptions(
                    backend=args.backend,
                    recycle_method=args.recycle_method,
                    column_solver=args.column_solver,
                    plant_solver=args.plant_solver,
                ),
            )
            if args.command == "run":
                overrides = read_json(args.overrides) if args.overrides else {}
                run = runner.run({**overrides, **_settings(case, args.set)})
                workspace.save_run(run)
                result = run.to_dict()
            else:
                study = _STUDIES[args.command]
                request = study_request(study, read_json(args.request))
                told = {} if args.command == "profile" else {"progress": _note}
                result = study(runner, workspace=workspace, **told, **request).artifact
            _note(f"Saved as {result['artifact_id'][:8]} in {args.workspace}.")
            if args.output:
                write_json(args.output, result)
            if getattr(args, "csv", None):
                Path(args.csv).write_text(artifact_csv(result), encoding="utf-8")
            if args.report:
                Path(args.report).write_text(render_artifact(result), encoding="utf-8")
        if as_json:
            print(json.dumps(result, indent=2, allow_nan=False))
        elif args.command == "example":
            print(f"Wrote {result['path']}")
        elif args.command == "validate":
            print(f"{args.case} is a valid case, {result['name']}")
        else:
            print(render_artifact(result), end="")
        return 2 if isinstance(result, dict) and result.get("accepted") is False else 0
    except (ValueError, TypeError, KeyError, OSError, RuntimeError) as exc:
        reason: Any = exc
        if isinstance(exc, KeyError) and exc.args:
            reason = exc.args[0]
        elif isinstance(exc, OSError) and exc.strerror and exc.filename:
            reason = f"{exc.filename}: {exc.strerror[0].lower()}{exc.strerror[1:]}"
        if as_json:
            text = json.dumps({"error": str(reason), "error_type": type(exc).__name__})
        else:
            text = f"fugacio: error: {reason}"
        print(text, file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
