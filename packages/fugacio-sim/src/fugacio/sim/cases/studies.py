"""Reproducible parameter sweeps, checked sensitivities, and constrained design studies."""

from __future__ import annotations

import gc
import inspect
import itertools
import math
from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import jax
import jax.numpy as jnp
import numpy as np

from fugacio.sim.cases.quantities import (
    PRESSURE,
    TEMPERATURE,
    CaseValidationError,
    boolean,
    choice,
    display_value,
    integer,
    number,
    object_fields,
    quantity,
    unit_for,
)
from fugacio.sim.cases.reports import failure_reason
from fugacio.sim.cases.results import CaseRun, compare_runs, pressure_limits, sealed
from fugacio.sim.cases.runtime import CaseRunner
from fugacio.sim.cases.schema import sequence
from fugacio.sim.cases.workspace import CaseWorkspace
from fugacio.sim.optimize import minimize
from fugacio.thermo.diagnostics import SolveStatus
from fugacio.thermo.sensitivity import derivative_strategy, linearize

#: Something that takes a line of text, such as `print`.
Progress = Callable[[str], None]

#: Distance that an optimum keeps from a pressure limit, relative to the highest pressure.
#: It's far above the roundoff of a step, and far below anything that matters.
_WALL_CLEARANCE = 1e-8

_OPTIMIZER_MESSAGES = {
    SolveStatus.CONVERGED: "The design meets the optimality conditions.",
    SolveStatus.MAX_ITERATIONS: "The optimizer reached max_iterations.",
    SolveStatus.INFEASIBLE: "The constraints can't all be met near this design.",
    SolveStatus.STALLED: "No smaller step improved the design.",
}

if TYPE_CHECKING:
    from fugacio.sim.cases.profiling import PerformanceRecorder


@dataclass(frozen=True)
class StudyResult:
    """A study manifest and the complete audited runs it references.

    ``save`` writes runs first, then the manifest, so a published manifest never
    references an unwritten run. Failed points remain first-class study records.
    """

    artifact: dict[str, Any]
    runs: tuple[CaseRun, ...]

    @property
    def study_id(self) -> str:
        """Content identity of the study manifest."""
        return self.artifact["artifact_id"]

    @property
    def accepted(self) -> bool:
        """Whether the study's explicit acceptance criteria passed."""
        return self.artifact["accepted"]

    def markdown(self) -> str:
        """Render the study's results as Markdown tables."""
        from fugacio.sim.cases.reports import render_artifact

        return render_artifact(self.artifact)

    def save(self, workspace: CaseWorkspace) -> str:
        """Persist all dependent runs and then the manifest."""
        for run in self.runs:
            workspace.save_run(run)
        return workspace.save_artifact(self.artifact)


def _names(runner: CaseRunner, names: Any, path: str, *, metrics: bool = False) -> tuple[str, ...]:
    known = runner.document["metrics"] if metrics else runner.parameters
    noun = "metric" if metrics else "parameter"
    result = []
    for i, name in enumerate(sequence(names, path, minimum=1, maximum=100)):
        choice(name, known, f"{path}[{i}]", noun)
        if name in result:
            raise CaseValidationError(f"{path}[{i}]", f"{noun} {name} is listed twice")
        if not metrics and name in runner.manipulated:
            raise CaseValidationError(
                f"{path}[{i}]",
                f"a design specification already determines parameter {name}; choose another",
            )
        result.append(name)
    return tuple(result)


def study_request(study: Callable[..., StudyResult], request: Any) -> dict[str, Any]:
    """Check a study's arguments, such as those in a request file, against its signature.

    Args:
        study: Kind of study.
        request: The request, as plain data.

    Returns:
        The request, checked and complete.
    """
    arguments = {
        k: p
        for k, p in inspect.signature(study).parameters.items()
        if k not in ("runner", "workspace", "recorder", "progress")
    }
    return object_fields(
        request,
        "request",
        allowed=arguments,
        required=[k for k, p in arguments.items() if p.default is p.empty],
    )


def _strategy(inputs: int, outputs: int, mode: Any, batch_size: Any) -> dict[str, Any]:
    choice(mode, ("auto", "forward", "reverse"), "derivative_mode", "derivative mode")
    integer(batch_size, "derivative_batch_size", 1)
    return derivative_strategy(inputs, outputs, mode=mode, batch_size=batch_size)


def _overrides(runner: CaseRunner, values: dict[str, Any]) -> dict[str, Any]:
    return {
        k: {
            "value": float(display_value(v, runner.parameters[k].unit)),
            "unit": runner.parameters[k].unit,
        }
        for k, v in values.items()
    }


def sweep(
    runner: CaseRunner,
    grid: dict[str, list[Any]],
    *,
    workspace: CaseWorkspace | None = None,
    max_points: int = 100,
    progress: Progress | None = None,
) -> StudyResult:
    """Run a deterministic Cartesian sweep of explicit parameter quantities.

    Invalid point inputs and failed physical solves are retained, never silently
    omitted from averages or presented as successful operating points. ``grid`` maps
    each parameter name to a list of quantities, such as ``{"value": 350, "unit": "K"}``.

    Args:
        runner: The compiled case to study.
        grid: A list of quantities for each parameter, by name.
        workspace: Where to save the runs and the study. Nothing is saved without one.
        max_points: Largest number of points to accept, up to 1000.
        progress: Called with a line of text whenever a point is done.

    Returns:
        The study, with every run it made.
    """
    if not isinstance(grid, dict) or not grid:
        raise CaseValidationError(
            "grid", 'expected lists of quantities, such as {"temperature": [{"value": 350, ...}]}'
        )
    names = _names(runner, list(grid), "grid")
    axes = [sequence(grid[k], "grid." + k, minimum=1, maximum=1000) for k in names]
    integer(max_points, "max_points", 1, 1000)
    count = math.prod(map(len, axes))
    if count > max_points:
        raise CaseValidationError(
            "grid", f"the grid has {count} points, more than max_points = {max_points}"
        )
    # Reject malformed units/references up front, while retaining valid but
    # physically impossible combinations as individual failed points below.
    for name, axis in zip(names, axes, strict=True):
        p = runner.parameters[name]
        for i, raw in enumerate(axis):
            quantity(raw, p.dimension, f"grid.{name}[{i}]", difference=p.difference)
    points, runs = [], []
    for row in itertools.product(*axes):
        overrides = dict(zip(names, row, strict=True))
        try:
            run = runner.run(overrides)
            runs.append(run)
            if workspace is not None:
                workspace.save_run(run)
            points.append(
                {
                    "parameters": overrides,
                    "accepted": run.accepted,
                    "run_id": run.run_id,
                    "metrics": run.to_dict()["metrics"],
                    **({} if run.accepted else {"error": failure_reason(run)}),
                }
            )
        except (ValueError, RuntimeError, ArithmeticError) as exc:
            points.append(
                {
                    "parameters": overrides,
                    "accepted": False,
                    "run_id": None,
                    "error": str(exc),
                    "error_type": type(exc).__name__,
                }
            )
        if progress is not None:
            outcome = "passed" if points[-1]["accepted"] else "failed"
            progress(f"Point {len(points)} of {count} {outcome}.")
    result = StudyResult(
        sealed(
            "sweep",
            {
                "case_id": runner.case.case_id,
                "grid": grid,
                "points": points,
                "accepted": all(p["accepted"] for p in points),
                "accepted_count": sum(p["accepted"] for p in points),
                "failed_count": sum(not p["accepted"] for p in points),
            },
        ),
        tuple(runs),
    )
    if workspace is not None:
        result.save(workspace)
    return result


def _phase_signature(run: CaseRun) -> dict[str, str]:
    result = {}
    for k, s in run.to_dict()["streams"].items():
        beta = s.get("vapor_fraction")
        result[k] = (
            "empty"
            if s["flow_mol_s"] == 0
            else "unknown"
            if beta is None
            else "liquid"
            if beta < 1e-7
            else "vapor"
            if beta > 1 - 1e-7
            else "two_phase"
        )
    return result


def _failed_baseline(
    kind: str,
    runner: CaseRunner,
    baseline: CaseRun,
    request: dict[str, Any],
    workspace: CaseWorkspace | None,
) -> StudyResult:
    result = StudyResult(
        sealed(
            kind,
            {
                "case_id": runner.case.case_id,
                "baseline_id": baseline.run_id,
                "accepted": False,
                "reason": f"The baseline failed its acceptance checks. {failure_reason(baseline)}",
                "request": request,
                "scope": "No derivative or optimization claim follows from this failed baseline.",
            },
        ),
        (baseline,),
    )
    if workspace is not None:
        result.save(workspace)
    return result


def _directional_jacobian(
    function: Callable[..., Any],
    *,
    mode: str = "auto",
    batch_size: int = 1,
    recorder: PerformanceRecorder | None = None,
) -> Callable[..., Any]:
    """Reuse one converged linearization for every direction at a design point."""
    count = 0

    def evaluate(x: Any) -> tuple[np.ndarray, np.ndarray, bool]:
        nonlocal count
        index, count = count, count + 1
        if recorder is None:
            local = linearize(function, jnp.asarray(x), has_aux=True)
            matrix = np.asarray(local.jacobian(mode=mode, batch_size=batch_size))
        else:
            local = recorder.measure(
                f"linearization[{index}]",
                lambda: linearize(function, jnp.asarray(x), has_aux=True),
            )
            matrix = np.asarray(
                recorder.measure(
                    f"jacobian[{index}]", lambda: local.jacobian(mode=mode, batch_size=batch_size)
                )
            )
        value = np.asarray(local.value)
        accepted = bool(local.auxiliary) and bool(np.all(np.isfinite(matrix)))
        return value, matrix, accepted and bool(np.all(np.isfinite(value)))

    return evaluate


def sensitivities(
    runner: CaseRunner,
    parameters: list[str],
    metrics: list[str],
    *,
    overrides: dict[str, Any] | None = None,
    relative_step: float = 1e-4,
    relative_tolerance: float = 2e-3,
    release_caches: bool = False,
    derivative_mode: str = "auto",
    derivative_batch_size: int = 1,
    workspace: CaseWorkspace | None = None,
    recorder: PerformanceRecorder | None = None,
    progress: Progress | None = None,
) -> StudyResult:
    """Compare implicit JAX derivatives with centered differences of accepted runs.

    Both differences stay within declared bounds. Phase-regime changes,
    nonfinite derivatives, failed perturbed runs, and boundary points are
    reported as unverified, with no extrapolated gradient claim. This checks a
    local derivative; it doesn't establish uncertainty or a global response.
    ``relative_step`` scales with the largest of the parameter's SI value, its range,
    and 1.
    An optional ``recorder`` observes derivative phases without changing the
    study's identity or acceptance criteria.

    Args:
        runner: The compiled case to study.
        parameters: Names of the parameters to differentiate with respect to.
        metrics: Names of the metrics to differentiate.
        overrides: Quantities that replace parameters of the case, by name.
        relative_step: Finite-difference step, relative to the size of the parameter.
        relative_tolerance: Largest relative difference to accept between the two
            derivatives.
        release_caches: Clear JAX's in-memory caches between phases, which lowers peak
            memory.
        derivative_mode: ``"auto"``, ``"forward"``, or ``"reverse"``.
        derivative_batch_size: Number of derivative directions to compute at once.
        workspace: Where to save the runs and the study. Nothing is saved without one.
        recorder: Timer that observes the phases of the study.
        progress: Called with a line of text whenever a part of the study is done.

    Returns:
        The study, with every run it made.
    """
    names = _names(runner, parameters, "parameters")
    outputs = _names(runner, metrics, "metrics", metrics=True)
    strategy = _strategy(len(names), len(outputs), derivative_mode, derivative_batch_size)
    boolean(release_caches, "release_caches")
    if not 0 < number(relative_step, "relative_step") < 0.1:
        raise CaseValidationError(
            "relative_step", f"must be between 0 and 0.1, not {relative_step:g}"
        )
    if number(relative_tolerance, "relative_tolerance") <= 0:
        raise CaseValidationError(
            "relative_tolerance", f"must be above 0, not {relative_tolerance}"
        )
    baseline = runner.run(overrides)
    if workspace is not None:
        workspace.save_run(baseline)
    if not baseline.accepted:
        return _failed_baseline(
            "sensitivities",
            runner,
            baseline,
            {
                "parameters": parameters,
                "metrics": metrics,
                "relative_step": relative_step,
                "relative_tolerance": relative_tolerance,
                "release_caches": release_caches,
                "derivative_mode": derivative_mode,
                "derivative_batch_size": derivative_batch_size,
            },
            workspace,
        )
    initialization = runner.initialization(baseline)
    values = runner.parameter_values(overrides)
    x = jnp.asarray([values[k] for k in names])
    if release_caches:
        jax.clear_caches()
        gc.collect()

    def vector(v: Any) -> Any:
        e = runner.evaluate(
            {**values, **dict(zip(names, v, strict=True))}, initialization=initialization
        )
        return jnp.asarray([e.metrics[k] for k in outputs]), jnp.all(
            jnp.asarray([r.converged for r in e.reports.values()])
        )

    _, derivatives, derivative_ok = _directional_jacobian(
        vector, mode=derivative_mode, batch_size=derivative_batch_size, recorder=recorder
    )(x)
    if release_caches:
        jax.clear_caches()
        gc.collect()
    rows, runs = [], [baseline]
    for col, name in enumerate(names):
        p = runner.parameters[name]
        center = float(values[name])
        scale = abs(center)
        if p.lower is not None and p.upper is not None:
            scale = max(scale, float(p.upper - p.lower))
        scale = scale or unit_for(p.unit).factor
        step = relative_step * scale
        if p.lower is not None:
            step = min(step, (center - p.lower) / 2)
        if p.upper is not None:
            step = min(step, (p.upper - center) / 2)
        if step <= abs(center) * 1e-12:
            rows.append(
                {
                    "parameter": name,
                    "accepted": False,
                    "reason": "No centered finite-difference interval inside parameter bounds.",
                }
            )
            continue
        pair = []
        error = None
        if progress is not None:
            progress(f"Checking the derivatives by {name}, {col + 1} of {len(names)}.")
        for sign in (-1, 1):
            try:
                run = runner.run(_overrides(runner, {**values, name: center + sign * step}))
                pair.append(run)
                runs.append(run)
                if workspace is not None:
                    workspace.save_run(run)
            except (ValueError, RuntimeError, ArithmeticError) as exc:
                error = str(exc)
                break
        phase_ok = (
            len(pair) == 2
            and all(_phase_signature(r) == _phase_signature(baseline) for r in pair)
            and "unknown" not in _phase_signature(baseline).values()
        )
        accepted = len(pair) == 2 and all(r.accepted for r in pair) and phase_ok and derivative_ok
        comparisons = {}
        for row, metric in enumerate(outputs):
            ad = float(derivatives[row, col])
            fd = None
            if len(pair) == 2:
                lo, hi = (r.to_dict()["metrics"][metric]["value_si"] for r in pair)
                if lo is not None and hi is not None:
                    fd = (hi - lo) / (2 * step)
            baseline_value = baseline.to_dict()["metrics"][metric]["value_si"]
            floor = max(abs(baseline_value), 1) / scale * 1e-6
            disagreement = (
                abs(ad - fd) / max(abs(ad), abs(fd), floor)
                if fd is not None and math.isfinite(ad)
                else None
            )
            valid = accepted and disagreement is not None and disagreement <= relative_tolerance
            metric_unit = runner.document["metrics"][metric]["unit"]
            conversion = unit_for(p.unit).factor / unit_for(metric_unit).factor
            comparisons[metric] = {
                "accepted": valid,
                "autodiff_si": ad,
                "finite_difference_si": fd,
                "relative_error": disagreement,
                "autodiff_display": ad * conversion,
                "derivative_unit": f"({metric_unit})/({p.unit} increment)",
            }
        rows.append(
            {
                "parameter": name,
                "accepted": accepted and all(c["accepted"] for c in comparisons.values()),
                "step_si": step,
                "phase_regime_unchanged": phase_ok,
                "perturbed_run_ids": [r.run_id for r in pair],
                "error": error,
                "metrics": comparisons,
            }
        )
    result = StudyResult(
        sealed(
            "sensitivities",
            {
                "case_id": runner.case.case_id,
                "baseline_id": baseline.run_id,
                "initialization": "accepted_baseline; finite-difference runs start cold",
                "accepted": all(r["accepted"] for r in rows),
                "relative_step": relative_step,
                "relative_tolerance": relative_tolerance,
                "derivative_numerically_accepted": derivative_ok,
                "derivatives": strategy,
                "release_caches": release_caches,
                "parameters": list(names),
                "metrics": list(outputs),
                "results": rows,
                "scope": (
                    "Local implicit derivatives checked against centered differences; "
                    "no global smoothness or uncertainty claim."
                ),
            },
        ),
        tuple(runs),
    )
    if workspace is not None:
        result.save(workspace)
    return result


def _constraints(runner: CaseRunner, constraints: list[dict[str, Any]]) -> list[dict[str, Any]]:
    result: list[dict[str, Any]] = []
    for i, raw in enumerate(sequence(constraints, "constraints", maximum=100)):
        path = f"constraints[{i}]"
        d = object_fields(
            raw,
            path,
            allowed={"metric", "lower", "upper", "equal", "tolerance"},
            required={"metric", "tolerance"},
        )
        choice(d["metric"], runner.document["metrics"], path + ".metric", "metric")
        dim = unit_for(runner.document["metrics"][d["metric"]]["unit"]).dimension
        sides = [k for k in ("lower", "upper", "equal") if k in d]
        if not sides or ("equal" in sides and len(sides) != 1):
            raise CaseValidationError(path, "give lower, upper, or both; or give equal alone")
        tol = quantity(d["tolerance"], dim, path + ".tolerance", difference=dim == TEMPERATURE)
        if tol <= 0:
            raise CaseValidationError(path + ".tolerance", "must be above 0")
        bounds = {
            k: quantity(
                d[k],
                dim,
                path + "." + k,
                difference=runner.document["metrics"][d["metric"]]["unit"].startswith("delta_"),
            )
            for k in sides
        }
        if bounds.get("lower", -math.inf) > bounds.get("upper", math.inf):
            raise CaseValidationError(path, "lower exceeds upper")
        result.extend(
            {"metric": d["metric"], "side": k, "target": v, "tolerance": tol}
            for k, v in bounds.items()
        )
    return result


def optimize(
    runner: CaseRunner,
    variables: list[str],
    objective: str,
    *,
    sense: str = "min",
    constraints: list[dict[str, Any]] | None = None,
    overrides: dict[str, Any] | None = None,
    max_iterations: int = 100,
    release_caches: bool = False,
    derivative_mode: str = "auto",
    derivative_batch_size: int = 1,
    workspace: CaseWorkspace | None = None,
    recorder: PerformanceRecorder | None = None,
    progress: Progress | None = None,
) -> StudyResult:
    """Find a constrained local optimum with `fugacio.sim.minimize` and exact derivatives.

    Variables use their declared bounds. Trial points get numerical checks;
    baseline and final points additionally receive independent physical audits.
    Success requires optimizer termination, feasibility, finite derivatives, and
    accepted final physics. A failed final candidate is retained, never promoted.
    Screening economics and local optimization don't imply a global optimum.
    The artifact gives a shadow price for each constraint and each active bound: the
    derivative of the optimal objective with respect to the limit.
    Each constraint is a mapping with ``metric``, ``tolerance``, and either ``equal`` or
    one or both of ``lower`` and ``upper``, given as quantities.
    An optional ``recorder`` measures each local linearization and Jacobian
    application without adding timing fields to the study artifact.

    Args:
        runner: The compiled case to study.
        variables: Names of the parameters to adjust. Each needs a lower and an upper
            bound.
        objective: Name of the metric to optimize.
        sense: ``"min"`` or ``"max"``.
        constraints: Limits on metrics, as described above.
        overrides: Quantities that replace parameters of the case, by name.
        max_iterations: Iteration cap of the optimizer.
        release_caches: Clear JAX's in-memory caches between phases, which lowers peak
            memory.
        derivative_mode: ``"auto"``, ``"forward"``, or ``"reverse"``.
        derivative_batch_size: Number of derivative directions to compute at once.
        workspace: Where to save the runs and the study. Nothing is saved without one.
        recorder: Timer that observes the phases of the study.
        progress: Called with a line of text whenever a part of the study is done.

    Returns:
        The study, with every run it made.
    """
    names = _names(runner, variables, "variables")
    boolean(release_caches, "release_caches")
    choice(objective, runner.document["metrics"], "objective", "metric")
    choice(sense, ("min", "max"), "sense", "sense")
    integer(max_iterations, "max_iterations", 1, 1000)
    for k in names:
        p = runner.parameters[k]
        if p.lower is None or p.upper is None or p.lower >= p.upper:
            raise CaseValidationError(
                "variables",
                f"variable {k} needs distinct bounds; declare lower and upper in parameters.{k}",
            )
    limits = _constraints(runner, constraints or [])
    strategy = _strategy(len(names), 1 + len(limits), derivative_mode, derivative_batch_size)
    baseline = runner.run(overrides)
    if workspace is not None:
        workspace.save_run(baseline)
    if not baseline.accepted:
        return _failed_baseline(
            "optimization",
            runner,
            baseline,
            {
                "variables": variables,
                "objective": objective,
                "sense": sense,
                "constraints": constraints or [],
                "max_iterations": max_iterations,
                "release_caches": release_caches,
                "derivative_mode": derivative_mode,
                "derivative_batch_size": derivative_batch_size,
            },
            workspace,
        )
    initialization = runner.initialization(baseline)
    values = runner.parameter_values(overrides)
    lower = jnp.asarray([runner.parameters[k].lower for k in names])
    highest = jnp.asarray([runner.parameters[k].upper for k in names])
    span = highest - lower
    x0 = np.asarray((jnp.asarray([values[k] for k in names]) - lower) / span)
    sign = 1 if sense == "min" else -1

    def within(x: Any) -> dict[str, Any]:
        """The parameters at ``x``. Roundoff mustn't put one beyond its own bound."""
        value = np.clip(lower + span * x, lower, highest)
        return dict(zip(names, value, strict=True))

    def metric_scale(name: str, value: float) -> float:
        # Annual costs are stored as USD/s, often much smaller than one. An
        # arbitrary 1 SI-unit floor can make a profitable move look stationary.
        return max(abs(value), unit_for(runner.document["metrics"][name]["unit"]).factor, 1e-12)

    scales = jnp.asarray(
        [
            metric_scale(objective, baseline.to_dict()["metrics"][objective]["value_si"]),
            *(metric_scale(c["metric"], c["target"]) for c in limits),
        ]
    )
    history: list[dict[str, Any]] = []
    if release_caches:
        jax.clear_caches()
        gc.collect()
    # Pressures that no unit can pass, which only a pressure among the variables can reach.
    walls = [
        (d, i)
        for d in runner.units
        for i in range(len(pressure_limits(d, initialization.streams, values)))
        if any(unit_for(runner.parameters[k].unit).dimension == PRESSURE for k in names)
    ]
    typical = max(float(s.p) for s in initialization.streams.values())

    def evaluate(x: Any) -> tuple[Any, Any]:
        e = runner.evaluate(
            {**values, **dict(zip(names, lower + span * x, strict=True))},
            initialization=initialization,
        )
        vector = (
            jnp.asarray([sign * e.metrics[objective], *(e.metrics[c["metric"]] for c in limits)])
            / scales
        )
        left = {d.name: pressure_limits(d, e.streams, e.parameters) for d, _ in walls}
        vector = jnp.concatenate(
            [vector, jnp.asarray([left[d.name][i][1] / typical for d, i in walls])]
        )
        ok = jnp.all(jnp.asarray([r.converged for r in e.reports.values()])) & jnp.all(
            jnp.isfinite(vector)
        )
        return vector, ok

    jacobian = _directional_jacobian(
        evaluate, mode=derivative_mode, batch_size=derivative_batch_size, recorder=recorder
    )
    size = 1 + len(limits) + len(walls)
    cached_x: np.ndarray | None = None
    cached: tuple[np.ndarray, np.ndarray] | None = None

    def point(x: Any) -> tuple[np.ndarray, np.ndarray]:
        nonlocal cached_x, cached
        x = np.asarray(x)
        if cached_x is not None and np.array_equal(x, cached_x) and cached is not None:
            return cached
        valid, reason = False, None
        try:
            runner.validate_values({**values, **within(x)})
            value, jac, ok = jacobian(jnp.asarray(x))
            v, j = np.asarray(value), np.asarray(jac)
            valid = bool(ok) and bool(np.all(np.isfinite(v))) and bool(np.all(np.isfinite(j)))
            if not valid:
                reason = "Numerical solve or derivative failed."
        except (ValueError, RuntimeError, ArithmeticError) as exc:
            reason = str(exc)
        finally:
            if release_caches:
                # The local map is gone and its results are host arrays. Drop
                # unreachable Python cycles, but retain compiled unit kernels:
                # clearing JAX's caches here forces expensive recompilation at
                # the next point and can increase its compiler memory peak.
                gc.collect()
        if progress is not None:
            unit = runner.document["metrics"][objective]["unit"]
            found = display_value(sign * float(v[0]) * float(scales[0]), unit) if valid else None
            outcome = (
                "failed"
                if found is None
                else f"{objective} is {found:.6g} {unit}".removesuffix(" 1")
            )
            progress(f"Design {len(history) + 1}: {outcome}.")
        history.append(
            {
                "normalized_variables": x.tolist(),
                "numerically_accepted": bool(valid),
                "reason": reason,
            }
        )
        if not valid:
            # The optimizer rejects a nonfinite trial and takes a shorter step.
            v = np.full(size, np.nan)
            j = np.full((len(v), len(names)), np.nan)
        cached_x, cached = x.copy(), (v, j)
        return cached

    # The optimizer calls this function eagerly, so the flowsheet solves on the host
    # and stays out of any trace. Its derivatives are the kernels' implicit ones.
    @jax.custom_jvp
    def trial(x: Any) -> Any:
        if isinstance(x, jax.core.Tracer):  # Only the shape matters here.
            return jnp.zeros(size)
        return jnp.asarray(point(x)[0])

    @trial.defjvp
    def _(primals: Any, tangents: Any) -> Any:
        return trial(primals[0]), jnp.asarray(point(primals[0])[1]) @ tangents[0]

    targets = np.asarray([c["target"] for c in limits]) / np.asarray(scales[1:])
    equal = np.asarray([i for i, c in enumerate(limits) if c["side"] == "equal"], dtype=int)
    bounded = np.asarray([i for i, c in enumerate(limits) if c["side"] != "equal"], dtype=int)
    direction = np.asarray([-1.0 if c["side"] == "lower" else 1.0 for c in limits])

    def excess(rows: np.ndarray) -> Any:
        return lambda x, _: direction[rows] * (trial(x)[1 + rows] - targets[rows])

    # Then only the limits that the variables move are left.
    first, slopes = point(x0)
    moving = [bool(np.any(slope)) for slope in slopes[1 + len(limits) :]]
    kept = np.asarray([True] * (1 + len(limits)) + moving)
    walls = list(itertools.compress(walls, moving))
    size, cached = int(kept.sum()), (first[kept], slopes[kept])
    strategy = _strategy(len(names), size, derivative_mode, derivative_batch_size)

    def inequalities(x: Any, _: Any) -> Any:
        return jnp.concatenate(
            [excess(bounded)(x, _), _WALL_CLEARANCE - trial(x)[1 + len(limits) :]]
        )

    # Hold the constraints well inside the tolerances that the study is judged by.
    steepest = np.max(np.abs(slopes[1 : 1 + len(limits)]), axis=1, initial=0.0) * np.asarray(
        scales[1:]
    )
    allowed = [c["tolerance"] / g for c, g in zip(limits, steepest, strict=True) if g > 0]
    solved = minimize(
        lambda x, _: trial(x)[0],
        jnp.asarray(x0),
        bounds=(0.0, 1.0),
        eq_constraints=excess(equal) if equal.size else None,
        ineq_constraints=inequalities if bounded.size or walls else None,
        tol=float(np.clip(0.1 * min(allowed, default=1.0), 1e-10, 1e-6)),
        max_iter=max_iterations,
        jit=False,
    )
    solution = np.asarray(solved.x)
    trial_values, final_derivatives = point(solution)
    status = SolveStatus(int(solved.report.status))
    optimizer: dict[str, Any] = {
        "method": "SQP",
        "success": bool(solved.converged),
        "status": status.name.lower(),
        "message": _OPTIMIZER_MESSAGES.get(status, "The optimizer stopped at a failed solve."),
        "iterations": int(solved.n_iter),
        "max_iterations": max_iterations,
    }
    final_numerical = history[-1]["numerically_accepted"]
    final_values = {**values, **within(solution)}
    rejected = [
        np.asarray(h["normalized_variables"]) for h in history if not h["numerically_accepted"]
    ]
    if rejected and not optimizer["success"]:
        # The optimizer can't see a limit that makes a trial fail. Say which one it ran into.
        nearest = within(min(rejected, key=lambda x: float(np.max(np.abs(x - solution)))))
        try:
            reason = failure_reason(runner.run(_overrides(runner, {**values, **nearest})))
        except (ValueError, RuntimeError, ArithmeticError) as exc:
            reason = str(exc)
        if reason:
            optimizer["message"] += f" A trial next to it failed: {reason}."
    if release_caches:
        jax.clear_caches()
        gc.collect()
    try:
        candidate = runner.run(_overrides(runner, final_values))
    except (ValueError, RuntimeError, ArithmeticError) as exc:
        result = StudyResult(
            sealed(
                "optimization",
                {
                    "case_id": runner.case.case_id,
                    "accepted": False,
                    "baseline_id": baseline.run_id,
                    "candidate_id": None,
                    "derivatives": strategy,
                    "variables": list(names),
                    "objective": objective,
                    "sense": sense,
                    "release_caches": release_caches,
                    "constraints": constraints or [],
                    "history": history,
                    "error": str(exc),
                    "error_type": type(exc).__name__,
                    "optimizer": optimizer,
                },
            ),
            (baseline,),
        )
        if workspace is not None:
            result.save(workspace)
        return result
    # A shadow price is the derivative of the best objective with respect to a limit.
    shadow = np.zeros(len(limits))
    shadow[equal] = solved.multipliers.equality
    shadow[bounded] = solved.multipliers.inequality[: bounded.size]
    units = {k: m["unit"] for k, m in runner.document["metrics"].items()}

    def price(slope: float, unit: str) -> dict[str, Any]:
        value = sign * float(scales[0]) * slope
        ratio = unit_for(unit).factor / unit_for(units[objective]).factor
        return {
            "shadow_price_si": value,
            "shadow_price": value * ratio,
            "shadow_price_unit": f"({units[objective]})/({unit} increment)",
        }

    feasibility = []
    for i, c in enumerate(limits):
        value = candidate.to_dict()["metrics"][c["metric"]]["value_si"]
        violation = (
            math.inf
            if value is None
            else abs(value - c["target"])
            if c["side"] == "equal"
            else max(c["target"] - value, 0)
            if c["side"] == "lower"
            else max(value - c["target"], 0)
        )
        feasibility.append(
            {
                **c,
                "violation_si": violation,
                "accepted": violation <= c["tolerance"],
                **price(-direction[i] * shadow[i] / float(scales[1 + i]), units[c["metric"]]),
            }
        )
    active_bounds = [
        {"variable": k, "bound": side, **price(slope * float(m[i]) / float(span[i]), p.unit)}
        for i, k in enumerate(names)
        for p in (runner.parameters[k],)
        for side, slope, m in (
            ("lower", 1.0, solved.multipliers.lower),
            ("upper", -1.0, solved.multipliers.upper),
        )
        if float(m[i]) > 0
    ]
    operating_limits = [
        {
            "unit": d.name,
            "limit": pressure_limits(d, initialization.streams, values)[i][0],
            "left_si": float(left) * typical,
            "active": bool(m > 0),
        }
        for (d, i), left, m in zip(
            walls,
            trial_values[1 + len(limits) :],
            solved.multipliers.inequality[bounded.size :],
            strict=True,
        )
    ]
    # Re-solving the final candidate cold makes a seed-dependent branch change
    # visible. Numerical trial metrics cannot silently replace the audited run.
    trial_metrics = trial_values[: 1 + len(limits)] * np.asarray(scales)
    trial_metrics[0] *= sign
    initialization_checks = []
    for i, metric in enumerate([objective, *(c["metric"] for c in limits)]):
        cold = candidate.to_dict()["metrics"][metric]["value_si"]
        warm = float(trial_metrics[i])
        tolerance = 1e-6 * float(scales[i])
        initialization_checks.append(
            {
                "metric": metric,
                "trial_si": warm,
                "cold_start_si": cold,
                "tolerance_si": tolerance,
                "accepted": cold is not None and abs(warm - cold) <= tolerance,
            }
        )
    valid = (
        optimizer["success"]
        and final_numerical
        and candidate.accepted
        and all(c["accepted"] for c in feasibility)
        and bool(np.all(np.isfinite(final_derivatives)))
        and all(c["accepted"] for c in initialization_checks)
    )
    result = StudyResult(
        sealed(
            "optimization",
            {
                "case_id": runner.case.case_id,
                "accepted": valid,
                "baseline_id": baseline.run_id,
                "candidate_id": candidate.run_id,
                "candidate_failure": failure_reason(candidate),
                "derivatives": strategy,
                "initialization": "accepted_baseline; final candidate starts cold",
                "initialization_checks": initialization_checks,
                "variables": list(names),
                "objective": objective,
                "sense": sense,
                "release_caches": release_caches,
                "constraints": constraints or [],
                "optimizer": optimizer,
                "feasibility": feasibility,
                "active_bounds": active_bounds,
                "operating_limits": operating_limits,
                "history": history,
                "comparison": compare_runs(baseline, candidate),
                "scope": (
                    "Local constrained optimum candidate; only final and baseline "
                    "points receive full physical audits. No global optimality claim."
                ),
            },
        ),
        (baseline, candidate),
    )
    if workspace is not None:
        result.save(workspace)
    return result
