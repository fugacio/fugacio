"""Markdown reports of saved runs, studies, and comparisons, from their records alone."""

from __future__ import annotations

import itertools
import math
import re
from typing import Any

from fugacio.sim.cases.results import CaseRun, verify_artifact
from fugacio.thermo.components import get

_BAR = re.compile(r"(?<!\\)\|")


def _cell(value: Any) -> str:
    return str(value).replace("|", "\\|").replace("\n", " ")


def _table(header: list[str], rows: list[list[Any]], *, numeric: int = 0) -> list[str]:
    """Lay out a Markdown table whose last ``numeric`` columns align right."""
    rule = ["---"] * (len(header) - numeric) + ["---:"] * numeric
    return [f"| {' | '.join(map(_cell, row))} |" for row in (header, rule, *rows)]


def _aligned(lines: list[str]) -> str:
    """Join a report's lines, padding each table so that it also reads as plain text."""
    done: list[str] = []
    for is_table, group in itertools.groupby(lines, lambda line: line.startswith("| ")):
        if not is_table:
            done.extend(group)
            continue
        rows = [[c.strip() for c in _BAR.split(line)[1:-1]] for line in group]
        right = [cell.endswith(":") for cell in rows[1]]
        widths = [max(map(len, column)) for column in zip(*rows, strict=True)]
        for i, row in enumerate(rows):
            if i == 1:
                cells = ["-" * (w - r) + ":" * r for w, r in zip(widths, right, strict=True)]
            else:
                cells = [
                    cell.rjust(w) if r else cell.ljust(w)
                    for cell, w, r in zip(row, widths, right, strict=True)
                ]
            done.append(f"| {' | '.join(cells)} |")
    return "\n".join(done) + "\n"


def _number(value: Any) -> str:
    finite = isinstance(value, int | float) and math.isfinite(value)
    return f"{value:.8g}" if finite else "unavailable"


#: What a failed solve's status means to a reader of the report.
_STATUS_TEXT = {
    "max_iterations": "didn't converge",
    "nonfinite": "has no finite solution",
    "singular": "has a singular system of equations",
    "stalled": "stopped before it converged",
    "invalid_input": "can't work with this input",
    "infeasible": "can't meet its specification",
    "out_of_domain": "is outside the range of the property model",
    "trivial": "found no separate phases",
    "invalid_stream": "has no valid state",
}


def _failure_detail(check: dict[str, Any]) -> str:
    """The first-level causes of a failed check, named for a reader."""
    reasons = [str(check["error"])] if "error" in check else list(check.get("issues", []))
    failed = {
        name: item
        for group in ("units", "reports", "streams", "boundaries", "results")
        for name, item in check.get(group, {}).items()
        if not (item.get("accepted", True) and item.get("converged", True))
    }
    # A failed unit leaves undefined streams and closures behind; name the cause alone.
    for prefix in ("unit:", "stream:"):
        cause = {k: v for k, v in failed.items() if k.startswith(prefix)}
        if cause:
            failed = cause
            break
    for name, item in failed.items():
        label = name.replace(":", " ")
        if item.get("issues"):
            reasons.append(f"{label}: {'; '.join(item['issues'])}")
        else:
            text = _STATUS_TEXT.get(str(item.get("status")), "")
            reasons.append(f"{label} {text}".rstrip())
    return ", ".join(reasons[:6]) + (" (and more)" if len(reasons) > 6 else "")


def render_report(run: CaseRun) -> str:
    """Render only recorded values, keeping qualification and acceptance distinct.

    Args:
        run: The run.

    Returns:
        The report, in Markdown.
    """
    d = run.to_dict()
    lines = [
        f"# {_cell(d['case']['name'])}",
        "",
        f"Run `{run.run_id}`",
        "",
        f"Process acceptance: **{'passed' if run.accepted else 'failed'}**. "
        f"Backend: `{d['solver']['backend']}`.",
        f"Column linear solver: `{d['solver']['column_solver']}`. "
        f"Process linear solver: `{d['solver']['plant_solver']}`.",
        "",
        "| Check | Result |",
        "| --- | --- |",
    ]
    for k, v in d["checks"].items():
        result = "passed" if v["accepted"] else "failed"
        detail = "" if v["accepted"] else _failure_detail(v)
        lines.append(f"| {_cell(k)} | {result}{': ' + _cell(detail) if detail else ''} |")
    lines += [
        "",
        "## Metrics",
        "",
        "| Metric | Value | Unit | Source |",
        "| --- | ---: | --- | --- |",
    ]
    for k, m in d["metrics"].items():
        value = f"{m['value']:.8g}" if m["value"] is not None else "unavailable"
        lines.append(f"| {_cell(k)} | {value} | {_cell(m['unit'])} | {_cell(m['source'])} |")
    components = list(d["case"]["components"])
    molar_masses = [get(c).mw * 1e-3 for c in components]
    lines += [
        "",
        "## Streams",
        "",
        "Mole fractions follow the case component order; the vapor fraction is molar.",
        "",
        "| Stream | mol/s | kg/s | K | Pa | Vapor fraction | "
        + " | ".join(f"x {_cell(c)}" for c in components)
        + " | Enthalpy, W |",
        "| --- | ---: | ---: | ---: | ---: | ---: | "
        + " | ".join("---:" for _ in components)
        + " | ---: |",
    ]
    for k, st in d["streams"].items():
        flows = st["component_flow_mol_s"]
        # A failed solve has no flows, and JSON holds them as nulls.
        mass = (
            None if None in flows else sum(n * m for n, m in zip(flows, molar_masses, strict=True))
        )
        fractions = st["mole_fractions"] or [None] * len(components)
        values = [
            _number(st["flow_mol_s"]),
            _number(mass),
            _number(st["temperature_k"]),
            _number(st["pressure_pa"]),
            _number(st.get("vapor_fraction")),
            *(_number(v) for v in fractions),
            _number(st["enthalpy_flow_w"]),
        ]
        lines.append(f"| {_cell(k)} | " + " | ".join(values) + " |")
    lines += [
        "",
        "## Transfers",
        "",
        "Heat and shaft work are positive into the fluid.",
        "",
        "| Unit | Heat, W | Work, W |",
        "| --- | ---: | ---: |",
    ]
    lines += [
        f"| {_cell(k)} | {_number(u['heat_w'])} | {_number(u['work_w'])} |"
        for k, u in d["units"].items()
    ]
    lines += [
        "",
        "## Evidence and limits",
        "",
        f"Empirical qualification: `{d['qualification']['status']}`. {d['qualification']['scope']}",
        "",
        d["checks"]["physical"]["scope"],
        "",
        d["checks"]["economics"]["scope"],
        "",
        (
            "Unknown validation ranges remain unknown. Process acceptance "
            "doesn't qualify an entire plant or property-model family."
        ),
        "",
    ]
    if "reaction_evidence" in d:
        lines += [d["reaction_evidence"]["scope"], ""]
    lines += ["- " + _cell(a) for a in d["parameter_evidence"].get("assumptions", [])]
    lines += ["- " + _cell(u["assumption"]) for u in d["units"].values() if "assumption" in u]
    return _aligned(lines)


def _quantity(value: Any, unit: str | None) -> str:
    shown = _number(value)
    return shown if unit in (None, "1") or shown == "unavailable" else f"{shown} {unit}"


def _passed(value: Any) -> str:
    return "passed" if value else "failed"


def _comparison(data: dict[str, Any]) -> list[str]:
    parameters = [
        [
            name,
            _quantity(p["baseline"], p["baseline_unit"]),
            _quantity(p["candidate"], p["candidate_unit"]),
        ]
        for name, p in data["parameters"].items()
    ]
    metrics = []
    for name, m in data["metrics"].items():
        change = m["relative_change"]
        metrics.append(
            [
                name,
                m["unit"],
                _number(m["baseline"]),
                _number(m["candidate"]),
                "unavailable" if change is None else f"{100 * change:+.3g}%",
            ]
        )
    return [
        "## Parameters",
        "",
        *_table(["Parameter", "Baseline", "Candidate"], parameters, numeric=2),
        "",
        "## Metrics",
        "",
        *_table(["Metric", "Unit", "Baseline", "Candidate", "Change"], metrics, numeric=3),
    ]


def _sweep(data: dict[str, Any]) -> list[str]:
    names = list(data["grid"])
    # A point with an invalid input has no metrics, so take the units from the others.
    units = {k: m["unit"] for p in data["points"] for k, m in p.get("metrics", {}).items()}
    rows = [
        [
            _passed(point["accepted"]),
            *(
                _quantity(q["value"], q["unit"]) if isinstance(q, dict) else _number(q)
                for q in (point["parameters"][k] for k in names)
            ),
            *(_number(point.get("metrics", {}).get(k, {}).get("value")) for k in units),
        ]
        for point in data["points"]
    ]
    header = ["Checks", *names, *(f"{k}, {u}" for k, u in units.items())]
    lines = _table(header, rows, numeric=len(names) + len(units))
    errors = [f"- Point {i}: {p['error']}" for i, p in enumerate(data["points"], 1) if "error" in p]
    return [*lines, *(["", *errors] if errors else [])]


def _sensitivities(data: dict[str, Any]) -> list[str]:
    rows, notes = [], []
    for item in data["results"]:
        if "metrics" not in item:
            notes.append(f"- {item['parameter']}: {item['reason']}")
        for metric, m in item.get("metrics", {}).items():
            error = "unavailable" if m["relative_error"] is None else f"{m['relative_error']:.2g}"
            rows.append(
                [
                    item["parameter"],
                    metric,
                    _passed(m["accepted"]),
                    m["derivative_unit"],
                    _number(m["autodiff_display"]),
                    error,
                ]
            )
    header = ["Parameter", "Metric", "Check", "Unit", "Derivative", "Error of the check"]
    return [*_table(header, rows, numeric=2), *(["", *notes] if notes else [])]


def _optimization(data: dict[str, Any]) -> list[str]:
    optimizer = data["optimizer"]
    goal = "Minimize" if data["sense"] == "min" else "Maximize"
    lines = [f"{goal} {data['objective']}. {optimizer['message']}", ""]
    if "comparison" not in data:
        return [*lines, f"The final design failed: {data['error']}"]
    limits = [
        [
            f"{c['metric']} ({c['side']})",
            _passed(c["accepted"]),
            c["shadow_price_unit"],
            _number(c["shadow_price"]),
        ]
        for c in data["feasibility"]
    ] + [
        [
            f"{b['variable']} ({b['bound']} bound)",
            "active",
            b["shadow_price_unit"],
            _number(b["shadow_price"]),
        ]
        for b in data["active_bounds"]
    ]
    if limits:
        header = ["Limit", "State", "Unit", "Shadow price"]
        lines += ["## Limits", "", *_table(header, limits, numeric=1), ""]
    return [*lines, *_comparison(data["comparison"])]


def _profile(data: dict[str, Any]) -> list[str]:
    rows = [[p["name"], f"{p['seconds']:.3g}"] for p in data["observations"]["phases"]]
    return _table(["Phase", "Seconds"], rows, numeric=1)


_SECTIONS = {
    "comparison": _comparison,
    "sweep": _sweep,
    "sensitivities": _sensitivities,
    "optimization": _optimization,
    "profile": _profile,
}


def render_artifact(artifact: dict[str, Any]) -> str:
    """Render any verified workspace artifact as Markdown.

    A run gets the full engineering report (`render_report`), and a study or a
    comparison gets tables of its results. Nothing is recomputed.

    Args:
        artifact: The artifact.

    Returns:
        The report, in Markdown.
    """
    data = verify_artifact(artifact)
    kind = data["kind"]
    if kind == "run":
        return render_report(CaseRun.from_dict(artifact))
    lines = [f"# {kind.capitalize()}", "", f"Artifact `{data['artifact_id']}`", ""]
    for key in ("case_id", "baseline_id", "candidate_id"):
        if data.get(key):
            lines.append(f"- {key.split('_')[0].capitalize()}: `{data[key]}`")
    if kind == "comparison":
        for run in ("baseline", "candidate"):
            lines.append(f"- The {run} {_passed(data[run + '_accepted'])} its checks.")
    else:
        lines.append(f"- Study acceptance: **{_passed(data['accepted'])}**")
    lines.append("")
    # A study of a failed baseline records only the reason.
    body = [data["reason"]] if "reason" in data else _SECTIONS[kind](data)
    scope = ["", data["scope"]] if "scope" in data else []
    return _aligned([*lines, *body, *scope])
