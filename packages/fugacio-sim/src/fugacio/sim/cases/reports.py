"""Markdown reports of saved runs, studies, and comparisons, from their records alone."""

from __future__ import annotations

import csv
import io
import itertools
import math
import re
from typing import Any

from fugacio.sim.cases.quantities import UNITS, is_temperature
from fugacio.sim.cases.results import NO_INLET, CaseRun, verify_artifact
from fugacio.sim.unit_limits import unlikely_state
from fugacio.thermo.components import get
from fugacio.thermo.diagnostics import SolveStatus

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


#: What the status of a failed solve or a bad stream means to a reader of the report.
_STATUS_TEXT = {status.name.lower(): status.meaning for status in SolveStatus} | {
    "invalid_stream": "has no valid state"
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
    # A unit without a finite result usually follows one that has another reason to fail.
    nonfinite = SolveStatus.NONFINITE.name.lower()
    specific = {k: v for k, v in failed.items() if v.get("status", nonfinite) != nonfinite}
    for name, item in (specific or failed).items():
        label = name.replace(":", " ")
        if item.get("issues"):
            reasons.append(f"{label}: {'; '.join(item['issues'])}")
        else:
            text = _STATUS_TEXT.get(str(item.get("status")), "")
            reasons.append(f"{label} {text}".rstrip())
    return ", ".join(reasons[:6]) + (" (and more)" if len(reasons) > 6 else "")


def failure_reason(run: CaseRun) -> str:
    """Name the checks that a run fails, and why.

    Args:
        run: The run.

    Returns:
        One sentence fragment, empty if every check passed.
    """
    checks = run.to_dict()["checks"]
    failed = {k: v for k, v in checks.items() if not v["accepted"]}
    # A failed solve makes the later checks fail as well; it's the cause. An operating limit
    # that a unit breaks explains the failure better than its solver does.
    if "numerical" in failed:
        broken = {
            k: v
            for k, v in failed.get("unit_operating_limits", {}).get("units", {}).items()
            if not v["accepted"] and NO_INLET not in v["issues"]
        }
        if broken:
            failed = {"unit_operating_limits": {"units": broken}}
        else:
            failed = {"numerical": failed["numerical"]}
    return "; ".join(
        f"{name.replace('_', ' ')} check: {_failure_detail(check)}"
        for name, check in failed.items()
    )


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
    if d["parameters"]:
        lines += ["", "## Parameters", ""]
        rows = [
            [k, p["unit"], "specification" if p["manipulated"] else "input", _number(p["value"])]
            for k, p in d["parameters"].items()
        ]
        lines += _table(["Parameter", "Unit", "Set by", "Value"], rows, numeric=1)
    components = list(d["case"]["components"])
    molar_masses = [get(c).mw * 1e-3 for c in components]
    unlikely = [
        f"- Stream {_cell(k)}: {phrase}."
        for k, st in d["streams"].items()
        for phrase in unlikely_state(components, t=st["temperature_k"], p=st["pressure_pa"])
    ]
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
    if unlikely:
        lines += ["", "These states are unlikely. Check the units of the inputs:", "", *unlikely]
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
        "The physical check covers: " + d["checks"]["physical"]["scope"],
        "",
        d["checks"]["economics"]["scope"],
        "",
        (
            "These checks show that the solution is consistent. They don't show that the models "
            "match a real plant."
        ),
        "",
    ]
    if "reaction_evidence" in d:
        lines += [d["reaction_evidence"]["scope"], ""]
    lines += ["- " + _cell(a) for a in d["parameter_evidence"].get("assumptions", [])]
    lines += ["- " + _cell(u["assumption"]) for u in d["units"].values() if "assumption" in u]
    return _aligned(lines)


def artifact_csv(artifact: dict[str, Any]) -> str:
    """The streams of a run, or the points of a sweep, as a table for a spreadsheet.

    Args:
        artifact: The verified artifact of a run or a sweep.

    Returns:
        Comma-separated values, with units in the header and full precision. A value that a
        failed solve doesn't have is empty.

    Raises:
        ValueError: For any other kind of artifact.
    """
    data = verify_artifact(artifact)
    rows: list[dict[str, Any]]
    if data["kind"] == "run":
        components = data["case"]["components"]
        rows = [
            {
                "stream": name,
                "flow, mol/s": s["flow_mol_s"],
                "temperature, K": s["temperature_k"],
                "pressure, Pa": s["pressure_pa"],
                "vapor fraction": s.get("vapor_fraction"),
                "enthalpy, W": s["enthalpy_flow_w"],
                **{
                    f"{c}, mol/s": n
                    for c, n in zip(components, s["component_flow_mol_s"], strict=True)
                },
            }
            for name, s in data["streams"].items()
        ]
    elif data["kind"] == "sweep":
        rows = []
        for point in data["points"]:
            row: dict[str, Any] = {"accepted": point["accepted"]}
            for name, q in point["parameters"].items():
                given = q if isinstance(q, dict) else {"value": q, "unit": "1"}
                row[name if given["unit"] == "1" else f"{name}, {given['unit']}"] = given["value"]
            for name, m in point.get("metrics", {}).items():
                row[name if m["unit"] == "1" else f"{name}, {m['unit']}"] = m["value"]
            rows.append(row)
    else:
        raise ValueError(f"only a run or a sweep has a table to export, not a {data['kind']}")
    text = io.StringIO()
    # The first point of a sweep can lack the metrics of a later one.
    header = list(dict.fromkeys(name for row in rows for name in row))
    writer = csv.DictWriter(text, header, lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return text.getvalue()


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
        if change is not None:
            shown = f"{100 * change:+.3g}%"
        elif m["delta_si"] is not None and is_temperature(m["unit"]):
            shown = f"{m['delta_si'] / UNITS[m['unit']].factor:+.3g} {m['unit']}"
        else:
            shown = "unavailable"
        metrics.append(
            [
                name,
                m["unit"],
                _number(m["baseline"]),
                _number(m["candidate"]),
                shown,
            ]
        )
    changed = [what for what in ("package", "solver", "policy") if data.get(f"{what}_changed")]
    labels = {
        "package": "property package",
        "solver": "solver settings",
        "policy": "acceptance policy",
    }
    others = [f"The runs differ in their {labels[what]}." for what in changed]
    return [
        *(["\n".join(others), ""] if others else []),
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
            if item.get("error"):
                notes.append(f"- {item['parameter']}: {item['error']}")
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
    notes = list(dict.fromkeys(notes))
    return [*_table(header, rows, numeric=2), *(["", *notes] if notes else [])]


def _optimization(data: dict[str, Any]) -> list[str]:
    optimizer = data["optimizer"]
    goal = "Minimize" if data["sense"] == "min" else "Maximize"
    lines = [f"{goal} {data['objective']}. {optimizer['message']}", ""]
    if "comparison" not in data:
        return [*lines, f"The final design failed: {data['error']}"]
    if data.get("candidate_failure"):
        lines += [f"The final design failed: {data['candidate_failure']}.", ""]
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
    for limit in data["operating_limits"]:
        if limit["active"]:
            lines += [f"The design is at a limit of {limit['unit']}: {limit['limit']}.", ""]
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
