"""Every kind of failed unit gives a run with a readable report, not an exception."""

from __future__ import annotations

import re
from typing import Any

import pytest

from fugacio.sim.cases import CaseRunner, ProcessCase, compare_runs, sweep
from fugacio.sim.cases.examples import example_case
from fugacio.sim.cases.reports import failure_reason, render_artifact

PAIR, HALF = ["propane", "n-butane"], [0.5, 0.5]
ISOMERS, PURE = ["n-butane", "isobutane"], [1, 0]


def q(value: float, unit: str) -> dict[str, Any]:
    return {"value": value, "unit": unit}


def feed(t: float, *, p: float = 1.0, z: list[float] = HALF) -> dict[str, Any]:
    return {"flow": q(10, "mol/s"), "z": z, "temperature": q(t, "K"), "pressure": q(p, "bar")}


def rows(report: str) -> list[str]:
    """The lines of a report, without the padding that aligns its tables."""
    return [re.sub(r" +", " ", line) for line in report.splitlines()]


REACTIONS = {
    "isomers": {
        "phase": "vapor",
        "reactions": [
            {
                "name": "isomerization",
                "nu": [-1, 1],
                "rate": {
                    "k_forward": q(1, "mol/(m3 s)"),
                    "reference_temperature": q(300, "K"),
                },
            }
        ],
    }
}
COOLED = {"reaction_set": "isomers", "duty": q(-1e9, "W")}
UNMET = "unit u can't meet its specification"


@pytest.mark.parametrize(
    "kind,settings,feeds,reason",
    [
        ("heater", {"duty": q(-1e9, "W")}, [feed(300)], UNMET),
        ("heater", {"t_out": q(320, "K"), "dp": q(2, "bar")}, [feed(300)], "leaves no pressure"),
        ("heater", {"vapor_fraction": 0.5}, [feed(300, p=100)], "found no separate phases"),
        ("valve", {"p_out": q(5, "bar")}, [feed(300)], "without shaft work can't raise pressure"),
        ("pump", {"p_out": q(5, "bar")}, [feed(300)], "requires a liquid inlet"),
        ("pump", {"p_out": q(0.5, "bar")}, [feed(200)], "at least the inlet pressure"),
        ("compressor", {"p_out": q(0.5, "bar")}, [feed(300)], "at least the inlet pressure"),
        ("turbine", {"p_out": q(5, "bar")}, [feed(300)], "at most the inlet pressure"),
        ("flash", {"duty": q(-1e9, "W"), "p": q(1, "bar")}, [feed(300)], UNMET),
        ("mixer", {"p": q(5, "bar")}, [feed(300)], "without shaft work can't raise pressure"),
        (
            "component_separator",
            {"split_to_top": [1, 0], "top_p": q(9, "bar")},
            [feed(300)],
            "without shaft work can't raise pressure",
        ),
        ("heat_exchanger", {"duty": q(1e8, "W")}, [feed(400), feed(250)], UNMET),
        ("heat_exchanger", {"ua": q(100, "W/K")}, [feed(300), feed(400)], UNMET),
        (
            "column",
            {
                "n_stages": 6,
                "feed_stages": [3],
                "p": q(8, "bar"),
                "specs": [
                    {"kind": "distillate_rate", "value": q(50, "mol/s")},
                    {"kind": "reflux_ratio", "value": 2},
                ],
            },
            [feed(320, p=9)],
            "the distillate rate, 50 mol/s, must be below the 10 mol/s fed",
        ),
        ("stoichiometric_reactor", {"nu": [-1, 1], "key": "n-butane", "conversion": 0.5}, 0, ""),
        ("equilibrium_reactor", COOLED, 0, "unit u "),
        ("cstr", {**COOLED, "volume": q(1, "m3")}, 0, "unit u "),
        ("pfr", {**COOLED, "volume": q(1, "m3")}, 0, "unit u "),
        (
            "reactive_flash",
            {"reaction_set": "isomers", "t": q(4000, "K"), "p": q(1, "bar")},
            0,
            "is outside the range of the property model",
        ),
    ],
)
def test_a_failed_unit_is_reported_with_its_reason(kind, settings, feeds, reason):
    if not feeds:  # A reactor.
        feeds = [feed(400, z=PURE)]
        if kind == "stoichiometric_reactor":
            settings, reason = {**settings, "duty": q(-1e9, "W")}, UNMET
    two = kind in ("flash", "component_separator", "heat_exchanger", "column", "reactive_flash")
    names = [f"feed{i}" for i in range(len(feeds))]
    reactive = feeds[0]["z"] is PURE
    case = {
        "schema_version": 1,
        "name": "failure",
        "components": ISOMERS if reactive else PAIR,
        "property_package": {"method": "pr"},
        "feeds": dict(zip(names, feeds, strict=True)),
        "units": [
            {
                "name": "u",
                "kind": kind,
                "inlets": names,
                "outlets": ["a", "b"] if two else ["a"],
                "settings": settings,
            }
        ],
        "metrics": {"heat": {"expression": {"unit": "u", "property": "heat"}, "unit": "kW"}},
        **({"reaction_sets": REACTIONS} if reactive else {}),
    }
    run = CaseRunner(ProcessCase.from_dict(case)).run()
    failures = [line for line in rows(run.markdown()) if "| failed: " in line]
    assert not run.accepted
    assert any(reason in line for line in failures), failures
    if kind == "column":
        # The unit gives its own reason, not only that it can't work with the input.
        assert any("| numerical |" in line and reason in line for line in failures), failures


def test_a_feed_with_an_impossible_enthalpy_is_reported():
    case = example_case().to_dict()
    case["feeds"]["feed"].pop("temperature")
    case["feeds"]["feed"]["enthalpy"] = q(1e9, "J/mol")
    run = CaseRunner(ProcessCase.from_dict(case)).run()
    assert not run.accepted
    assert "feed has no valid state" in run.markdown()


def test_reports_and_comparisons_describe_a_failure():
    case = example_case().to_dict()
    good = CaseRunner(ProcessCase.from_dict(case))
    case["units"][0]["settings"]["dp"] = q(500, "bar")
    bad = CaseRunner(ProcessCase.from_dict(case))
    comparison = render_artifact(compare_runs(good.run(), bad.run()))
    assert "The candidate failed its checks." in comparison
    assert "| duty | kW | 2.0363243 | unavailable | unavailable |" in rows(comparison)
    assert "duty has no finite value" in bad.run().markdown()
    study = sweep(good, {"temperature": [q(340, "K"), q(500, "K")]})
    lines = rows(study.markdown())
    assert "| failed | 500 K | unavailable | unavailable | unavailable |" in lines
    assert "- Point 2: parameters.temperature: 500 K is above its upper bound of 400 K" in lines


def test_a_failed_point_of_a_sweep_says_why():
    case = example_case().to_dict()
    case["parameters"]["drop"] = {"value": 0, "lower": 0, "upper": 500, "unit": "bar"}
    case["units"][0]["settings"]["dp"] = {"parameter": "drop"}
    runner = CaseRunner(ProcessCase.from_dict(case))
    grid = {"drop": [q(0, "bar"), q(400, "bar")]}
    study = sweep(runner, grid)
    good, bad = study.artifact["points"]
    assert "error" not in good
    assert "heater: the pressure drop leaves no pressure" in bad["error"]
    assert f"Point 2: {bad['error']}" in render_artifact(study.artifact)


def test_the_unit_that_fails_first_is_named_with_its_limit():
    """The heater after the pump was blamed too, as a unit that converged."""
    document = example_case().to_dict()
    pump = {"kind": "pump", "name": "pump", "inlets": ["feed"], "outlets": ["pumped"]}
    document["units"][0]["inlets"] = ["pumped"]
    document["units"].insert(0, pump | {"settings": {"p_out": q(5, "bar")}})
    run = CaseRunner(ProcessCase.from_dict(document)).run()
    reason = failure_reason(run)
    assert reason.startswith("unit operating limits check: pump: the liquid-pump model requires")
    assert "heater" not in reason
    reports = run.to_dict()["checks"]["numerical"]["reports"]
    assert all(r["converged"] == (r["status"] == "converged") for r in reports.values())


def test_a_comparison_names_what_else_differs():
    case = example_case().to_dict()
    first = CaseRunner(ProcessCase.from_dict(case)).run()
    assert "The runs differ" not in render_artifact(compare_runs(first, first))
    case["property_package"] = {"method": "srk"}
    second = CaseRunner(ProcessCase.from_dict(case)).run()
    report = render_artifact(compare_runs(first, second))
    assert "The runs differ in their property package." in report
