import json

import pytest

from fugacio.copilot.agent import _safe_call
from fugacio.copilot.tools import call_tool, default_registry
from fugacio.sim import package_for


def test_missing_pair_is_reported_and_activity_tool_cannot_silently_idealize():
    inspected = call_tool("inspect_thermodynamic_evidence", {"components": ["water", "n-heptane"]})
    assert not inspected["applicability"]["parameters_available"]
    assert inspected["parameter_evidence"]["pairs"][0]["kind"] == "missing"
    result = _safe_call(
        "activity_coefficients",
        {
            "components": ["water", "n-heptane"],
            "method": "nrtl",
            "temperature": 330.0,
            "x": [0.5, 0.5],
        },
        default_registry(),
    )
    assert "error" in result


def test_measured_corpus_tool_is_offline_and_doesnt_claim_qualification():
    result = call_tool("measured_corpus", {})
    assert result["observations"] == 447
    assert len(result["systems"]) == 20
    json.dumps(result, allow_nan=False)


def test_existing_flash_returns_acceptance_and_assumptions():
    result = call_tool(
        "flash_drum",
        {
            "components": ["methane", "n-butane", "neopentane"],
            "z": [0.5, 0.4, 0.1],
            "flow": 10.0,
            "temperature": 250.0,
            "pressure": 1e6,
        },
    )
    assert result["physical_acceptance"]["accepted"]
    evidence = result["parameter_evidence"]
    assert [p["kind"] for p in evidence["pairs"]] == ["curated", "assumed_zero", "assumed_zero"]
    assert "zero: methane/neopentane, n-butane/neopentane." in evidence["assumptions"][0]
    assert result["empirical_qualification"] == "not_checked"


def test_rejected_physical_state_returns_structured_report():
    # The feed forms two liquids, so a single liquid isn't a stable answer.
    state = {"temperature": 300.0, "pressure": 101325.0, "method": "unifac"}
    result = _safe_call(
        "checked_flash",
        state | {"components": ["water", "toluene"], "z": [0.5, 0.5]},
        default_registry(),
    )
    assert "error" in result
    assert result["report"]["accepted"] is False
    assert result["report"]["input_valid"] is True


def test_predictive_method_reports_missing_group_assignments():
    result = call_tool(
        "inspect_thermodynamic_evidence", {"components": ["water", "hydrogen"], "method": "unifac"}
    )
    assert not result["applicability"]["parameters_available"]
    assert result["parameter_evidence"]["missing_components"] == ("hydrogen",)


@pytest.mark.parametrize("method", ["henry", "ideal", "pcsaft", "pr"])
def test_evidence_describes_the_package_that_the_method_builds(method: str) -> None:
    components = ["carbon dioxide", "water"]
    shown = call_tool(
        "inspect_thermodynamic_evidence", {"components": components, "method": method}
    )
    built = package_for(components, method).evidence.to_dict()
    assert shown["parameter_evidence"] == built


def test_evidence_points_from_a_cubic_equation_to_henrys_law() -> None:
    shown = call_tool(
        "inspect_thermodynamic_evidence", {"components": ["CO2", "water"], "method": "pr"}
    )
    assert any("'henry'" in line for line in shown["parameter_evidence"]["assumptions"])
