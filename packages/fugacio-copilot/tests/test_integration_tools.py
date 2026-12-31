"""Copilot tools for the heat-integration layer (targets, curves, optimum, network)."""

import pytest

from fugacio.copilot import call_tool, summarize_heat_integration, tool_schemas

# The textbook four-stream problem, expressed as tool-call JSON.
FOUR_STREAM = [
    {"name": "C1", "t_supply": 293.15, "t_target": 408.15, "cp": 2.0, "h": 1.0},
    {"name": "H1", "t_supply": 443.15, "t_target": 333.15, "cp": 3.0, "h": 1.0},
    {"name": "C2", "t_supply": 353.15, "t_target": 413.15, "cp": 4.0, "h": 1.0},
    {"name": "H2", "t_supply": 423.15, "t_target": 303.15, "cp": 1.5, "h": 1.0},
]


def test_integration_tools_are_registered() -> None:
    names = {s["name"] for s in tool_schemas()}
    assert names >= {
        "heat_integration_targets",
        "composite_curves",
        "optimum_dt_min",
        "heat_exchanger_network",
    }


def test_heat_integration_targets_four_stream() -> None:
    out = call_tool("heat_integration_targets", {"streams": FOUR_STREAM, "dt_min": 10.0})
    assert out["hot_utility_w"] == pytest.approx(20.0, abs=1e-6)
    assert out["cold_utility_w"] == pytest.approx(60.0, abs=1e-6)
    assert out["pinch"]["exists"]
    assert out["pinch"]["hot_temperature_k"] == pytest.approx(363.15, abs=1e-6)
    assert out["minimum_units"] == 7
    assert out["area_target_m2"] > 0.0
    assert out["total_annual_cost_usd_yr"] > 0.0
    # The Markdown report renders the headline targets.
    md = summarize_heat_integration(out)
    assert "Heat integration" in md
    assert "Pinch" in md


def test_targets_accept_duty_instead_of_cp() -> None:
    streams = [
        {"name": "H", "t_supply": 473.15, "t_target": 373.15, "duty": 200.0},
        {"name": "C", "t_supply": 353.15, "t_target": 453.15, "duty": 200.0},
    ]
    out = call_tool("heat_integration_targets", {"streams": streams, "dt_min": 20.0})
    # Equal-duty, equal-CP streams fully overlap: a threshold problem.
    assert not out["pinch"]["exists"]


def test_composite_curves_tool() -> None:
    out = call_tool("composite_curves", {"streams": FOUR_STREAM, "dt_min": 10.0})
    assert out["minimum_approach_k"] == pytest.approx(10.0, abs=1e-6)
    # The points where a stream starts or ends, each once.
    assert out["hot_composite"]["temperature_k"] == [303.15, 333.15, 423.15, 443.15]
    assert out["hot_composite"]["enthalpy_w"] == pytest.approx([0.0, 45.0, 450.0, 510.0])
    assert len(out["grand_composite"]["net_heat_flow_w"]) >= 2


def test_optimum_dt_min_tool() -> None:
    out = call_tool(
        "optimum_dt_min",
        {"streams": FOUR_STREAM, "dt_min_low": 1.0, "dt_min_high": 40.0, "area_cost_b": 800.0},
    )
    assert 1.0 <= out["optimal_dt_min_k"] <= 40.0
    assert out["total_annual_cost_usd_yr"] > 0.0


def test_heat_exchanger_network_tool() -> None:
    out = call_tool("heat_exchanger_network", {"streams": FOUR_STREAM, "dt_min": 10.0})
    assert out["feasible"]
    assert out["achieves_minimum_utilities"]
    assert out["hot_utility_w"] == pytest.approx(20.0, abs=1e-6)
    assert out["minimum_approach_k"] >= 10.0 - 1e-6
    assert len(out["exchangers"]) == out["number_of_units"]
    kinds = {e["kind"] for e in out["exchangers"]}
    assert kinds <= {"process", "heater", "cooler"}


def test_network_tool_rejects_streams_without_cp_or_duty() -> None:
    with pytest.raises(ValueError, match="needs either 'cp' or 'duty'"):
        call_tool(
            "heat_exchanger_network",
            {"streams": [{"name": "X", "t_supply": 373.15, "t_target": 323.15}], "dt_min": 10.0},
        )


def test_a_utility_has_to_be_hot_or_cold_enough() -> None:
    """High-pressure steam at 526 K was priced for heating a stream to 900 K."""
    hot = [{"name": "C", "t_supply": 300.0, "t_target": 900.0, "cp": 1000.0}]
    out = call_tool("heat_integration_targets", {"streams": hot, "dt_min": 10.0})
    assert out["hot_utility"] == "fired_heat"
    assert out["lowest_hot_utility_temperature_k"] == pytest.approx(910.0)
    with pytest.raises(ValueError, match=r"hp_steam is at 526.4 K.*910 K or hotter; choose"):
        call_tool(
            "heat_integration_targets",
            {"streams": hot, "dt_min": 10.0, "hot_utility": "hp_steam"},
        )
    cold = [{"name": "H", "t_supply": 300.0, "t_target": 200.0, "cp": 1000.0}]
    out = call_tool("heat_integration_targets", {"streams": cold, "dt_min": 10.0})
    assert out["cold_utility"] is None and out["total_annual_cost_usd_yr"] is None
    assert "cold enough" in out["note"]
    assert "Heat integration" in summarize_heat_integration(out)


def test_optimum_dt_min_uses_a_utility_that_works() -> None:
    streams = [
        {"name": "H", "t_supply": 400.0, "t_target": 320.0, "cp": 2000.0},
        {"name": "C", "t_supply": 310.0, "t_target": 450.0, "cp": 3000.0},
    ]
    out = call_tool("optimum_dt_min", {"streams": streams, "dt_min_low": 2.0})
    # Medium-pressure steam works for an approach of up to 7.2 K, but the best one is larger.
    assert out["hot_utility"] == "hp_steam"
    assert 457.2 < 450.0 + out["optimal_dt_min_k"] <= 526.4
