"""Copilot tools for the dynamics & control layer (FOPDT id, PID tuning, loops)."""

import numpy as np
import pytest

from fugacio.copilot import call_tool, summarize_pid_tuning, tool_schemas


def test_dynamics_tools_are_registered() -> None:
    names = {s["name"] for s in tool_schemas()}
    assert names >= {"identify_fopdt", "tune_pid", "closed_loop_response", "recommend_pid_tuning"}


def test_identify_fopdt_recovers_synthetic_model() -> None:
    gain, tau, dead = 2.0, 5.0, 1.5
    t = np.linspace(0.0, 40.0, 160)
    y = np.where(t >= dead, gain * (1.0 - np.exp(-(t - dead) / tau)), 0.0)
    out = call_tool("identify_fopdt", {"time": t.tolist(), "response": y.tolist()})
    assert out["gain"] == pytest.approx(gain, rel=1e-2)
    assert out["tau_s"] == pytest.approx(tau, rel=5e-2)
    assert out["dead_time_s"] == pytest.approx(dead, rel=1e-1)
    assert out["r_squared"] > 0.999


def test_tune_pid_returns_gains_and_metrics() -> None:
    out = call_tool(
        "tune_pid", {"gain": 2.0, "tau": 5.0, "dead_time": 1.5, "rule": "imc", "controller": "PI"}
    )
    assert out["kc"] > 0.0
    assert out["tau_i_s"] == pytest.approx(5.0, rel=1e-6)  # IMC PI: tau_i = tau
    cl = out["closed_loop"]
    assert cl["iae"] > 0.0
    assert 0.0 <= cl["overshoot_fraction"] < 1.0
    assert cl["settling_time_s"] > 0.0


def test_tune_pid_rejects_unknown_rule() -> None:
    with pytest.raises(ValueError, match="rule must be one of imc"):
        call_tool("tune_pid", {"gain": 1.0, "tau": 1.0, "dead_time": 0.1, "rule": "magic"})


def test_closed_loop_response_reaches_setpoint() -> None:
    out = call_tool(
        "closed_loop_response",
        {
            "gain": 2.0,
            "tau": 5.0,
            "dead_time": 1.0,
            "kc": 0.9,
            "tau_i": 5.0,
            "points": 21,
        },
    )
    assert len(out["time_s"]) == 21
    assert len(out["response"]) == 21
    assert out["response"][-1] == pytest.approx(out["setpoint"], abs=2e-2)
    assert out["metrics"]["steady_state_error"] == pytest.approx(0.0, abs=2e-2)


def test_recommend_pid_tuning_picks_lowest_iae() -> None:
    out = call_tool(
        "recommend_pid_tuning", {"gain": 2.0, "tau": 5.0, "dead_time": 1.5, "controller": "PI"}
    )
    candidates = out["candidates"]
    assert len(candidates) >= 3
    best = min(candidates, key=lambda c: c["iae"])
    assert out["recommended_rule"] == best["rule"]
    # The Markdown report renders the comparison and flags the recommendation.
    md = summarize_pid_tuning(out)
    assert "PID tuning comparison" in md
    assert out["recommended_rule"] in md


def test_saturation_limits_are_respected() -> None:
    out = call_tool(
        "closed_loop_response",
        {
            "gain": 2.0,
            "tau": 5.0,
            "dead_time": 1.0,
            "kc": 50.0,
            "tau_i": 2.0,
            "output_min": 0.0,
            "output_max": 1.0,
            "points": 31,
        },
    )
    assert max(out["control"]) <= 1.0 + 1e-9
    assert min(out["control"]) >= 0.0 - 1e-9


SLOW = {"gain": 2.0, "tau": 5.0, "dead_time": 1.5}


def test_loop_that_never_settles_has_a_null_settling_time_and_a_note() -> None:
    # The output can only bring the process to 0.6.
    out = call_tool("tune_pid", SLOW | {"output_max": 0.3})["closed_loop"]
    assert out["settled"] is False and out["settling_time_s"] is None
    assert "ends at 0.6 against a setpoint of 1" in out["note"]
    # Proportional control alone leaves an offset.
    out = call_tool("closed_loop_response", SLOW | {"kc": 0.5})["metrics"]
    assert out["settled"] is False and out["steady_state_error"] == pytest.approx(0.5)


def test_no_rule_is_recommended_when_none_reaches_the_setpoint() -> None:
    out = call_tool("recommend_pid_tuning", SLOW | {"output_max": 0.3})
    assert out["recommended_rule"] is None
    assert "No recommendation" in summarize_pid_tuning(out)


def test_simulation_resolves_the_derivative_filter() -> None:
    # The filter's time constant is 0.06 s, and the horizon 78 s. A run with a step three
    # times shorter gives an IAE of 3.007 and an overshoot of 0.137.
    gains = {"kc": 1.5, "tau_i": 5.0, "tau_d": 0.6}
    out = call_tool("closed_loop_response", SLOW | gains)["metrics"]
    assert out["settled"] is True
    assert out["iae"] == pytest.approx(3.007, rel=5e-3)
    assert out["overshoot_fraction"] == pytest.approx(0.137, abs=0.01)


def test_lambda_tuned_loop_matches_its_analytic_error() -> None:
    # With tau_i = tau, the open loop is K kc exp(-L s) / (tau s), and without overshoot the
    # integral of the error is tau / (K kc), whatever the dead time and the horizon.
    loop = {"gain": 2.0, "tau": 5.0, "dead_time": 0.05, "kc": 5.0, "tau_i": 5.0}
    for t_final in (30.0, 400.0):
        out = call_tool("closed_loop_response", loop | {"t_final": t_final})["metrics"]
        assert out["iae"] == pytest.approx(0.5, rel=2e-3)


def test_rules_without_a_dead_time_are_skipped_with_a_reason() -> None:
    out = call_tool("recommend_pid_tuning", {"gain": 2.0, "tau": 5.0, "dead_time": 0.0})
    assert out["recommended_rule"] == "imc"
    assert {entry["rule"] for entry in out["skipped"]} == {"ziegler_nichols", "cohen_coon", "amigo"}
    with pytest.raises(ValueError, match="use imc"):
        call_tool("tune_pid", {"gain": 2.0, "tau": 5.0, "dead_time": 0.0, "rule": "amigo"})
