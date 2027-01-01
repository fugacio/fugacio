"""What the tools refuse, and what the refusal tells the model."""

from __future__ import annotations

from typing import Any

import pytest

from fugacio.copilot import call_tool
from fugacio.sim import bare_module_cost, tray_quantity_factor

AMMONIA = {"components": ["nitrogen", "hydrogen", "ammonia"]}
SPLIT = {
    "components": ["propane", "n-butane"],
    "z": [0.5, 0.5],
    "feed_flow": 100.0,
    "pressure": 10e5,
}
COLUMN = SPLIT | {
    "feed_temperature": 320.0,
    "n_stages": 10,
    "feed_stage": 5,
    "distillate_rate": 50.0,
}
PLANT = {"a": [[0.9]], "b": [[0.1]], "c": [[1.0]], "q": 1.0, "r": 0.1, "setpoint": [1.0]}
HOT = {"t_supply": 400.0, "t_target": 300.0}


@pytest.mark.parametrize(
    ("tool", "arguments", "message"),
    [
        (
            "heat_of_reaction",
            AMMONIA | {"equation": "nitrogen + hydrogen = 2 ammonia"},
            r"doesn't balance: it changes H by \+4",
        ),
        (
            "heat_of_reaction",
            {"components": ["nitrogen"], "equation": "nitrogen + 3 hydrogen = 2 ammonia"},
            "with every species in components",
        ),
        (
            "reaction_equilibrium",
            AMMONIA
            | {
                "equations": ["nitrogen + 3 hydrogen = 2 ammonia"],
                "n": [1.0, 3.0],
                "temperature": 700.0,
                "pressure": 1e7,
            },
            "each of the 3 components",
        ),
        (
            "reactor",
            AMMONIA
            | {
                "equations": ["nitrogen + 3 hydrogen = 2 ammonia"],
                "n": [1.0, 3.0, 0.0],
                "temperature": 700.0,
                "pressure": 1e7,
                "conversion": 0.2,
            },
            "mode='equilibrium' doesn't use conversion",
        ),
        ("fit_kinetics", {"temperature": [300.0, 300.0], "rate_constant": [1.0, 1.1]}, "two temp"),
        (
            "fit_kinetics",
            {"temperature": [300.0, 310.0], "rate_constant": [1.0, 0.0]},
            "above zero",
        ),
        (
            "shortcut_distillation",
            SPLIT | {"temperature": 330.0, "light_key": 0, "heavy_key": 2},
            "from 0 to 1, not 2",
        ),
        (
            "shortcut_distillation",
            SPLIT | {"temperature": 330.0, "light_key": 1, "heavy_key": 0},
            "Swap the keys",
        ),
        (
            "rigorous_distillation",
            COLUMN | {"reflux": 2.0, "feed_stage": 11},
            "from 1 .* to n_stages",
        ),
        (
            "rigorous_distillation",
            COLUMN | {"reflux": 2.0, "distillate_rate": 120.0},
            "below the feed",
        ),
        ("rigorous_distillation", COLUMN | {"reflux": 2.0, "side_draw_rate": 5.0}, "needs both"),
        (
            "rigorous_distillation",
            COLUMN | {"reflux": 2.0, "side_draw_stage": 5, "side_draw_rate": 99.0},
            "add up to less than the feed",
        ),
        (
            "optimize_column_reflux",
            COLUMN | {"distillate_rate": 60.0, "light_key": 0, "target_purity": 0.9},
            r"can't be purer than 0\.8333",
        ),
        (
            "size_column",
            {"vapor_molar_flow": 100.0, "temperature": 350.0, "pressure": 1e5, "n_stages": 10}
            | {"molar_mass": 0.044},
            "molar_mass must be at least 1",
        ),
        ("equipment_cost", {"kind": "compressor", "size": 5e4}, "450 to 3000 kW"),
        ("equipment_cost", {"kind": "fired_heater", "size": 5e3, "material": "Ti"}, "'CS', 'SS'"),
        ("find_azeotrope", {"components": ["ethanol", "water"]}, "exactly one of temperature"),
        ("steam_state", {"pressure": 1e5}, "exactly one of temperature, quality"),
        ("steam_state", {"pressure": 1e5, "temperature": 5000.0}, r"covers 273\.16 to 2000 K"),
        ("steam_state", {"pressure": 3e7, "quality": 0.5}, "critical pressures"),
        (
            "reference_fluid_state",
            {"fluid": "co2", "temperature": 50.0, "pressure": 1e5},
            "which 50 K is outside",
        ),
        ("reference_saturation", {"fluid": "co2", "temperature": 400.0}, "triple and critical"),
        ("reference_saturation", {"fluid": "xenon", "temperature": 200.0}, "known: .*argon"),
        ("simulate_mpc", PLANT | {"setpoint": [1.0, 2.0]}, "each of the 1 outputs"),
        ("simulate_mpc", PLANT | {"b": [[0.1], [0.2]]}, "b must be 1 by 1"),
        ("simulate_mpc", PLANT | {"r": 0.0}, "r must be positive definite"),
        ("simulate_mpc", PLANT | {"u_max": -1.0}, "u_max zero or above"),
        ("simulate_mpc", PLANT | {"continuous": True}, "needs a sample time dt"),
        ("lqr_design", {"a": [[1.1]], "b": [[0.0]], "q": 1.0, "r": 1.0}, "no input reaches"),
        ("tune_pid", {"gain": 0.0, "tau": 5.0, "dead_time": 1.0}, "gain can't be zero"),
        ("identify_fopdt", {"time": [0, 1, 2, 3], "response": [0, 1, 2]}, "at least 4 entries"),
        (
            "heat_integration_targets",
            {"streams": [HOT | {"cp": 1.0, "duty": 100.0}], "dt_min": 10.0},
            "either 'cp' or 'duty', and not both",
        ),
        (
            "heat_integration_targets",
            {"streams": [HOT | {"cp": -1.0}], "dt_min": 10.0},
            r"streams\[0\]\.cp must be above 0",
        ),
        (
            "heat_exchanger_network",
            {"streams": [HOT | {"t_target": 400.0, "duty": 1.0}], "dt_min": 10.0},
            "same supply and target temperature",
        ),
    ],
)
def test_impossible_requests_are_refused(
    tool: str, arguments: dict[str, Any], message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        call_tool(tool, arguments)


def test_column_shell_is_costed_for_its_pressure() -> None:
    column = {"vapor_molar_flow": 100.0, "temperature": 350.0, "n_stages": 10, "molar_mass": 60.0}
    out = call_tool("size_column", column | {"pressure": 20e5})
    shell = bare_module_cost(
        "vessel", out["shell_volume_m3"], pressure_barg=18.98675, diameter=out["diameter_m"]
    )
    tray = bare_module_cost("tray", 3.14159265 / 4 * out["diameter_m"] ** 2).bare_module
    assert out["shell_cost_usd"] == pytest.approx(float(shell.bare_module))
    assert out["trays_cost_usd"] == pytest.approx(float(tray * tray_quantity_factor(10) * 10))


def test_costs_without_interest() -> None:
    out = call_tool("annual_cost", {"capex": 1e6, "opex": 5e4, "interest_rate": 0.0})
    assert out["total_annual_cost_usd_per_year"] == pytest.approx(1.5e5)


def test_arrhenius_fit_recovers_its_constants() -> None:
    from math import exp

    t = [300.0, 320.0, 350.0]
    k = [2e7 * exp(-6e4 / (8.31446261815324 * ti)) for ti in t]
    out = call_tool("fit_kinetics", {"temperature": t, "rate_constant": k})
    assert out["activation_energy_j_mol"] == pytest.approx(6e4)
    assert out["pre_exponential_a"] == pytest.approx(2e7)
    assert out["r_squared"] == pytest.approx(1.0)


def test_screening_keeps_the_solvents_it_can_rank() -> None:
    out = call_tool(
        "solvent_screening", {"solute": "ethanol", "solvents": ["n-hexane", "methane", "water"]}
    )
    assert [entry["solvent"] for entry in out["ranking"]] == ["water", "n-hexane"]
    assert [entry["solvent"] for entry in out["unavailable"]] == ["methane"]
