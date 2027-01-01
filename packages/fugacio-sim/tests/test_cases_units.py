"""Case units against the same units called directly."""

from __future__ import annotations

from typing import Any

import jax.numpy as jnp
import pytest

from fugacio.sim import (
    ColumnFeed,
    SideDraw,
    package_for,
    purity,
    reflux_ratio,
    rigorous_column,
    stoichiometric_reactor,
)
from fugacio.sim.cases import CaseRunner, CaseValidationError, ProcessCase
from fugacio.sim.economics import bare_module_cost, tray_quantity_factor
from fugacio.sim.stream import Stream
from fugacio.thermo import SRK
from fugacio.thermo.reactions import Reaction


def q(value: float, unit: str) -> dict[str, Any]:
    return {"value": value, "unit": unit}


def case(
    components: list[str], unit: dict[str, Any], *, t: float, p: float, z: list[float], **extra: Any
) -> dict[str, Any]:
    """A case with one feed of 10 mol/s and one unit."""
    return {
        "schema_version": 1,
        "name": "one-unit",
        "components": components,
        "property_package": {"method": "pr"},
        "feeds": {
            "feed": {
                "flow": q(10, "mol/s"),
                "z": z,
                "temperature": q(t, "K"),
                "pressure": q(p, "Pa"),
            }
        },
        "units": [{"name": "unit", "inlets": ["feed"], **unit}],
        **extra,
    }


def solve(document: dict[str, Any]) -> dict[str, Any]:
    return CaseRunner(ProcessCase.from_dict(document)).run().to_dict()


# The liquid that leaves an ideal stage is saturated, so the draw stage, 7, is ideal.
EFFICIENCY = [1.0, *[0.9] * 5, 1.0, 0.9, 0.9, 1.0]
LIGHT = ["propane", "n-butane", "n-pentane"]


def test_column_with_a_pressure_profile_and_a_specified_side_draw():
    unit = {
        "kind": "column",
        "outlets": ["top", "bottom", "middle"],
        "settings": {
            "n_stages": 10,
            "feed_stages": [5],
            "p_top": q(8, "bar"),
            "p_bottom": q(8.2, "bar"),
            "efficiency": EFFICIENCY,
            "specs": [
                {"kind": "reflux_ratio", "value": 3},
                {
                    "kind": "mole_fraction",
                    "value": 0.45,
                    "component": "n-butane",
                    "product": "middle",
                },
            ],
            "side_draws": [{"stage": 7, "phase": "liquid", "ratio": 0.2}],
        },
    }
    run = solve(case(LIGHT, unit, t=330, p=8.5e5, z=[0.4, 0.35, 0.25]))
    assert run["accepted"], run["checks"]
    package = package_for(LIGHT, "pr")
    feed = Stream.from_fractions(tuple(LIGHT), jnp.array([0.4, 0.35, 0.25]), 10.0, 330.0, 8.5e5)
    direct = rigorous_column(
        [ColumnFeed(feed, 5)],
        10,
        p_top=8e5,
        p_bottom=8.2e5,
        efficiency=jnp.array(EFFICIENCY),
        specs=[reflux_ratio(3.0), purity("n-butane", "draw:0", 0.45)],
        side_draws=[SideDraw(7, "liquid", ratio=0.2)],
        model=package,
    )
    draw = run["streams"]["middle"]["component_flow_mol_s"]
    assert draw == pytest.approx(direct.side_draws[0].n.tolist(), rel=1e-6)
    assert run["units"]["unit"]["profiles_si"]["p"][-1] == pytest.approx(8.2e5)


def test_a_side_draw_with_a_set_rate_and_bad_side_draws():
    unit = {
        "kind": "column",
        "outlets": ["top", "bottom", "middle"],
        "settings": {
            "n_stages": 8,
            "feed_stages": [4],
            "p": q(8, "bar"),
            "specs": [
                {"kind": "reflux_ratio", "value": 3},
                {"kind": "distillate_rate", "value": q(4, "mol/s")},
            ],
            "side_draws": [{"stage": 6, "phase": "liquid", "rate": q(7.2, "kmol/h")}],
        },
    }
    document = case(LIGHT, unit, t=330, p=8.5e5, z=[0.4, 0.35, 0.25])
    run = solve(document)
    assert run["accepted"], run["checks"]
    totals = [sum(run["streams"][s]["component_flow_mol_s"]) for s in ("top", "bottom", "middle")]
    assert totals == pytest.approx([4.0, 4.0, 2.0], rel=1e-7)

    (draw,) = unit["settings"]["side_draws"]
    draw["ratio"] = 0.2
    with pytest.raises(CaseValidationError, match="give either rate or ratio"):
        ProcessCase.from_dict(document)
    del draw["ratio"], draw["rate"]
    with pytest.raises(CaseValidationError, match="give either rate or ratio"):
        ProcessCase.from_dict(document)


def test_draw_ratio_above_one_and_a_feed_below_its_stage_pressure():
    unit = {
        "kind": "column",
        "outlets": ["top", "bottom", "middle"],
        "settings": {
            "n_stages": 8,
            "feed_stages": [4],
            "p": q(8, "bar"),
            "specs": [{"kind": "reflux_ratio", "value": 3}, {"kind": "boilup_ratio", "value": 2}],
            "side_draws": [{"stage": 6, "phase": "liquid", "ratio": 1.5}],
        },
    }
    assert solve(case(LIGHT, unit, t=320, p=8e5, z=[0.4, 0.35, 0.25]))["accepted"]
    run = solve(case(LIGHT, unit, t=320, p=7e5, z=[0.4, 0.35, 0.25]))
    limits = run["checks"]["unit_operating_limits"]
    assert not run["accepted"] and not limits["accepted"]
    assert "pressure of its stage" in limits["units"]["unit"]["issues"][0]


def test_a_column_pressure_that_falls_towards_the_bottom_breaks_a_limit():
    settings = {
        "n_stages": 6,
        "feed_stages": [3],
        "p_top": q(8, "bar"),
        "p_bottom": q(7, "bar"),
        "specs": [{"kind": "reflux_ratio", "value": 2}, {"kind": "boilup_ratio", "value": 2}],
    }
    unit = {"kind": "column", "outlets": ["top", "bottom"], "settings": settings}
    run = solve(case(LIGHT, unit, t=320, p=9e5, z=[0.4, 0.35, 0.25]))
    assert not run["accepted"]
    (issue,) = run["checks"]["unit_operating_limits"]["units"]["unit"]["issues"]
    assert "can't fall" in issue


def test_the_report_names_the_pairs_without_interaction_parameters():
    unit = {"kind": "heater", "outlets": ["out"], "settings": {"t_out": q(330, "K")}}
    names = ["methane", "propane", "water"]
    document = case(names, unit, t=350, p=1e5, z=[0.5, 0.3, 0.2])
    pairs = package_for(names).evidence.pairs
    zero = ["/".join(p.components) for p in pairs if p.kind == "assumed_zero"]
    assert 0 < len(zero) < len(pairs)
    report = CaseRunner(ProcessCase.from_dict(document)).run().markdown()
    assert f"- Binary interactions taken as zero: {', '.join(zero)}." in report


def test_a_case_can_use_raoults_law():
    unit = {
        "kind": "flash",
        "outlets": ["vapor", "liquid"],
        "settings": {"t": q(80, "degC"), "p": q(110, "kPa")},
    }
    z = [0.45, 0.35, 0.2]
    package = {"method": "ideal"}
    components = ["acetone", "acetonitrile", "nitromethane"]
    run = solve(case(components, unit, t=353.15, p=2e5, z=z, property_package=package))
    assert run["accepted"], run["checks"]
    assert run["streams"]["vapor"]["flow_mol_s"] == pytest.approx(8.1931, rel=1e-4)


def test_stoichiometric_reactor_takes_the_extent_of_each_reaction_of_a_set():
    components = ["methane", "water", "carbon monoxide", "carbon dioxide", "hydrogen"]
    reactions = {"reforming": [-1, -1, 1, 0, 3], "shift": [0, -1, -1, 1, 1]}
    z = [0.2, 0.6, 0.05, 0.05, 0.1]
    document = case(
        components,
        {
            "kind": "stoichiometric_reactor",
            "outlets": ["product"],
            "settings": {
                "reaction_set": "steam",
                "extents": [q(1.5, "mol/s"), q(1, "mol/s")],
                "t_out": q(1000, "K"),
            },
        },
        t=900,
        p=2e6,
        z=z,
        reaction_sets={
            "steam": {
                "phase": "vapor",
                "reactions": [{"name": k, "nu": nu} for k, nu in reactions.items()],
            }
        },
        metrics={
            "shift": {
                "expression": {"unit": "unit", "property": "extent", "reaction": "shift"},
                "unit": "mol/s",
            }
        },
    )
    run = solve(document)
    assert run["accepted"], run["checks"]
    assert run["metrics"]["shift"]["value_si"] == pytest.approx(1.0)
    direct = stoichiometric_reactor(
        Stream.from_fractions(tuple(components), jnp.array(z), 10.0, 900.0, 2e6),
        [Reaction(tuple(components), jnp.array(nu, dtype=float)) for nu in reactions.values()],
        extent=jnp.array([1.5, 1.0]),
        t_out=1000.0,
        model=package_for(components, "pr"),
    )
    assert run["units"]["unit"]["heat_w"] == pytest.approx(float(direct.duty), rel=1e-9)
    settings = document["units"][0]["settings"]
    # An extent that uses more methane than there is fails with a report.
    settings["extents"][0] = q(3, "mol/s")
    failed = solve(document)
    assert not failed["accepted"]
    assert failed["checks"]["numerical"]["reports"]["unit:unit"]["status"] == "invalid_input"
    settings["conversion"] = 0.5
    with pytest.raises(
        CaseValidationError, match="either nu with key with conversion or reaction_set"
    ):
        ProcessCase.from_dict(document)


def test_equipment_costs_match_the_correlations():
    document = case(
        ["methane"],
        {"kind": "heater", "outlets": ["product"], "settings": {"t_out": q(320, "K")}},
        t=300,
        p=1e5,
        z=[1.0],
    )
    vessel = {"name": "drum", "kind": "vessel", "size": q(10, "m3"), "cepci": 800}
    tray = {"name": "trays", "kind": "tray", "size": q(2, "m2"), "cepci": 800}
    vessel |= {"pressure": q(21.01325, "bar"), "diameter": q(1.2, "m"), "material": "SS"}
    document["economics"] = {
        "operating_time": q(8000, "h"),
        "heating_price": q(5, "USD/GJ"),
        "cooling_price": q(1, "USD/GJ"),
        "electricity_price": q(0.1, "USD/kWh"),
        "equipment": [vessel, tray | {"quantity": 12}],
    }
    equipment = solve(document)["equipment"]
    drum = bare_module_cost(
        "vessel", 10.0, pressure_barg=20.0, diameter=1.2, material="SS", cepci=800.0
    )
    trays = 12 * tray_quantity_factor(12) * bare_module_cost("tray", 2.0, cepci=800.0).bare_module
    assert equipment["drum"]["installed_usd"] == pytest.approx(float(drum.bare_module))
    assert equipment["trays"]["installed_usd"] == pytest.approx(float(trays))
    # A pump doesn't come in titanium, which used to fail only when the case ran.
    document["economics"]["equipment"] = [
        {"name": "p1", "kind": "pump", "size": q(5, "kW"), "cepci": 800, "material": "Ti"}
    ]
    with pytest.raises(CaseValidationError, match=r'material of a pump "Ti"\. Choose from CS'):
        ProcessCase.from_dict(document)
    # A cost outside the range of its correlation fails the check.
    document["economics"]["equipment"] = [vessel | {"size": q(5000, "m3")}]
    run = solve(document)
    assert not run["checks"]["economics"]["accepted"]
    assert not run["equipment"]["drum"]["in_range"]
    [issue] = run["checks"]["economics"]["issues"]
    assert "its size is 5000 m^3" in issue and "volume of 0.3 to 520 m^3" in issue


def test_case_with_dissolved_gases():
    names = ["carbon dioxide", "water"]
    document = case(
        names,
        {
            "kind": "flash",
            "outlets": ["gas", "water"],
            "settings": {"t": q(298.15, "K"), "p": q(2e5, "Pa")},
        },
        t=298.15,
        p=2e5,
        z=[0.5, 0.5],
        property_package={"method": "nrtl", "options": {"henry": ["carbon dioxide"]}},
    )
    package = CaseRunner(ProcessCase.from_dict(document)).package
    assert package.vapor_pressure.gases == (0,)
    run = solve(document)
    assert run["accepted"], run["checks"]
    document["property_package"] = {"method": "ideal", "options": {"henry": ["methane"]}}
    with pytest.raises(CaseValidationError, match=r"henry\[0\].*methane"):
        ProcessCase.from_dict(document)


def test_gamma_phi_options_reach_the_package():
    names = ["ethanol", "water"]
    options = {"vapor": "eos", "eos": "srk", "phi_saturation": True, "alpha_default": 0.4}
    document = case(
        names,
        {"kind": "heater", "outlets": ["product"], "settings": {"t_out": q(340, "K")}},
        t=330,
        p=1e5,
        z=[0.5, 0.5],
        property_package={"method": "nrtl", "options": options},
    )
    package = CaseRunner(ProcessCase.from_dict(document)).package
    direct = package_for(names, "nrtl", **{**options, "eos": SRK})
    assert package.eos is SRK
    assert float(package.ln_phi(340.0, 1e5, jnp.array([0.5, 0.5]), phase="vapor")[0]) == float(
        direct.ln_phi(340.0, 1e5, jnp.array([0.5, 0.5]), phase="vapor")[0]
    )
    options["eos"] = "pr78"
    with pytest.raises(CaseValidationError, match=r'options\.eos: unknown value "pr78"'):
        ProcessCase.from_dict(document)


def test_an_exchanger_whose_curves_cross_between_its_ends_breaks_a_limit():
    def settings(**extra):
        return {"min_approach": q(10, "delta_degC"), **extra}

    unit = {"kind": "heat_exchanger", "outlets": ["cooled", "steam"], "settings": settings()}
    document = case(["water"], unit, t=300, p=1e5, z=[1.0])
    document["feeds"]["gas"] = {
        "flow": q(40, "mol/s"),
        "z": [1.0],
        "temperature": q(600, "K"),
        "pressure": q(0.2, "bar"),
    }
    document["units"][0]["inlets"] = ["gas", "feed"]
    assert solve(document)["accepted"]
    document["units"][0]["settings"] = settings(zones=1)
    run = solve(document)
    (issue,) = run["checks"]["unit_operating_limits"]["units"]["unit"]["issues"]
    assert "K below the cold side" in issue and not run["accepted"]
