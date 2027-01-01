"""Every tool's schema: agreement with its handler, units, and the check of each call."""

from __future__ import annotations

import inspect
import json
import warnings
from collections.abc import Iterator
from typing import Any

import pytest

from fugacio.copilot import DesignSession, call_tool, default_registry
from fugacio.copilot.registry import ToolSpec, check_arguments, fractions, parameters
from fugacio.sim.cases import CaseWorkspace
from fugacio.thermo.acceptance import PhysicalAcceptanceError
from fugacio.thermo.diagnostics import FugacioWarning, warn_caller

REGISTRY = default_registry()


@pytest.fixture(scope="module")
def design_registry(tmp_path_factory: pytest.TempPathFactory) -> dict[str, ToolSpec]:
    return DesignSession(CaseWorkspace(tmp_path_factory.mktemp("cases"))).registry()


def assert_schema_matches_handler(spec: ToolSpec) -> None:
    signature = inspect.signature(spec.run).parameters
    assert set(spec.parameters["properties"]) == set(signature), spec.name
    needed = {k for k, p in signature.items() if p.default is inspect.Parameter.empty}
    assert set(spec.parameters["required"]) == needed, spec.name
    assert spec.parameters["additionalProperties"] is False


@pytest.mark.parametrize("name", sorted(REGISTRY))
def test_schema_matches_its_handler(name: str) -> None:
    assert_schema_matches_handler(REGISTRY[name])


def test_design_schemas_match_their_handlers(design_registry: dict[str, ToolSpec]) -> None:
    for spec in design_registry.values():
        assert_schema_matches_handler(spec)


def test_default_methods_are_what_the_schema_says() -> None:
    for spec in REGISTRY.values():
        for key, p in inspect.signature(spec.run).parameters.items():
            text = spec.parameters["properties"][key].get("description", "")
            if isinstance(p.default, str) and p.default:
                assert "default" in text, (spec.name, key)
                assert p.default in text or p.default == "CS", (spec.name, key)


def leaves(schema: dict[str, Any], path: str) -> Iterator[tuple[str, dict[str, Any]]]:
    yield path, schema
    for key, value in schema.get("properties", {}).items():
        yield from leaves(value, f"{path}.{key}")


def test_every_argument_is_described() -> None:
    for spec in REGISTRY.values():
        for path, schema in leaves(spec.parameters, spec.name):
            if path != spec.name:
                assert schema.get("description"), path
    json.dumps([s.parameters for s in REGISTRY.values()], allow_nan=False)


SPEC = ToolSpec(
    "demo",
    "A demonstration.",
    parameters(
        {"count": {"type": "integer", "minimum": 1}, "values": {"type": "array", "maxItems": 2}},
        {
            "mode": {"type": "string", "enum": ["fast", "slow"]},
            "ratio": {"type": "number", "exclusiveMinimum": 0, "exclusiveMaximum": 1},
            "item": {
                "type": "object",
                "properties": {"size": {"type": "number"}},
                "required": ["size"],
            },
        },
    ),
    lambda **kwargs: kwargs,
)


def test_valid_arguments_are_normalized() -> None:
    checked = check_arguments(
        SPEC, {"count": 3.0, "values": [1, "a"], "mode": None, "item": {"size": 2}}
    )
    assert checked == {"count": 3, "values": [1, "a"], "item": {"size": 2}}
    assert isinstance(checked["count"], int)


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"cuont": 1}, r"unknown argument 'cuont' \(did you mean 'count'\?\); accepted: count,"),
        ({"count": None}, "count must be a whole number, not None"),
        ({"count": 1.5}, "count must be a whole number, not 1.5"),
        ({"count": True}, "count must be a whole number, not True"),
        ({"count": "3"}, "count must be a whole number, not '3'"),
        ({"count": 0}, "count must be at least 1, not 0"),
        ({"values": 5}, "values must be a list"),
        ({"values": [1, 2, 3]}, "values must have at most 2 entries, not 3"),
        ({"mode": "medium"}, "mode must be one of fast, slow, not 'medium'"),
        ({"ratio": 1.0}, "ratio must be below 1"),
        ({"ratio": float("nan")}, "ratio must be a number, not nan"),
        ({"item": {}}, "missing required arguments in item: size"),
        ({"item": {"size": "big"}}, "item.size must be a number, not 'big'"),
        ({"item": {"size": 1, "color": 2}}, "unknown argument 'color' in item"),
    ],
)
def test_wrong_arguments_say_what_is_accepted(change: dict[str, Any], message: str) -> None:
    with pytest.raises(ValueError, match="demo: " + message):
        check_arguments(SPEC, {"count": 1, "values": []} | change)


def test_missing_arguments_are_listed_together() -> None:
    with pytest.raises(ValueError, match="missing required arguments: count, values"):
        check_arguments(SPEC, {})


def test_a_result_that_is_not_finite_is_an_error_with_its_place() -> None:
    spec = ToolSpec("bad", "", parameters({}), lambda: {"a": [1.0, {"b": float("nan")}]})
    with pytest.raises(ValueError, match=r"no finite value for a\[1\]\.b"):
        call_tool("bad", {}, {"bad": spec})


def test_a_result_carries_what_fugacio_warned_about() -> None:
    def run() -> dict[str, Any]:
        for _ in range(2):
            warn_caller(FugacioWarning("the liquid splits"))
        warnings.warn("a deprecated library", DeprecationWarning, stacklevel=1)
        return {"flow": 1.0}

    spec = ToolSpec("shaky", "", parameters({}), run)
    with pytest.warns(DeprecationWarning, match="a deprecated library") as others:
        result = call_tool("shaky", {}, {"shaky": spec})
    assert result == {"flow": 1.0, "warnings": ["the liquid splits"]}
    assert len(others) == 1


def test_fractions_are_checked_against_their_components() -> None:
    assert fractions(["a", "b"], [0.25, 0.75], "z").tolist() == [0.25, 0.75]
    with pytest.raises(ValueError, match=r"add up to 0\.9"):
        fractions(["a", "b"], [0.5, 0.4], "z")
    with pytest.raises(ValueError, match="1 mole fractions for 2 components"):
        fractions(["a", "b"], [1.0], "z")


STATE = {"z": [0.5, 0.5], "flow": 1.0, "temperature": 300.0, "pressure": 1e5}


@pytest.mark.parametrize(
    ("components", "message"),
    [
        (["methane", "propnae"], "unknown component 'propnae' .did you mean .*'propane'"),
        (["methane", "Methane"], "each component must appear once"),
    ],
)
def test_component_names_are_checked(components: list[str], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        call_tool("flash_drum", STATE | {"components": components})


FLASH = {
    "components": ["ethanol", "water"],
    "z": [0.3, 0.7],
    "flow": 100.0,
    "temperature": 356.0,
    "pressure": 101325.0,
    "method": "nrtl",
}


@pytest.mark.parametrize("pressure", [1.013, 101.325])
def test_a_pressure_in_another_unit_is_pointed_out(pressure: float) -> None:
    result = call_tool("flash_drum", {**FLASH, "pressure": pressure})
    assert "Pressures are in Pa" in result["check_units"][0]
    assert "check_units" not in call_tool("flash_drum", FLASH)


def test_a_temperature_in_celsius_is_pointed_out() -> None:
    with pytest.raises(PhysicalAcceptanceError, match=r"83 °C is 356\.15"):
        call_tool("flash_drum", {**FLASH, "temperature": 83.0})
    azeotrope = {"components": ["ethanol", "water"], "method": "nrtl", "temperature": 78.0}
    assert "Temperatures are in K" in call_tool("find_azeotrope", azeotrope)["check_units"][0]
    # Air is a gas and a liquid at such a temperature.
    air = {"components": ["nitrogen", "oxygen"], "z": [0.8, 0.2], "flow": 1.0}
    cold = call_tool("flash_drum", {**air, "temperature": 80.0, "pressure": 1.2e5})
    assert "check_units" not in cold


def test_an_error_about_an_argument_gives_its_unit() -> None:
    with pytest.raises(ValueError, match=r"not '356 K'; it means: Feed temperature \(K\)"):
        call_tool("flash_drum", {**FLASH, "temperature": "356 K"})
    with pytest.raises(ValueError, match=r"pressure \(Feed pressure \(Pa, absolute\)\)"):
        call_tool("flash_drum", {k: v for k, v in FLASH.items() if k != "pressure"})
