"""The shape of a copilot tool, its argument schema, and the check of every call.

A tool declares its arguments as JSON Schema, and `check_arguments` holds each call to
that schema before the engine sees it. The messages are written for a model that has to
correct its own call: they name the argument, what was wrong, and what's accepted.

The rest of the module is the vocabulary that the tool modules share: schema builders
that always carry a unit, and helpers that turn JSON into engine objects and back.
"""

from __future__ import annotations

import difflib
import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import jax.numpy as jnp
from jax import Array

from fugacio.sim import METHODS, Stream, package_for
from fugacio.thermo import get

JsonDict = dict[str, Any]


@dataclass(frozen=True)
class ToolSpec:
    """A callable tool with an LLM-facing JSON schema.

    Attributes:
        name: Unique tool name.
        description: What the tool does, for the planner.
        parameters: JSON-schema object describing the arguments. A call with an argument
            that ``properties`` doesn't list is refused, unless
            ``additionalProperties`` is true.
        run: The implementation, taking keyword arguments and returning a dict.
    """

    name: str
    description: str
    parameters: JsonDict
    run: Callable[..., JsonDict]


# --------------------------------------------------------------------------- #
# Argument checks
# --------------------------------------------------------------------------- #
_TYPE_NAMES = {
    "string": "a string",
    "number": "a number",
    "integer": "a whole number",
    "boolean": "true or false",
    "array": "a list",
    "object": "an object",
}


def _is_type(value: Any, kind: str) -> bool:
    if kind in ("number", "integer"):
        if isinstance(value, bool) or not isinstance(value, int | float):
            return False
        return math.isfinite(value) and (kind == "number" or float(value).is_integer())
    types: dict[str, type | tuple[type, ...]] = {
        "string": str,
        "boolean": bool,
        "array": (list, tuple),
        "object": dict,
    }
    return kind not in types or isinstance(value, types[kind])


def _shown(value: Any) -> str:
    text = repr(value)
    return text if len(text) <= 60 else text[:57] + "..."


def _suggestion(name: str, known: Sequence[str]) -> str:
    close = difflib.get_close_matches(name, known, n=3)
    return f" (did you mean {' or '.join(map(repr, close))}?)" if close else ""


def _check_value(value: Any, schema: Mapping[str, Any], path: str) -> Any:
    """Check one value, and return it as the integer or the float that the schema asks for."""
    kind = schema.get("type")
    if kind is not None and not _is_type(value, kind):
        meaning = (
            f"; it means: {schema['description']}" if "(" in schema.get("description", "") else ""
        )
        raise ValueError(
            f"{path} must be {_TYPE_NAMES.get(kind, kind)}, not {_shown(value)}{meaning}"
        )
    if "enum" in schema and value not in schema["enum"]:
        raise ValueError(
            f"{path} must be one of {', '.join(map(str, schema['enum']))}, not {_shown(value)}"
        )
    if isinstance(value, str):
        return value
    for key, allowed, words in (
        ("minimum", lambda v, bound: v >= bound, "at least"),
        ("exclusiveMinimum", lambda v, bound: v > bound, "above"),
        ("maximum", lambda v, bound: v <= bound, "at most"),
        ("exclusiveMaximum", lambda v, bound: v < bound, "below"),
    ):
        if key in schema and not allowed(value, schema[key]):
            raise ValueError(f"{path} must be {words} {schema[key]:g}, not {_shown(value)}")
    if isinstance(value, list | tuple):
        count = len(value)
        fewest, most = schema.get("minItems", 0), schema.get("maxItems", math.inf)
        if not fewest <= count <= most:
            limit = f"at least {fewest}" if count < fewest else f"at most {most}"
            raise ValueError(f"{path} must have {limit} entries, not {count}")
        items = schema.get("items", {})
        return [_check_value(v, items, f"{path}[{i}]") for i, v in enumerate(value)]
    if isinstance(value, dict) and "properties" in schema:
        return _check_object(value, schema, path)
    # A whole number would make JAX's derivatives fail.
    return {"integer": int, "number": float}.get(str(kind), lambda v: v)(value)


def _check_object(value: Mapping[str, Any], schema: Mapping[str, Any], path: str) -> JsonDict:
    """Check the names and values of an object's properties.

    A null for an optional property counts as leaving it out, because some models send
    one for every argument they don't use.
    """
    properties = schema.get("properties", {})
    required = schema.get("required", ())
    where = f" in {path}" if path else ""
    given = {k: v for k, v in value.items() if v is not None or k in required}
    if not schema.get("additionalProperties", False):
        for name in given:
            if name not in properties:
                raise ValueError(
                    f"unknown argument {name!r}{where}{_suggestion(name, list(properties))}; "
                    f"accepted: {', '.join(properties) or 'none'}"
                )
    missing = [name for name in required if name not in given]
    if missing:
        named = [
            f"{name} ({properties[name]['description']})"
            if "description" in properties.get(name, {})
            else name
            for name in missing
        ]
        raise ValueError(f"missing required arguments{where}: {', '.join(named)}")
    prefix = f"{path}." if path else ""
    return {k: _check_value(v, properties.get(k, {}), prefix + k) for k, v in given.items()}


def check_arguments(spec: ToolSpec, arguments: JsonDict) -> JsonDict:
    """Hold a call's arguments to the tool's schema.

    Args:
        spec: The tool.
        arguments: The arguments of the call.

    Returns:
        The arguments to run the tool with. Optional nulls are gone, and each number is an
        integer or a float, whichever the schema asks for.

    Raises:
        ValueError: If an argument is missing, unknown, of the wrong type, or out of
            range. The message says what's accepted.
    """
    try:
        return _check_object(arguments, spec.parameters, "")
    except ValueError as exc:
        raise ValueError(f"{spec.name}: {exc}") from None


#: Below this pressure (Pa), a value in bar, kPa, or atm is the likelier explanation.
_LOW_PRESSURE = 1000.0
#: Below this reduced temperature, nearly every substance is a solid.
_LOW_REDUCED_TEMPERATURE = 0.35


def unit_notes(spec: ToolSpec, arguments: JsonDict) -> list[str]:
    """Point out temperatures and pressures that look like another unit.

    A number carries no unit, so a pressure in bar passes every check and gives a sound
    answer to the wrong question. Such states do exist, so this is advice, not an error.

    Args:
        spec: The tool.
        arguments: Its checked arguments.

    Returns:
        One sentence for each suspicious value.
    """
    notes: list[str] = []
    coldest = [100.0 / _LOW_REDUCED_TEMPERATURE]
    names = arguments.get("components")
    if isinstance(names, list):
        coldest = [get(name).tc for name in names if _is_known(name)] or coldest
    limit = _LOW_REDUCED_TEMPERATURE * min(coldest)

    def visit(value: Any, schema: Mapping[str, Any], path: str) -> None:
        if isinstance(value, dict):
            for key, item in value.items():
                inner = schema.get("properties", {}).get(key, {})
                visit(item, inner, f"{path}.{key}" if path else key)
        elif isinstance(value, list):
            for i, item in enumerate(value):
                visit(item, {**schema, **schema.get("items", {})}, f"{path}[{i}]")
        elif isinstance(value, int | float) and not isinstance(value, bool):
            meaning = schema.get("description", "")
            if meaning.endswith("(Pa, absolute)") and value < _LOW_PRESSURE:
                notes.append(
                    f"{path} is {value:g} Pa, a deep vacuum. Pressures are in Pa: "
                    "1 bar is 100000, and 1 kPa is 1000."
                )
            elif _is_temperature(meaning) and value < limit:
                notes.append(
                    f"{path} is {value:g} K, or {value - 273.15:.4g} °C, where everything here "
                    f"is likely to be solid. Temperatures are in K: {value:g} °C is "
                    f"{value + 273.15:g}."
                )

    visit(arguments, spec.parameters, "")
    return notes


def _is_temperature(meaning: str) -> bool:
    relative = "difference" in meaning or "approach" in meaning
    return "emperature" in meaning and meaning.endswith("(K)") and not relative


def _is_known(name: Any) -> bool:
    try:
        get(name)
    except (KeyError, AttributeError, ValueError):
        return False
    return True


# --------------------------------------------------------------------------- #
# Schema vocabulary
# --------------------------------------------------------------------------- #
def parameters(required: JsonDict, optional: JsonDict | None = None) -> JsonDict:
    """The schema of a tool's arguments, from its required and its optional properties.

    Args:
        required: Schemas of the required arguments, by name.
        optional: Schemas of the optional arguments, by name.

    Returns:
        The schema.
    """
    return {
        "type": "object",
        "properties": {**required, **(optional or {})},
        "required": list(required),
        "additionalProperties": False,
    }


def number(description: str, **bounds: float) -> JsonDict:
    """Schema of a number. ``description`` gives its unit, ``bounds`` JSON-schema limits.

    Args:
        description: What the value means, with its unit.
        **bounds: Limits, such as ``minimum`` and ``maximum``.

    Returns:
        The schema.
    """
    return {"type": "number", "description": description, **bounds}


def positive(description: str) -> JsonDict:
    """Schema of a number above zero.

    Args:
        description: What the value means, with its unit.

    Returns:
        The schema.
    """
    return number(description, exclusiveMinimum=0)


def integer(description: str, low: int, high: int) -> JsonDict:
    """Schema of a whole number from ``low`` to ``high``.

    Args:
        description: What the value means, with its unit.
        low: Smallest number or length.
        high: Largest number or length.

    Returns:
        The schema.
    """
    return {"type": "integer", "description": description, "minimum": low, "maximum": high}


def choice(options: Sequence[str], description: str) -> JsonDict:
    """Schema of a string from a fixed set.

    Args:
        options: The accepted strings.
        description: What the value means, with its unit.

    Returns:
        The schema.
    """
    return {"type": "string", "enum": list(options), "description": description}


def numbers(description: str, *, low: int = 1, high: int = 1000) -> JsonDict:
    """Schema of a list of ``low`` to ``high`` numbers.

    Args:
        description: What the value means, with its unit.
        low: Smallest number or length.
        high: Largest number or length.

    Returns:
        The schema.
    """
    return {
        "type": "array",
        "items": {"type": "number"},
        "minItems": low,
        "maxItems": high,
        "description": description,
    }


def component_list(low: int = 1, high: int = 20) -> JsonDict:
    """Schema of a list of ``low`` to ``high`` component names.

    Args:
        low: Smallest number or length.
        high: Largest number or length.

    Returns:
        The schema.
    """
    return {
        "type": "array",
        "items": {"type": "string"},
        "minItems": low,
        "maxItems": high,
        "description": "Component names, such as 'n-butane' (list_components has them all)",
    }


def mole_fractions(what: str) -> JsonDict:
    """Schema of the mole fractions of ``what``.

    Args:
        what: What the value describes.

    Returns:
        The schema.
    """
    return numbers(f"{what} mole fractions, one per component, which add up to 1", high=20)


def temperature(what: str = "Temperature") -> JsonDict:
    """Schema of an absolute temperature.

    Args:
        what: What the value describes.

    Returns:
        The schema.
    """
    return positive(f"{what} (K)")


def pressure(what: str = "Pressure") -> JsonDict:
    """Schema of an absolute pressure.

    Args:
        what: What the value describes.

    Returns:
        The schema.
    """
    return positive(f"{what} (Pa, absolute)")


COMPONENT = {
    "type": "string",
    "description": "Component name, such as 'n-butane' (list_components has them all)",
}
METHOD = choice(
    METHODS,
    "Property package. The default, pr (Peng-Robinson), suits hydrocarbons and gases. Choose nrtl, "
    "uniquac, unifac, or dortmund for polar liquids, such as alcohols with water, and henry for "
    "gases that dissolve in water, such as CO2 in a water scrubber",
)
#: Arguments that describe a feed stream.
FEED: JsonDict = {
    "components": component_list(),
    "z": mole_fractions("Feed"),
    "flow": positive("Feed flow (mol/s)"),
    "temperature": temperature("Feed temperature"),
    "pressure": pressure("Feed pressure"),
}


# --------------------------------------------------------------------------- #
# JSON to engine objects, and back
# --------------------------------------------------------------------------- #
def finite(value: Any) -> float | None:
    """``value`` as a JSON number, or ``None`` if it's NaN or infinite.

    Args:
        value: The number.

    Returns:
        The number, or ``None``.
    """
    result = float(value)
    return result if math.isfinite(result) else None


def floats(values: Any) -> list[float]:
    """An array as a list of floats.

    Args:
        values: The array.

    Returns:
        The list.
    """
    return [float(v) for v in values]


def distinct(components: Sequence[str]) -> list[str]:
    """The database names of ``components``, which must be known and differ.

    Args:
        components: Component names, in any accepted spelling.

    Returns:
        The database names.

    Raises:
        ValueError: If a name isn't in the database or appears twice.
    """
    from fugacio.thermo import names

    found = []
    for name in components:
        try:
            found.append(get(name).name)
        except KeyError:
            raise ValueError(
                f"unknown component {name!r}{_suggestion(name.lower(), names())}; "
                "list_components returns the known names"
            ) from None
    if len(set(found)) != len(found):
        raise ValueError(f"each component must appear once in {list(components)}")
    return found


def fractions(components: Sequence[str], values: Sequence[float], name: str) -> Array:
    """Check mole fractions against their components.

    Args:
        components: Component names.
        values: Mole fractions, one per component.
        name: The argument's name, for the error message.

    Returns:
        The mole fractions as an array.

    Raises:
        ValueError: If the count is wrong, one is negative, or they don't add up to 1.
    """
    if len(values) != len(components):
        raise ValueError(
            f"{name} has {len(values)} mole fractions for {len(components)} components; "
            "give one per component, in the same order"
        )
    total = math.fsum(values)
    if min(values) < 0.0 or abs(total - 1.0) > 1e-6:
        raise ValueError(
            f"{name} must be mole fractions from 0 to 1 that add up to 1; "
            f"these add up to {total:.6g}"
        )
    return jnp.asarray(values, dtype=float) / total


def amounts(components: Sequence[str], values: Sequence[float], name: str) -> Array:
    """Check amounts or molar flows, one per component, against their components.

    Args:
        components: Component names.
        values: Amounts (mol) or molar flows (mol/s).
        name: Name of the argument, for error messages.

    Returns:
        The amounts.

    Raises:
        ValueError: If the count is wrong, one is negative, or all are zero.
    """
    if len(values) != len(components) or min(values) < 0.0 or sum(values) <= 0.0:
        raise ValueError(
            f"{name} must give one amount of zero or more for each of the "
            f"{len(components)} components, and at least one above zero"
        )
    return jnp.asarray(values, dtype=float)


def index(value: int, components: Sequence[str], name: str) -> int:
    """Check a component index.

    Args:
        value: The position.
        components: Component names.
        name: Name of the argument, for error messages.

    Returns:
        The position.

    Raises:
        ValueError: If there's no such component.
    """
    if not 0 <= value < len(components):
        raise ValueError(
            f"{name} is the position of a component, from 0 to {len(components) - 1}, not {value}"
        )
    return value


def package(components: Sequence[str], method: str = "pr") -> Any:
    """Property package for ``components`` by method name.

    Args:
        components: Component names.
        method: Name of the property method.

    Returns:
        The package.
    """
    return package_for(distinct(components), method)


def stream(
    components: Sequence[str], z: Sequence[float], flow: float, t: float, p: float, name: str = "z"
) -> Stream:
    """A feed `Stream` from a tool's arguments (mol/s, K, and Pa).

    Args:
        components: Component names.
        z: Mole fractions, in the order of ``components``.
        flow: Molar flow (mol/s).
        t: Temperature (K).
        p: Pressure (Pa).
        name: Name of the argument, for error messages.

    Returns:
        The stream.
    """
    known = distinct(components)
    return Stream.from_fractions(tuple(known), fractions(known, z, name), flow, t, p)


def stream_dict(s: Stream) -> JsonDict:
    """The state of a stream as JSON.

    Args:
        s: The stream.

    Returns:
        The state in SI units.
    """
    return {
        "flow_mol_s": float(s.total),
        "composition": floats(s.z),
        "temperature_k": float(s.t),
        "pressure_pa": float(s.p),
    }


def with_evidence(result: JsonDict, model: Any) -> JsonDict:
    """Add what's known about the package's parameters, and what wasn't checked.

    Args:
        result: The tool's result, which is changed.
        model: The property package.

    Returns:
        The same result.
    """
    result.setdefault("parameter_evidence", model.evidence.to_dict())
    result.setdefault("physical_acceptance", "not_checked")
    result.setdefault("empirical_qualification", "not_checked")
    return result
