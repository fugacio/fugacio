"""Explicit engineering quantities at the process-case boundary.

Numerical kernels consume SI values. Case files retain their declared units;
references are checked dimensionally before a solver is compiled. This small,
closed vocabulary deliberately rejects spelling guesses and ambiguous units.
"""

from __future__ import annotations

import difflib
import json
import math
import re
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any

# mass, length, time, amount, temperature, currency
Dimension = tuple[int, int, int, int, int, int]
DIMENSIONLESS: Dimension = (0, 0, 0, 0, 0, 0)
TEMPERATURE: Dimension = (0, 0, 0, 0, 1, 0)
PRESSURE: Dimension = (1, -1, -2, 0, 0, 0)
FLOW: Dimension = (0, 0, -1, 1, 0, 0)
MASS_FLOW: Dimension = (1, 0, -1, 0, 0, 0)
POWER: Dimension = (1, 2, -3, 0, 0, 0)
ENERGY: Dimension = (1, 2, -2, 0, 0, 0)
MOLAR_ENERGY: Dimension = (1, 2, -2, -1, 0, 0)
LENGTH: Dimension = (0, 1, 0, 0, 0, 0)
AREA: Dimension = (0, 2, 0, 0, 0, 0)
VOLUME: Dimension = (0, 3, 0, 0, 0, 0)
CONCENTRATION: Dimension = (0, -3, 0, 1, 0, 0)
REACTION_RATE: Dimension = (0, -3, -1, 1, 0, 0)
TIME: Dimension = (0, 0, 1, 0, 0, 0)
MONEY: Dimension = (0, 0, 0, 0, 0, 1)
CONDUCTANCE: Dimension = (1, 2, -3, 0, -1, 0)
FILM: Dimension = (1, 0, -3, 0, -1, 0)
ENERGY_PRICE: Dimension = (-1, -2, 2, 0, 0, 1)
ANNUAL_COST: Dimension = (0, 0, -1, 0, 0, 1)
YEAR_SECONDS = 365.25 * 86400.0

_DIMENSION_NAMES: dict[Dimension, str] = {
    DIMENSIONLESS: "a dimensionless number",
    TEMPERATURE: "a temperature",
    PRESSURE: "a pressure",
    FLOW: "a molar flow",
    MASS_FLOW: "a mass flow",
    POWER: "a power",
    ENERGY: "an energy",
    MOLAR_ENERGY: "a molar energy",
    LENGTH: "a length",
    AREA: "an area",
    VOLUME: "a volume",
    CONCENTRATION: "a concentration",
    REACTION_RATE: "a reaction rate",
    TIME: "a time",
    MONEY: "an amount of money",
    CONDUCTANCE: "a heat conductance",
    FILM: "a heat-transfer coefficient",
    ENERGY_PRICE: "an energy price",
    ANNUAL_COST: "a cost rate",
}


@dataclass(frozen=True)
class Unit:
    """An affine conversion ``SI = value * factor + offset``."""

    dimension: Dimension
    factor: float = 1.0
    offset: float = 0.0


UNITS: dict[str, Unit] = {
    "1": Unit(DIMENSIONLESS),
    "%": Unit(DIMENSIONLESS, 0.01),
    "K": Unit(TEMPERATURE),
    "degC": Unit(TEMPERATURE, 1.0, 273.15),
    "degF": Unit(TEMPERATURE, 5.0 / 9.0, 255.3722222222222),
    "delta_K": Unit(TEMPERATURE),
    "delta_degC": Unit(TEMPERATURE),
    "delta_degF": Unit(TEMPERATURE, 5.0 / 9.0),
    "Pa": Unit(PRESSURE),
    "kPa": Unit(PRESSURE, 1e3),
    "MPa": Unit(PRESSURE, 1e6),
    "bar": Unit(PRESSURE, 1e5),
    "atm": Unit(PRESSURE, 101325.0),
    "psi": Unit(PRESSURE, 6894.757293168),
    "mol/s": Unit(FLOW),
    "mol/h": Unit(FLOW, 1.0 / 3600),
    "kmol/s": Unit(FLOW, 1e3),
    "kmol/h": Unit(FLOW, 1e3 / 3600),
    "kg/s": Unit(MASS_FLOW),
    "kg/h": Unit(MASS_FLOW, 1.0 / 3600),
    "W": Unit(POWER),
    "kW": Unit(POWER, 1e3),
    "MW": Unit(POWER, 1e6),
    "J": Unit(ENERGY),
    "kJ": Unit(ENERGY, 1e3),
    "MJ": Unit(ENERGY, 1e6),
    "GJ": Unit(ENERGY, 1e9),
    "kWh": Unit(ENERGY, 3.6e6),
    "J/mol": Unit(MOLAR_ENERGY),
    "kJ/mol": Unit(MOLAR_ENERGY, 1e3),
    "m": Unit(LENGTH),
    "ft": Unit(LENGTH, 0.3048),
    "m2": Unit(AREA),
    "ft2": Unit(AREA, 0.09290304),
    "m3": Unit(VOLUME),
    "L": Unit(VOLUME, 1e-3),
    "mol/m3": Unit(CONCENTRATION),
    "kmol/m3": Unit(CONCENTRATION, 1e3),
    "mol/L": Unit(CONCENTRATION, 1e3),
    "mol/(m3 s)": Unit(REACTION_RATE),
    "kmol/(m3 h)": Unit(REACTION_RATE, 1e3 / 3600),
    "s": Unit(TIME),
    "min": Unit(TIME, 60.0),
    "h": Unit(TIME, 3600.0),
    "USD": Unit(MONEY),
    "USD/yr": Unit(ANNUAL_COST, 1.0 / YEAR_SECONDS),
    "USD/J": Unit(ENERGY_PRICE),
    "USD/GJ": Unit(ENERGY_PRICE, 1e-9),
    "USD/kWh": Unit(ENERGY_PRICE, 1.0 / 3.6e6),
    "W/K": Unit(CONDUCTANCE),
    "kW/K": Unit(CONDUCTANCE, 1e3),
    "W/(m2 K)": Unit(FILM),
}


class CaseValidationError(ValueError):
    """Invalid case data, with a path identifying the responsible field."""

    def __init__(self, path: str, message: str) -> None:
        self.path = path
        super().__init__(f"{path}: {message}")


def shown(value: Any) -> str:
    """Show a value the way its JSON file does, shortened if it's long.

    Args:
        value: The value.

    Returns:
        At most 60 characters.
    """
    try:
        text = json.dumps(value, ensure_ascii=False)
    except (TypeError, ValueError):
        text = repr(value)
    return text if len(text) <= 60 else text[:57] + "..."


def closest(value: Any, known: Iterable[str]) -> str:
    """End a sentence about an unknown name, with the known names that resemble it.

    Args:
        value: The unknown name.
        known: Known names.

    Returns:
        The end of the sentence, with its punctuation.
    """
    if not isinstance(value, str):
        return "."
    text, names = value.lower(), {k.lower(): k for k in known}
    matches = difflib.get_close_matches(text, names, n=2)
    if not matches and len(text) > 2:  # Such as "butane" or "minimize".
        matches = [n for n in names if text in n or (len(n) > 2 and n in text)][:3]
    return f"; did you mean {' or '.join(shown(names[m]) for m in matches)}?" if matches else "."


def unknown_name(noun: str, value: Any, known: Iterable[str]) -> str:
    """Describe a name outside a closed vocabulary, with a suggestion and the vocabulary.

    Args:
        noun: What the name stands for, such as ``"unit"``.
        value: The unknown name.
        known: Known names.

    Returns:
        The error message.
    """
    names = list(known)
    listed = f"Choose from {', '.join(names)}" if names else "None are declared"
    return f"unknown {noun} {shown(value)}{closest(value, names)} {listed}"


def choice(value: Any, options: Iterable[str], path: str, noun: str) -> str:
    """Read one name out of a closed vocabulary.

    Args:
        value: The value.
        options: Allowed names.
        path: Where the value sits in the document, for error messages.
        noun: What the name stands for, such as ``"unit"``.

    Returns:
        The name.
    """
    names = list(options)
    if not isinstance(value, str) or value not in names:
        raise CaseValidationError(path, unknown_name(noun, value, names))
    return value


def boolean(value: Any, path: str) -> bool:
    """Read a JSON boolean, rejecting 0, 1, and strings.

    Args:
        value: The value.
        path: Where the value sits in the document, for error messages.

    Returns:
        The boolean.
    """
    if not isinstance(value, bool):
        raise CaseValidationError(path, f"expected true or false, not {shown(value)}")
    return value


def number(value: Any, path: str) -> float:
    """Read a finite JSON number, rejecting booleans and implicit string casts.

    Args:
        value: The JSON value.
        path: Where the value sits in the document, for error messages.

    Returns:
        The number.
    """
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise CaseValidationError(path, f"expected a finite number, not {shown(value)}")
    try:
        result = float(value)
    except OverflowError:
        result = math.inf
    if not math.isfinite(result):
        raise CaseValidationError(path, "expected a finite number")
    return result


def integer(value: Any, path: str, minimum: int = 0, maximum: int = 10000) -> int:
    """Read a bounded JSON integer without truncating floats.

    Args:
        value: The JSON value.
        path: Where the value sits in the document, for error messages.
        minimum: Smallest value.
        maximum: Largest value.

    Returns:
        The integer.
    """
    if isinstance(value, bool) or not isinstance(value, int) or not minimum <= value <= maximum:
        raise CaseValidationError(
            path, f"expected an integer in [{minimum}, {maximum}], not {shown(value)}"
        )
    return value


def object_fields(
    value: Any, path: str, *, allowed: Iterable[str], required: Iterable[str] = ()
) -> dict[str, Any]:
    """Reject unknown or missing fields, naming the accepted ones.

    Args:
        value: The JSON object.
        path: Where the value sits in the document, for error messages.
        allowed: Names that it may have.
        required: Names that it must have.

    Returns:
        The object.
    """
    if not isinstance(value, dict) or not all(isinstance(k, str) for k in value):
        raise CaseValidationError(path, f"expected an object, not {shown(value)}")
    accepted, needed = sorted(allowed), sorted(set(required) - value.keys())
    for name in value:
        if name not in accepted:
            raise CaseValidationError(path, unknown_name("field", name, accepted))
    if needed:
        raise CaseValidationError(
            path, f"missing {', '.join(needed)}; the fields are {', '.join(accepted)}"
        )
    return value


def unit_for(symbol: Any, path: str = "unit") -> Unit:
    """Resolve a unit exactly; a misspelling never becomes a dimensionless value.

    Args:
        symbol: Symbol of the unit.
        path: Where the value sits in the document, for error messages.

    Returns:
        The unit.
    """
    return UNITS[choice(symbol, UNITS, path, "unit")]


def is_temperature(symbol: str) -> bool:
    """Whether a unit is for temperatures, and not for differences between them.

    Args:
        symbol: Symbol of the unit.

    Returns:
        True for ``K``, ``degC``, and ``degF``.
    """
    return unit_for(symbol).dimension == TEMPERATURE and not symbol.startswith("delta_")


def dimension_name(dimension: Dimension, *, difference: bool = False) -> str:
    """Name what a dimension measures, for an error message.

    Args:
        dimension: The dimension.
        difference: Whether the quantity is a difference, such as a temperature interval.

    Returns:
        The name, with an article.
    """
    if dimension == TEMPERATURE and difference:
        return "a temperature difference"
    return _DIMENSION_NAMES.get(dimension, "a quantity with no named unit")


def _suitable_units(dimension: Dimension, *, difference: bool = False) -> list[str]:
    """List the units of a dimension.

    A kelvin serves for an absolute temperature and for an interval. A degree Celsius or
    Fahrenheit has an offset, so an interval takes delta_degC or delta_degF instead.
    """
    return [
        k
        for k, unit in UNITS.items()
        if unit.dimension == dimension
        and (
            dimension != TEMPERATURE
            or (unit.offset == 0 if difference else not k.startswith("delta_"))
        )
    ]


def expected_unit(dimension: Dimension, *, difference: bool = False) -> str:
    """Say what a field measures and which units it accepts.

    Args:
        dimension: The dimension.
        difference: Whether the quantity is a difference, such as a temperature interval.

    Returns:
        The start of an error message.
    """
    symbols = _suitable_units(dimension, difference=difference)
    name = dimension_name(dimension, difference=difference)
    return f"expected {name}" + (f" in {', '.join(symbols)}" if symbols else "")


def _basis_hint(symbol: Any, dimension: Dimension) -> str:
    """Explain a unit whose likeliest substitute would change what the number means."""
    text = symbol.lower().replace(" ", "") if isinstance(symbol, str) else ""
    if dimension == PRESSURE and re.search(r"g\)?$|gauge", text) and not text.endswith("kg"):
        return "; pressures are absolute, so add the atmospheric pressure to a gauge one"
    if dimension == FLOW and re.match(r"(k|m)?g/|t/|tonnes?/|lbm?/", text):
        return "; flows are molar, so divide a mass flow by the molar mass"
    if dimension == FLOW and re.match(r"n?m3/|l/|s?cf|gpm|bbl/", text):
        return "; flows are molar, so convert a volume flow with the molar volume"
    return ""


def quantity(
    value: Any,
    dimension: Dimension,
    path: str,
    *,
    difference: bool = False,
) -> float:
    """Convert an explicit quantity, or a dimensionless bare number, into SI.

    Dimensional literals require ``{"value": ..., "unit": ...}``. Temperature
    differences reject affine absolute-temperature units.

    Args:
        value: A mapping with ``"value"`` and ``"unit"``, or a bare number.
        dimension: Dimension that it must have.
        path: Where the value sits in the document, for error messages.
        difference: Whether a temperature is a difference.

    Returns:
        The value in SI units.
    """
    wanted = expected_unit(dimension, difference=difference)
    if not isinstance(value, dict):
        if dimension == DIMENSIONLESS:
            return number(value, path)
        raise CaseValidationError(
            path, f'{wanted}, written as {{"value": ..., "unit": ...}}, not {shown(value)}'
        )
    data = object_fields(value, path, allowed=("value", "unit"), required=("value", "unit"))
    suitable = _suitable_units(dimension, difference=difference)
    if not isinstance(data["unit"], str) or data["unit"] not in suitable:
        hint = _basis_hint(data["unit"], dimension) or closest(data["unit"], suitable).rstrip(".")
        raise CaseValidationError(path + ".unit", f"{wanted}, not {shown(data['unit'])}{hint}")
    unit = UNITS[data["unit"]]
    return number(
        number(data["value"], path + ".value") * unit.factor + unit.offset, path + ".si_value"
    )


def display_value(value: float, symbol: str) -> float:
    """Convert an SI result to a requested display unit.

    Args:
        value: The value in SI units.
        symbol: Symbol of the unit to show.

    Returns:
        The value in that unit.
    """
    unit = unit_for(symbol)
    return (value - unit.offset) / unit.factor


def multiply_dimensions(left: Dimension, right: Dimension, sign: int = 1) -> Dimension:
    """Combine dimensions for multiplication or division.

    Args:
        left: First dimension.
        right: Second dimension.
        sign: 1 to multiply, or -1 to divide.

    Returns:
        The combined dimension.
    """
    return tuple(a + sign * b for a, b in zip(left, right, strict=True))  # type: ignore[return-value]
