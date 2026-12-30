"""Versioned, immutable, portable process definitions.

Only registered units and a bounded expression grammar can appear in a case.
There are no Python expressions, imports, pickle objects, or executable file
references in the format. Arbitrary Python flowsheets remain a separate API.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp

from fugacio.sim.cases.jsonio import canonical_json, digest, loads, read_json, write_json
from fugacio.sim.cases.quantities import (
    DIMENSIONLESS,
    FLOW,
    MOLAR_ENERGY,
    PRESSURE,
    TEMPERATURE,
    CaseValidationError,
    Dimension,
    boolean,
    choice,
    closest,
    dimension_name,
    display_value,
    expected_unit,
    integer,
    number,
    object_fields,
    quantity,
    shown,
    unit_for,
)
from fugacio.thermo.components import DATABASE, get

SCHEMA_VERSION = 1
_NAME = re.compile(r"[A-Za-z][A-Za-z0-9_-]{0,63}\Z")


def identifier(value: Any, path: str) -> str:
    """Validate a portable identifier usable in files, metrics, and connections.

    Args:
        value: The name.
        path: Where the value sits in the document, for error messages.

    Returns:
        The name.
    """
    if not isinstance(value, str) or not _NAME.fullmatch(value):
        raise CaseValidationError(
            path, f"use a letter followed by up to 63 letters, digits, _ or -, not {shown(value)}"
        )
    return value


def text(value: Any, path: str) -> str:
    """Read a description of at most 20000 characters.

    Args:
        value: The value.
        path: Where the value sits in the document, for error messages.

    Returns:
        The text.
    """
    if not isinstance(value, str) or len(value) > 20000:
        raise CaseValidationError(path, "expected text of at most 20000 characters")
    return value


def component_name(value: Any, path: str) -> str:
    """Resolve a component name to the database's own spelling.

    Args:
        value: The value.
        path: Where the value sits in the document, for error messages.

    Returns:
        The name in the database.
    """
    if not isinstance(value, str) or value.strip().lower() not in DATABASE:
        raise CaseValidationError(
            path,
            f"unknown component {shown(value)}{closest(value, DATABASE)} "
            "fugacio.thermo.names() lists the known ones",
        )
    return get(value).name


def sequence(value: Any, path: str, *, minimum: int = 0, maximum: int = 1000) -> list[Any]:
    """Read a bounded array with a path-aware length error.

    Args:
        value: The JSON value.
        path: Where the value sits in the document, for error messages.
        minimum: Smallest length.
        maximum: Largest length.

    Returns:
        The list.
    """
    if not isinstance(value, list) or not minimum <= len(value) <= maximum:
        size = f"{minimum}" if minimum == maximum else f"{minimum} to {maximum}"
        found = f"{len(value)}" if isinstance(value, list) else shown(value)
        raise CaseValidationError(path, f"expected an array of {size} items, not {found}")
    return value


@dataclass(frozen=True)
class Parameter:
    """A scalar operating parameter with SI defaults and optional SI bounds."""

    name: str
    value: float
    unit: str
    lower: float | None = None
    upper: float | None = None

    @property
    def dimension(self) -> Dimension:
        """Physical dimension of this parameter."""
        return unit_for(self.unit).dimension

    @property
    def difference(self) -> bool:
        """Whether the parameter represents a temperature interval."""
        return self.unit.startswith("delta_")

    def check(self, value: float, path: str) -> None:
        """Reject overrides outside the declared bounds."""
        for side, bound, beyond in (
            ("below its lower", self.lower, self.lower is not None and value < self.lower),
            ("above its upper", self.upper, self.upper is not None and value > self.upper),
        ):
            if beyond and bound is not None:
                given, limit = (display_value(v, self.unit) for v in (value, bound))
                unit = "" if self.unit == "1" else " " + self.unit
                raise CaseValidationError(
                    path, f"{given:.10g}{unit} is {side} bound of {limit:.10g}{unit}"
                )


def parse_parameters(data: Any) -> dict[str, Parameter]:
    """Parse scalar parameter declarations, converting defaults and bounds together.

    Args:
        data: The declarations in the case.

    Returns:
        The compiled parameters, by name.
    """
    if not isinstance(data, dict) or len(data) > 1000:
        raise CaseValidationError("parameters", "expected an object with at most 1000 parameters")
    result = {}
    for name, raw in data.items():
        path = "parameters." + identifier(name, "parameters")
        d = object_fields(
            raw,
            path,
            allowed={"value", "unit", "lower", "upper", "description"},
            required={"value", "unit"},
        )
        text(d.get("description", ""), path + ".description")
        u = unit_for(d["unit"], path + ".unit")

        def convert(key: str, d: Any = d, path: str = path, u: Any = u) -> float:
            return number(number(d[key], path + "." + key) * u.factor + u.offset, path + "." + key)

        p = Parameter(
            name,
            convert("value"),
            d["unit"],
            convert("lower") if "lower" in d else None,
            convert("upper") if "upper" in d else None,
        )
        if p.lower is not None and p.upper is not None and p.lower > p.upper:
            raise CaseValidationError(path, "lower bound exceeds upper bound")
        p.check(p.value, path)
        result[name] = p
    return result


def parse_overrides(overrides: Any, parameters: dict[str, Parameter]) -> dict[str, float]:
    """Convert explicit quantities for named parameters into SI values within their bounds.

    Args:
        overrides: Quantities by parameter name, or ``None``.
        parameters: Declared parameters, by name.

    Returns:
        Values in SI units, by parameter name.
    """
    if overrides is None:
        return {}
    if not isinstance(overrides, dict):
        raise CaseValidationError(
            "parameters",
            'expected an object such as {"name": {"value": ..., "unit": ...}}, '
            f"not {shown(overrides)}",
        )
    result = {}
    for name, raw in overrides.items():
        p = parameters[choice(name, parameters, "parameters", "parameter")]
        path = "parameters." + name
        result[name] = quantity(raw, p.dimension, path, difference=p.difference)
        p.check(result[name], path)
    return result


def value_spec(
    value: Any,
    dimension: Dimension,
    parameters: dict[str, Parameter],
    path: str,
    *,
    difference: bool = False,
) -> float | str:
    """Compile a literal or ``{"parameter": name}`` reference into an SI value spec.

    Args:
        value: The literal or the reference.
        dimension: Dimension that it must have.
        parameters: Declared parameters, by name.
        path: Where the value sits in the document, for error messages.
        difference: Whether a temperature is a difference.

    Returns:
        The value in SI units, or the name of a parameter.
    """
    if isinstance(value, dict) and "parameter" in value:
        d = object_fields(value, path, allowed={"parameter"}, required={"parameter"})
        name = choice(d["parameter"], parameters, path + ".parameter", "parameter")
        p = parameters[name]
        if p.dimension != dimension or (dimension == TEMPERATURE and p.difference != difference):
            raise CaseValidationError(
                path,
                f"{expected_unit(dimension, difference=difference)}, but parameter "
                f"{shown(name)} is {dimension_name(p.dimension, difference=p.difference)} "
                f"in {p.unit}",
            )
        return name
    return quantity(value, dimension, path, difference=difference)


def resolve_value(value: Any, parameters: dict[str, Any]) -> Any:
    """Resolve an already validated SI value tree without making traced values concrete.

    Args:
        value: A compiled value, or a mapping or list of them.
        parameters: Parameter values in SI units, by name.

    Returns:
        The values in SI units.
    """
    if isinstance(value, str):
        return parameters[value]
    if isinstance(value, list | tuple):
        return jnp.asarray([resolve_value(v, parameters) for v in value])
    return jnp.asarray(value, dtype=float)


@partial(jax.jit, static_argnums=0)
def _ph_stream(components: tuple[str, ...], z: Any, flow: Any, p: Any, h: Any, package: Any) -> Any:
    """Flash a feed to its enthalpy; a failure gives a NaN stream, which a run reports."""
    from fugacio.sim.stream import Stream

    return Stream.from_ph(components, z, flow, p, h, model=package)


@dataclass(frozen=True)
class FeedDefinition:
    """Compiled feed specifications, retaining explicit branch selection."""

    name: str
    flow: float | str
    z: tuple[float | str, ...]
    pressure: float | str
    temperature: float | str | None
    enthalpy: float | str | None
    phase: str | None

    def build(self, components: tuple[str, ...], parameters: dict[str, Any], package: Any) -> Any:
        """Construct a differentiable stream from operating parameters."""
        from fugacio.sim.stream import Stream

        z = resolve_value(self.z, parameters)
        flow = resolve_value(self.flow, parameters)
        p = resolve_value(self.pressure, parameters)
        if self.enthalpy is not None:
            h = resolve_value(self.enthalpy, parameters)
            return _ph_stream(components, z, flow, p, h, package)
        return Stream.from_fractions(
            components, z, flow, resolve_value(self.temperature, parameters), p, phase=self.phase
        )


def parse_feeds(
    data: Any, components: tuple[str, ...], parameters: dict[str, Parameter]
) -> tuple[FeedDefinition, ...]:
    """Validate feed bases and specifications without running thermodynamics.

    Args:
        data: The declarations in the case.
        components: The case's component names.
        parameters: Declared parameters, by name.

    Returns:
        The compiled feeds.
    """
    if not isinstance(data, dict) or not 1 <= len(data) <= 1000:
        raise CaseValidationError("feeds", "expected an object with 1 to 1000 named feeds")
    result = []
    for name, raw in data.items():
        path = "feeds." + identifier(name, "feeds")
        d = object_fields(
            raw,
            path,
            allowed={"flow", "z", "temperature", "pressure", "enthalpy", "phase"},
            required={"flow", "z", "pressure"},
        )
        if ("temperature" in d) == ("enthalpy" in d):
            raise CaseValidationError(path, "specify exactly one of temperature and enthalpy")
        phase = d.get("phase")
        if phase is not None:
            choice(phase, ("liquid", "vapor"), path + ".phase", "phase")
            if "enthalpy" in d:
                raise CaseValidationError(
                    path + ".phase", "an enthalpy already determines the phase; remove this field"
                )

        def v(key: str, dim: Dimension, d: Any = d, path: str = path) -> float | str:
            return value_spec(d[key], dim, parameters, path + "." + key)

        fractions = sequence(d["z"], path + ".z", minimum=len(components), maximum=len(components))
        result.append(
            FeedDefinition(
                name,
                v("flow", FLOW),
                tuple(
                    value_spec(x, DIMENSIONLESS, parameters, f"{path}.z[{i}]")
                    for i, x in enumerate(fractions)
                ),
                v("pressure", PRESSURE),
                v("temperature", TEMPERATURE) if "temperature" in d else None,
                v("enthalpy", MOLAR_ENERGY) if "enthalpy" in d else None,
                phase,
            )
        )
    return tuple(result)


def validate_feed_values(feeds: tuple[FeedDefinition, ...], parameters: dict[str, float]) -> None:
    """Check a concrete set of feed conditions before compiling any physical calculation.

    Args:
        feeds: The compiled feeds.
        parameters: Parameter values in SI units, by name.
    """

    def r(value: float | str) -> float:
        return parameters[value] if isinstance(value, str) else value

    for feed in feeds:
        path = "feeds." + feed.name
        z = [r(v) for v in feed.z]
        if any(x < 0 or x > 1 for x in z) or abs(sum(z) - 1.0) > 1e-10:
            raise CaseValidationError(
                path + ".z", f"mole fractions must be nonnegative and sum to 1, not {sum(z):.12g}"
            )
        if r(feed.flow) < 0:
            raise CaseValidationError(path + ".flow", "molar flow must be nonnegative")
        if r(feed.pressure) <= 0:
            raise CaseValidationError(path + ".pressure", "absolute pressure must be positive")
        if feed.temperature is not None and r(feed.temperature) <= 0:
            raise CaseValidationError(
                path + ".temperature", "absolute temperature must be positive"
            )
    if not any(r(f.flow) > 0 for f in feeds):
        raise CaseValidationError("feeds", "at least one feed must have positive flow")


def _package_schema(raw: Any, components: tuple[str, ...]) -> None:
    from fugacio.sim.models import CUBICS, METHODS, REFERENCE_METHODS

    d = object_fields(
        raw,
        "property_package",
        allowed={"method", "options", "measured_fit", "qualification"},
        required={"method"},
    )
    method = choice(d["method"], METHODS, "property_package.method", "method")
    supported = {"parameter_policy"}
    if method in ("pr", "srk", "rk", "vdw", "pcsaft"):
        supported |= {"kij", "use_database_kij"}
    elif method in ("ideal", "henry", "nrtl", "uniquac", "unifac", "dortmund"):
        supported |= {"eos", "henry", "kij", "vapor", "poynting", "phi_saturation"}
        supported |= {"alpha_default"} if method == "nrtl" else set()
    opts = object_fields(d.get("options", {}), "property_package.options", allowed=supported)
    if method in REFERENCE_METHODS and len(components) != 1:
        raise CaseValidationError(
            "property_package", "reference-fluid packages require one component"
        )
    if "measured_fit" in d and set(opts) - {"parameter_policy"}:
        raise CaseValidationError(
            "property_package.options", "measured fits retain their fitted model assumptions"
        )
    for key in ("poynting", "phi_saturation", "use_database_kij"):
        if key in opts:
            boolean(opts[key], "property_package.options." + key)
    for key, options in (
        ("vapor", ("ideal", "eos")),
        ("eos", CUBICS),
        ("parameter_policy", ("strict", "allow_ideal")),
    ):
        if key in opts:
            choice(opts[key], options, "property_package.options." + key, "value")
    if "alpha_default" in opts:
        alpha = number(opts["alpha_default"], "property_package.options.alpha_default")
        if not 0 < alpha < 1:
            raise CaseValidationError(
                "property_package.options.alpha_default", f"must be between 0 and 1, not {alpha:g}"
            )
    if "henry" in opts:
        path = "property_package.options.henry"
        for i, gas in enumerate(sequence(opts["henry"], path, minimum=1, maximum=len(components))):
            choice(gas, components, f"{path}[{i}]", "component")
    if "kij" in opts:
        path, n = "property_package.options.kij", len(components)
        for i, row in enumerate(sequence(opts["kij"], path, minimum=n, maximum=n)):
            for j, value in enumerate(sequence(row, f"{path}[{i}]", minimum=n, maximum=n)):
                number(value, f"{path}[{i}][{j}]")
    if "measured_fit" in d:
        if d["method"] != "nrtl" or len(components) != 2:
            raise CaseValidationError(
                "property_package.measured_fit", "requires a binary NRTL package"
            )
        if not isinstance(d["measured_fit"], dict):
            raise CaseValidationError(
                "property_package.measured_fit", "expected an inline MeasuredFit artifact"
            )
    if "qualification" in d:
        q = object_fields(
            d["qualification"],
            "property_package.qualification",
            allowed={"holdout_ids"},
            required={"holdout_ids"},
        )
        ids = sequence(q["holdout_ids"], "property_package.qualification.holdout_ids", minimum=1)
        if (
            "measured_fit" not in d
            or not all(isinstance(i, str) for i in ids)
            or len(set(ids)) != len(ids)
        ):
            raise CaseValidationError(
                "property_package.qualification", "requires a measured fit and unique holdout IDs"
            )


@dataclass(frozen=True)
class ProcessCase:
    """An immutable validated case with a stable content hash.

    Construct with `from_dict` or `load`. ``to_dict`` returns a new
    object, so a caller cannot mutate a compiled case by editing its source map.
    """

    _json: str

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> ProcessCase:
        """Validate an entire process description, including topology and metric dimensions."""
        # Normalize Python tuples to JSON arrays and reject non-JSON objects.
        try:
            d = loads(canonical_json(value))
        except CaseValidationError:
            raise
        except (TypeError, ValueError) as exc:
            raise CaseValidationError("case", f"not a JSON document: {exc}") from exc
        object_fields(
            d,
            "case",
            allowed={
                "schema_version",
                "name",
                "description",
                "components",
                "property_package",
                "parameters",
                "feeds",
                "units",
                "metrics",
                "specifications",
                "economics",
                "reaction_sets",
            },
            required={"schema_version", "name", "components", "property_package", "feeds", "units"},
        )
        if integer(d["schema_version"], "schema_version") != SCHEMA_VERSION:
            raise CaseValidationError("schema_version", f"supported version is {SCHEMA_VERSION}")
        identifier(d["name"], "name")
        text(d.get("description", ""), "description")
        canonical = tuple(
            component_name(n, f"components[{i}]")
            for i, n in enumerate(sequence(d["components"], "components", minimum=1, maximum=100))
        )
        if len(set(canonical)) != len(canonical):
            raise CaseValidationError("components", "each component can appear only once")
        d["components"] = list(canonical)
        _package_schema(d["property_package"], canonical)
        params = parse_parameters(d.setdefault("parameters", {}))
        feeds = parse_feeds(d["feeds"], canonical, params)
        values = {k: p.value for k, p in params.items()}
        validate_feed_values(feeds, values)
        from fugacio.sim.cases.registry import parse_units, validate_topology, validate_unit_values

        units = parse_units(d["units"], canonical, params, d.get("reaction_sets", {}))
        validate_topology(feeds, units)
        validate_unit_values(units, values)
        from fugacio.sim.cases.expressions import validate_metrics, validate_specifications

        validate_metrics(d, units, params)
        validate_specifications(d, units, params)
        from fugacio.sim.cases.costing import validate_economics

        validate_economics(d, units, params)
        return cls(canonical_json(d))

    @classmethod
    def load(cls, path: str | Path) -> ProcessCase:
        """Read and validate a portable JSON case."""
        return cls.from_dict(read_json(path))

    def save(self, path: str | Path) -> None:
        """Atomically save the case with its explicit input units."""
        write_json(path, self.to_dict())

    def to_dict(self) -> dict[str, Any]:
        """Return a detached JSON representation."""
        return loads(self._json)

    @property
    def name(self) -> str:
        """Portable case name."""
        return self.to_dict()["name"]

    @property
    def case_id(self) -> str:
        """SHA-256 identity of this exact case revision."""
        return digest(self.to_dict())

    @property
    def components(self) -> tuple[str, ...]:
        """Canonical ordered component basis."""
        return tuple(self.to_dict()["components"])

    @property
    def parameters(self) -> dict[str, Parameter]:
        """Fresh parameter declarations in SI."""
        return parse_parameters(self.to_dict()["parameters"])

    def with_parameters(self, overrides: dict[str, Any]) -> ProcessCase:
        """Create a new case revision using explicit quantities for parameter updates."""
        d, parameters = self.to_dict(), self.parameters
        for name, si in parse_overrides(overrides, parameters).items():
            d["parameters"][name]["value"] = display_value(si, parameters[name].unit)
        return self.from_dict(d)
