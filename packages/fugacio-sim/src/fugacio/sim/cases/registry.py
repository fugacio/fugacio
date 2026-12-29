"""Registered case units sharing the existing physical implementations.

The registry is a closed, inspectable vocabulary for portable case files.
Settings compile to SI value trees; structural settings remain static while
operating references remain differentiable. Unit results retain all reported
energy transfers, equipment quantities, stage profiles, and reaction sources.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from typing import Any, NamedTuple

import jax.numpy as jnp

from fugacio.sim import unit_limits as limits
from fugacio.sim.cases.quantities import (
    AREA,
    CONDUCTANCE,
    DIMENSIONLESS,
    FILM,
    FLOW,
    POWER,
    PRESSURE,
    TEMPERATURE,
    UNITS,
    VOLUME,
    CaseValidationError,
    Dimension,
    Unit,
    choice,
    integer,
    number,
    object_fields,
    shown,
)
from fugacio.sim.cases.schema import (
    FeedDefinition,
    Parameter,
    identifier,
    resolve_value,
    sequence,
    value_spec,
)
from fugacio.sim.stream import Stream
from fugacio.thermo.diagnostics import SolveReport, residual_report


@dataclass(frozen=True)
class ScalarSetting:
    """Dimensional and physical constraints for one scalar unit setting."""

    dimension: Dimension = DIMENSIONLESS
    default: float | None = None
    lower: float | None = None
    upper: float | None = None
    positive: bool = False
    difference: bool = False


_TEMPERATURE = ScalarSetting(TEMPERATURE, positive=True)
_PRESSURE = ScalarSetting(PRESSURE, positive=True)
_DROP = ScalarSetting(PRESSURE, default=0.0, lower=0.0)
_EFFICIENCY = ScalarSetting(default=0.75, positive=True, upper=1.0)


@dataclass(frozen=True)
class UnitType:
    """A registered physical unit's ports and scalar setting vocabulary.

    A unit takes exactly one of the settings in ``exactly_one``, and all the settings of
    exactly one group in ``alternatives``.
    """

    name: str
    inputs: tuple[int, int]
    outputs: tuple[int, int]
    scalars: dict[str, ScalarSetting]
    required: tuple[str, ...] = ()
    exactly_one: tuple[str, ...] = ()
    alternatives: tuple[tuple[str, ...], ...] = ()
    structural: tuple[str, ...] = ()
    description: str = ""
    backends: tuple[str, ...] = ("sequential", "eo")
    structural_required: tuple[str, ...] = ()


#: What to write for each structural setting, which isn't a single number.
STRUCTURAL_SETTINGS = {
    "condenser": '`"total"` (the default), `"partial"`, or `null` for none',
    "extents": "A list with the extent of each reaction in the set, as a molar flow",
    "feed_stages": "A list with a stage number for each inlet; stage 1 is the top",
    "flow": '`"counter"` (the default) or `"parallel"`',
    "fractions": "A list with a fraction for each outlet",
    "key": "The name of the reactant that `conversion` refers to",
    "n_stages": "A whole number from 2 to 500, counting the condenser and the reboiler",
    "nu": "A list with a stoichiometric coefficient for each component",
    "reaction_set": "The name of a set under `reaction_sets`",
    "reaction_volumes": "A list with a volume for each stage, or one volume for every "
    "stage but the top and the bottom",
    "reboiler": '`"kettle"` (the default) or `null` for none',
    "side_draws": "A list of side draws, each with `stage`, `phase`, and `rate` or `ratio`",
    "specs": "A list of column specifications, each with `kind` and `value`",
    "split_to_top": "A list with the fraction of each component that goes to the first outlet",
    "stage_duties": "A list of stage duties, each with `stage` and `duty`",
    "steps": "A whole number from 1 to 4,096; 64 by default",
    "zones": "A whole number from 1 to 100; 1 by default",
}

UNIT_TYPES: dict[str, UnitType] = {
    "mixer": UnitType(
        "mixer",
        (1, 100),
        (1, 1),
        {"t": _TEMPERATURE, "p": _PRESSURE},
        description="Adiabatic or temperature-specified mixer.",
    ),
    "splitter": UnitType(
        "splitter",
        (1, 1),
        (2, 100),
        {},
        structural=("fractions",),
        structural_required=("fractions",),
        description="Conservative flow splitter.",
    ),
    "heater": UnitType(
        "heater",
        (1, 1),
        (1, 1),
        {
            "t_out": _TEMPERATURE,
            "duty": ScalarSetting(POWER),
            "vapor_fraction": ScalarSetting(lower=0.0, upper=1.0),
            "dp": _DROP,
        },
        exactly_one=("t_out", "duty", "vapor_fraction"),
        description=(
            "Heater or cooler with an outlet temperature, duty, or outlet vapor-fraction "
            "specification, from 0 at the bubble point to 1 at the dew point."
        ),
    ),
    "valve": UnitType(
        "valve",
        (1, 1),
        (1, 1),
        {"p_out": _PRESSURE},
        required=("p_out",),
        description="Isenthalpic pressure letdown.",
    ),
    "pump": UnitType(
        "pump",
        (1, 1),
        (1, 1),
        {"p_out": _PRESSURE, "efficiency": _EFFICIENCY},
        required=("p_out",),
        description="Liquid pump retaining shaft power.",
    ),
    "compressor": UnitType(
        "compressor",
        (1, 1),
        (1, 1),
        {"p_out": _PRESSURE, "efficiency": _EFFICIENCY},
        required=("p_out",),
        description="Isentropic compressor with efficiency.",
    ),
    "turbine": UnitType(
        "turbine",
        (1, 1),
        (1, 1),
        {"p_out": _PRESSURE, "efficiency": ScalarSetting(default=0.85, positive=True, upper=1.0)},
        required=("p_out",),
        description="Isentropic expansion retaining recovered power.",
    ),
    "flash": UnitType(
        "flash",
        (1, 1),
        (2, 2),
        {"t": _TEMPERATURE, "p": _PRESSURE, "duty": ScalarSetting(POWER)},
        required=("p",),
        exactly_one=("t", "duty"),
        description=(
            "Flash drum with vapor and liquid products: isothermal at t (duty reported) "
            "or at a specified duty (zero is an adiabatic drum)."
        ),
    ),
    "component_separator": UnitType(
        "component_separator",
        (1, 1),
        (2, 2),
        {
            "top_t": _TEMPERATURE,
            "top_p": _PRESSURE,
            "bottom_t": _TEMPERATURE,
            "bottom_p": _PRESSURE,
        },
        structural=("split_to_top",),
        structural_required=("split_to_top",),
        description="Specified component split; inferred heat is explicitly reported.",
    ),
    "heat_exchanger": UnitType(
        "heat_exchanger",
        (2, 2),
        (2, 2),
        {
            "duty": ScalarSetting(POWER, lower=0.0),
            "t_hot_out": _TEMPERATURE,
            "t_cold_out": _TEMPERATURE,
            "min_approach": ScalarSetting(TEMPERATURE, lower=0.0, difference=True),
            "ua": ScalarSetting(CONDUCTANCE, positive=True),
            "area": ScalarSetting(AREA, positive=True),
            "u": ScalarSetting(FILM, positive=True),
            "dp_hot": _DROP,
            "dp_cold": _DROP,
        },
        exactly_one=("duty", "t_hot_out", "t_cold_out", "min_approach", "ua", "area"),
        structural=("flow", "zones"),
        description=(
            "Two-sided exchanger, retaining duty, area, conductance, and temperature curves."
        ),
    ),
    "column": UnitType(
        "column",
        (1, 100),
        (2, 100),
        {
            "p": _PRESSURE,
            "p_top": _PRESSURE,
            "p_bottom": _PRESSURE,
            "efficiency": ScalarSetting(default=1.0, positive=True, upper=1.0),
            "reflux_temperature": _TEMPERATURE,
        },
        alternatives=(("p",), ("p_top", "p_bottom")),
        structural=(
            "n_stages",
            "feed_stages",
            "specs",
            "condenser",
            "reboiler",
            "side_draws",
            "stage_duties",
            "reaction_set",
            "reaction_volumes",
        ),
        structural_required=("n_stages", "feed_stages", "specs"),
        description=(
            "Rigorous MESH column with complete products and stage profiles. Give p for a "
            "uniform pressure, or p_top and p_bottom for a linear profile. The efficiency is "
            "one number or a list with one per stage. A side draw's fraction is its flow "
            "divided by the flow of that phase to the next stage."
        ),
    ),
    "stoichiometric_reactor": UnitType(
        "stoichiometric_reactor",
        (1, 1),
        (1, 1),
        {
            "conversion": ScalarSetting(lower=0.0, upper=1.0),
            "t_out": _TEMPERATURE,
            "duty": ScalarSetting(POWER),
            "dp": _DROP,
        },
        exactly_one=("t_out", "duty"),
        alternatives=(("nu", "key", "conversion"), ("reaction_set", "extents")),
        structural=("nu", "key", "reaction_set", "extents"),
        description=(
            "Specified reaction and formation-consistent energy. Give nu, key, and conversion "
            "for one reaction with a conversion of its key reactant, or reaction_set and "
            "extents, a list of molar flows with one per reaction."
        ),
    ),
}

for _kind in ("equilibrium_reactor", "cstr", "pfr"):
    UNIT_TYPES[_kind] = UnitType(
        _kind,
        (1, 1),
        (1, 1),
        {
            "t_out": _TEMPERATURE,
            "duty": ScalarSetting(POWER),
            "dp": _DROP,
            **(
                {"volume": ScalarSetting(VOLUME, positive=True)}
                if _kind != "equilibrium_reactor"
                else {}
            ),
        },
        required=("reaction_set",) + (("volume",) if _kind != "equilibrium_reactor" else ()),
        exactly_one=("t_out", "duty"),
        structural=("reaction_set",) + (("steps",) if _kind == "pfr" else ()),
        description={
            "equilibrium_reactor": "Reactor whose outlet reaches equilibrium in a single phase.",
            "cstr": "Well-mixed tank with a given volume and kinetics.",
            "pfr": "Plug-flow reactor with a given volume and kinetics.",
        }[_kind],
    )
UNIT_TYPES["reactive_flash"] = UnitType(
    "reactive_flash",
    (1, 1),
    (2, 2),
    {"t": _TEMPERATURE, "p": _PRESSURE},
    required=("t", "p", "reaction_set"),
    structural=("reaction_set",),
    description="Chemical and phase equilibrium with vapor/liquid products and heat duty.",
)


_COLUMN_SPEC_DIMS = {
    "reflux_ratio": DIMENSIONLESS,
    "boilup_ratio": DIMENSIONLESS,
    "reflux_rate": FLOW,
    "distillate_rate": FLOW,
    "bottoms_rate": FLOW,
    "condenser_duty": POWER,
    "reboiler_duty": POWER,
    "mole_fraction": DIMENSIONLESS,
    "recovery": DIMENSIONLESS,
    "component_flow": FLOW,
    "stage_temperature": TEMPERATURE,
}
_DRAW_DIMS = {"rate": FLOW, "ratio": DIMENSIONLESS}


@dataclass(frozen=True)
class UnitDefinition:
    """A validated, compiled unit definition over one case component basis."""

    name: str
    kind: str
    inlets: tuple[str, ...]
    outlets: tuple[str, ...]
    settings: dict[str, Any]
    structure: dict[str, Any] = field(default_factory=dict)

    @property
    def unit_type(self) -> UnitType:
        """Registry entry for this unit."""
        return UNIT_TYPES[self.kind]


def component_index(name: Any, components: tuple[str, ...], path: str) -> int:
    """Resolve component names in specifications, rejecting index ambiguity.

    Args:
        name: Component name.
        components: Component names, in order.
        path: Where the value sits in the document, for error messages.

    Returns:
        Position of the component.
    """
    if not isinstance(name, str) or name.strip().lower() not in components:
        name = choice(name, components, path, "component of this case")
    return components.index(name.strip().lower())


def element_matrix(components: tuple[str, ...]) -> tuple[tuple[str, ...], list[list[float]]]:
    """Read exact element counts from the component formulas, including parentheses.

    Args:
        components: The case's component names.

    Returns:
        The elements, and the number of atoms of each (rows) in each component (columns).
    """
    from fugacio.thermo.reaction_system import element_matrix as shared_elements

    try:
        return shared_elements(components)
    except ValueError as exc:
        raise CaseValidationError("reaction", str(exc)) from exc


def _column_structure(
    raw: dict[str, Any],
    components: tuple[str, ...],
    params: dict[str, Parameter],
    path: str,
    n_in: int,
    outlets: tuple[str, ...],
) -> dict[str, Any]:
    # A specification names a side draw by its outlet stream.
    products = {
        **{name: f"draw:{k}" for k, name in enumerate(outlets[2:])},
        "distillate": "distillate",
        "bottoms": "bottoms",
    }
    n = integer(raw.get("n_stages"), path + ".n_stages", 2, 500)
    stages = [
        integer(v, path + ".feed_stages", 1, n)
        for v in sequence(raw.get("feed_stages"), path + ".feed_stages", minimum=n_in, maximum=n_in)
    ]
    condenser = raw.get("condenser", "total")
    reboiler = raw.get("reboiler", "kettle")
    for value, key, options in (
        (condenser, "condenser", ("total", "partial")),
        (reboiler, "reboiler", ("kettle",)),
    ):
        if value is not None:
            choice(value, options, f"{path}.{key}", f"{key} type (use null for none)")
    specs = []
    count = int(condenser is not None) + int(reboiler is not None)
    declared = sequence(raw.get("specs", []), path + ".specs")
    if len(declared) != count:
        raise CaseValidationError(
            path + ".specs",
            "a column needs one specification for its condenser and one for its reboiler; "
            f"this one needs {count}, not {len(declared)}",
        )
    for i, spec in enumerate(declared):
        sp = f"{path}.specs[{i}]"
        d = object_fields(
            spec,
            sp,
            allowed={"kind", "value", "component", "product", "stage"},
            required={"kind", "value"},
        )
        kind = choice(d["kind"], _COLUMN_SPEC_DIMS, sp + ".kind", "column specification")
        compiled: dict[str, Any] = {
            "kind": kind,
            "value": value_spec(d["value"], _COLUMN_SPEC_DIMS[kind], params, sp + ".value"),
        }
        if kind in ("mole_fraction", "recovery", "component_flow"):
            for key in ("component", "product"):
                if key not in d:
                    raise CaseValidationError(sp, f"a {kind} specification needs a {key}")
            compiled["component"] = component_index(d["component"], components, sp + ".component")
            compiled["product"] = products[
                choice(d["product"], products, sp + ".product", "column product")
            ]
        elif "component" in d or "product" in d:
            raise CaseValidationError(
                sp,
                "component and product apply only to mole_fraction, recovery, and "
                "component_flow specifications",
            )
        if kind == "stage_temperature":
            compiled["stage"] = integer(d.get("stage"), sp + ".stage", 1, n)
        elif "stage" in d:
            raise CaseValidationError(sp, "stage applies only to a stage_temperature specification")
        specs.append(compiled)
    signatures = [(s["kind"], s.get("component"), s.get("product"), s.get("stage")) for s in specs]
    if len(set(signatures)) != len(signatures):
        raise CaseValidationError(path + ".specs", "duplicate column specifications")
    draws = []
    for i, draw in enumerate(sequence(raw.get("side_draws", []), path + ".side_draws")):
        dp = f"{path}.side_draws[{i}]"
        d = object_fields(
            draw,
            dp,
            allowed={"stage", "phase", *_DRAW_DIMS},
            required={"stage", "phase"},
        )
        given = [key for key in _DRAW_DIMS if key in d]
        if len(given) != 1:
            raise CaseValidationError(dp, "give either rate or ratio")
        (size,) = given
        choice(d["phase"], ("liquid", "vapor"), dp + ".phase", "phase")
        draws.append(
            {
                "stage": integer(d["stage"], dp + ".stage", 1, n),
                "phase": d["phase"],
                size: value_spec(d[size], _DRAW_DIMS[size], params, f"{dp}.{size}"),
            }
        )
    if len(outlets) != 2 + len(draws):
        raise CaseValidationError(
            path,
            "a column's outlets are its distillate, its bottoms, and one stream per side draw; "
            f"with {len(draws)} side draws, it needs {2 + len(draws)} outlets, not {len(outlets)}",
        )
    duties = []
    for i, duty in enumerate(sequence(raw.get("stage_duties", []), path + ".stage_duties")):
        dp = f"{path}.stage_duties[{i}]"
        d = object_fields(duty, dp, allowed={"stage", "duty"}, required={"stage", "duty"})
        duties.append(
            {
                "stage": integer(d["stage"], dp + ".stage", 1, n),
                "duty": value_spec(d["duty"], POWER, params, dp + ".duty"),
            }
        )
    return {
        "n_stages": n,
        "feed_stages": stages,
        "condenser": condenser,
        "reboiler": reboiler,
        "specs": specs,
        "side_draws": draws,
        "stage_duties": duties,
    }


def _per_stage(
    raw: Any,
    dimension: Dimension,
    structure: dict[str, Any],
    parameters: dict[str, Parameter],
    path: str,
) -> list[float | str]:
    """Read one value per column stage, from the top."""
    n = structure["n_stages"]
    return [
        value_spec(v, dimension, parameters, f"{path}[{i}]")
        for i, v in enumerate(sequence(raw, path, minimum=n, maximum=n))
    ]


def _single_reaction(
    source: dict[str, Any], components: tuple[str, ...], sp: str
) -> dict[str, Any]:
    """Read a reaction's coefficients and its key reactant."""
    n = len(components)
    nu = [
        number(v, f"{sp}.nu[{i}]")
        for i, v in enumerate(sequence(source["nu"], sp + ".nu", minimum=n, maximum=n))
    ]
    key_index = component_index(source["key"], components, sp + ".key")
    if not any(v > 0 for v in nu):
        raise CaseValidationError(
            sp + ".nu", "a reaction needs products, which have positive coefficients"
        )
    if nu[key_index] >= 0:
        raise CaseValidationError(
            sp + ".key",
            f"{components[key_index]} isn't a reactant; reactants have negative coefficients in nu",
        )
    elements, matrix = element_matrix(components)
    created = [
        f"{sum(a * b for a, b in zip(row, nu, strict=True)):+g} {element}"
        for element, row in zip(elements, matrix, strict=True)
        if abs(sum(a * b for a, b in zip(row, nu, strict=True))) > 1e-8
    ]
    if created:
        raise CaseValidationError(
            sp + ".nu",
            f"the reaction must conserve every element, but it creates {', '.join(created)}",
        )
    return {"nu": nu, "key": key_index}


def parse_units(
    raw: Any,
    components: tuple[str, ...],
    parameters: dict[str, Parameter],
    reaction_sets: Any = None,
) -> tuple[UnitDefinition, ...]:
    """Compile registered unit specifications with strict port and setting validation.

    Args:
        raw: The declarations in the case.
        components: The case's component names.
        parameters: Declared parameters, by name.
        reaction_sets: Compiled reaction sets, by name.

    Returns:
        The compiled units.
    """
    from fugacio.sim.cases.reactions import parse_reaction_sets

    sets = parse_reaction_sets(
        {} if reaction_sets is None else reaction_sets, components, parameters
    )
    result = []
    for i, value in enumerate(sequence(raw, "units", minimum=1, maximum=500)):
        path = f"units[{i}]"
        d = object_fields(
            value,
            path,
            allowed={"name", "kind", "inlets", "outlets", "settings"},
            required={"name", "kind", "inlets", "outlets"},
        )
        name = identifier(d["name"], path + ".name")
        path = "units." + name
        kind = choice(d["kind"], UNIT_TYPES, path + ".kind", "unit kind")
        entry = UNIT_TYPES[kind]
        ins = tuple(
            identifier(v, path + ".inlets")
            for v in sequence(
                d["inlets"], path + ".inlets", minimum=entry.inputs[0], maximum=entry.inputs[1]
            )
        )
        outs = tuple(
            identifier(v, path + ".outlets")
            for v in sequence(
                d["outlets"], path + ".outlets", minimum=entry.outputs[0], maximum=entry.outputs[1]
            )
        )
        sp = path + ".settings"
        source = object_fields(
            d.get("settings", {}),
            sp,
            allowed=set(entry.scalars) | set(entry.structural),
            required=set(entry.required),
        )
        if entry.exactly_one and sum(key in source for key in entry.exactly_one) != 1:
            given = [key for key in entry.exactly_one if key in source]
            raise CaseValidationError(
                sp,
                f"specify exactly one of {', '.join(entry.exactly_one)}, "
                f"but this unit gives {' and '.join(given) or 'none'}",
            )
        groups = [set(group) for group in entry.alternatives]
        if groups and source.keys() & set().union(*groups) not in groups:
            ways = " or ".join(" with ".join(group) for group in entry.alternatives)
            raise CaseValidationError(sp, f"give either {ways}")
        settings: dict[str, Any] = {}
        for key, rule in entry.scalars.items():
            if kind == "column" and key == "efficiency" and isinstance(source.get(key), list):
                continue  # One per stage, read once the number of stages is known.
            if key in source:
                settings[key] = value_spec(
                    source[key],
                    rule.dimension,
                    parameters,
                    sp + "." + key,
                    difference=rule.difference,
                )
            elif rule.default is not None:
                settings[key] = rule.default
        structure: dict[str, Any] = {}
        if kind in ("splitter", "component_separator"):
            key = "fractions" if kind == "splitter" else "split_to_top"
            length = len(outs) if kind == "splitter" else len(components)
            settings[key] = [
                value_spec(v, DIMENSIONLESS, parameters, f"{sp}.{key}[{j}]")
                for j, v in enumerate(
                    sequence(source.get(key), sp + "." + key, minimum=length, maximum=length)
                )
            ]
        elif kind == "heat_exchanger":
            structure = {
                "flow": choice(
                    source.get("flow", "counter"),
                    ("counter", "parallel"),
                    sp + ".flow",
                    "flow arrangement",
                ),
                "zones": integer(source.get("zones", 1), sp + ".zones", 1, 100),
            }
            if "area" in settings and "u" not in settings:
                raise CaseValidationError(sp, "area requires the heat-transfer coefficient u")
        elif kind == "column":
            structure = _column_structure(source, components, parameters, sp, len(ins), outs)
            if "reflux_temperature" in settings and structure["condenser"] != "total":
                raise CaseValidationError(sp + ".reflux_temperature", "requires a total condenser")
            if "efficiency" not in settings:
                settings["efficiency"] = _per_stage(
                    source["efficiency"], DIMENSIONLESS, structure, parameters, sp + ".efficiency"
                )
        elif kind == "stoichiometric_reactor":
            if "nu" in source:
                structure = _single_reaction(source, components, sp)
        if "reaction_set" in source:
            selected = choice(source["reaction_set"], sets, sp + ".reaction_set", "reaction set")
            structure["reactions"] = sets[selected]
            structure["components"] = components
            if kind in ("column", "cstr", "pfr") and any(
                "rate" not in r for r in sets[selected]["reactions"]
            ):
                raise CaseValidationError(
                    sp + ".reaction_set",
                    f"a {kind} needs a rate for every reaction of {shown(selected)}",
                )
            if kind == "stoichiometric_reactor":
                n = len(sets[selected]["reactions"])
                settings["extents"] = [
                    value_spec(v, FLOW, parameters, f"{sp}.extents[{j}]")
                    for j, v in enumerate(
                        sequence(source["extents"], sp + ".extents", minimum=n, maximum=n)
                    )
                ]
            if kind == "column":
                if "reaction_volumes" not in source:
                    raise CaseValidationError(sp, "a reactive column needs reaction_volumes")
                volumes = source["reaction_volumes"]
                settings["reaction_volumes"] = (
                    _per_stage(volumes, VOLUME, structure, parameters, sp + ".reaction_volumes")
                    if isinstance(volumes, list)
                    else value_spec(volumes, VOLUME, parameters, sp + ".reaction_volumes")
                )
            if kind == "pfr":
                structure["steps"] = integer(source.get("steps", 64), sp + ".steps", 1, 4096)
        elif "reaction_volumes" in source:
            raise CaseValidationError(sp, "reaction_volumes requires a reaction_set")
        result.append(UnitDefinition(name, kind, ins, outs, settings, structure))
    if len({u.name for u in result}) != len(result):
        raise CaseValidationError("units", "unit names must be unique")
    return tuple(result)


def validate_topology(feeds: tuple[FeedDefinition, ...], units: tuple[UnitDefinition, ...]) -> None:
    """Require one producer and at most one consumer per material stream.

    A split is explicit equipment; connecting the same material stream twice
    would otherwise duplicate matter. Recycles are allowed and need a path from
    a feed plus at least one external product.

    Args:
        feeds: The compiled feeds.
        units: The case's compiled units.
    """
    from fugacio.sim.graph import connection_edges

    feed_names = {f.name for f in feeds}
    producers = feed_names | {name for unit in units for name in unit.outlets}
    for unit in units:
        for name in unit.inlets:
            choice(name, sorted(producers), f"units.{unit.name}.inlets", "stream")
    try:
        connection_edges(
            tuple(f.name for f in feeds),
            tuple((u.name, u.inlets, u.outlets) for u in units),
        )
    except ValueError as exc:
        raise CaseValidationError("connections", str(exc)) from exc
    consumers = Counter(name for unit in units for name in unit.inlets)
    for name, count in consumers.items():
        if count > 1:
            raise CaseValidationError(
                "connections", f"stream {name!r} is consumed more than once; add a splitter"
            )
    unused = sorted(feed_names - consumers.keys())
    if unused:
        raise CaseValidationError(
            "feeds", f"every feed must enter a unit, but {', '.join(unused)} doesn't"
        )
    if not producers - consumers.keys():
        raise CaseValidationError(
            "connections", "every stream enters a unit, so the case has no product"
        )
    reachable = set(feed_names)
    for _ in units:
        for unit in units:
            if reachable.intersection(unit.inlets):
                reachable.update(unit.outlets)
    disconnected = [u.name for u in units if not reachable.intersection(u.inlets)]
    if disconnected:
        raise CaseValidationError(
            "connections", f"units have no path from a feed: {', '.join(disconnected)}"
        )


def _limit_message(rule: ScalarSetting, value: float) -> str:
    """State the limits of a setting in SI units, next to the value that breaks them."""
    limits = [
        *(["above 0"] if rule.positive else []),
        *([f"at least {rule.lower:g}"] if rule.lower is not None else []),
        *([f"at most {rule.upper:g}"] if rule.upper is not None else []),
    ]
    symbol = next(
        k for k, u in UNITS.items() if u == Unit(rule.dimension) and not k.startswith("delta_")
    )
    unit = "" if symbol == "1" else " " + symbol
    return f"must be {' and '.join(limits)}{unit}, not {value:g}{unit}"


def validate_unit_values(units: tuple[UnitDefinition, ...], parameters: dict[str, float]) -> None:
    """Check resolved physical setting limits at each concrete operating point.

    Args:
        units: The case's compiled units.
        parameters: Parameter values in SI units, by name.
    """

    def r(value: Any) -> float:
        return parameters[value] if isinstance(value, str) else float(value)

    for unit in units:
        path = "units." + unit.name + ".settings"
        for key, rule in unit.unit_type.scalars.items():
            if key not in unit.settings:
                continue
            given = unit.settings[key]
            for value in map(r, given if isinstance(given, list) else [given]):
                if (
                    (not rule.positive or value > 0)
                    and (rule.lower is None or value >= rule.lower)
                    and (rule.upper is None or value <= rule.upper)
                ):
                    continue
                raise CaseValidationError(path + "." + key, _limit_message(rule, value))
        for key, check, message in (
            ("fractions", limits.split_fractions_valid, limits.SPLIT_FRACTIONS),
            ("split_to_top", limits.recoveries_valid, limits.RECOVERIES),
        ):
            if key not in unit.settings:
                continue
            if not bool(check(jnp.asarray([r(v) for v in unit.settings[key]]))):
                raise CaseValidationError(path + "." + key, message)
        if "reactions" in unit.structure:
            from fugacio.sim.cases.reactions import validate_reaction_values

            validate_reaction_values(
                unit.structure["reactions"],
                parameters,
                unit.structure["components"],
                path + ".reaction_set",
            )
        if "reaction_volumes" in unit.settings:
            given = unit.settings["reaction_volumes"]
            # One volume applies to the interior stages, as in rigorous_column.
            volumes = [r(v) for v in given] if isinstance(given, list) else [0.0, r(given)]
            if any(v < 0 for v in volumes):
                raise CaseValidationError(path + ".reaction_volumes", "volumes can't be negative")
            if (
                unit.structure["condenser"] == "total"
                and unit.structure["reactions"]["phase"] == "vapor"
                and volumes[0] > 0
            ):
                raise CaseValidationError(
                    path + ".reaction_volumes",
                    "a total condenser holds no vapor, so its volume (the first) must be 0",
                )
        if unit.kind == "column":
            for i, spec in enumerate(unit.structure["specs"]):
                value = r(spec["value"])
                kind = spec["kind"]
                fraction = kind in ("mole_fraction", "recovery")
                if (fraction and not 0 < value < 1) or (kind != "condenser_duty" and value <= 0):
                    limits_text = "between 0 and 1" if fraction else "above 0"
                    raise CaseValidationError(
                        f"{path}.specs[{i}].value",
                        f"{kind} must be {limits_text}, not {value:g} (in SI)",
                    )
            for i, draw in enumerate(unit.structure["side_draws"]):
                size = "rate" if "rate" in draw else "ratio"
                value = r(draw[size])
                if value < 0:
                    raise CaseValidationError(
                        f"{path}.side_draws[{i}].{size}", f"can't be negative, unlike {value:g}"
                    )


class UnitEvaluation(NamedTuple):
    """Differentiable unit results with explicit external energy and reaction sources."""

    outlets: tuple[Stream, ...]
    heat: Any
    work: Any
    generation: Any
    report: SolveReport
    quantities: dict[str, Any]
    profiles: dict[str, Any]
    heating: Any
    cooling: Any


def evaluate_unit(
    definition: UnitDefinition,
    inputs: tuple[Stream, ...],
    parameters: dict[str, Any],
    package: Any,
    *,
    guess: dict[str, Any] | None = None,
    column_solver: str = "block",
) -> UnitEvaluation:
    """Evaluate a registered unit using the existing public numerical kernels.

    Args:
        definition: The unit.
        inputs: Inlet streams.
        parameters: Parameter values in SI units, by name.
        package: Property package.
        guess: First estimate for the unit's solver, if there is one.
        column_solver: Linear solver of a column's Newton steps.

    Returns:
        The unit's outlets, heat, work, and reports.
    """
    from fugacio.sim import distillation as dist
    from fugacio.sim import units as ops
    from fugacio.sim.cases.reactions import REACTOR_KINDS, build_reaction_set
    from fugacio.sim.heat_exchanger import heat_exchanger
    from fugacio.sim.properties import enthalpy_flow

    kind = definition.kind
    system = (
        build_reaction_set(definition.structure["reactions"], inputs[0].components, parameters)
        if "reactions" in definition.structure
        else None
    )
    kw = {k: resolve_value(v, parameters) for k, v in definition.settings.items()}
    zero = jnp.asarray(0.0)
    heat, work = zero, zero
    generation = jnp.zeros_like(inputs[0].n)
    report = residual_report(jnp.zeros(1))
    quantities: dict[str, Any] = {}
    profiles: dict[str, Any] = {}
    heating = cooling = None
    outputs: tuple[Stream, ...]
    result: Any

    def h(streams: tuple[Stream, ...]) -> Any:
        return sum((enthalpy_flow(s, model=package) for s in streams), zero)

    if kind == "mixer":
        outputs = (ops.mix(list(inputs), model=package, **kw),)
        heat = h(outputs) - h(inputs) if "t" in kw else zero
    elif kind == "splitter":
        outputs = ops.splitter(inputs[0], kw["fractions"])
    elif kind == "heater":
        result = ops.heater(inputs[0], model=package, **kw)
        outputs, heat, report = (result.outlet,), result.duty, result.report
    elif kind == "valve":
        outputs = (ops.valve(inputs[0], model=package, **kw),)
    elif kind in ("pump", "compressor", "turbine"):
        result = getattr(ops, kind)(inputs[0], model=package, **kw)
        outputs, work, report = (result.outlet,), result.work, result.report
        if hasattr(result, "ideal_work"):
            quantities["ideal_work"] = result.ideal_work
    elif kind == "flash":
        if "duty" in kw:
            result = ops.adiabatic_flash(inputs[0], kw["p"], duty=kw["duty"], model=package)
        else:
            result = ops.flash_drum_with_info(inputs[0], kw["t"], kw["p"], model=package)
        outputs, heat, report = result.outlets, result.duty, result.report
    elif kind == "component_separator":
        outputs = ops.component_separator(inputs[0], **kw)
        heat = h(outputs) - h(inputs)
    elif kind == "heat_exchanger":
        result = heat_exchanger(
            inputs[0], inputs[1], model=package, check=False, **kw, **definition.structure
        )
        outputs, report = (result.hot_out, result.cold_out), result.report
        quantities.update(
            {
                k: getattr(result, k)
                for k in (
                    "duty",
                    "ua",
                    "lmtd",
                    "area",
                    "approach_hot_end",
                    "approach_cold_end",
                    "min_approach",
                )
            }
        )
        profiles.update(hot_temperature=result.hot_curve, cold_temperature=result.cold_curve)
    elif kind == "column":
        st = definition.structure
        specs = [
            dist.ColumnSpec(**{**s, "value": resolve_value(s["value"], parameters)})
            for s in st["specs"]
        ]
        draws = [
            dist.SideDraw(
                d["stage"],
                d["phase"],
                **{k: resolve_value(d[k], parameters) for k in _DRAW_DIMS if k in d},
            )
            for d in st["side_draws"]
        ]
        duties = [
            dist.StageDuty(**{**s, "duty": resolve_value(s["duty"], parameters)})
            for s in st["stage_duties"]
        ]
        result = dist.rigorous_column(
            [
                dist.ColumnFeed(feed, stage)
                for feed, stage in zip(inputs, st["feed_stages"], strict=True)
            ],
            st["n_stages"],
            specs=specs,
            condenser=st["condenser"],
            reboiler=st["reboiler"],
            side_draws=draws,
            stage_duties=duties,
            model=package,
            check=False,
            guess=guess,
            linear_solver=column_solver,
            reactions=system,
            **kw,
        )
        outputs = (result.distillate, result.bottoms, *result.side_draws)
        generation = jnp.sum(result.generation, axis=0)
        if system is not None:
            quantities["extent"] = jnp.sum(
                result.reaction_volumes[:, None] * result.reaction_rates, axis=0
            )
            quantities["generation"] = generation
            profiles.update(
                generation=result.generation,
                reaction_rates=result.reaction_rates,
                reaction_heat=result.reaction_heat,
                reaction_volumes=result.reaction_volumes,
            )
        heat_terms = jnp.array(
            [result.condenser_duty, result.reboiler_duty, *(s.duty for s in duties)]
        )
        heat = jnp.sum(heat_terms)
        heating, cooling = jnp.sum(jnp.maximum(heat_terms, 0)), jnp.sum(jnp.maximum(-heat_terms, 0))
        report = result.report
        quantities.update(
            {
                k: getattr(result, k)
                for k in ("condenser_duty", "reboiler_duty", "reflux_ratio", "boilup_ratio")
            }
        )
        profiles.update(
            {
                k: getattr(result, k)
                for k in (
                    "t",
                    "p",
                    "x",
                    "y",
                    "k",
                    "liquid_flow",
                    "vapor_flow",
                    "stage_liquid",
                    "stage_vapor",
                )
            }
        )
    elif kind in REACTOR_KINDS:
        assert system is not None
        from fugacio.sim.reaction_units import reaction_reactor
        from fugacio.sim.reactive import reactive_flash

        if kind == "reactive_flash":
            result = reactive_flash(inputs[0], system, model=package, check=False, **kw)
            outputs = (result.vapor, result.liquid)
        else:
            result = reaction_reactor(
                inputs[0],
                system,
                kind="equilibrium" if kind == "equilibrium_reactor" else kind,
                model=package,
                check=False,
                **kw,
                **({"steps": definition.structure["steps"]} if kind == "pfr" else {}),
            )
            outputs = (result.outlet,)
            profiles.update(
                coordinate=result.coordinate,
                component_flow=result.component_profile,
                t=result.temperature_profile,
                p=result.pressure_profile,
                reaction_rates=result.rate_profile,
            )
            quantities.update(
                material_error=result.material_error,
                element_error=result.element_error,
                energy_error=result.energy_error,
                phase_error=result.phase_error,
                integration_error=result.integration_error,
            )
        heat, generation, report = result.duty, result.generation, result.report
        quantities.update(extent=result.extent, generation=result.generation)
    elif kind == "stoichiometric_reactor":
        from fugacio.sim.reactors import stoichiometric_reactor
        from fugacio.thermo.reactions import Reaction

        if system is not None:
            stoichiometry = [r["nu"] for r in definition.structure["reactions"]["reactions"]]
            extent = kw["extents"]
        else:
            stoichiometry = [definition.structure["nu"]]
            key = definition.structure["key"]
            # The conversion is the key reactant's, whichever reactant runs out first.
            extent = kw["conversion"] * inputs[0].n[key] / -stoichiometry[0][key]
        result = stoichiometric_reactor(
            inputs[0],
            [
                Reaction(tuple(inputs[0].components), jnp.asarray(nu, dtype=float))
                for nu in stoichiometry
            ],
            extent=extent,
            t_out=kw.get("t_out"),
            duty=kw.get("duty"),
            dp=kw["dp"],
            model=package,
        )
        outputs, heat, generation, report = (
            result.outlets,
            result.duty,
            result.generation,
            result.report,
        )
        quantities["extent"] = result.extent if system is not None else result.extent[0]
        quantities["generation"] = result.generation
    else:
        raise ValueError(f"unregistered unit {kind!r}")
    quantities.update(heat=heat, work=work)
    return UnitEvaluation(
        outputs,
        heat,
        work,
        generation,
        report,
        quantities,
        profiles,
        jnp.maximum(heat, 0) if heating is None else heating,
        jnp.maximum(-heat, 0) if cooling is None else cooling,
    )


def registry_schema() -> list[dict[str, Any]]:
    """Describe the portable unit vocabulary for CLI clients and copilot planning.

    Returns:
        One description per kind of unit.
    """
    return [
        {
            "kind": entry.name,
            "description": entry.description,
            "inlets": list(entry.inputs),
            "outlets": list(entry.outputs),
            "backends": list(entry.backends),
            "settings": list(entry.scalars) + list(entry.structural),
            "required": list(entry.required) + list(entry.structural_required),
            "exactly_one": list(entry.exactly_one),
            "alternatives": [list(group) for group in entry.alternatives],
            "structural_settings": {name: STRUCTURAL_SETTINGS[name] for name in entry.structural},
            "scalar_settings": {
                name: {
                    "si_dimension": list(rule.dimension),
                    "default_si": rule.default,
                    "lower_si": rule.lower,
                    "upper_si": rule.upper,
                    "positive": rule.positive,
                    "temperature_difference": rule.difference,
                }
                for name, rule in entry.scalars.items()
            },
        }
        for entry in UNIT_TYPES.values()
    ]
