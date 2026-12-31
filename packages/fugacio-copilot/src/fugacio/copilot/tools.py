"""The tool registry that exposes the Fugacio engine to an LLM design agent.

The copilot layer turns natural-language design goals into engineering
calculations. The bridge between a language model and the differentiable engine
is a set of *tools*: deterministic, JSON-in/JSON-out functions with machine-
readable schemas (the same shape OpenAI / Anthropic function-calling expects).

Each topic has a module of its own, and `default_registry` puts them together. Every
call goes through `call_tool`, which holds the arguments to the tool's schema and the
result to strict JSON.
"""

from __future__ import annotations

import json
import math
import warnings
from typing import Any

from fugacio.copilot.case_tools import case_tool_specs
from fugacio.copilot.column_tools import column_tool_specs
from fugacio.copilot.dynamics_tools import dynamics_tool_specs
from fugacio.copilot.economics_tools import economics_tool_specs
from fugacio.copilot.evidence_tools import evidence_tool_specs
from fugacio.copilot.integration_tools import integration_tool_specs
from fugacio.copilot.mpc_tools import mpc_tool_specs
from fugacio.copilot.phase_tools import phase_tool_specs
from fugacio.copilot.property_tools import property_tool_specs
from fugacio.copilot.reaction_tools import reaction_tool_specs
from fugacio.copilot.registry import JsonDict, ToolSpec, check_arguments, unit_notes
from fugacio.copilot.saft_tools import saft_tool_specs
from fugacio.copilot.steam_tools import steam_tool_specs
from fugacio.copilot.unit_tools import unit_tool_specs
from fugacio.sim import UnlikelyStateWarning
from fugacio.thermo.diagnostics import FugacioWarning


def default_registry() -> dict[str, ToolSpec]:
    """Return the built-in tool registry keyed by tool name.

    Returns:
        The tools, by name.
    """
    specs = [
        *property_tool_specs(),
        *unit_tool_specs(),
        *column_tool_specs(),
        *phase_tool_specs(),
        *reaction_tool_specs(),
        *economics_tool_specs(),
        *steam_tool_specs(),
        *dynamics_tool_specs(),
        *integration_tool_specs(),
        *mpc_tool_specs(),
        *saft_tool_specs(),
        *evidence_tool_specs(),
        *case_tool_specs(),
    ]
    return {spec.name: spec for spec in specs}


def tool_schemas(registry: dict[str, ToolSpec] | None = None) -> list[JsonDict]:
    """Return the function-calling schemas for every tool in the registry.

    Args:
        registry: Tools by name. ``None`` means the built-in ones.

    Returns:
        One schema per tool.
    """
    registry = default_registry() if registry is None else registry
    return [
        {"name": s.name, "description": s.description, "parameters": s.parameters}
        for s in registry.values()
    ]


def _nonfinite(value: Any, path: str = "") -> str | None:
    """Where the first NaN or infinity is in a JSON-like value, if there is one."""
    if isinstance(value, float) and not math.isfinite(value):
        return path
    items: Any = ()
    if isinstance(value, dict):
        items = ((f"{path}.{k}" if path else str(k), v) for k, v in value.items())
    elif isinstance(value, list | tuple):
        items = ((f"{path}[{i}]", v) for i, v in enumerate(value))
    return next((found for p, v in items if (found := _nonfinite(v, p)) is not None), None)


def call_tool(
    name: str,
    arguments: JsonDict,
    registry: dict[str, ToolSpec] | None = None,
) -> JsonDict:
    """Dispatch a tool call by name with a JSON argument dict.

    Args:
        name: Name of the tool.
        arguments: Arguments of the call.
        registry: Tools to choose from; the default is `default_registry`.

    Returns:
        The tool's result, as JSON data. What Fugacio warned about is under ``"warnings"``.

    Raises:
        KeyError: If ``name`` isn't a registered tool.
        ValueError: If the arguments don't match the tool's schema, or the result has a
            NaN or an infinity, which would be a failed calculation.
    """
    registry = default_registry() if registry is None else registry
    if name not in registry:
        raise KeyError(f"unknown tool {name!r}; available: {sorted(registry)}")
    checked = check_arguments(registry[name], arguments)
    notes = unit_notes(registry[name], checked)
    try:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            result = registry[name].run(**checked)
    except (ValueError, RuntimeError) as exc:
        if notes:
            exc.args = (f"{exc}. {' '.join(notes)}".replace("..", "."), *exc.args[1:])
        raise
    if notes:
        result = {**result, "check_units": notes}
    cautions = []
    for w in caught:
        if notes and issubclass(w.category, UnlikelyStateWarning):
            continue  # The notes say the same, and name the argument.
        if issubclass(w.category, FugacioWarning):
            cautions.append(str(w.message))
        else:
            warnings.warn_explicit(w.message, w.category, w.filename, w.lineno)
    if cautions:
        result = {**result, "warnings": list(dict.fromkeys(cautions))}
    where = _nonfinite(result)
    if where is not None:
        raise ValueError(
            f"{name}: the calculation gave no finite value for {where}, so there's no result; "
            "the state is probably outside the range of the model"
        )
    json.dumps(result, allow_nan=False)
    return result
