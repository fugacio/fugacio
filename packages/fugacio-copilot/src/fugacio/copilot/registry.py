"""The shape of a copilot tool, and helpers that every tool module shares."""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

import jax.numpy as jnp
from jax import Array

JsonDict = dict[str, Any]


@dataclass(frozen=True)
class ToolSpec:
    """A callable tool with an LLM-facing JSON schema.

    Attributes:
        name: Unique tool name.
        description: One-line description for the planner.
        parameters: JSON-schema object describing the arguments.
        run: The implementation, taking keyword arguments and returning a dict.
    """

    name: str
    description: str
    parameters: JsonDict
    run: Callable[..., JsonDict]


def finite(value: Any) -> float | None:
    """``value`` as a JSON number, or ``None`` if it's NaN or infinite."""
    number = float(value)
    return number if math.isfinite(number) else None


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
    return jnp.asarray(values, dtype=float)
