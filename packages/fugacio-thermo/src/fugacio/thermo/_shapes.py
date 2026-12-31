"""Shape checks of compositions, which would otherwise broadcast to a wrong answer."""

from __future__ import annotations

import inspect
from collections.abc import Callable, Mapping, Sequence
from functools import wraps
from typing import Any, ParamSpec, TypeVar

import jax.numpy as jnp

P = ParamSpec("P")
T = TypeVar("T")

#: Arguments that hold one fraction for each component.
_FRACTIONS = ("x", "y", "z", "w")


def require_fractions(name: str, value: Any, n: int, components: Sequence[str] = ()) -> None:
    """Raise ``ValueError`` unless ``value`` has one entry for each of ``n`` components."""
    if jnp.shape(value) != (n,):
        names = f" ({', '.join(components)})" if components else ""
        raise ValueError(
            f"{name} needs {n} fraction{'s' if n != 1 else ''}, one for each component{names}, "
            f"but its shape is {jnp.shape(value)}"
        )


def _count(arguments: Mapping[str, Any]) -> int | None:
    """Number of components, from the first argument that has something for each."""
    if "components" in arguments:
        return len(arguments["components"])
    for name in ("tc", "k"):
        if name in arguments:
            shape = jnp.shape(arguments[name])
            return shape[0] if len(shape) == 1 else None
    params = arguments.get("params")
    return None if params is None else jnp.shape(params.m)[0]


def check_fractions(arguments: Mapping[str, Any]) -> None:
    """Check the compositions among the arguments of a call by their names."""
    given = [name for name in _FRACTIONS if arguments.get(name) is not None]
    n = _count(arguments) if given else None
    if n is not None:
        for name in given:
            require_fractions(name, arguments[name], n)


def checks_fractions(function: Callable[P, T]) -> Callable[P, T]:
    """Decorate a function so that a composition of the wrong length raises ``ValueError``."""
    signature = inspect.signature(function)

    @wraps(function)
    def call(*args: P.args, **kwargs: P.kwargs) -> T:
        check_fractions(signature.bind(*args, **kwargs).arguments)
        return function(*args, **kwargs)

    return call
