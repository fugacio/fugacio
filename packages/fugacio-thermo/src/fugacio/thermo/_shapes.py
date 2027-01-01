"""Shape checks of a state, which would otherwise broadcast to a wrong answer."""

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
#: Arguments that hold one number for each component and aren't fractions.
_CONSTANTS = ("k", "tc", "pc", "omega")
#: Arguments that hold one number for the whole state.
_SCALARS = ("t", "p", "h", "s", "q")


def require_scalar(name: str, value: Any) -> None:
    """Raise ``ValueError`` unless ``value`` is a single number.

    As many temperatures as there are components would otherwise pass for one of each.
    """
    if jnp.ndim(value) != 0:
        raise ValueError(
            f"{name} must be one number, not an array of shape {jnp.shape(value)}; use jax.vmap "
            "to calculate many states"
        )


def check_scalars(arguments: Mapping[str, Any]) -> None:
    """Check the temperature, the pressure, and the like among the arguments of a call."""
    for name in _SCALARS:
        if arguments.get(name) is not None:
            require_scalar(name, arguments[name])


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


def as_arrays(arguments: dict[str, Any]) -> None:
    """Turn lists of fractions, K-values, and critical constants into arrays, in place."""
    for name in (*_FRACTIONS, *_CONSTANTS):
        if isinstance(arguments.get(name), list):
            arguments[name] = jnp.asarray(arguments[name], dtype=float)


def check_fractions(arguments: Mapping[str, Any]) -> None:
    """Check the shape of a mixture's state among the arguments of a call by their names."""
    given = [name for name in _FRACTIONS if arguments.get(name) is not None]
    n = _count(arguments) if given else None
    if n is not None:
        check_scalars(arguments)
        for name in given:
            require_fractions(name, arguments[name], n)


def _checks(check: Callable[[Mapping[str, Any]], None], function: Callable[P, T]) -> Callable[P, T]:
    signature = inspect.signature(function)

    @wraps(function)
    def call(*args: P.args, **kwargs: P.kwargs) -> T:
        bound = signature.bind(*args, **kwargs)
        as_arrays(bound.arguments)
        check(bound.arguments)
        return function(*bound.args, **bound.kwargs)

    return call


def checks_fractions(function: Callable[P, T]) -> Callable[P, T]:
    """Decorate a function of a mixture so that a state of the wrong shape raises ``ValueError``."""
    return _checks(check_fractions, function)


def checks_scalars(function: Callable[P, T]) -> Callable[P, T]:
    """Decorate a function of one state so that an array of states raises ``ValueError``."""
    return _checks(check_scalars, function)
