"""Compiled functions that need few programs for their derivatives.

JAX compiles a program for every combination of inputs and outputs that a derivative flows
through. A heat exchanger in a flowsheet used to compile its temperature curves a dozen times
for one gradient: with a varying duty, with a varying feed, with both, and so on. A kernel
has one program for its value, one that also prepares the derivative, and one for each
direction that the derivative is taken in.
"""

from __future__ import annotations

import inspect
from collections.abc import Callable
from functools import lru_cache, partial, wraps
from typing import Any, NamedTuple, ParamSpec, TypeVar

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array
from jax.custom_derivatives import SymbolicZero, zero_from_primal

from fugacio.thermo._iteration import beneath, is_traced, known
from fugacio.thermo._shapes import as_arrays, check_fractions
from fugacio.thermo.diagnostics import SolveReport

P = ParamSpec("P")
T = TypeVar("T")


class _Call(NamedTuple):
    """Everything about a call that isn't a number, which its programs depend on.

    Attributes:
        function: The function to evaluate.
        static: Names and values of the static arguments.
        structure: Tree structure of the other arguments, by name.
        varies: Which leaves of the arguments are real numbers.
        parameters: Which of those belong to a property package.
    """

    function: Callable[..., Any]
    static: tuple[tuple[str, Any], ...]
    structure: Any
    varies: tuple[bool, ...]
    parameters: tuple[bool, ...]

    def __call__(self, moving: list[Array], fixed: list[Array]) -> Any:
        m, f = iter(moving), iter(fixed)
        leaves = [next(m) if real else next(f) for real in self.varies]
        arguments = jax.tree_util.tree_unflatten(self.structure, leaves)
        return self.function(**arguments, **dict(self.static))


def _inexact(x: Any) -> bool:
    return bool(jnp.issubdtype(jnp.result_type(x), jnp.inexact))


@lru_cache(maxsize=1)
def _models() -> tuple[type, ...]:
    from fugacio.thermo.helmholtz.fluids import HelmholtzFluid
    from fugacio.thermo.reaction_system import ReactionSet
    from fugacio.thermo.saft.parameters import SaftParameters

    return (HelmholtzFluid, ReactionSet, SaftParameters)


def _is_model(x: Any) -> bool:
    return hasattr(x, "signature") or hasattr(x, "ln_gamma") or isinstance(x, _models())


def _is_report(x: Any) -> bool:
    return isinstance(x, SolveReport)


def _belonging(tree: Any, kind: Callable[[Any], bool]) -> list[bool]:
    """Which leaves are part of a certain kind of object."""
    parts = jax.tree_util.tree_map(
        lambda x: jax.tree_util.tree_map(lambda _: kind(x), x), tree, is_leaf=kind
    )
    return jax.tree_util.tree_leaves(parts)


def _bond(leaves: list[Array]) -> Array:
    """Zero, which formally depends on every one of the values.

    The selection never takes the other branch, so a NaN doesn't spread.
    """
    # The sum of an empty array is zero, but it still counts as a use of it.
    anchor = sum((jnp.ravel(x)[0] if x.size else jnp.sum(x)).real.astype(float) for x in leaves)
    return jnp.where(jnp.zeros((), dtype=bool), anchor, 0.0)


@jax.jit
def _tie(leaves: list[Array]) -> list[Array]:
    """The same values, so that a derivative through one of them flows through all."""
    bond = _bond(leaves)
    return [x + bond.astype(x.dtype) for x in leaves]


@partial(jax.jit, static_argnums=(0, 1))
def _linearize(
    call: _Call, active: tuple[bool, ...], moving: list[Array], fixed: list[Array]
) -> tuple[Any, Callable[[list[Array]], list[Array]]]:
    """The value, and the linear map from tangents of the active inputs to those of its leaves."""
    template: list[Any] = []

    def value(varied: list[Array]) -> list[Array]:
        v = iter(varied)
        result = call([next(v) if on else x for on, x in zip(active, moving, strict=True)], fixed)
        template[:] = [jax.tree_util.tree_map(jnp.result_type, result)]
        # Statuses and counts have no tangents, which a compiled function couldn't return.
        # A result that ignores the inputs would leave a tracer in the linear map.
        bond = _bond(varied)
        return [
            jnp.asarray(x, dtype=jnp.promote_types(jnp.result_type(x), float)) + bond
            for x in jax.tree_util.tree_leaves(result)
        ]

    varied = [x for on, x in zip(active, moving, strict=True) if on]
    leaves, linear = jax.linearize(value, varied)
    kinds, structure = jax.tree_util.tree_flatten(template[0])
    typed = [jnp.asarray(x, dtype=kind) for x, kind in zip(leaves, kinds, strict=True)]
    return jax.tree_util.tree_unflatten(structure, typed), linear


@partial(jax.jit, static_argnums=0)
def _push(
    kept: tuple[bool, ...], linear: Callable[[list[Array]], list[Array]], tangents: list[Array]
) -> list[Array]:
    """Tangents of the leaves of the value that have one."""
    return [t for keep, t in zip(kept, linear(tangents), strict=True) if keep]


@partial(jax.jit, static_argnums=0)
def _value(call: _Call, moving: list[Array], fixed: list[Array]) -> Any:
    return call(moving, fixed)


@partial(jax.custom_jvp, nondiff_argnums=(0,))
def _evaluate(call: _Call, moving: list[Array], fixed: list[Array]) -> Any:
    return beneath(partial(_value, call), moving, fixed, closed=True)


@partial(_evaluate.defjvp, symbolic_zeros=True)
def _evaluate_jvp(call: _Call, primals: Any, tangents: Any) -> Any:
    moving, fixed = primals
    given = [not isinstance(t, SymbolicZero) for t in tangents[0]]
    # Parameters rarely vary, and their derivatives make a program larger.
    needed = {
        kind: any(g for g, p in zip(given, call.parameters, strict=True) if p == kind)
        for kind in (False, True)
    }
    active = tuple(needed[p] for p in call.parameters)
    value, linear = beneath(partial(_linearize, call, active), moving, fixed, closed=True)
    directions: list[Array] = [
        t if g else jnp.zeros_like(x)
        for x, t, g, on in zip(moving, tangents[0], given, active, strict=True)
        if on
    ]
    leaves, structure = jax.tree_util.tree_flatten(value)
    kept = tuple(
        _inexact(x) and not report
        for x, report in zip(leaves, _belonging(value, _is_report), strict=True)
    )
    if not all(g for g, on in zip(given, active, strict=True) if on):
        directions = _tie(directions)
    pushed = _push(kept, linear, directions)
    pushed = iter(_tie(pushed) if len(pushed) > 1 else pushed)
    return value, jax.tree_util.tree_unflatten(
        structure,
        [
            next(pushed).astype(x.dtype) if keep else zero_from_primal(x, symbolic_zeros=True)
            for keep, x in zip(kept, leaves, strict=True)
        ],
    )


def compile_kernel(
    function: Callable[..., Any], *, static_argnames: tuple[str, ...] = ()
) -> Callable[..., Any]:
    """Compile a function, and share the programs of its derivatives.

    One program serves every input and output, so none of them can be left out. Where one
    output has an infinite slope, such as a square root at zero, the derivatives of the
    others with respect to the same input are NaN, even if nothing uses that output.
    `jax.jit` would drop it. Gate or mask such an output inside the function.

    Args:
        function: Function of arrays, and of trees such as streams and property packages.
        static_argnames: Arguments that are part of the program, such as options. They have
            to be hashable.

    Returns:
        The compiled function, with the same arguments.
    """
    signature = inspect.signature(function)
    compiled = jax.jit(function, static_argnames=static_argnames)

    @wraps(function)
    def call(*args: Any, **kwargs: Any) -> Any:
        if not is_traced((args, kwargs)):
            return beneath(lambda: compiled(*args, **kwargs), closed=True)
        if not known((args, kwargs)):
            # Part of a larger program, which JAX differentiates as a whole.
            return compiled(*args, **kwargs)
        bound = signature.bind(*args, **kwargs)
        bound.apply_defaults()
        dynamic = {k: v for k, v in bound.arguments.items() if k not in static_argnames}
        leaves, structure = jax.tree_util.tree_flatten(dynamic)
        varies = tuple(_inexact(x) for x in leaves)
        owned = _belonging(dynamic, _is_model)
        described = _Call(
            function,
            tuple((k, bound.arguments[k]) for k in static_argnames),
            structure,
            varies,
            tuple(o for o, real in zip(owned, varies, strict=True) if real),
        )
        # Without their weak types, which would make another program.
        leaves = [jnp.asarray(x, dtype=jnp.asarray(x).dtype) for x in leaves]
        moving = [x for x, real in zip(leaves, varies, strict=True) if real]
        fixed = [x for x, real in zip(leaves, varies, strict=True) if not real]
        return _evaluate(described, moving, fixed)

    call._cache_size = compiled._cache_size  # type: ignore[attr-defined]
    return call


def _plain(x: Any) -> bool:
    return isinstance(x, Array | np.ndarray | np.generic | float | int)


def compile_function(
    *static_argnames: str, prepare: Callable[[dict[str, Any]], None] | None = None
) -> Callable[[Callable[P, T]], Callable[P, T]]:
    """Compile a public function once for each structure of its arguments.

    Without this, a solver compiles its loops again on every call outside `jax.jit`. A call
    with a model that isn't a JAX pytree, or with an option that isn't hashable, runs as
    written. A composition of the wrong length raises ``ValueError``.

    Args:
        *static_argnames: Options that are part of the program, such as a tolerance. The
            function doesn't need to have all of them.
        prepare: Changes the arguments before the program sees them, and warns about them.

    Returns:
        A decorator.
    """

    def decorate(function: Callable[P, T]) -> Callable[P, T]:
        signature = inspect.signature(function)
        static = tuple(name for name in static_argnames if name in signature.parameters)
        kernel = compile_kernel(function, static_argnames=static)

        @wraps(function)
        def call(*args: P.args, **kwargs: P.kwargs) -> T:
            bound = signature.bind(*args, **kwargs)
            as_arrays(bound.arguments)
            check_fractions(bound.arguments)
            args, kwargs = bound.args, bound.kwargs  # type: ignore[assignment]
            if is_traced((args, kwargs)) and not known((args, kwargs)):
                return function(*args, **kwargs)
            if prepare is not None:
                bound.apply_defaults()
                prepare(bound.arguments)
                args, kwargs = bound.args, bound.kwargs  # type: ignore[assignment]
            dynamic = {k: v for k, v in bound.arguments.items() if k not in static}
            options = {k: v for k, v in bound.arguments.items() if k in static}
            try:
                hash(tuple(options.values()))
            except TypeError:
                return function(*args, **kwargs)
            if not all(_plain(x) for x in jax.tree_util.tree_leaves(dynamic)):
                return function(*args, **kwargs)
            # A whole number, or a weak type, would make another program.
            dynamic = jax.tree_util.tree_map(
                lambda x: (
                    jnp.asarray(x, dtype=float)
                    if isinstance(x, float | int) and not isinstance(x, bool)
                    else jnp.asarray(x, dtype=jnp.asarray(x).dtype)
                ),
                dynamic,
            )
            return kernel(**dynamic, **options)

        return call

    return decorate
