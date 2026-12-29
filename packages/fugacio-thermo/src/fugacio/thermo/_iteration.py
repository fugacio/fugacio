"""Keep concrete solver orchestration outside compiled physical kernels."""

from collections.abc import Callable, Mapping, Sequence, Set
from functools import partial
from types import FunctionType, MethodType
from typing import Any

import jax
import jax.numpy as jnp


def is_traced(tree: Any) -> bool:
    """Whether numerical inputs are being staged by a JAX transformation."""
    return any(isinstance(x, jax.core.Tracer) for x in jax.tree_util.tree_leaves(tree))


def while_loop(condition: Callable[..., Any], body: Callable[..., Any], state: Any) -> Any:
    """Use the same iteration eagerly and under an enclosing JAX trace.

    The body or the condition can close over a traced value while the initial state is
    concrete, so the state is tested after every pass. The first traced one continues
    in a compiled loop. Implicit solvers detach their primal inputs before entering
    this loop, so derivatives never unroll iterations.
    """
    while True:
        proceed = condition(state)
        if is_traced((state, proceed)):
            return jax.lax.while_loop(condition, body, state)
        if not bool(proceed):
            return state
        state = body(state)


@partial(jax.custom_jvp, nondiff_argnums=(0,))
def primal_call(function: Callable[..., Any], arguments: Any) -> Any:
    """Execute a detached solver below the ambient derivative trace.

    A stop-gradient alone can still transform and recompile nested JIT calls
    under partial evaluation. This boundary reuses the ordinary primal kernels.
    The caller must attach the converged equation's derivative separately.
    """
    return function(*jax.lax.stop_gradient(arguments))


@primal_call.defjvp
def _primal_jvp(function: Callable[..., Any], primals: Any, tangents: Any) -> Any:
    value = primal_call(function, primals[0])

    def zero(x: Any) -> Any:
        dtype = jnp.asarray(x).dtype
        return jnp.zeros_like(
            x, dtype=dtype if jnp.issubdtype(dtype, jnp.inexact) else jax.dtypes.float0
        )

    zeros = jax.tree_util.tree_map(zero, value)
    return value, zeros


def captures_tracer(function: Any) -> bool:
    """Whether a callable closes over a value that a JAX transformation is varying.

    The search follows closures, default arguments, bound methods, partial
    applications, and the containers and instances they hold. It doesn't trace
    the function, so it costs almost nothing to ask.
    """
    seen: set[int] = set()
    stack = [function]
    while stack:
        value = stack.pop()
        if isinstance(value, jax.core.Tracer):
            return True
        if value is None or isinstance(value, (str, bytes, int, float, complex, jax.Array, type)):
            continue
        if id(value) in seen:
            continue
        seen.add(id(value))
        if isinstance(value, FunctionType):
            for cell in value.__closure__ or ():
                try:
                    stack.append(cell.cell_contents)
                except ValueError:  # a name that isn't bound yet
                    continue
            stack.extend(value.__defaults__ or ())
            stack.extend((value.__kwdefaults__ or {}).values())
        elif isinstance(value, MethodType):
            stack.extend((value.__self__, value.__func__))
        elif isinstance(value, partial):
            stack.extend((value.func, *value.args, *value.keywords.values()))
        elif isinstance(value, Mapping):
            stack.extend(value.values())
        elif isinstance(value, (Sequence, Set)):
            stack.extend(value)
        else:
            wrapped = getattr(value, "__wrapped__", None)
            if wrapped is not None:
                stack.append(wrapped)
            stack.extend(getattr(value, "__dict__", {}).values())
    return False


def lift_captures(
    function: Callable[[Any, Any], Any], x: Any, params: Any
) -> tuple[Callable[[Any, Any], Any], Any]:
    """Move the traced values that ``function(x, params)`` closes over into its parameters.

    An implicit solver differentiates a residual with respect to its declared
    parameters only, so a captured value would otherwise get a derivative of
    zero, or escape its trace. The returned function takes the returned
    parameters, and gives captured values the same treatment as declared ones.
    A function that captures no traced value is returned as it is.
    """
    if not captures_tracer(function):
        return function, params
    converted, captured = jax.closure_convert(function, x, params)
    if not captured:
        return function, params

    def lifted(value: Any, joint: tuple[Any, list[Any]]) -> Any:
        declared, hoisted = joint
        return converted(value, declared, *hoisted)

    return lifted, (params, captured)
