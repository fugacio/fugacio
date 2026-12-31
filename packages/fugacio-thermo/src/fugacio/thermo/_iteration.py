"""Keep concrete solver orchestration outside compiled physical kernels."""

from collections.abc import Callable, Mapping, Sequence, Set
from functools import partial
from types import FunctionType, MethodType
from typing import Any

import jax
import jax.numpy as jnp
from jax import Array
from jax.custom_derivatives import zero_from_primal
from jax.flatten_util import ravel_pytree

try:
    from jax._src.core import eval_context as _eval_context
except ImportError:  # pragma: no cover - private module moved
    # It works too, but JAX then keeps a second copy of each program.
    _eval_context = jax.ensure_compile_time_eval


def is_traced(tree: Any) -> bool:
    """Whether numerical inputs are being staged by a JAX transformation."""
    return any(isinstance(x, jax.core.Tracer) for x in jax.tree_util.tree_leaves(tree))


def ravel_floats(tree: Any) -> tuple[Array, Callable[[Array], Any]]:
    """Ravel unknowns into one vector of floats, and return the function that restores them.

    `jax.flatten_util.ravel_pytree` alone would give each integer in a first estimate back
    as an integer, so a solver could never change it by a fraction.
    """
    return ravel_pytree(jax.tree_util.tree_map(lambda x: jnp.asarray(x, dtype=float), tree))


def settled(tree: Any, *, detach: bool = False) -> Any:
    """Take the values that are already known out of their tracers.

    `jax.grad` and `jax.linearize` calculate with known numbers, but wrap them to follow
    their derivatives. A compiled function that's called with a wrapped number is compiled
    again for each level of wrapping, although the numbers are the same.

    Args:
        tree: Values, some of which can be tracers.
        detach: Drop the derivatives. Otherwise, a value that carries one keeps its tracer.

    Returns:
        The same tree. Values that aren't known yet, such as those inside `jax.jit`, stay
        tracers.
    """

    def settle(value: Any) -> Any:
        while isinstance(value, jax.core.Tracer):
            partial_value = getattr(value, "pval", None)
            if partial_value is not None and partial_value.is_known():
                value = partial_value.get_known()
            elif hasattr(value, "primal") and (
                detach or type(getattr(value, "tangent", None)).__name__ == "Zero"
            ):
                value = value.primal
            else:
                break
        return value

    return jax.tree_util.tree_map(settle, tree)


def _staging() -> bool:
    """Whether an operation on plain numbers would wait for an enclosing program to run."""
    return is_traced(settled(jax.lax.add(1.0, 1.0), detach=True))


def known(tree: Any) -> bool:
    """Whether every value is a number by now, perhaps one whose derivative is followed."""
    return not is_traced(settled(tree, detach=True)) and not _staging()


def beneath(
    function: Callable[..., Any], *arguments: Any, detach: bool = False, closed: bool = False
) -> Any:
    """Call a function below any transformation that follows derivatives of known numbers.

    Compiled functions then reuse the programs of an ordinary call. If the function closes
    over a value that a transformation varies, it's called the ordinary way instead.

    Args:
        function: The function.
        *arguments: Its arguments.
        detach: Drop the derivatives of the arguments, and so those of the result.
        closed: Whether the function is known to use no traced values but its arguments,
            which saves a search.

    Returns:
        The result of the function.
    """
    values = settled(arguments, detach=detach)
    if is_traced(values) or _staging() or (not closed and captures_tracer(function)):
        return function(*(jax.lax.stop_gradient(arguments) if detach else arguments))
    with _eval_context():
        return function(*values)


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
def _primal(function: Callable[..., Any], arguments: Any) -> Any:
    return beneath(function, *arguments, detach=True)


@partial(_primal.defjvp, symbolic_zeros=True)
def _primal_jvp(function: Callable[..., Any], primals: Any, tangents: Any) -> Any:
    value = _primal(function, primals[0])
    return value, jax.tree_util.tree_map(partial(zero_from_primal, symbolic_zeros=True), value)


def primal_call(function: Callable[..., Any], arguments: Any) -> Any:
    """Execute a detached solver below the ambient derivative trace.

    A stop-gradient alone can still transform and recompile nested JIT calls
    under partial evaluation. This boundary reuses the ordinary primal kernels.
    The caller must attach the converged equation's derivative separately.
    """
    return _primal(function, arguments)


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
