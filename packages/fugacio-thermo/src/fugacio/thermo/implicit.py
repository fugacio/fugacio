"""Implicit differentiation of fixed-point solvers.

Phase-equilibrium calculations are *iterative*: a flash, a bubble point, or a
saturation pressure is the solution of a fixed-point or root-finding loop.
Back-propagating through the individual iterations would be wasteful and
numerically noisy. Instead Fugacio differentiates the *converged solution*
directly, via the implicit function theorem.

For a fixed point ``x* = g(x*, theta)`` the sensitivity to the parameters
``theta`` satisfies::

    (I - dg/dx) dx*/dtheta = dg/dtheta

so a linear solve of the residual Jacobian yields implicit sensitivities
regardless of how many iterations the forward solve took. This is the same trick
used by the cubic-root `fugacio.thermo.eos.compress_factor`, generalized to vector unknowns.
"""

from __future__ import annotations

from collections.abc import Callable
from functools import partial
from typing import Any, Literal, NamedTuple

import jax
import jax.numpy as jnp
from jax import Array
from jax.flatten_util import ravel_pytree

from fugacio.thermo._gating import active_where, gated_tangents
from fugacio.thermo._gating import gate_derivative as gate_derivative
from fugacio.thermo._gating import gate_tree as gate_tree
from fugacio.thermo._iteration import (
    beneath,
    known,
    lift_captures,
    primal_call,
    while_loop,
)
from fugacio.thermo.diagnostics import SolveResult, SolveStatus, residual_report
from fugacio.thermo.linear import DenseJacobian, Jacobian, JacobianFn

ResidualFn = Callable[[Array, Any], Array]
#: Tangent of a value, from ``(value, inputs, tangents of the inputs)``. Inputs that don't
#: vary have a `jax.custom_derivatives.SymbolicZero`.
Rule = Callable[[Array, Any, Any], Array]


@partial(jax.custom_jvp, nondiff_argnums=(0,))
def attach_rule(rule: Rule, value: Array, inputs: Any) -> Array:
    """Return a detached value whose derivative is given by a rule, to any order.

    A `jax.custom_jvp` function that returns ``value`` isn't enough. When JAX
    differentiates a scan in reverse mode, it first moves the part that doesn't
    depend on the scanned values out of the loop. On the way, it replaces the
    remaining custom functions by their bodies, since it expects no further
    derivative. A second derivative then takes that of the body, which is zero
    here. JAX leaves a conditional alone if it can't tell which branch is taken,
    so the body keeps the rule inside one. Its branches are the same.

    Args:
        rule: Function that gives the tangent of ``value``.
        value: The value, which carries no derivative of its own.
        inputs: Everything that the value depends on, as a pytree.

    Returns:
        ``value``, with the derivative from ``rule``.
    """
    if known((value, inputs)):
        return value  # There's no loop around it.
    # The choice has to depend on every input, or JAX could tell it for some of them.
    leaves = [jnp.asarray(x) for x in jax.tree_util.tree_leaves((value, inputs))]
    anchors = [jnp.ravel(x)[0].astype(bool) for x in leaves if x.size]
    if not anchors:
        return value
    ruled = partial(_attach_rule_once, rule)
    return jax.lax.cond(jnp.any(jnp.stack(anchors)), ruled, ruled, value, inputs)


@partial(jax.custom_jvp, nondiff_argnums=(0,))
def _attach_rule_once(rule: Rule, value: Array, inputs: Any) -> Array:
    return value


@partial(_attach_rule_once.defjvp, symbolic_zeros=True)
@partial(attach_rule.defjvp, symbolic_zeros=True)
def _attach_rule_jvp(
    rule: Rule, primals: tuple[Array, Any], tangents: tuple[Array, Any]
) -> tuple[Array, Array]:
    value = attach_rule(rule, *primals)
    return value, rule(value, primals[1], tangents[1])


def _parameter_direction(residual: ResidualFn, root: Array, params: Any, params_dot: Any) -> Array:
    """Differentiate only parameter leaves active in this JAX transformation.

    Materializing zero directions for fixed property packages makes nested
    flashes trace derivatives of every coefficient before discarding them.
    Symbolic zeros keep those leaves closed over while retaining their ordinary
    differentiability when a caller actually varies them.
    """
    leaves, tree = jax.tree_util.tree_flatten(params)
    dots = jax.tree_util.tree_leaves(params_dot)
    active = [
        i for i, dot in enumerate(dots) if not isinstance(dot, jax.custom_derivatives.SymbolicZero)
    ]
    if not active:
        return jnp.zeros_like(root)

    def selected(*values: Any) -> Array:
        inputs = list(leaves)
        for i, value in zip(active, values, strict=True):
            inputs[i] = value
        return residual(root, jax.tree_util.tree_unflatten(tree, inputs))

    _, direction = jax.jvp(
        selected, tuple(leaves[i] for i in active), tuple(dots[i] for i in active)
    )
    return direction


def _residual_linearization(
    residual: ResidualFn, root: Array, params: Any, params_dot: Any
) -> tuple[Array, Callable[[Array], Array], Array]:
    """Share converged residual data between state and active parameter directions.

    A scalar duty root can contain energy flashes, which themselves contain
    equilibrium roots. Separate JVP calls at each level duplicate those nested
    primal calculations in derivative executables. One linearization retains
    their shared data without activating fixed property-package coefficients.
    """
    leaves, tree = jax.tree_util.tree_flatten(params)
    dots = jax.tree_util.tree_leaves(params_dot)
    active = [
        i for i, dot in enumerate(dots) if not isinstance(dot, jax.custom_derivatives.SymbolicZero)
    ]

    def linearize(root: Array, leaves: list[Any]) -> tuple[Array, Any]:
        def selected(x: Array, values: tuple[Any, ...]) -> Array:
            inputs = list(leaves)
            for i, value in zip(active, values, strict=True):
                inputs[i] = value
            return residual(x, jax.tree_util.tree_unflatten(tree, inputs))

        return jax.linearize(selected, root, tuple(leaves[i] for i in active))

    value, push = beneath(linearize, root, leaves)
    parameters = tuple(leaves[i] for i in active)
    zeros = jax.tree_util.tree_map(jnp.zeros_like, parameters)
    direction = (
        push(jnp.zeros_like(root), tuple(dots[i] for i in active))
        if active
        else jnp.zeros_like(root)
    )
    return value, lambda v: push(v, zeros), direction


#: Inputs of a system, counted by number, up to which its whole Jacobian is worked out.
_FEW_INPUTS = 32


def _small_jacobian(
    residual: ResidualFn, root: Array, params: Any, params_dot: Any
) -> tuple[Array, Array] | None:
    """The Jacobian in the root, and the direction in the parameters, for a small system.

    Both come from one forward pass over unit directions. The tangent is then a product
    with a matrix, so a gradient has nothing of the system left to transpose, and JAX has
    no linear program of it to trace and compile. ``None`` means that too many parameters
    vary for this.
    """
    leaves, tree = jax.tree_util.tree_flatten(params)
    dots = jax.tree_util.tree_leaves(params_dot)
    active = [
        i for i, dot in enumerate(dots) if not isinstance(dot, jax.custom_derivatives.SymbolicZero)
    ]
    varied = [leaves[i] for i in active]
    if sum(jnp.size(leaf) for leaf in varied) > _FEW_INPUTS:
        return None

    def slopes(root: Array, leaves: list[Any]) -> Array:
        flat, restore = ravel_pytree((root, [leaves[i] for i in active]))

        def along(direction: Array) -> Array:
            def moved(point: Array) -> Array:
                x, values = restore(point)
                inputs = list(leaves)
                for i, value in zip(active, values, strict=True):
                    inputs[i] = value
                return jnp.ravel(residual(x, jax.tree_util.tree_unflatten(tree, inputs)))

            return jax.jvp(moved, (flat,), (direction,))[1]

        return jax.vmap(along, out_axes=1)(jnp.eye(flat.size, dtype=flat.dtype))

    matrix = beneath(slopes, root, leaves)
    change = jnp.concatenate([jnp.zeros(0), *(jnp.ravel(dots[i]) for i in active)])
    return matrix[:, : root.size], matrix[:, root.size :] @ change


def newton_root(
    residual: ResidualFn,
    params: Any,
    x0: Array,
    tol: float = 1e-12,
    max_iter: int = 100,
    damping: float = 1.0,
) -> Array:
    """Solve a scalar ``residual(x, params) = 0`` by a damped Newton iteration.

    The forward Newton step uses the *autodiff* slope ``dr/dx`` and an optional
    ``damping`` (step multiplier in ``(0, 1]``) for stability; the converged root
    is differentiated with respect to ``params`` by the implicit function theorem
    (the iteration itself isn't traced).

    This is the inner-loop primitive for density branches, where a solve is
    repeated inside every property evaluation and the caller selects among
    branches. It doesn't verify convergence: callers must check the residual at
    the returned point (as the SAFT and reference-fluid branch selectors do)
    before accepting it. Use `newton_root_with_info` for a checked scalar root.

    Args:
        residual: Function ``residual(x, params)`` whose root is wanted.
        params: Differentiable parameters of the residual. Values that ``residual``
            closes over are differentiated as well.
        x0: First estimate; it carries no derivative.
        tol: Step size that ends the iteration.
        max_iter: Largest number of iterations.
        damping: Step multiplier in ``(0, 1]``.

    Returns:
        The final iterate; differentiable with respect to ``params``.
    """
    residual, params = lift_captures(residual, jnp.asarray(x0, dtype=float), params)
    start, frozen = jax.lax.stop_gradient((jnp.asarray(x0, dtype=float), params))

    def cond(carry: tuple[Array, Array, Array]) -> Array:
        _x, i, err = carry
        return (err > tol) & (i < max_iter)

    def body(carry: tuple[Array, Array, Array]) -> tuple[Array, Array, Array]:
        x, i, _ = carry
        r, dr = jax.jvp(lambda xx: residual(xx, frozen), (x,), (jnp.ones_like(x),))
        dr = jnp.where(jnp.abs(dr) < 1e-30, 1e-30, dr)
        x_new = x - damping * r / dr
        return x_new, i + 1, jnp.abs(x_new - x)

    x_star, _, _ = jax.lax.while_loop(cond, body, (start, jnp.asarray(0), jnp.asarray(jnp.inf)))
    return attach_rule(partial(_newton_root_rule, residual), x_star, params)


def _newton_root_rule(residual: ResidualFn, root: Array, params: Any, params_dot: Any) -> Array:
    _, push, direction = _residual_linearization(residual, root, params, params_dot)
    return -direction / push(jnp.ones_like(root))


def implicit_solution(
    residual: ResidualFn,
    value: Array,
    theta: Any,
    valid: Array,
    jacobian: JacobianFn | Literal["sequential"] | None = None,
) -> Array:
    """Attach an implicit derivative to a detached, independently solved root.

    The initial guess and iteration history carry no derivative. Both forward
    and reverse differentiation solve the linearized residual system. A failed
    primal has a nonfinite sensitivity, preventing optimization from silently
    consuming derivatives at an unconverged iterate.
    ``jacobian`` optionally supplies an exact structured linearization. The
    same operator is used for forward derivatives and its transposed adjoint.
    ``jacobian="sequential"`` builds a dense matrix one direction at a time,
    sharing one residual linearization between state and parameter directions.
    This avoids repeated nested unit linearizations in a recycle residual.

    Args:
        residual: System ``residual(x, theta)`` that ``value`` solves.
        value: The detached root.
        theta: Differentiable parameters.
        valid: Whether the root may be used; if not, its derivative is NaN.
        jacobian: Structured Jacobian factory ``(x, theta)``. ``None`` means a dense one.

    Returns:
        ``value``, with its implicit derivative.
    """
    return attach_rule(partial(_implicit_rule, residual, jacobian), value, (theta, valid))


def _implicit_rule(
    residual: ResidualFn,
    jacobian: JacobianFn | Literal["sequential"] | None,
    root: Array,
    inputs: tuple[Any, Array],
    directions: tuple[Any, Any],
) -> Array:
    theta, valid = inputs
    theta_dot, _ = directions
    moved = active_where(valid, theta_dot)
    if isinstance(jacobian, str):
        if jacobian != "sequential":
            raise ValueError("the dense implicit Jacobian strategy must be sequential")
        tangent = _joint_dense_tangent(residual, root, theta, moved)
        return _gated_root_tangent(tangent, valid, theta_dot)
    # The root system is square. Forward assembly avoids a reverse trace of
    # nested unit solvers; reverse callers still transpose the linear solve.
    matrix: Jacobian
    if jacobian is None and (small := _small_jacobian(residual, root, theta, moved)):
        matrix, rhs = DenseJacobian(small[0]), small[1]
    elif jacobian is None:
        _, push, rhs = _residual_linearization(residual, root, theta, moved)
        basis = jnp.eye(root.size, dtype=root.dtype).reshape((root.size, *root.shape))
        matrix = DenseJacobian(jax.vmap(push)(basis).reshape(root.size, root.size).T)
    else:
        matrix = jacobian(root, theta)
        rhs = _parameter_direction(residual, root, theta, moved)
    tangent = matrix.solve(-jnp.ravel(rhs)).reshape(root.shape)
    return _gated_root_tangent(tangent, valid, theta_dot)


def attach_derivative(function: ResidualFn, value: Array, params: Any) -> Array:
    """Return ``value``, differentiated as ``function(value, params)``.

    Use this for a value that a detached search has already computed. ``function`` is
    traced only if something differentiates the result, so an ordinary evaluation
    doesn't compile it.

    Args:
        function: Function of ``(value, params)`` with the derivative that's wanted.
        value: The detached value.
        params: Differentiable parameters of ``function``.

    Returns:
        ``value``, with the derivative of ``function``.
    """
    return attach_rule(partial(_parameter_direction, function), value, params)


def stationary_value(
    function: Callable[[tuple[Array, Array], Any], Array],
    residual: ResidualFn,
    value: Array,
    point: Array,
    params: Any,
    valid: Array,
) -> Array:
    """Return ``value``, the least or greatest value of a function, with its derivatives.

    The function doesn't change with ``point`` to first order, so its first derivative holds
    the point fixed and costs no linear solve. The second derivative needs the movement of
    the point, which ``residual`` gives.

    Args:
        function: Function of ``((value, point), params)`` that is stationary in the point.
        residual: System ``residual(point, params)`` that the point solves.
        value: The detached value.
        point: The detached point.
        params: Differentiable parameters of both functions.
        valid: Whether the point solves the system; if not, a second derivative is NaN.

    Returns:
        ``value``, with its derivatives with respect to ``params``.
    """
    function, declared = lift_captures(function, (value, point), params)
    residual, joint = lift_captures(residual, point, params)
    rule = partial(_stationary_rule, function, residual)
    return attach_rule(rule, value, (declared, joint, point, valid))


def _stationary_rule(
    function: Callable[[tuple[Array, Array], Any], Array],
    residual: ResidualFn,
    value: Array,
    inputs: tuple[Any, Any, Array, Array],
    directions: tuple[Any, Any, Any, Any],
) -> Array:
    declared, joint, point, valid = inputs
    moving = implicit_solution(residual, point, joint, valid)
    return _parameter_direction(
        lambda _, params: function((value, moving), params), value, declared, directions[0]
    )


def _gated_root_tangent(tangent: Array, valid: Array, theta_dot: Any) -> Array:
    """Poison a failed root's parameters too: its residual may ignore some of them."""
    dots = [
        dot
        for dot in jax.tree_util.tree_leaves(theta_dot)
        if not isinstance(dot, jax.custom_derivatives.SymbolicZero)
    ]
    return gated_tangents([tangent], valid, dots)[0]


def _joint_dense_tangent(residual: ResidualFn, root: Array, theta: Any, theta_dot: Any) -> Array:
    """Reuse one nested residual linearization for the matrix and right-hand side."""
    _, push, rhs = _residual_linearization(residual, root, theta, theta_dot)
    directions = jnp.eye(root.size, dtype=root.dtype)
    matrix = jax.lax.map(lambda v: push(v.reshape(root.shape)).ravel(), directions).T
    return jnp.linalg.solve(matrix, -rhs.ravel()).reshape(root.shape)


def _newton_iterations(
    residual: ResidualFn,
    x0: Array,
    theta: Any,
    tol: float,
    max_iter: int,
    scale: Array,
    residual_scale: Array,
    lower: Array,
    upper: Array,
    jacobian: JacobianFn | None = None,
) -> SolveResult:
    """Scaled, bounded Newton with an actual residual-decreasing line search."""
    alphas = jnp.asarray([1.0, 0.5, 0.25, 0.1, 0.03, 0.01, 0.003, 0.001])

    def f(y: Array) -> Array:
        return residual(y * scale, theta) / residual_scale

    def norm(r: Array) -> Array:
        return jnp.max(jnp.abs(r), initial=0.0)

    y0 = jnp.clip(jnp.asarray(x0, dtype=float), lower, upper) / scale
    r0 = f(y0)

    def cond(carry: tuple[Array, Array, Array, Array, Array]) -> Array:
        _, r, i, _, stalled = carry
        return (norm(r) > tol) & jnp.all(jnp.isfinite(r)) & (i < max_iter) & ~stalled

    def body(carry: tuple[Array, Array, Array, Array, Array]) -> tuple:
        y, r, i, _, _ = carry
        matrix = (
            DenseJacobian(jax.jacrev(f)(y).reshape(y.size, y.size))
            if jacobian is None
            else jacobian(y * scale, theta).scaled(1 / residual_scale.ravel(), scale.ravel())
        )
        dy = matrix.solve(-r.ravel()).reshape(y.shape)

        def regularized(_: None) -> Array:
            # A singular Newton matrix can still have a useful descent direction.
            # This changes the search step, never the equations or their derivative.
            jac = matrix.to_dense()
            jt = jac.T
            damping = 1e-8 * jnp.maximum(jnp.max(jnp.abs(jt @ jac)), 1.0)
            return jnp.linalg.solve(
                jt @ jac + damping * jnp.eye(y.size), -(jt @ r.ravel())
            ).reshape(y.shape)

        dy = jax.lax.cond(jnp.all(jnp.isfinite(dy)), lambda _: dy, regularized, None)

        def trial(alpha: Array) -> tuple[Array, Array, Array]:
            candidate = jnp.clip((y + alpha * dy) * scale, lower, upper) / scale
            r_new = f(candidate)
            merit = jnp.sum(r_new * r_new)
            merit = jnp.where(jnp.all(jnp.isfinite(r_new)), merit, jnp.inf)
            return candidate, r_new, merit

        # Sequential trials keep phase-selective residuals selective and avoid
        # evaluating every expensive flowsheet residual when a full step works.
        candidate, trial_r, merit = trial(alphas[0])

        def search_cond(state: tuple) -> Array:
            index, _, _, score = state
            return (index < alphas.size) & (score > 0.01 * jnp.sum(r * r))

        def search_body(state: tuple) -> tuple:
            index, best_point, best_values, best_score = state
            point, values, score = trial(alphas[index])
            better = score < best_score
            return (
                index + 1,
                jnp.where(better, point, best_point),
                jnp.where(better, values, best_values),
                jnp.minimum(score, best_score),
            )

        _, candidate, trial_r, merit = jax.lax.while_loop(
            search_cond, search_body, (jnp.asarray(1), candidate, trial_r, merit)
        )
        accept = merit < jnp.sum(r * r)
        y_new = jnp.where(accept, candidate, y)
        r_new = jnp.where(accept, trial_r, r)
        step = norm(y_new - y)
        return y_new, r_new, i + 1, step, ~accept

    y, r, iterations, step, stalled = jax.lax.while_loop(
        cond, body, (y0, r0, jnp.asarray(0), jnp.asarray(0.0), jnp.asarray(False))
    )
    report = residual_report(r, tol, iterations=iterations, step_norm=step)
    status = jnp.where(stalled & ~report.converged, SolveStatus.STALLED, report.status)
    return SolveResult(y * scale, report._replace(status=status))


def _declared_jacobian(jacobian: JacobianFn, x: Array, joint: tuple[Any, Any]) -> Jacobian:
    """The Jacobian for parameters that `lift_captures` has joined with captured values."""
    return jacobian(x, joint[0])


def newton_system_with_info(
    residual: ResidualFn,
    params: Any,
    x0: Array,
    tol: float = 1e-10,
    max_iter: int = 50,
    *,
    scale: Array | None = None,
    residual_scale: Array | None = None,
    lower: Array | None = None,
    upper: Array | None = None,
    jacobian: JacobianFn | None = None,
    stall_tol: float = 0.0,
    gate: bool = True,
) -> SolveResult:
    """Solve a square residual system and report convergence independently.

    Args:
        residual: Vector residual ``F(x, params)`` with the same shape as ``x``.
        params: Differentiable parameters. Values that ``residual`` closes over are
            differentiated as well.
        x0: Starting vector; may be a previously converged solution.
        tol: Maximum scaled residual accepted as converged.
        max_iter: Maximum number of Newton steps.
        scale: Positive characteristic variable magnitudes; defaults to one.
        residual_scale: Positive equation scales; defaults to one.
        lower: Optional lower bounds used only during initialization and search.
        upper: Optional upper bounds used only during initialization and search.
        jacobian: Optional exact structured Jacobian factory ``(x, params)``.
            It must describe the original residual, before the supplied scales.
        stall_tol: Residual accepted when no Newton step can reduce it further,
            i.e., at the floating-point floor of a canceling residual. Zero (the
            default) never accepts a stalled iterate.
        gate: Give an unconverged root nonfinite derivatives. Pass ``False``
            only when the caller selects among roots and gates the result.

    Returns:
        Best iterate and a `SolveReport`. Bounds and scales are numerical
        aids, not additional equations. Sensitivities are defined only when the
        original residual converges to a locally nonsingular root.

    Raises:
        ValueError: If the tolerance or iteration cap is invalid.
    """
    if tol <= 0 or max_iter < 0 or stall_tol < 0:
        raise ValueError("tolerances must be positive and max_iter must be nonnegative")
    x0 = jnp.asarray(x0, dtype=float)
    lifted, joint = lift_captures(residual, x0, params)
    if lifted is not residual:
        if jacobian is not None:
            jacobian = partial(_declared_jacobian, jacobian)
        residual, params = lifted, joint
    ones = jnp.ones_like(x0)
    sc = ones if scale is None else jnp.broadcast_to(jnp.asarray(scale), x0.shape)
    rs = ones if residual_scale is None else jnp.broadcast_to(jnp.asarray(residual_scale), x0.shape)
    lo = -jnp.full_like(x0, jnp.inf) if lower is None else jnp.broadcast_to(lower, x0.shape)
    hi = jnp.full_like(x0, jnp.inf) if upper is None else jnp.broadcast_to(upper, x0.shape)
    args = jax.lax.stop_gradient((x0, params, sc, rs, lo, hi))
    raw = _newton_iterations(residual, args[0], args[1], tol, max_iter, *args[2:], jacobian)
    valid_input = jnp.all((sc > 0) & (rs > 0) & jnp.isfinite(sc) & jnp.isfinite(rs) & (lo <= hi))
    status = raw.report.status
    floor = (status == SolveStatus.STALLED) & (raw.report.residual_norm <= stall_tol)
    status = jnp.where(floor, SolveStatus.CONVERGED, status)
    report = raw.report._replace(status=jnp.where(valid_input, status, SolveStatus.INVALID_INPUT))
    report = jax.lax.stop_gradient(report)
    value = implicit_solution(
        residual,
        jax.lax.stop_gradient(raw.value),
        params,
        report.converged if gate else jnp.asarray(True),
        jacobian,
    )
    return SolveResult(value, report)


#: Substitutions between two extrapolations of `fixed_point_with_info`.
_EXTRAPOLATION_PERIOD = 6


def _remaining_steps(r: Array, before: Array, first: Array) -> tuple[Array, Array]:
    """The sum of all later steps of a substitution, from the last three.

    Fits two modes, so that ``r = -m1 before - m2 first`` holds for every later triple
    too. Also returns whether both modes contract, and slowly enough to be worth it.
    """
    aa, ab, bb = jnp.vdot(before, before), jnp.vdot(before, first), jnp.vdot(first, first)
    ra, rb = jnp.vdot(r, before), jnp.vdot(r, first)
    determinant = aa * bb - ab**2
    two = determinant > 1e-10 * aa * bb
    safe = jnp.where(two, determinant, 1.0)
    # Parallel steps show a single mode.
    m1 = jnp.where(two, (ab * rb - bb * ra) / safe, -ra / jnp.maximum(aa, 1e-300))
    m2 = jnp.where(two, (ab * ra - aa * rb) / safe, 0.0)
    # The product of ``1 - ratio`` over the modes, which is also positive if both grow.
    total = 1.0 + m1 + m2
    usable = (total > 0.0) & (total < 0.75) & (jnp.abs(m2) < 1.0) & (jnp.abs(m1) < 1.0 + m2)
    return (r - m2 * before) / jnp.where(usable, total, 1.0), usable


class Substitution(NamedTuple):
    """Where a detached fixed-point iteration ended.

    Attributes:
        x: Last iterate.
        residual: ``g(x) - x``.
        aux: Whatever ``g`` returned beside its value there.
        iterations: Substitutions in this start.
        step_norm: Largest change in the last one.
    """

    x: Array
    residual: Array
    aux: Any
    iterations: Array
    step_norm: Array


def iterate_fixed_point(
    g: Callable[[Array], tuple[Array, Any]],
    starts: Array,
    accept: Callable[[Substitution, Array, Any], Array],
    *,
    tol: float,
    max_iter: int,
    probe: Array | None = None,
    challenge: Callable[[Substitution, Substitution], Array] | None = None,
    better: Callable[[Substitution, Substitution], Array] | None = None,
) -> tuple[Substitution, Array, Any]:
    """Iterate a map from one start after another, until a result is accepted.

    With ``challenge`` and ``better``, the later starts can still replace an accepted
    result. Each is evaluated once, and goes on only if it might lead to a better one.

    Everything happens in one loop, so ``g`` is compiled once however many starts there
    are. The inputs must be detached: no derivative passes through here.

    Args:
        g: Maps an iterate to its next value and any pytree of results.
        starts: Initial iterates, shape ``(m, n)``.
        accept: Judges the end of a start, given the index of the start and the results
            of ``g`` at the probe.
        tol: Largest residual of a converged iterate.
        max_iter: Largest number of substitutions per start.
        probe: A point at which ``g`` is evaluated once, before the first start.
        challenge: Judges from the first evaluation of a start, and the accepted end so
            far, whether to go on. ``None`` stops at the first accepted end.
        better: Whether an accepted end, the first argument, is better than the one so far.

    Returns:
        The best accepted end; or, if none is accepted, the first converged one, or
        that of the first start; whether one was accepted; and the results of ``g`` at the probe.
    """
    count, n = starts.shape
    origin = 0 if probe is None else -1
    aux_shape = jax.eval_shape(g, starts[0])[1]
    blank = jax.tree_util.tree_map(lambda leaf: jnp.zeros(leaf.shape, leaf.dtype), aux_shape)
    flat, restore = ravel_pytree(blank)

    # One vector holds an evaluated iterate, ``(x, residual, aux, iterations, step)``, so
    # that each choice between two of them is a single operation for the compiler.
    def unpack(end: Array) -> Substitution:
        return Substitution(
            end[:n], end[n : 2 * n], restore(end[2 * n : -2]), end[-2].astype(int), end[-1]
        )

    def begin(x: Array) -> Array:
        # The first pass (at iteration -1) evaluates the start.
        return jnp.concatenate([x, jnp.zeros(n), flat, jnp.asarray([-1.0, 0.0])])

    def body(carry: tuple) -> tuple:
        run, before, first, index, fallback, known, best, has_best, _ = carry
        x, r, i = run[:n], run[n : 2 * n], run[-2]
        leap, usable = _remaining_steps(r, before, first)
        due = jnp.mod(i, _EXTRAPOLATION_PERIOD) == _EXTRAPOLATION_PERIOD - 1
        extrapolate = (i >= 0) & due & usable
        step = jnp.where(extrapolate, leap, r)
        value, aux = g(x + step)
        r_new = value - (x + step)
        size = jnp.max(jnp.abs(r_new))
        # A nonfinite residual ends an ordinary step, but only undoes a long one.
        undo = extrapolate & ~(size < jnp.max(jnp.abs(r)))
        size = jnp.where(undo, jnp.max(jnp.abs(r)), size)
        new = jnp.concatenate([x + step, r_new, ravel_pytree(aux)[0]])
        counters = jnp.stack([i + 1.0, jnp.max(jnp.abs(step))])
        end = jnp.concatenate([jnp.where(undo, run[:-2], new), counters])

        probing = index < 0
        known = jnp.where(probing, end, known)
        finished = probing | (size <= tol) | ~jnp.isfinite(size) | (i + 1.0 >= max_iter)
        accepted = finished & ~probing & accept(unpack(end), index, unpack(known).aux)
        if challenge is None or better is None:
            improved, done = accepted, accepted
        else:
            hopeless = has_best & (i < 0) & ~challenge(unpack(end), unpack(best))
            finished = finished | hopeless
            accepted = accepted & ~hopeless
            improved = accepted & (~has_best | better(unpack(end), unpack(best)))
            done = jnp.asarray(False)
        best, has_best = jnp.where(improved, end, best), has_best | accepted
        sounder = (size <= tol) & (jnp.max(jnp.abs(fallback[n : 2 * n])) > tol)
        fallback = jnp.where((index == 0) | sounder, end, fallback)
        restart = finished & ~done & (index < count - 1)
        following = begin(starts[jnp.minimum(index + 1, count - 1)])
        return (
            jnp.where(restart, following, end),
            jnp.where(restart, 0.0, r),
            jnp.where(restart, 0.0, before),
            jnp.where(restart, index + 1, index),
            fallback,
            known,
            best,
            has_best,
            finished & ~restart,
        )

    run, nothing, no = (
        begin(starts[0] if probe is None else probe),
        jnp.zeros(n),
        jnp.asarray(False),
    )
    _, _, _, _, fallback, known, best, accepted, _ = jax.lax.while_loop(
        lambda carry: ~carry[-1],
        body,
        (run, nothing, nothing, jnp.asarray(origin), run, run, run, no, no),
    )
    return unpack(jnp.where(accepted, best, fallback)), accepted, unpack(known).aux


def fixed_point_with_info(
    g: Callable[[Array, Any], Array],
    params: Any,
    x0: Array,
    tol: float = 1e-12,
    max_iter: int = 200,
) -> SolveResult:
    """Converge a contraction and solve its derivative as a linear system.

    Plain substitution slows down where some modes of ``g`` contract slowly, as in
    a flash close to a critical point. Every few steps, the iteration therefore
    fits its last three residuals to two modes and sums the rest of their geometric
    series at once (the general dominant eigenvalue method of Crowe and Nishio). It
    returns to plain substitution if the residual doesn't shrink.

    The derivative doesn't repeat the forward fixed-point iteration, so a
    slowly converging adjoint cannot silently exhaust a separate iteration cap.

    Args:
        g: The map ``g(x, params)``.
        params: Differentiable parameters.
        x0: First estimate; it carries no derivative.
        tol: Largest residual ``g(x) - x`` of a fixed point.
        max_iter: Largest number of iterations.

    Returns:
        The fixed point and its report.
    """
    if tol <= 0 or max_iter < 0:
        raise ValueError("tol must be positive and max_iter must be nonnegative")
    g, params = lift_captures(g, jnp.asarray(x0, dtype=float), params)
    held = jax.lax.stop_gradient(params)
    start = jax.lax.stop_gradient(jnp.asarray(x0, dtype=float))
    end, _, _ = iterate_fixed_point(
        lambda x: (jnp.ravel(g(x.reshape(start.shape), held)), None),
        start.reshape(1, -1),
        lambda *_: jnp.asarray(True),
        tol=tol,
        max_iter=max_iter,
    )
    x = end.x.reshape(start.shape)
    report = residual_report(end.residual, tol, iterations=end.iterations, step_norm=end.step_norm)
    value = implicit_solution(
        lambda x, th: g(x, th) - x, jax.lax.stop_gradient(x), params, report.converged
    )
    return SolveResult(value, report)


def _bracketed_iterations(
    residual: ResidualFn,
    params: Any,
    points: Array,
    *,
    rising: bool,
    tol: float,
    max_iter: int,
    residual_tol: float,
    relative_tol: float,
) -> SolveResult:
    """Find and check a scalar root without an ambient derivative trace.

    One loop evaluates ``points`` in order until two neighbors bracket a root, and
    then shrinks that bracket. Scanning in the same loop compiles the residual, which
    is often a whole flash, only once.
    """
    points, theta = jax.lax.stop_gradient((jnp.asarray(points, dtype=float), params))
    last = points.shape[0] - 1

    def limits(ends: tuple[Array, Array, Array, Array]) -> tuple[Array, Array, Array]:
        """Accepted residual, whether an end is a root, and the number of halvings."""
        left, right, fl, fr = ends
        smaller = jnp.minimum(jnp.abs(fl), jnp.abs(fr))
        # Bisection takes ``halvings`` steps; interpolation usually takes far fewer, and
        # the radius below keeps it from ever taking more than one step extra.
        halvings = jnp.ceil(jnp.log2(jnp.maximum((right - left) / tol, 1.0)))
        return (
            jnp.maximum(residual_tol, relative_tol * smaller),
            smaller <= residual_tol,
            halvings,
        )

    def cond(state: tuple) -> Array:
        scanned, found, cell, (left, right, _, _), _, i = state
        scanning = ~found & (scanned <= last)
        return scanning | (found & ~limits(cell)[1] & ((right - left) > tol) & (i < max_iter))

    def body(state: tuple) -> tuple:
        scanned, found, cell, (left, right, fleft, fright), f_last, i = state
        _, _, halvings = limits(cell)
        mid = (left + right) / 2
        # Interpolate, truncate toward the middle, and project onto a safe interval
        # (the ITP method of Oliveira and Takahashi, 2020).
        secant = (fright * left - fleft * right) / (fright - fleft)
        toward = jnp.sign(mid - secant)
        shift = 0.2 * (right - left) ** 2 / (cell[1] - cell[0])
        trial = jnp.where(shift <= jnp.abs(mid - secant), secant + toward * shift, mid)
        radius = 0.5 * (tol * 2.0 ** (halvings + 1.0 - i) - (right - left))
        trial = jnp.where(jnp.abs(trial - mid) <= radius, trial, mid - toward * radius)
        inside = (trial > left) & (trial < right)
        x = jnp.where(found, jnp.where(inside, trial, mid), points[jnp.minimum(scanned, last)])
        fx = residual(x, theta)

        # Scanning: the last point is on the left, and this one closes the cell or replaces it.
        crossing = (
            (fleft <= 0.0) & (fx > 0.0)
            if rising
            else (jnp.sign(fleft) != jnp.sign(fx)) | (fleft == 0) | (fx == 0)
        )
        closes = (scanned > 0) & jnp.isfinite(fleft) & jnp.isfinite(fx) & crossing & (left <= x)
        cell_new = (left, x, fleft, fx)
        # Shrinking: a nonfinite trial moves the bracket left, toward the finite side.
        same = jnp.sign(fx) == jnp.sign(fleft)
        shrunk = (
            jnp.where(same, x, left),
            jnp.where(same, right, x),
            jnp.where(same, fx, fleft),
            jnp.where(same, fright, fx),
        )
        passed = (x, x, fx, fx)

        def choose(a: Any, b: Any, c: Any) -> Any:
            return jax.tree_util.tree_map(
                lambda u, v, w: jnp.where(found, u, jnp.where(closes, v, w)), a, b, c
            )

        return (
            jnp.where(found, scanned, scanned + 1),
            found | closes,
            choose(cell, cell_new, cell),
            choose(shrunk, cell_new, passed),
            jnp.where(found, fx, f_last),
            jnp.where(found, i + 1, i),
        )

    unknown = jnp.asarray(jnp.nan)
    empty = (points[0], points[last], unknown, unknown)
    start = (jnp.asarray(0), jnp.asarray(False), empty, empty, unknown, jnp.asarray(0))
    _, found, cell, (left, right, _, _), f_last, iterations = while_loop(cond, body, start)
    left, right = (jnp.where(found, a, b) for a, b in ((left, cell[0]), (right, cell[1])))
    allowed, endpoint, _ = limits(cell)
    allowed = jnp.where(jnp.isfinite(allowed), allowed, residual_tol)
    at_lower = jnp.abs(cell[2]) <= residual_tol
    root = jnp.where(endpoint, jnp.where(at_lower, cell[0], cell[1]), (left + right) / 2)
    f_last = jnp.where(iterations > 0, f_last, cell[2])
    final = jnp.where(endpoint, jnp.where(at_lower, cell[2], cell[3]), f_last)
    report = residual_report(
        jnp.atleast_1d(final / allowed), 1.0, iterations=iterations, step_norm=right - left
    )
    report = report._replace(
        status=jnp.where(found, report.status, SolveStatus.INVALID_INPUT),
        residual_norm=jnp.abs(final),
    )
    return SolveResult(root, jax.lax.stop_gradient(report))


def bracketed_root_with_info(
    residual: ResidualFn,
    params: Any,
    lo: Array,
    hi: Array,
    tol: float = 1e-12,
    max_iter: int = 200,
    *,
    residual_tol: float = 1e-8,
    relative_tol: float = 1e-6,
    gate: bool = True,
) -> SolveResult:
    """Shrink a validated scalar bracket and check the resulting residual.

    Each step interpolates, or bisects where that wouldn't shrink the bracket
    enough, so a smooth root takes a few evaluations and no root takes more than
    bisection does. The forward pass uses only residual values, so it is robust through the
    poles and kinks that scalar equilibrium residuals (bubble/dew temperature,
    Underwood roots, saturation lines) exhibit near bracket ends. ``tol`` stops
    the iteration by bracket width; acceptance is judged independently from the
    residual at the returned point. A root is converged only when

    * both endpoint residuals are finite and differ in sign (a bracket without a
      sign change is reported as ``INVALID_INPUT`` rather than returning an
      endpoint), and
    * ``|residual(root)| <= max(residual_tol, relative_tol * min(|f(lo)|, |f(hi)|))``,
      so a sign change across a pole or jump, whose residual stays large as the
      bracket shrinks, is reported as a failure. The residual of the last
      trial point is reused for that check: it lies within ``tol`` of the
      returned root, and evaluating it again would compile a second copy of the
      residual (an exchanger or column solve).

    Endpoints that already solve the equation take zero iterations.

    Args:
        residual: Scalar function ``residual(x, params) -> r``.
        params: Differentiable parameter pytree forwarded to ``residual``.
        lo: Lower bracket; carries no derivative.
        hi: Upper bracket; carries no derivative.
        tol: Bracket-width stopping tolerance.
        max_iter: Iteration cap.
        residual_tol: Absolute residual floor, in the residual's units.
        relative_tol: Residual tolerance relative to the smaller endpoint residual.
        gate: Give an unconverged root nonfinite derivatives. Pass ``False`` only
            when the caller selects among several roots and gates the selected
            value itself (a zero cotangent times a NaN gate is still NaN).

    Returns:
        The best root estimate and its report; the value is differentiable with
        respect to ``params`` by the implicit function theorem.

    Raises:
        ValueError: If tolerances or the iteration limit are invalid.
    """
    points = jnp.stack([jnp.asarray(lo, dtype=float), jnp.asarray(hi, dtype=float)])
    return _checked_bracketed_root(
        residual,
        params,
        points,
        rising=False,
        gate=gate,
        tol=tol,
        max_iter=max_iter,
        residual_tol=residual_tol,
        relative_tol=relative_tol,
    )


def _checked_bracketed_root(
    residual: ResidualFn, params: Any, points: Array, *, gate: bool = True, **options: Any
) -> SolveResult:
    """Run `_bracketed_iterations` detached, and attach the implicit derivative."""
    if (
        options["tol"] <= 0
        or options["residual_tol"] <= 0
        or options["relative_tol"] < 0
        or options["max_iter"] < 0
    ):
        raise ValueError("tolerances must be positive and max_iter nonnegative")
    residual, params = lift_captures(residual, points[0], params)
    root, report = primal_call(
        partial(_bracketed_iterations, residual, **options), (params, points)
    )
    value = implicit_solution(
        lambda x, th: jnp.atleast_1d(residual(x[0], th)),
        jnp.atleast_1d(root),
        params,
        report.converged if gate else jnp.asarray(True),
    )[0]
    return SolveResult(value, report)


def scanned_root_with_info(
    residual: ResidualFn,
    params: Any,
    lo: Array,
    hi: Array,
    tol: float = 1e-12,
    max_iter: int = 200,
    *,
    points: int = 12,
    residual_tol: float = 1e-8,
    relative_tol: float = 1e-6,
) -> SolveResult:
    """Locate the first increasing sign change of ``residual`` on a grid, then solve it.

    Saturation residuals are often undefined (NaN) over part of a physically
    wide bracket: a bubble pressure doesn't exist above a mixture's critical
    region, and a reference state doesn't exist above a component's critical
    temperature. A grid of ``points`` values finds the first cell whose ends
    are finite with ``f <= 0 < f``; that cell is shrunk as in
    `bracketed_root_with_info`. No such cell is reported as ``INVALID_INPUT``.

    Args:
        residual: Function ``residual(x, params)`` whose root is wanted.
        params: Differentiable parameters of the residual.
        lo: Lower end of the bracket.
        hi: Upper end of the bracket.
        tol: Width of the bracket, or size of the residual, that ends the iteration.
        max_iter: Largest number of iterations.
        points: Number of grid points.
        residual_tol: Absolute residual that a root may have, in the residual's units.
        relative_tol: Residual that a root may have, relative to the smaller one at the
            bracket's ends.

    Returns:
        The root and its report, differentiable with respect to ``params``.

    Raises:
        ValueError: If fewer than two grid points are requested.
    """
    if points < 2:
        raise ValueError("a bracket scan needs at least two points")
    grid = jnp.linspace(jnp.asarray(lo, dtype=float), jnp.asarray(hi, dtype=float), points)
    return _checked_bracketed_root(
        residual,
        params,
        grid,
        rising=True,
        tol=tol,
        max_iter=max_iter,
        residual_tol=residual_tol,
        relative_tol=relative_tol,
    )


def bracketed_root(
    residual: ResidualFn,
    params: Any,
    lo: Array,
    hi: Array,
    tol: float = 1e-12,
    max_iter: int = 200,
) -> Array:
    """Return a validated bracketed root with implicit forward and reverse derivatives.

    The value is the best estimate of `bracketed_root_with_info`. An
    invalid bracket or an unconverged residual gives nonfinite derivatives; use
    the ``_with_info`` form to accept or reject the value itself.

    Args:
        residual: Function ``residual(x, params)`` whose root is wanted.
        params: Differentiable parameters of the residual.
        lo: Lower end of the bracket.
        hi: Upper end of the bracket.
        tol: Width of the bracket, or size of the residual, that ends the iteration.
        max_iter: Largest number of iterations.

    Returns:
        The best estimate of the root.
    """
    return bracketed_root_with_info(residual, params, lo, hi, tol, max_iter).value


def newton_root_with_info(
    residual: ResidualFn,
    params: Any,
    x0: Array,
    tol: float = 1e-10,
    max_iter: int = 100,
    *,
    lower: Array | None = None,
    upper: Array | None = None,
) -> SolveResult:
    """Solve a scalar root with residual-decreasing steps and a checked report.

    Args:
        residual: Function ``residual(x, params)`` whose root is wanted.
        params: Differentiable parameters of the residual. Values that ``residual``
            closes over are differentiated as well.
        x0: First estimate; it carries no derivative.
        tol: Largest residual of a root.
        max_iter: Largest number of iterations.
        lower: Lower bound of the root, for the search only.
        upper: Upper bound of the root, for the search only.

    Returns:
        The root and its report.
    """
    result = newton_system_with_info(
        lambda x, th: jnp.atleast_1d(residual(x[0], th)),
        params,
        jnp.atleast_1d(x0),
        tol,
        max_iter,
        lower=lower,
        upper=upper,
    )
    return SolveResult(result.value[0], result.report)
