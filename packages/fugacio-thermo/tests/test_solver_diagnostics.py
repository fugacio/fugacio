"""Analytic roots and failure cases for the differentiable solver contract."""

import json
import math

import jax
import jax.numpy as jnp
import pytest

from fugacio.thermo.diagnostics import ConvergenceError, SolveStatus, require_converged
from fugacio.thermo.implicit import fixed_point_with_info, newton_system_with_info


@pytest.mark.parametrize("kind", ["bracketed", "newton"])
def test_scalar_root_pytree_directions_and_hessian(kind):
    from fugacio.thermo.implicit import bracketed_root, newton_root

    def solve(values, seed=1.0):
        params = {"target": values[0], "coefficient": values[1], "fixed": jnp.array([0.5, 0.5])}

        def residual(x, th):
            return th["coefficient"] * x**2 - th["target"] * jnp.sum(th["fixed"])

        if kind == "bracketed":
            return bracketed_root(residual, params, 0.1 * seed, 10.0)
        return newton_root(residual, params, seed)

    def exact(values):
        return jnp.sqrt(values[0] / values[1])

    x = jnp.array([8.0, 2.0])
    assert solve(x) == pytest.approx(float(exact(x)), abs=1e-10)
    assert jnp.allclose(jax.jacfwd(solve)(x), jax.jacfwd(exact)(x), atol=1e-10)
    assert jnp.allclose(jax.jacrev(solve)(x), jax.jacrev(exact)(x), atol=1e-10)
    assert jnp.allclose(jax.jit(jax.hessian(solve))(x), jax.hessian(exact)(x), atol=1e-10)
    assert jax.grad(lambda seed: solve(x, seed))(1.0) == 0.0


def test_scaled_newton_jvp_vjp_hessian_and_batch():
    def solve(target):
        return newton_system_with_info(
            lambda x, th: x**2 - th,
            target,
            jnp.array([1.0]),
            scale=jnp.array([10.0]),
            residual_scale=jnp.array([100.0]),
            tol=1e-12,
            lower=jnp.array([0.0]),
        ).value[0]

    target = jnp.array([4.0])
    assert solve(target) == pytest.approx(2.0)
    assert jax.jacfwd(solve)(target)[0] == pytest.approx(0.25)
    assert jax.jacrev(solve)(target)[0] == pytest.approx(0.25)
    assert jax.hessian(solve)(target)[0, 0] == pytest.approx(-0.03125)
    assert jnp.allclose(jax.jit(jax.vmap(solve))(jnp.array([[4.0], [9.0]])), jnp.array([2.0, 3.0]))


def test_iteration_limit_is_not_success_and_has_no_valid_sensitivity():
    def solve(target):
        return newton_system_with_info(
            lambda x, th: x**2 - th, target, jnp.array([1.0]), max_iter=1
        )

    result = jax.jit(solve)(jnp.array([100.0]))
    assert not result.report.converged
    assert result.report.status == SolveStatus.MAX_ITERATIONS
    assert jnp.isfinite(result.value).all()
    assert not jnp.isfinite(jax.jacrev(lambda t: solve(t).value)(jnp.array([100.0]))).all()
    with pytest.raises(ConvergenceError, match=r"reactor.*energy"):
        require_converged(result.report, "reactor", ("energy",))
    json.dumps(result.report.to_dict(), allow_nan=False)


def test_infeasible_bounds_and_nonfinite_residual_are_reported():
    bounded = newton_system_with_info(
        lambda x, th: x - th, jnp.array([2.0]), jnp.array([0.0]), upper=jnp.array([1.0])
    )
    assert bounded.report.status == SolveStatus.STALLED
    invalid = newton_system_with_info(lambda x, _: jnp.log(x), None, jnp.array([-1.0]))
    assert invalid.report.status == SolveStatus.NONFINITE
    assert invalid.report.to_dict()["residual_norm"] is None
    json.dumps(invalid.report.to_dict(), allow_nan=False)


def test_fixed_point_checks_the_initial_solution_and_actual_residual():
    result = fixed_point_with_info(lambda x, th: 0.5 * x + th, jnp.array([1.0]), jnp.array([2.0]))
    assert result.report.converged
    assert result.report.iterations == 0
    assert jax.jacfwd(
        lambda th: fixed_point_with_info(lambda x, p: 0.5 * x + p, th, jnp.array([0.0])).value
    )(jnp.array([1.0]))[0, 0] == pytest.approx(2.0)


@pytest.mark.parametrize(
    ("residual", "root", "most"),
    [
        (lambda x, _: jnp.exp(3.0 * x) - 5.0, math.log(5.0) / 3.0, 9),
        (lambda x, _: jnp.tanh(200.0 * (x - 0.7)), 0.7, 16),
        # A root of high multiplicity and a pole's edge give no useful slope.
        (lambda x, _: (x - 0.3) ** 9, 0.3, 42),
        (lambda x, _: jnp.where(x < 0.61, -1e-3, 1e6 * (x - 0.61)), 0.61, 42),
        (lambda x, _: jnp.where(x < 0.8, x - 0.4, jnp.nan), None, 0),
    ],
)
def test_bracketed_root_interpolates_but_never_takes_longer_than_bisection(residual, root, most):
    from fugacio.thermo.implicit import bracketed_root_with_info

    solved = bracketed_root_with_info(residual, None, 0.0, 1.0, 1e-12)
    assert int(solved.report.iterations) <= most
    if root is None:
        assert solved.report.status == SolveStatus.INVALID_INPUT
    else:
        assert float(solved.value) == pytest.approx(root, abs=2e-12)
    compiled = jax.jit(lambda lo: bracketed_root_with_info(residual, None, lo, 1.0, 1e-12))(0.0)
    # Rounding differs between compiled and separate operations, so the count may as well.
    assert int(compiled.report.iterations) <= most


def test_checked_bracket_rejects_invalid_brackets_and_discontinuities():
    from fugacio.thermo.implicit import bracketed_root_with_info

    endpoint = bracketed_root_with_info(lambda x, p: x - p, 1.0, 1.0, 2.0)
    assert endpoint.value == 1.0
    assert endpoint.report.converged and endpoint.report.iterations == 0
    invalid = bracketed_root_with_info(lambda x, _: x**2 + 1, None, -1.0, 1.0)
    assert invalid.report.status == SolveStatus.INVALID_INPUT
    jump = bracketed_root_with_info(lambda x, _: jnp.where(x < 0.2, -1.0, 1.0), None, 0.0, 1.0)
    assert not jump.report.converged
    assert jump.report.residual_norm == 1.0


def test_a_solver_that_captures_a_batched_value_runs_eagerly():
    # The bracket is concrete, so only the first evaluation shows that the target varies.
    from fugacio.thermo.implicit import bracketed_root_with_info

    def root(target):
        return bracketed_root_with_info(lambda x, _: x**2 - target, None, 0.0, 5.0)

    targets = jnp.array([1.0, 4.0, 9.0])
    expected = jnp.array([1.0, 2.0, 3.0])
    for solve in (jax.vmap(root), jax.jit(jax.vmap(root))):
        solved = solve(targets)
        assert bool(jnp.all(solved.report.converged))
        assert jnp.allclose(solved.value, expected, atol=1e-10)
    # It's differentiated as well, like a declared parameter.
    slope = jax.grad(lambda target: root(target).value)
    assert jnp.allclose(jax.vmap(slope)(targets), 0.5 / expected, rtol=1e-8)
    assert float(jax.jit(slope)(4.0)) == pytest.approx(0.25)


@pytest.mark.parametrize("structured", [False, True])
def test_newton_differentiates_captured_values(structured):
    from fugacio.thermo.implicit import newton_root, newton_root_with_info, newton_system_with_info
    from fugacio.thermo.linear import DenseJacobian

    def system(target):
        jacobian = (lambda x, scale: DenseJacobian(2.0 * scale * x[None])) if structured else None
        solved = newton_system_with_info(
            lambda x, scale: scale * x**2 - target, 1.0, jnp.ones(1), jacobian=jacobian
        )
        return solved.value[0]

    def scalar(target):
        return newton_root(lambda x, _: x**2 - target, None, jnp.asarray(1.0))

    def checked(target):
        return newton_root_with_info(lambda x, _: x**2 - target, None, jnp.asarray(1.0)).value

    targets = jnp.array([1.0, 4.0, 9.0])
    for root in (system,) if structured else (system, scalar, checked):
        assert jnp.allclose(jax.vmap(root)(targets), jnp.sqrt(targets), rtol=1e-8)
        assert float(jax.grad(root)(4.0)) == pytest.approx(0.25)
        assert float(jax.jit(jax.jacfwd(root))(4.0)) == pytest.approx(0.25)
        assert jnp.allclose(jax.vmap(jax.grad(root))(targets), 0.5 / jnp.sqrt(targets), rtol=1e-8)
