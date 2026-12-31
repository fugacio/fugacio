"""Differentiable optimization core.

The solvers are checked against problems with a known optimum, including published
constrained and badly scaled test problems, and against problems with no solution.
The distinguishing feature is that the *solution* carries exact derivatives with
respect to the parameters, which are checked against closed forms and finite
differences, including the active-set case where a bound switches a sensitivity off.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from fugacio.sim.dynamics import integrate
from fugacio.sim.optimize import argmin, least_squares, minimize
from fugacio.thermo.diagnostics import ConvergenceError, SolveStatus


def test_bfgs_quadratic() -> None:
    # min 0.5 (x-a)^T (x-a)  =>  x* = a.
    a = jnp.array([1.0, -2.0, 3.0])
    res = minimize(lambda x, _: 0.5 * jnp.sum((x - a) ** 2), jnp.zeros(3))
    assert bool(res.converged)
    assert jnp.allclose(res.x, a, atol=1e-5)


def test_bfgs_rosenbrock() -> None:
    def rosen(x: jax.Array, _: object) -> jax.Array:
        return jnp.sum(100.0 * (x[1:] - x[:-1] ** 2) ** 2 + (1.0 - x[:-1]) ** 2)

    res = minimize(rosen, jnp.array([-1.2, 1.0]), max_iter=500)
    assert jnp.allclose(res.x, jnp.ones(2), atol=1e-3)


def test_newton_and_bfgs_agree() -> None:
    a = jnp.array([2.0, 5.0])

    def f(x: jax.Array, _: object) -> jax.Array:
        return jnp.sum((x - a) ** 2) + 0.1 * jnp.sum(x**4)

    x_newton = minimize(f, jnp.zeros(2), method="newton").x
    x_bfgs = minimize(f, jnp.zeros(2), max_iter=500).x
    assert jnp.allclose(x_newton, x_bfgs, atol=1e-3)


def test_bound_constrained() -> None:
    # min (x-5)^2 on [0, 3]  =>  x* = 3 (upper bound active).
    res = minimize(
        lambda x, _: jnp.sum((x - 5.0) ** 2),
        jnp.array([1.0]),
        bounds=(jnp.array([0.0]), jnp.array([3.0])),
    )
    assert float(res.x[0]) == pytest.approx(3.0, abs=1e-4)


def test_constrained_equality() -> None:
    # min x^2 + y^2  s.t.  x + y = 1  =>  (0.5, 0.5).
    res = minimize(
        lambda v, _: v[0] ** 2 + v[1] ** 2,
        jnp.array([2.0, -1.0]),
        eq_constraints=lambda v, _: jnp.array([v[0] + v[1] - 1.0]),
    )
    assert bool(res.converged)
    assert jnp.allclose(res.x, jnp.array([0.5, 0.5]), atol=1e-4)
    assert float(res.constraint_violation) < 1e-5


def test_constrained_inequality() -> None:
    # min (x-2)^2  s.t.  x <= 1  =>  x* = 1.
    res = minimize(
        lambda x, _: (x[0] - 2.0) ** 2,
        jnp.array([0.0]),
        ineq_constraints=lambda x, _: jnp.array([x[0] - 1.0]),
    )
    assert float(res.x[0]) == pytest.approx(1.0, abs=1e-3)


def test_least_squares_line_fit() -> None:
    # Fit y = m x + b to exact data; recover (m, b).
    xs = jnp.array([0.0, 1.0, 2.0, 3.0])
    ys = 2.0 * xs - 1.0

    def resid(p: jax.Array, _: object) -> jax.Array:
        return p[0] * xs + p[1] - ys

    res = least_squares(resid, jnp.array([0.0, 0.0]))
    assert jnp.allclose(res.x, jnp.array([2.0, -1.0]), atol=1e-5)
    assert float(res.fun) < 1e-10


def test_argmin_unconstrained_gradient_closed_form() -> None:
    # x*(theta) = argmin (x - theta)^2 = theta  =>  d x*/d theta = 1.
    def solve(theta: jax.Array) -> jax.Array:
        return argmin(lambda x, th: jnp.sum((x - th) ** 2), jnp.zeros(2), theta)

    theta = jnp.array([3.0, -1.0])
    assert jnp.allclose(solve(theta), theta, atol=1e-5)
    jac = jax.jacobian(solve)(theta)
    assert jnp.allclose(jac, jnp.eye(2), atol=1e-4)


def test_argmin_parametric_quadratic_gradient_matches_fd() -> None:
    # min 0.5 x^T A x - (theta b)^T x  =>  x* = theta A^{-1} b, linear in theta.
    a_mat = jnp.array([[3.0, 1.0], [1.0, 2.0]])
    b = jnp.array([1.0, -1.0])

    def total(theta: float) -> jax.Array:
        x = argmin(
            lambda x, th: 0.5 * x @ a_mat @ x - th * (b @ x),
            jnp.zeros(2),
            theta,
        )
        return jnp.sum(x)

    g = float(jax.grad(total)(2.0))
    fd = float((total(2.0 + 1e-3) - total(2.0 - 1e-3)) / 2e-3)
    assert g == pytest.approx(fd, rel=1e-4)


def test_argmin_equality_constrained_gradient() -> None:
    # min x^2 + y^2 s.t. x + y = theta  =>  x*=y*=theta/2, sum = theta.
    def total(theta: jax.Array) -> jax.Array:
        v = argmin(
            lambda v, _: v[0] ** 2 + v[1] ** 2,
            jnp.array([0.0, 0.0]),
            theta,
            eq_constraints=lambda v, th: jnp.array([v[0] + v[1] - th]),
        )
        return jnp.sum(v)

    assert float(jax.grad(total)(1.0)) == pytest.approx(1.0, abs=1e-3)


def test_argmin_bound_active_set_switches_sensitivity() -> None:
    # min (x - theta)^2 s.t. x <= 1.
    #   theta < 1: x* = theta (free)   => dx*/dtheta = 1
    #   theta > 1: x* = 1     (active) => dx*/dtheta = 0
    def solve(theta: jax.Array) -> jax.Array:
        return argmin(
            lambda x, th: (x[0] - th) ** 2,
            jnp.array([0.0]),
            theta,
            bounds=(jnp.array([-10.0]), jnp.array([1.0])),
        )[0]

    assert float(jax.grad(solve)(0.5)) == pytest.approx(1.0, abs=1e-3)
    assert float(jax.grad(solve)(2.0)) == pytest.approx(0.0, abs=1e-3)


def test_argmin_is_jittable() -> None:
    f = jax.jit(lambda theta: argmin(lambda x, th: jnp.sum((x - th) ** 2), jnp.zeros(2), theta))
    assert jnp.allclose(f(jnp.array([1.0, 2.0])), jnp.array([1.0, 2.0]), atol=1e-5)


# --------------------------------------------------------------------------- #
# Hard problems
# --------------------------------------------------------------------------- #
def _hs71(x: jax.Array, _: object) -> jax.Array:
    return x[0] * x[3] * (x[0] + x[1] + x[2]) + x[2]


def _heat_exchangers(x: jax.Array, _: object) -> jax.Array:
    """Constraints of Hock-Schittkowski problem 106, unscaled as published."""
    return jnp.array(
        [
            0.0025 * (x[3] + x[5]) - 1.0,
            0.0025 * (x[4] + x[6] - x[3]) - 1.0,
            0.01 * (x[7] - x[4]) - 1.0,
            -x[0] * x[5] + 833.33252 * x[3] + 100.0 * x[0] - 83333.333,
            -x[1] * x[6] + 1250.0 * x[4] + x[1] * x[3] - 1250.0 * x[3],
            -x[2] * x[7] + 1250000.0 + x[2] * x[4] - 2500.0 * x[4],
        ]
    )


@pytest.mark.parametrize("method", ["bfgs", "newton"])
def test_published_constrained_problems(method: str) -> None:
    # Hock and Schittkowski (1981), problem 71: bounds, an equality, and an inequality.
    res = minimize(
        _hs71,
        jnp.array([1.0, 5.0, 5.0, 1.0]),
        method=method,
        bounds=(1.0, 5.0),
        eq_constraints=lambda x, _: x @ x - 40.0,
        ineq_constraints=lambda x, _: 25.0 - jnp.prod(x),
    )
    res.check()
    assert float(res.fun) == pytest.approx(17.0140173, rel=1e-6)
    assert float(res.x[0]) == pytest.approx(1.0, abs=1e-9)
    assert float(res.multipliers.lower[0]) > 0.0
    assert jnp.allclose(res.multipliers.lower[1:], 0.0)

    # Problem 106, a heat-exchanger network whose terms span eight decades.
    res = minimize(
        lambda x, _: x[0] + x[1] + x[2],
        jnp.array([5000.0, 5000.0, 5000.0, 200.0, 350.0, 150.0, 225.0, 425.0]),
        method=method,
        bounds=(
            jnp.array([100.0, 1000.0, 1000.0, 10.0, 10.0, 10.0, 10.0, 10.0]),
            jnp.array([1e4, 1e4, 1e4, 1e3, 1e3, 1e3, 1e3, 1e3]),
        ),
        ineq_constraints=_heat_exchangers,
    )
    res.check()
    assert float(res.fun) == pytest.approx(7049.248, rel=1e-5)


@pytest.mark.parametrize("size", [1e-6, 1.0, 1e9])
def test_result_does_not_depend_on_units(size: float) -> None:
    # The same problem with its objective, constraint, and one variable in other units.
    target = jnp.array([2.0, 3.0])

    def cost(x: jax.Array, _: object) -> jax.Array:
        return size * jnp.sum((x / jnp.array([size, 1.0]) - target) ** 2)

    res = minimize(
        cost,
        jnp.array([0.5 * size, 0.5]),
        ineq_constraints=lambda x, _: size * (x[0] / size + x[1] - 4.0),
    )
    res.check()
    assert jnp.allclose(res.x / jnp.array([size, 1.0]), jnp.array([1.5, 2.5]), rtol=1e-6)
    # Relaxing "size * (sum - 4) <= 0" by e raises the limit on the sum by e / size.
    assert float(res.multipliers.inequality[0]) == pytest.approx(1.0, rel=1e-4)


def test_small_objective_on_a_large_offset_is_resolved() -> None:
    res = minimize(
        lambda t, _: 1e9 + 1e3 * (t - 350.0) ** 2, jnp.asarray(300.0), bounds=(200.0, 500.0)
    )
    assert bool(res.converged)
    assert float(res.x) == pytest.approx(350.0, abs=1e-3)


def test_trial_points_where_the_objective_is_not_finite_are_rejected() -> None:
    res = minimize(lambda x, _: -jnp.sqrt(4.0 - x**2) - x, jnp.asarray(0.0))
    res.check()
    assert float(res.x) == pytest.approx(2.0**0.5, abs=1e-5)


def test_contradictory_constraints_are_reported_as_infeasible() -> None:
    res = minimize(
        lambda x, _: x @ x,
        jnp.ones(2),
        ineq_constraints=lambda x, _: jnp.array([x[0] + x[1] + 1.0, 1.0 - x[0] - x[1]]),
    )
    assert int(res.report.status) == SolveStatus.INFEASIBLE
    with pytest.raises(ConvergenceError, match="infeasible"):
        res.check()
    crossed = minimize(lambda x, _: x**2, jnp.asarray(1.0), bounds=(2.0, 1.0))
    assert int(crossed.report.status) == SolveStatus.INVALID_INPUT


def test_objective_that_starts_out_nonfinite_is_reported() -> None:
    res = minimize(lambda x, _: jnp.log(x), jnp.asarray(-1.0))
    assert int(res.report.status) == SolveStatus.NONFINITE


def test_result_and_multipliers_differentiate_through_theta_captures_and_bounds() -> None:
    # min (x - a)^2 + (y - b)^2 s.t. x + y <= c, y >= d: with both active, y = d and
    # x = c - d, and the shadow price of the inequality is 2 (a - c + d).
    def solve(p: jax.Array) -> jax.Array:
        res = minimize(
            lambda v, a: (v[0] - a) ** 2 + (v[1] - p[1]) ** 2,
            jnp.array([0.0, 2.0]),
            p[0],
            ineq_constraints=lambda v, _: v[0] + v[1] - p[2],
            bounds=(jnp.array([-10.0, 0.0]).at[1].set(p[3]), None),
        )
        return jnp.concatenate([res.x, res.multipliers.inequality, res.fun[None]])

    p = jnp.array([3.0, 0.0, 2.0, 1.0])
    # The rows are x, y, the shadow price, and the objective.
    exact = jnp.array(
        [[0.0, 0, 1, -1], [0.0, 0, 0, 1], [2.0, 0, -2, 2], [4.0, -2, -4, 6]], dtype=float
    )
    assert jnp.allclose(solve(p), jnp.array([1.0, 1.0, 4.0, 5.0]), atol=1e-6)
    assert jnp.allclose(jax.jacfwd(solve)(p), exact, atol=1e-5)
    assert jnp.allclose(jax.jacrev(solve)(p), exact, atol=1e-5)
    assert jnp.allclose(jax.jit(jax.jacrev(solve))(p), exact, atol=1e-5)


def test_uncompiled_functions_give_the_same_result() -> None:
    def cost(x: jax.Array, a: float) -> jax.Array:
        return jnp.sum((x - a) ** 2) + jnp.sum(x**4)

    compiled = minimize(cost, jnp.zeros(2), 2.0)
    direct = minimize(cost, jnp.zeros(2), 2.0, jit=False)
    assert jnp.allclose(compiled.x, direct.x, rtol=1e-12)
    assert int(compiled.n_iter) == int(direct.n_iter)


def test_unknown_options_are_rejected() -> None:
    with pytest.raises(ValueError, match="bfgs"):
        minimize(lambda x, _: x**2, jnp.asarray(1.0), method="spg")
    with pytest.raises(ValueError, match="tol"):
        minimize(lambda x, _: x**2, jnp.asarray(1.0), tol=0.0)


# --------------------------------------------------------------------------- #
# Least squares
# --------------------------------------------------------------------------- #
def test_least_squares_fits_an_arrhenius_law_in_its_natural_units() -> None:
    # The prefactor and the activation temperature differ by six decades.
    t = jnp.linspace(300.0, 400.0, 11)
    rate = 1e9 * jnp.exp(-7000.0 / t)

    def fit(rate: jax.Array) -> jax.Array:
        res = least_squares(
            lambda k, r: k["a"] * jnp.exp(-k["e"] / t) / r - 1.0, {"a": 1e8, "e": 6000.0}, rate
        )
        res.check()
        return jnp.stack([res.x["a"], res.x["e"]])

    assert jnp.allclose(fit(rate), jnp.array([1e9, 7000.0]), rtol=1e-6)
    # Doubling every rate doubles the prefactor and leaves the activation energy.
    slope = jax.jvp(fit, (rate,), (rate,))[1]
    assert float(slope[0]) == pytest.approx(1e9, rel=1e-6)
    assert float(slope[1]) == pytest.approx(0.0, abs=1e-3)


def test_least_squares_respects_bounds() -> None:
    # The free optimum is (3, 1). With x <= 2 it moves along the coupled residual.
    def residual(x: jax.Array, _: object) -> jax.Array:
        return jnp.array([x[0] - 3.0, x[0] + x[1] - 4.0, 0.5 * (x[1] - 1.0)])

    res = least_squares(residual, jnp.array([0.0, 0.0]), bounds=(None, jnp.array([2.0, 10.0])))
    res.check()
    # d/dy of (y - 2)^2 + 0.25 (y - 1)^2 is zero at y = 1.8.
    assert jnp.allclose(res.x, jnp.array([2.0, 1.8]), atol=1e-6)
    assert float(res.multipliers.upper[0]) == pytest.approx(1.2, abs=1e-6)


def test_least_squares_reports_a_fit_that_did_not_finish() -> None:
    res = least_squares(lambda x, _: jnp.exp(x) - 5.0, jnp.array([0.0]), max_iter=1)
    assert int(res.report.status) == SolveStatus.MAX_ITERATIONS
    with pytest.raises(ConvergenceError):
        res.check()


def test_a_kink_ends_the_search_soon() -> None:
    # The slope jumps from -1 to 3 at the optimum, so no gradient ever settles at zero.
    def f(x: jax.Array, _: object) -> jax.Array:
        return jnp.sum(jnp.abs(x - 1.7) + 2.0 * jnp.maximum(x - 1.7, 0.0)) + 0.1 * x[0] ** 2

    res = minimize(f, jnp.array([0.3]))
    assert float(res.x[0]) == pytest.approx(1.7, abs=1e-5)
    assert int(res.n_iter) < 40


def test_a_rejected_step_costs_no_gradient() -> None:
    calls = {"value": 0, "slope": 0}

    def valley(x: jax.Array) -> jax.Array:
        return 100.0 * (x[1] - x[0] ** 2) ** 2 + (1.0 - x[0]) ** 2

    @jax.custom_jvp
    def counted(x: jax.Array) -> jax.Array:
        calls["value"] += 1
        return valley(x)

    @counted.defjvp
    def _(primals: tuple, tangents: tuple) -> tuple[jax.Array, jax.Array]:
        calls["slope"] += 1
        return counted(*primals), jax.jvp(valley, primals, tangents)[1]

    res = minimize(lambda x, _: counted(x), jnp.array([-1.2, 1.0]), jit=False)
    assert bool(res.converged)
    # Every slope counts one value as well, and the result counts another.
    assert calls["value"] > calls["slope"] + 1


def test_bounds_that_hold_a_decision_are_reported() -> None:
    target = {"a": -1.0, "b": 0.5, "c": 4.0}

    def f(x: dict, _: object) -> jax.Array:
        return sum((x[k] - target[k]) ** 2 for k in target)

    start = dict.fromkeys(target, 0.6)
    for solve in (
        lambda bounds: minimize(f, start, bounds=bounds),
        lambda bounds: jax.jit(lambda: minimize(f, start, bounds=bounds))(),
        lambda bounds: least_squares(
            lambda x, _: jnp.stack([x[k] - target[k] for k in target]), start, bounds=bounds
        ),
    ):
        sides = solve((0.0, 1.0)).at_bound
        assert {k: float(v) for k, v in sides.items()} == {"a": -1.0, "b": 0.0, "c": 1.0}
        assert not any(float(v) for v in solve(None).at_bound.values())


def test_an_objective_with_only_a_reverse_mode() -> None:
    def f(rate: jax.Array, _: object) -> jax.Array:
        path = integrate(lambda t, y, k: -k * y, jnp.asarray(1.0), 0.0, 1.0, rate[0])
        return (path.y - 0.5) ** 2

    res = minimize(f, jnp.array([0.3]))
    assert float(res.x[0]) == pytest.approx(float(jnp.log(2.0)), abs=1e-4)


def test_an_integer_in_the_first_estimate_can_change() -> None:
    start = {"t": 300, "f": 3.0}
    best = minimize(lambda x, _: (x["t"] - 350.5) ** 2 + (x["f"] - 1.5) ** 2, start)
    assert float(best.x["t"]) == pytest.approx(350.5)
    fit = least_squares(lambda x, _: jnp.stack([x["t"] - 350.5, x["f"] - 1.5]), start)
    assert float(fit.x["t"]) == pytest.approx(350.5)


def test_argmin_has_the_signs_of_minimize() -> None:
    x = argmin(lambda x, _: x**2, 3.0, ineq_constraints=lambda x, _: 1.0 - x)
    assert float(x) == pytest.approx(1.0)


def test_a_start_that_is_not_finite_is_named():
    result = minimize(lambda x, _: jnp.sum(jnp.log(x) ** 2), jnp.array([-1.0]))
    with pytest.raises(ConvergenceError, match="isn't finite at the starting point"):
        result.check()


@pytest.mark.parametrize("method", ["bfgs", "newton"])
@pytest.mark.parametrize("start", [(0.0, 0.0), (1e5, 0.0), (1e5, 1.0)])
def test_variables_of_unknown_scale_are_all_optimized(method, start):
    # The curvature along y is 1e18 times that along q, so a model with one curvature for
    # both stops q where it starts, with a step that looks converged.
    def cost(x, theta):
        q, y = x["q"] / 1e6 - 3.0, x["y"] / 1e-3 - 2.0
        return q**2 + y**2 + q * y

    x0 = {"q": jnp.asarray(start[0]), "y": jnp.asarray(start[1])}
    result = minimize(cost, x0, method=method)
    assert bool(result.report.converged)
    assert float(result.x["q"]) == pytest.approx(3e6, rel=1e-3)
    assert float(result.x["y"]) == pytest.approx(2e-3, rel=1e-3)


@pytest.mark.parametrize("constrained", [False, True])
def test_badly_scaled_problems_never_converge_falsely(constrained):
    rng = np.random.default_rng(3)

    def cost(x, theta):
        hessian, center, size, _, _ = theta
        z = x / size - center
        return 0.5 * z @ hessian @ z + 0.1 * jnp.sum(z**4)

    def balance(x, theta):
        _, _, size, row, total = theta
        return jnp.atleast_1d(row @ (x / size) - total)

    kwargs = {"eq_constraints": balance} if constrained else {}
    rough = jax.jit(lambda x, theta: minimize(cost, x, theta, **kwargs))
    exact = jax.jit(lambda x, theta: minimize(cost, x, theta, method="newton", **kwargs))
    converged = 0
    for _ in range(40):
        root = rng.normal(size=(4, 4))
        center, size = 2.0 * rng.normal(size=4), 10.0 ** rng.uniform(-6.0, 6.0, 4)
        row = rng.normal(size=4)
        theta = (root @ root.T + 0.3 * np.eye(4), center, size, row, row @ center + rng.normal())
        far = size * rng.normal(size=4) * 10.0 ** rng.uniform(-1.0, 2.0, 4)
        x0 = jnp.asarray(np.where(rng.random(4) < 0.6, 0.0, far))
        first, second = rough(x0, theta), exact(x0, theta)
        assert bool(second.report.converged)
        if bool(first.report.converged):
            converged += 1
            assert float(first.fun) == pytest.approx(float(second.fun), abs=1e-4)
    assert converged >= 36
