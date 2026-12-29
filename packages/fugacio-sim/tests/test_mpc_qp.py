"""The QP solver: full optimality conditions, scaling, failures, and derivatives."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from fugacio.sim.mpc import solve_qp, solve_qp_canonical
from fugacio.thermo.diagnostics import ConvergenceError, SolveStatus


def test_badly_scaled_box_problem_reaches_its_optimum() -> None:
    # Separable, so the optimum is known: the first variable runs to its bound.
    sol = solve_qp(jnp.diag(jnp.array([1e-3, 1e3])), jnp.array([-1.0, -1e3]), lb=0.0, ub=10.0)
    assert np.allclose(sol.x, [10.0, 1.0], rtol=1e-8)
    assert bool(sol.converged)
    assert np.allclose(sol.multipliers, [1.0 - 1e-2, 0.0], atol=1e-9)


@pytest.mark.parametrize("spread", [0, 6])
def test_random_problems_satisfy_the_kkt_conditions(spread: int) -> None:
    # Random convex problems with known feasible points, semidefinite Hessians, one-sided
    # rows, and variables and rows whose units span ``spread`` decades.
    rng = np.random.default_rng(spread)
    n, m, batch = 8, 20, 50
    problems = []
    for _ in range(batch):
        root = rng.normal(size=(n, rng.integers(1, n + 1)))
        units = 10 ** rng.uniform(-spread / 2, spread / 2, n)
        rows = 10 ** rng.uniform(-spread / 2, spread / 2, m)
        p = units[:, None] * (root @ root.T) * units
        a = rows[:, None] * rng.normal(size=(m, n)) * units
        value = a @ (rng.normal(size=n) / units)
        kind = rng.integers(0, 4, m)
        low = np.where(kind == 0, -np.inf, value - rows * rng.exponential(size=m))
        up = np.where(kind == 1, np.inf, value + rows * rng.exponential(size=m))
        # A linear term with a dual-feasible point keeps the problem bounded.
        lam = rng.exponential(size=m) * (np.isfinite(up) * 1.0 - np.isfinite(low) * 1.0)
        q = -p @ (rng.normal(size=n) / units) - a.T @ (lam / rows)
        problems.append((p, q, a, low, up))
    p, q, a, low, up = (np.stack(v) for v in zip(*problems, strict=True))
    sol = jax.jit(jax.vmap(solve_qp_canonical))(p, q, a, low, up)
    assert bool(jnp.all(sol.converged))

    x, lam = np.asarray(sol.x), np.asarray(sol.multipliers)
    con = np.einsum("bij,bj->bi", a, x)
    assert np.all((con >= low - 1e-6 * (1 + abs(con))) & (con <= up + 1e-6 * (1 + abs(con))))
    # Each multiplier may only push toward the side that holds it, and only when active.
    gap = np.where(lam > 0, up - con, con - low)
    scale = np.abs(lam) * (1 + np.abs(con))
    held = lam != 0
    assert np.all((np.abs(lam)[held] * gap[held]) <= 1e-5 * (1 + scale[held]))
    parts = np.stack([np.einsum("bij,bj->bi", p, x), q, np.einsum("bij,bi->bj", a, lam)])
    assert np.all(np.abs(parts.sum(0)) <= 1e-6 * (1e-3 + np.abs(parts).max((0, 2))[:, None]))


def test_rejected_and_infeasible_problems_say_so() -> None:
    eye, zero = jnp.eye(2), jnp.zeros(2)
    apart = solve_qp(eye, zero, g_ineq=jnp.array([[1.0, 1.0], [-1.0, -1.0]]), h_ineq=[1.0, -2.0])
    assert int(apart.report.status) == SolveStatus.INFEASIBLE
    crossed = solve_qp(eye, zero, lb=1.0, ub=0.0)
    assert int(crossed.report.status) == SolveStatus.INFEASIBLE
    concave = solve_qp(jnp.diag(jnp.array([1.0, -1.0])), zero, lb=-1.0, ub=1.0)
    assert int(concave.report.status) == SolveStatus.INVALID_INPUT
    unbounded = solve_qp(jnp.zeros((2, 2)), jnp.ones(2), ub=1.0)
    broken = solve_qp(eye, jnp.array([jnp.nan, 0.0]), ub=1.0)
    for sol in (apart, crossed, concave, unbounded, broken):
        assert not bool(sol.converged)
        with pytest.raises(ConvergenceError, match="quadratic program failed"):
            sol.check()
    slope = jax.grad(lambda ub: solve_qp(eye, zero, lb=1.0, ub=ub).x[0])(0.0)
    assert bool(jnp.isnan(slope))


def test_dependent_constraints_are_solved() -> None:
    twice = jnp.array([[1.0, 1.0], [2.0, 2.0]])
    equal = solve_qp(jnp.eye(2), jnp.zeros(2), a_eq=twice, b_eq=jnp.array([1.0, 2.0]))
    assert bool(equal.converged)
    assert np.allclose(equal.x, 0.5)

    def best(limit: jax.Array) -> jax.Array:
        rhs = limit * jnp.array([1.0, 2.0])
        return solve_qp(jnp.eye(2), -5.0 * jnp.ones(2), g_ineq=twice, h_ineq=rhs).x

    assert np.allclose(best(jnp.asarray(1.0)), 0.5)
    assert np.allclose(jax.jacobian(best)(1.0), 0.5)


def test_only_the_symmetric_part_of_p_matters() -> None:
    p = jnp.array([[2.0, 1.0], [0.0, 1.0]])
    q = jnp.array([-1.0, -1.0])
    assert np.allclose(solve_qp(p, q).x, solve_qp(0.5 * (p + p.T), q).x)


def test_derivatives_agree_in_both_modes_and_to_second_order() -> None:
    p = jnp.array([[2.0, 0.5], [0.5, 1.0]])
    g = jnp.array([[1.0, 1.0]])

    def best(th: jax.Array) -> jax.Array:
        return solve_qp(th[0] * p, th[1:3], g_ineq=g * th[3], h_ineq=th[4:5], lb=th[5], ub=2.0).x

    th = jnp.array([1.0, -1.0, -1.0, 1.0, 0.5, 0.2])
    step = 1e-5 * jnp.eye(6)
    slope = jnp.stack([(best(th + h) - best(th - h)) / 2e-5 for h in step], axis=1)
    assert np.allclose(jax.jacrev(best)(th), slope, atol=1e-7)
    assert np.allclose(jax.jacfwd(best)(th), slope, atol=1e-7)

    grad = jax.jit(jax.grad(lambda v: jnp.sum(best(v) ** 2)))
    curvature = jnp.stack([(grad(th + h) - grad(th - h)) / 2e-5 for h in step], axis=1)
    assert np.allclose(jax.hessian(lambda v: jnp.sum(best(v) ** 2))(th), curvature, atol=1e-6)


def test_malformed_problems_raise() -> None:
    eye, zero = jnp.eye(2), jnp.zeros(2)
    with pytest.raises(ValueError, match="square"):
        solve_qp(jnp.ones((2, 3)), zero)
    with pytest.raises(ValueError, match="together"):
        solve_qp(eye, zero, g_ineq=eye)
    with pytest.raises(ValueError, match="columns"):
        solve_qp(eye, zero, a_eq=jnp.ones((1, 3)), b_eq=1.0)
    with pytest.raises(ValueError, match="lb must be"):
        solve_qp(eye, zero, lb=jnp.zeros(3))
