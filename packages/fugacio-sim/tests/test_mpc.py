"""Advanced process control: Riccati/LQR, the QP, MPC, estimators, and tuning.

These are *self-contained* correctness tests (no external reference): the Riccati
solvers are checked by driving their own residual to zero and by the closed-loop
spectral radius / eigenvalue placement they imply; the QP against closed-form
minimizers and a finite-difference gradient; linear MPC by its exact equivalence
to the LQR (unconstrained) and by offset-free tracking and honoured constraints in
closed loop; the estimators by error reduction and the Kalman/MHE equivalence on a
linear-Gaussian model; and nonlinear MPC by regulating a pendulum. Differential
tests against SciPy's Riccati solvers live in ``test_mpc_oracles.py``.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from fugacio.sim.control.linearize import StateSpace
from fugacio.sim.mpc import (
    ClosedLoop,
    ExtendedKalmanFilter,
    GaussianState,
    KalmanFilter,
    UnscentedKalmanFilter,
    c2d,
    care,
    closed_loop_cost,
    constant_setpoint,
    dare,
    discretize,
    dlqr,
    kalman_gain,
    linear_feedback,
    linear_mpc,
    lqr,
    moving_horizon_estimate,
    nonlinear_feedback,
    nonlinear_mpc,
    quadratic_tracking,
    riccati_residual_continuous,
    riccati_residual_discrete,
    simulate_closed_loop,
    solve_qp,
    tune_mpc,
)
from fugacio.thermo.diagnostics import ConvergenceError


def _scalar(v: jnp.ndarray) -> float:
    return float(jnp.ravel(v)[0])


# --------------------------------------------------------------------------- #
# Riccati equations, LQR, Kalman gain
# --------------------------------------------------------------------------- #
def test_dare_residual_is_zero() -> None:
    a = jnp.array([[1.0, 0.1], [0.0, 1.0]])
    b = jnp.array([[0.0], [0.1]])
    q = jnp.diag(jnp.array([2.0, 1.0]))
    r = jnp.array([[0.5]])
    x = dare(a, b, q, r)
    res = riccati_residual_discrete(a, b, q, r, x)
    assert float(jnp.max(jnp.abs(res))) < 1e-8
    assert float(jnp.max(jnp.abs(x - x.T))) < 1e-10  # symmetric


def test_dlqr_stabilizes_closed_loop() -> None:
    a = jnp.array([[1.0, 0.1], [0.0, 1.0]])
    b = jnp.array([[0.0], [0.1]])
    k, _ = dlqr(a, b, jnp.eye(2), jnp.array([[1.0]]))
    eig = jnp.linalg.eigvals(a - b @ k)
    assert float(jnp.max(jnp.abs(eig))) < 1.0  # inside the unit disk


def test_care_residual_is_zero_and_continuous_lqr_stable() -> None:
    a = jnp.array([[0.0, 1.0], [-1.0, -0.5]])
    b = jnp.array([[0.0], [1.0]])
    q = jnp.diag(jnp.array([3.0, 1.0]))
    r = jnp.array([[0.7]])
    x = care(a, b, q, r)
    res = riccati_residual_continuous(a, b, q, r, x)
    assert float(jnp.max(jnp.abs(res))) < 1e-7
    k, _ = lqr(a, b, q, r)
    eig = jnp.linalg.eigvals(a - b @ k)
    assert float(jnp.max(jnp.real(eig))) < 0.0  # left half plane


def test_kalman_gain_solves_filter_riccati() -> None:
    a = jnp.array([[1.0, 0.1], [0.0, 0.95]])
    c = jnp.array([[1.0, 0.0]])
    qn = jnp.diag(jnp.array([1e-2, 1e-2]))
    rn = jnp.array([[0.1]])
    gain, p = kalman_gain(a, c, qn, rn)
    # P solves the *dual* DARE (A^T, C^T); reuse the discrete residual on the dual.
    res = riccati_residual_discrete(a.T, c.T, qn, rn, p)
    assert float(jnp.max(jnp.abs(res))) < 1e-8
    assert gain.shape == (2, 1)


def test_riccati_is_differentiable() -> None:
    a = jnp.array([[1.0, 0.1], [0.0, 1.0]])
    b = jnp.array([[0.0], [0.1]])

    def cost(qscale: jnp.ndarray) -> jnp.ndarray:
        x = dare(a, b, qscale * jnp.eye(2), jnp.array([[1.0]]))
        return jnp.trace(x)

    g = jax.grad(cost)(jnp.array(2.0))
    assert bool(jnp.isfinite(g)) and float(g) > 0.0  # more state penalty -> larger cost-to-go


# --------------------------------------------------------------------------- #
# Quadratic program
# --------------------------------------------------------------------------- #
def test_qp_equality_constraint_closed_form() -> None:
    n = 4
    # min 0.5||x||^2 s.t. sum(x) = 1  ->  x = 1/n.
    sol = solve_qp(jnp.eye(n), jnp.zeros(n), a_eq=jnp.ones((1, n)), b_eq=jnp.array([1.0]))
    assert np.allclose(np.asarray(sol.x), 1.0 / n, atol=1e-6)
    assert bool(sol.converged)


def test_qp_box_clips_unconstrained_minimizer() -> None:
    # min 0.5 x^2 - 3 x on [-1, 1]  ->  x = 1 (clipped from 3).
    sol = solve_qp(jnp.array([[1.0]]), jnp.array([-3.0]), lb=-1.0, ub=1.0)
    assert _scalar(sol.x) == pytest.approx(1.0, abs=1e-6)


def test_qp_inequality_kkt() -> None:
    # min 0.5||x||^2 s.t. x >= 1 (as -x <= -1)  ->  x = 1.
    sol = solve_qp(jnp.eye(2), jnp.zeros(2), g_ineq=-jnp.eye(2), h_ineq=-jnp.ones(2))
    assert np.allclose(np.asarray(sol.x), 1.0, atol=1e-6)
    assert float(sol.primal_residual) < 1e-6


def test_qp_gradient_matches_finite_difference() -> None:
    p = jnp.array([[2.0, 0.5], [0.5, 1.0]])
    g_ineq = jnp.array([[1.0, 1.0]])
    h_ineq = jnp.array([0.5])

    def x0_of_q(q: jnp.ndarray) -> jnp.ndarray:
        return solve_qp(p, q, g_ineq=g_ineq, h_ineq=h_ineq, lb=-2.0, ub=2.0).x[0]

    q = jnp.array([-1.0, -1.0])
    grad = jax.grad(x0_of_q)(q)
    eps = 1e-6
    fd = np.array(
        [
            (_scalar(x0_of_q(q.at[i].add(eps))) - _scalar(x0_of_q(q.at[i].add(-eps)))) / (2 * eps)
            for i in range(2)
        ]
    )
    assert np.allclose(np.asarray(grad), fd, atol=1e-4)


def test_qp_extreme_objective_stays_feasible() -> None:
    # Regression: a degenerate active set must not let the polish blow past the box.
    n = 6
    p = jnp.eye(n)
    q = jnp.full((n,), -1e3)  # unconstrained minimizer far outside the box
    # Rate-style coupling: consecutive entries differ by at most 0.4.
    rows = [(jnp.eye(n) - jnp.eye(n, k=-1)), -(jnp.eye(n) - jnp.eye(n, k=-1))]
    g_ineq = jnp.concatenate(rows, axis=0)
    h_ineq = jnp.full((2 * n,), 0.4)
    sol = solve_qp(p, q, g_ineq=g_ineq, h_ineq=h_ineq, lb=-1.0, ub=1.0)
    assert float(jnp.max(jnp.abs(sol.x))) <= 1.0 + 1e-4  # box respected
    assert float(sol.primal_residual) < 1e-3  # rate respected


# --------------------------------------------------------------------------- #
# Linear MPC
# --------------------------------------------------------------------------- #
def test_c2d_scalar_zoh() -> None:
    a, b, dt = -0.5, 2.0, 0.3
    ss = StateSpace(
        a=jnp.array([[a]]), b=jnp.array([[b]]), c=jnp.array([[1.0]]), d=jnp.zeros((1, 1))
    )
    dss = c2d(ss, dt)
    assert _scalar(dss.a) == pytest.approx(np.exp(a * dt), abs=1e-9)
    assert _scalar(dss.b) == pytest.approx((np.exp(a * dt) - 1.0) / a * b, abs=1e-9)


def test_unconstrained_mpc_reproduces_lqr() -> None:
    a = jnp.array([[1.0, 0.1], [0.0, 1.0]])
    b = jnp.array([[0.0], [0.1]])
    c = jnp.eye(2)
    k, _ = dlqr(a, b, jnp.diag(jnp.array([5.0, 1.0])), jnp.array([[0.5]]))
    mpc = linear_mpc(
        StateSpace(a=a, b=b, c=c, d=jnp.zeros((2, 1))),
        q=jnp.array([5.0, 1.0]),
        r=0.5,
        horizon=50,
        terminal="lqr",
        disturbance="none",
    )
    for x in (jnp.array([1.0, -0.5]), jnp.array([-0.3, 0.8])):
        u = mpc.solve(x, jnp.zeros(2), jnp.zeros(1)).u
        assert _scalar(u) == pytest.approx(_scalar(-(k @ x)), abs=1e-3)


def test_mpc_offset_free_under_disturbance() -> None:
    a = jnp.array([[0.9, 0.1], [0.0, 0.85]])
    b = jnp.array([[0.0], [0.5]])
    c = jnp.array([[1.0, 0.0]])
    mpc = linear_mpc(
        StateSpace(a=a, b=b, c=c, d=jnp.zeros((1, 1))),
        q=10.0,
        r=0.1,
        horizon=15,
        control_horizon=5,
        disturbance="output",
    )
    step = jax.jit(mpc.step)
    state = mpc.init_state(jnp.zeros(2))
    x = jnp.zeros(2)
    dist = 0.3  # constant unmeasured output disturbance
    r = jnp.array([1.0])
    y = c @ x + dist
    for _ in range(80):
        u, state = step(state, c @ x + dist, r)
        x = a @ x + b @ u
        y = c @ x + dist
    assert _scalar(y) == pytest.approx(1.0, abs=1e-3)  # zero steady-state offset


def test_mpc_respects_input_box_and_rate() -> None:
    a = jnp.array([[0.9, 0.1], [0.0, 0.85]])
    b = jnp.array([[0.0], [0.5]])
    c = jnp.array([[1.0, 0.0]])
    mpc = linear_mpc(
        StateSpace(a=a, b=b, c=c, d=jnp.zeros((1, 1))),
        q=10.0,
        r=0.1,
        horizon=20,
        control_horizon=8,
        u_min=-2.0,
        u_max=2.0,
        du_max=0.5,
    )
    step = jax.jit(mpc.step)
    state = mpc.init_state(jnp.zeros(2))
    x = jnp.zeros(2)
    us = []
    for _ in range(12):
        u, state = step(state, c @ x, jnp.array([100.0]))  # unreachable setpoint
        x = a @ x + b @ u
        us.append(_scalar(u))
    assert max(abs(v) for v in us) <= 2.0 + 1e-3  # box respected despite saturation
    rates = [abs(us[i] - (us[i - 1] if i else 0.0)) for i in range(len(us))]
    assert max(rates) <= 0.5 + 1e-3  # rate respected


def test_mpc_enforces_a_rate_limit_on_some_inputs_only() -> None:
    # One input is rate limited and the other isn't. The limit still holds (it
    # used to be dropped for every input unless all were finite).
    a = jnp.array([[0.9, 0.0], [0.0, 0.8]])
    b = jnp.eye(2) * 0.5
    c = jnp.eye(2)
    mpc = linear_mpc(
        StateSpace(a=a, b=b, c=c, d=jnp.zeros((2, 2))),
        q=10.0,
        r=0.1,
        horizon=15,
        control_horizon=6,
        u_min=-5.0,
        u_max=5.0,
        du_max=jnp.array([0.2, jnp.inf]),
    )
    step = jax.jit(mpc.step)
    state = mpc.init_state(jnp.zeros(2))
    x = jnp.zeros(2)
    previous = jnp.zeros(2)
    moves = []
    for _ in range(6):
        u, state = step(state, c @ x, jnp.array([5.0, 5.0]))
        x = a @ x + b @ u
        moves.append(jnp.abs(u - previous))
        previous = u
    moves = jnp.stack(moves)
    assert float(jnp.max(moves[:, 0])) <= 0.2 + 1e-3
    assert float(jnp.max(moves[:, 1])) > 0.2  # the unlimited input moves freely


def _double_integrator() -> StateSpace:
    dt = 0.1
    return StateSpace(
        a=jnp.array([[1.0, dt], [0.0, 1.0]]),
        b=jnp.array([[0.5 * dt**2], [dt]]),
        c=jnp.array([[1.0, 0.0]]),
        d=jnp.zeros((1, 1)),
    )


def test_mpc_is_offset_free_on_an_integrating_plant() -> None:
    plant = _double_integrator()
    mpc = linear_mpc(plant, q=10.0, r=0.1, horizon=20, u_min=-1.0, u_max=1.0, du_max=0.3)

    @jax.jit
    def final(load: jax.Array) -> jax.Array:
        controller, memory = linear_feedback(mpc, jnp.zeros(2))
        loop = simulate_closed_loop(
            lambda x, u: plant.a @ x + plant.b @ (u + load),
            controller,
            jnp.zeros(2),
            memory,
            constant_setpoint(1.0, 300),
            measure=lambda x: plant.c @ x,
        )
        return loop.outputs[-1, 0]

    for load in (0.0, 0.3):
        assert float(final(jnp.asarray(load))) == pytest.approx(1.0, abs=1e-6)


def test_a_level_with_two_valves_has_no_offset_under_a_load() -> None:
    """An integrator with more inputs than outputs can't have a disturbance on each input."""
    tank = StateSpace(jnp.eye(1), jnp.array([[0.5, -0.2]]), jnp.eye(1), jnp.zeros((1, 2)))
    mpc = linear_mpc(tank, q=1.0, r=0.01, horizon=10, u_min=-1.0, u_max=1.0)
    assert mpc.b_dist.shape == (1, 1)
    controller, start = linear_feedback(mpc, jnp.zeros(1))
    loop = simulate_closed_loop(
        lambda x, u: x + 0.9 * tank.b @ u - 0.1,  # a leak, and valves that pass less
        controller,
        jnp.zeros(1),
        start,
        constant_setpoint(2.0, 80),
    )
    assert float(loop.outputs[-1, 0]) == pytest.approx(2.0, abs=1e-6)
    assert float(jnp.max(jnp.abs(loop.inputs))) <= 1.0 + 1e-9


def test_mpc_rejects_a_disturbance_that_the_outputs_cannot_reveal() -> None:
    plant = _double_integrator()
    with pytest.raises(ValueError, match="disturbance='input'"):
        linear_mpc(plant, q=1.0, r=0.1, horizon=5, disturbance="output")
    hidden = plant._replace(c=jnp.array([[0.0, 1.0]]))  # the position is never measured
    with pytest.raises(ValueError, match="don't reveal every state"):
        linear_mpc(hidden, q=1.0, r=0.1, horizon=5, disturbance="none")

    @jax.jit
    def first_move(a: jax.Array) -> jax.Array:
        mpc = linear_mpc(plant._replace(a=a), q=1.0, r=0.1, horizon=5, disturbance="output")
        return mpc.step(mpc.init_state(0.0), jnp.zeros(1), jnp.ones(1))[0]

    assert bool(jnp.all(jnp.isnan(first_move(plant.a))))


def test_mpc_rejects_feedthrough() -> None:
    plant = _double_integrator()
    with pytest.raises(ValueError, match="feedthrough"):
        linear_mpc(plant._replace(d=jnp.ones((1, 1))), q=1.0, r=0.1, horizon=5)

    @jax.jit
    def converged(d: jax.Array) -> jax.Array:
        mpc = linear_mpc(plant._replace(d=d), q=1.0, r=0.1, horizon=5)
        return mpc.solve(jnp.zeros(2), 1.0, 0.0).converged

    assert bool(converged(jnp.zeros((1, 1))))
    assert not bool(converged(jnp.ones((1, 1))))


def test_mpc_reports_contradictory_limits() -> None:
    # The last input is 0, but the next one must be at least 1 and can move by only 0.3.
    mpc = linear_mpc(_double_integrator(), q=1.0, r=0.1, horizon=5, u_min=1.0, du_max=0.3)
    state = mpc.init_state(0.0)
    assert not bool(mpc.solve(jnp.zeros(2), 1.0, 0.0).converged)
    with pytest.raises(ConvergenceError, match="infeasible"):
        mpc.step(state, jnp.zeros(1), jnp.ones(1))
    u, _ = jax.jit(mpc.step)(state, jnp.zeros(1), jnp.ones(1))
    assert bool(jnp.isnan(u[0]))


def test_mpc_target_is_a_steady_state_when_outputs_outnumber_inputs() -> None:
    # Position 1 at speed 0.5 isn't a steady state, so the target gives up the speed.
    plant = _double_integrator()._replace(c=jnp.eye(2), d=jnp.zeros((2, 1)))
    mpc = linear_mpc(plant, q=1.0, r=0.1, horizon=5)
    x_ss, u_ss = mpc.target(jnp.array([1.0, 0.5]), jnp.zeros(mpc.n_dist))
    assert np.allclose(x_ss, [1.0, 0.0], atol=1e-9)
    assert np.allclose(u_ss, 0.0, atol=1e-9)


def test_mpc_softens_output_limits() -> None:
    plant = _double_integrator()
    mpc = linear_mpc(plant, q=10.0, r=0.1, horizon=20, u_min=-1.0, u_max=1.0, y_max=0.8)
    controller, memory = linear_feedback(mpc, jnp.zeros(2))
    loop = simulate_closed_loop(
        lambda x, u: plant.a @ x + plant.b @ u,
        controller,
        jnp.zeros(2),
        memory,
        constant_setpoint(1.0, 60),
        measure=lambda x: plant.c @ x,
    )
    assert float(jnp.max(loop.outputs)) <= 0.8 + 1e-6
    assert float(loop.outputs[-1, 0]) == pytest.approx(0.8, abs=1e-6)
    # A state that already breaks the limit still has a solution.
    assert bool(mpc.solve(jnp.array([2.0, 0.0]), 1.0, 0.0).converged)


def test_riccati_solvers_return_nan_without_a_stabilizing_solution() -> None:
    eye = jnp.eye(1)
    b = jnp.array([[0.0], [1.0]])
    assert bool(jnp.all(jnp.isnan(dare(jnp.diag(jnp.array([1.2, 0.5])), b, jnp.eye(2), eye))))
    assert bool(jnp.all(jnp.isnan(care(jnp.diag(jnp.array([1.0, -1.0])), b, jnp.eye(2), eye))))
    # An integrator that the cost can't see never settles.
    assert bool(jnp.isnan(dare(eye, eye, 0.0 * eye, eye)[0, 0]))
    assert bool(jnp.isnan(jax.grad(lambda a: dare(a * eye, 0.0 * eye, eye, eye)[0, 0])(1.1)))


# --------------------------------------------------------------------------- #
# State estimation
# --------------------------------------------------------------------------- #
def test_kalman_filter_reduces_error() -> None:
    a = jnp.array([[1.0, 0.1], [0.0, 0.95]])
    c = jnp.array([[1.0, 0.0]])
    kf = KalmanFilter(a=a, b=jnp.zeros((2, 1)), c=c, q=1e-3 * jnp.eye(2), r=jnp.array([[0.05]]))
    key = jax.random.PRNGKey(0)
    x = jnp.array([1.0, 0.5])
    state = GaussianState(mean=jnp.zeros(2), cov=jnp.eye(2))
    errs0, errs = [], []
    for _ in range(60):
        key, ks = jax.random.split(key)
        x = a @ x
        y = c @ x + 0.2 * jax.random.normal(ks, (1,))
        errs0.append(float(jnp.abs(state.mean[0] - x[0])))  # prior error before update
        state = kf.step(state, jnp.zeros(1), y)
        errs.append(float(jnp.abs(state.mean[0] - x[0])))
    # The filtered estimate tracks the true state to better than the noise level.
    assert float(np.mean(errs[20:])) < 0.1


def test_kalman_covariance_converges_to_steady_state() -> None:
    a = jnp.array([[1.0, 0.1], [0.0, 0.95]])
    c = jnp.array([[1.0, 0.0]])
    kf = KalmanFilter(a=a, b=jnp.zeros((2, 1)), c=c, q=1e-2 * jnp.eye(2), r=jnp.array([[0.1]]))
    state = GaussianState(mean=jnp.zeros(2), cov=jnp.eye(2))
    for _ in range(200):
        state = kf.step(state, jnp.zeros(1), jnp.zeros(1))
    # Posterior gain implied by the converged covariance equals the steady-state gain.
    p_prior = a @ state.cov @ a.T + 1e-2 * jnp.eye(2)
    s = c @ p_prior @ c.T + jnp.array([[0.1]])
    gain_converged = jnp.linalg.solve(s.T, (p_prior @ c.T).T).T
    assert np.allclose(np.asarray(gain_converged), np.asarray(kf.steady_state_gain()), atol=1e-5)


def _pendulum_data(seed: int) -> tuple:
    dt = 0.05

    def rhs(t: jnp.ndarray, x: jnp.ndarray, u: jnp.ndarray, th: None) -> jnp.ndarray:
        return jnp.array([x[1], -9.81 * jnp.sin(x[0]) - 0.2 * x[1]])

    trans = discretize(rhs, dt, method="rk4", substeps=2)

    def f(x, u):
        return trans(x, u, None)

    def h(x):
        return x[:1]  # measure the angle only

    key = jax.random.PRNGKey(seed)
    x = jnp.array([1.0, 0.0])
    xs, ys = [], []
    for _ in range(50):
        key, ks = jax.random.split(key)
        x = f(x, jnp.zeros(1))
        xs.append(x)
        ys.append(h(x) + 0.05 * jax.random.normal(ks, (1,)))
    return f, h, jnp.stack(xs), jnp.stack(ys)


def test_ekf_and_ukf_track_nonlinear_pendulum() -> None:
    f, h, xs, ys = _pendulum_data(1)
    q = 1e-4 * jnp.eye(2)
    r = jnp.array([[0.05**2]])
    state0 = GaussianState(mean=jnp.array([0.6, 0.0]), cov=0.5 * jnp.eye(2))
    us = jnp.zeros((ys.shape[0], 1))
    for filt in (
        ExtendedKalmanFilter(f=f, h=h, q=q, r=r),
        UnscentedKalmanFilter(f=f, h=h, q=q, r=r),
    ):
        traj = filt.filter(state0, us, ys)
        err = jnp.mean(jnp.abs(traj.mean[10:] - xs[10:]))
        assert float(err) < 0.15


def test_mhe_matches_kalman_on_linear_gaussian() -> None:
    a = jnp.array([[1.0, 0.1], [0.0, 0.9]])
    b = jnp.zeros((2, 1))
    c = jnp.array([[1.0, 0.0]])
    q = 1e-2 * jnp.eye(2)
    r = jnp.array([[0.1]])
    p0 = 0.5 * jnp.eye(2)

    def f(x, u):
        return a @ x

    def h(x):
        return c @ x

    key = jax.random.PRNGKey(7)
    x = jnp.array([0.8, -0.3])
    ys = []
    for _ in range(6):
        key, ks = jax.random.split(key)
        x = a @ x
        ys.append(c @ x + 0.1 * jax.random.normal(ks, (1,)))
    ys = jnp.stack(ys)
    us = jnp.zeros((ys.shape[0] - 1, 1))
    x_prior = jnp.array([0.7, -0.2])

    mhe = moving_horizon_estimate(f, h, us, ys, x_prior, q=q, r=r, p0=p0, max_iter=200)

    # Kalman equivalent: prior is the arrival belief; update at x0, then predict/update.
    kf = KalmanFilter(a=a, b=b, c=c, q=q, r=r)
    state = kf.update(GaussianState(mean=x_prior, cov=p0), ys[0])
    for k in range(1, ys.shape[0]):
        state = kf.step(state, us[k - 1], ys[k])
    assert np.allclose(np.asarray(mhe.x), np.asarray(state.mean), atol=1e-5)


def test_mhe_keeps_every_state_within_its_bounds() -> None:
    result = moving_horizon_estimate(
        lambda x, u: 0.5 * x + u,
        lambda x: x,
        jnp.zeros((3, 1)),
        jnp.array([[0.5], [-1.0], [-1.0], [-1.0]]),
        jnp.array([0.5]),
        q=1.0,
        r=0.01,
        p0=1.0,
        state_bounds=(0.0, 10.0),
    )
    # The later states are pinned at zero, so x0 solves a one-variable problem.
    x0 = (0.5 + 0.5 / 0.01) / (1.0 + 1.0 / 0.01 + 0.25)
    assert np.allclose(result.trajectory.ravel(), [x0, 0.0, 0.0, 0.0], atol=1e-9)
    assert np.allclose(result.noise.ravel(), [-0.5 * x0, 0.0, 0.0], atol=1e-9)
    assert bool(result.report.converged)


@pytest.mark.parametrize("bounds", [None, (jnp.array([-jnp.inf, -1.0]), jnp.inf)])
def test_mhe_gradients_match_finite_differences(bounds: tuple | None) -> None:
    f, _, _, ys = _pendulum_data(3)
    ys = ys[:8]

    @jax.jit
    def estimate(theta: jax.Array) -> jax.Array:
        # The measurements are an argument, and the sensor gain is closed over.
        return moving_horizon_estimate(
            f,
            lambda x: theta[0] * x[:1],
            jnp.zeros((7, 1)),
            ys + theta[1],
            jnp.array([1.0, 0.0]),
            q=1e-3 * theta[2],
            r=1e-2,
            p0=0.1,
            state_bounds=bounds,
        ).x

    theta = jnp.array([1.0, 0.0, 1.0])
    # The estimates are good to about 1e-9, which a smaller step would magnify.
    step = 1e-3 * jnp.eye(3)
    slope = jnp.stack([(estimate(theta + h) - estimate(theta - h)) / 2e-3 for h in step], axis=1)
    assert float(jnp.max(jnp.abs(slope))) > 0.01
    assert np.allclose(jax.jacrev(estimate)(theta), slope, atol=1e-6)


def test_mhe_reports_failure() -> None:
    window = (jnp.zeros((2, 1)), jnp.array([[1.0], [1.1], [0.9]]), jnp.array([1.0]))
    weights = {"q": 1.0, "r": 0.1, "p0": 1.0}

    def f(x: jax.Array, u: jax.Array) -> jax.Array:
        return jnp.sin(3.0 * x) + u

    with pytest.raises(ConvergenceError, match="moving-horizon"):
        moving_horizon_estimate(f, lambda x: x, *window, **weights, max_iter=1)
    run = jax.jit(
        lambda ys: moving_horizon_estimate(
            f, lambda x: x, window[0], ys, window[2], **weights, max_iter=1
        )
    )
    failed = run(window[1])
    assert not bool(failed.report.converged)
    assert bool(jnp.all(jnp.isnan(failed.x)))
    with pytest.raises(ValueError, match="us must have shape"):
        moving_horizon_estimate(f, lambda x: x, window[0], window[1].ravel(), window[2], **weights)


def test_ukf_does_not_depend_on_the_units_of_the_state() -> None:
    # A concentration near 1e-9 mol/m^3. For a linear model, the UKF is the Kalman filter.
    a, c = jnp.array([[0.9]]), jnp.eye(1)
    noise = {"q": 1e-20, "r": 1e-18}
    start = GaussianState(mean=jnp.array([1e-9]), cov=jnp.array([[1e-18]]))
    exact = KalmanFilter(a=a, b=jnp.zeros((1, 1)), c=c, **noise).step(start, 0.0, 2e-9)
    got = UnscentedKalmanFilter(f=lambda x, u: a @ x, h=lambda x: x, **noise).step(start, 0.0, 2e-9)
    assert np.allclose(got.mean, exact.mean, rtol=1e-6, atol=0.0)
    assert np.allclose(got.cov, exact.cov, rtol=1e-6, atol=0.0)
    # A state that's known exactly stays known.
    known = GaussianState(mean=jnp.ones(1), cov=jnp.zeros((1, 1)))
    still = UnscentedKalmanFilter(f=lambda x, u: x, h=lambda x: x, q=0.0, r=1.0)
    assert float(still.step(known, 0.0, 5.0).mean[0]) == pytest.approx(1.0)


def test_scalar_weights_scale_the_identity() -> None:
    a = jnp.array([[1.0, 0.1], [0.0, 0.9]])
    b = jnp.array([[0.0], [1.0]])
    assert np.allclose(dare(a, b, 2.0, 0.5), dare(a, b, 2.0 * jnp.eye(2), 0.5 * jnp.eye(1)))
    assert np.allclose(care(a, b, 2.0, 0.5), care(a, b, 2.0 * jnp.eye(2), 0.5 * jnp.eye(1)))
    gain, _ = kalman_gain(a, jnp.eye(2), 0.1, 0.2)
    assert np.allclose(gain, kalman_gain(a, jnp.eye(2), 0.1 * jnp.eye(2), 0.2 * jnp.eye(2))[0])
    with pytest.raises(ValueError, match=r"q must have shape \(2, 2\)"):
        dlqr(a, b, jnp.eye(3), 1.0)


# --------------------------------------------------------------------------- #
# Nonlinear MPC
# --------------------------------------------------------------------------- #
def test_nmpc_tracks_scalar_nonlinear_system() -> None:
    def rhs(t, x, u, th):
        return jnp.array([-(x[0] ** 3) + u[0]])

    trans = discretize(rhs, 0.2, method="rk4", substeps=4)
    stage, term = quadratic_tracking(q=20.0, r=0.01)
    mpc = nonlinear_mpc(
        trans, stage_cost=stage, terminal_cost=term, horizon=8, n_input=1, u_min=-5.0, u_max=5.0
    )
    step = jax.jit(lambda x, u, w, th: mpc.step(x, u, w, th))
    x, u, warm = jnp.array([0.0]), jnp.zeros(1), jnp.zeros((8, 1))
    theta = {"r": jnp.array([1.0])}
    for _ in range(30):
        u, warm = step(x, u, warm, theta)
        x = trans(x, u, None)
    assert _scalar(x) == pytest.approx(1.0, abs=0.1)


def test_nmpc_stabilizes_pendulum_with_rate_limit() -> None:
    dt = 0.05

    def prhs(t, x, u, th):
        return jnp.array([x[1], -9.81 * jnp.sin(x[0]) - 0.3 * x[1] + u[0]])

    trans = discretize(prhs, dt, method="rk4", substeps=2)
    stage, term = quadratic_tracking(q=jnp.array([10.0, 1.0]), r=0.01)
    mpc = nonlinear_mpc(
        trans,
        stage_cost=stage,
        terminal_cost=term,
        horizon=12,
        control_horizon=6,
        n_input=1,
        u_min=-20.0,
        u_max=20.0,
        du_max=8.0,
        max_iter=30,
    )
    step = jax.jit(lambda x, u, w, th: mpc.step(x, u, w, th))
    x, u, warm = jnp.array([0.8, 0.0]), jnp.zeros(1), jnp.zeros((6, 1))
    theta = {"r": jnp.array([0.0, 0.0])}
    for _ in range(60):
        u, warm = step(x, u, warm, theta)
        x = trans(x, u, None)
    assert abs(_scalar(x[0])) < 0.05  # driven upright/down to rest


def test_nonlinear_mpc_reports_the_solvers_own_diagnostics() -> None:
    def transition(x, u, theta):
        return 0.9 * x + 0.1 * u

    def stage(x, u, theta):
        return jnp.sum((x - 1.0) ** 2) + 0.01 * jnp.sum(u**2)

    mpc = nonlinear_mpc(transition, stage_cost=stage, horizon=8, n_input=1, max_iter=100)
    solved = mpc.solve(jnp.zeros(1))
    assert bool(solved.result.converged)
    assert int(solved.result.n_iter) < 100
    assert bool(jnp.isfinite(solved.result.grad_norm))
    # A solve that can't converge in its iteration budget says so eagerly.
    starved = nonlinear_mpc(transition, stage_cost=stage, horizon=8, n_input=1, max_iter=1)
    with pytest.raises(ConvergenceError):
        starved.solve(jnp.zeros(1))


def test_nmpc_differentiates_with_respect_to_everything_it_uses() -> None:
    # The model gain is closed over, and the rate limit makes the move track u_prev.
    def move(theta: jax.Array, du_max: float) -> jax.Array:
        stage, terminal = quadratic_tracking(q=theta[1], r=0.1)
        mpc = nonlinear_mpc(
            lambda x, u, _: theta[0] * x + u,
            stage_cost=stage,
            terminal_cost=terminal,
            horizon=4,
            n_input=1,
            du_max=du_max,
        )
        setpoint = {"r": jnp.array([1.0])}
        return mpc.solve(jnp.array([0.3]), setpoint, u_prev=theta[2:]).u[0]

    theta = jnp.array([0.9, 1.0, 0.05])
    for du_max, step in ((float("inf"), 1e-4), (0.1, 1e-3)):
        fd = [
            (move(theta + h, du_max) - move(theta - h, du_max)) / (2 * step)
            for h in step * jnp.eye(3)
        ]
        assert np.allclose(jax.grad(move)(theta, du_max), jnp.stack(fd), atol=2e-4)
    assert float(jax.grad(move)(theta, 0.1)[2]) == pytest.approx(1.0, abs=1e-6)


def test_nmpc_needs_the_last_input_to_limit_the_rate() -> None:
    stage, _ = quadratic_tracking(q=1.0, r=0.1)
    mpc = nonlinear_mpc(
        lambda x, u, _: 0.9 * x + u, stage_cost=stage, horizon=4, n_input=1, du_max=0.1
    )
    with pytest.raises(ValueError, match="u_prev"):
        mpc.solve(jnp.zeros(1), {"r": jnp.ones(1)})
    with pytest.raises(ValueError, match="setpoint has shape"):
        mpc.solve(jnp.zeros(1), {"r": jnp.ones(2)}, u_prev=jnp.zeros(1))


# --------------------------------------------------------------------------- #
# Closed-loop harness and tuning
# --------------------------------------------------------------------------- #
def _linear_loop_builder():
    a = jnp.array([[0.9, 0.1], [0.0, 0.85]])
    b = jnp.array([[0.0], [0.5]])
    c = jnp.array([[1.0, 0.0]])

    def plant(x, u):
        return a @ x + b @ u

    def meas(x):
        return c @ x

    def build(params: dict) -> ClosedLoop:
        mpc = linear_mpc(
            StateSpace(a=a, b=b, c=c, d=jnp.zeros((1, 1))),
            q=params["q"],
            r=params["r"],
            horizon=15,
            control_horizon=5,
            u_min=-3.0,
            u_max=3.0,
            disturbance="output",
        )
        step, c0 = linear_feedback(mpc, jnp.zeros(2))
        return simulate_closed_loop(
            plant, step, jnp.zeros(2), c0, constant_setpoint(1.0, 40), measure=meas
        )

    return build


def test_closed_loop_shapes_and_tracking() -> None:
    build = _linear_loop_builder()
    loop = jax.jit(build)({"q": 10.0, "r": 0.5})
    assert loop.states.shape == (41, 2)
    assert loop.outputs.shape == (41, 1)
    assert loop.inputs.shape == (40, 1)
    assert loop.setpoints.shape == (40, 1)
    assert _scalar(loop.outputs[-1]) == pytest.approx(1.0, abs=1e-3)


def test_tune_mpc_reduces_closed_loop_cost() -> None:
    build = _linear_loop_builder()

    def sim_from_log(lp: jnp.ndarray) -> ClosedLoop:
        return build({"q": jnp.exp(lp[0]), "r": jnp.exp(lp[1])})

    def perf(loop: ClosedLoop) -> jnp.ndarray:
        return closed_loop_cost(loop, error_weight=1.0, effort_weight=0.05)

    start = jnp.array([jnp.log(5.0), jnp.log(1.0)])
    grad = jax.grad(lambda lp: perf(sim_from_log(lp)))(start)
    assert bool(jnp.all(jnp.isfinite(grad)))
    res = tune_mpc(sim_from_log, start, performance=perf, method="bfgs", max_iter=25)
    assert float(perf(sim_from_log(res.x))) <= float(perf(sim_from_log(start))) + 1e-9


def test_nonlinear_feedback_closed_loop() -> None:
    def rhs(t, x, u, th):
        return jnp.array([-(x[0] ** 3) + u[0]])

    trans = discretize(rhs, 0.2, method="rk4", substeps=4)
    stage, term = quadratic_tracking(q=20.0, r=0.01)
    mpc = nonlinear_mpc(
        trans, stage_cost=stage, terminal_cost=term, horizon=8, n_input=1, u_min=-5.0, u_max=5.0
    )

    def plant(x, u):
        return trans(x, u, None)

    step, c0 = nonlinear_feedback(mpc)
    loop = simulate_closed_loop(plant, step, jnp.array([0.0]), c0, constant_setpoint(1.0, 25))
    assert _scalar(loop.outputs[-1]) == pytest.approx(1.0, abs=0.1)


def test_closed_loop_accepts_a_scalar_measurement_and_checks_setpoints() -> None:
    def run(setpoints: jax.Array) -> ClosedLoop:
        return simulate_closed_loop(
            lambda x, u: 0.5 * x + u,
            lambda state, y, r: (0.5 * r[:1], state),
            jnp.zeros(2),
            None,
            setpoints,
            measure=lambda x: x[0],
        )

    loop = run(jnp.ones(40))
    assert loop.outputs.shape == (41, 1)
    assert float(loop.outputs[-1, 0]) == pytest.approx(1.0)
    assert float(closed_loop_cost(loop)) > 0.0
    with pytest.raises(ValueError, match="setpoints have shape"):
        closed_loop_cost(run(jnp.ones((40, 2))))


def test_kalman_filter_with_a_feedthrough_needs_the_input_of_each_measurement() -> None:
    kf = KalmanFilter(
        jnp.array([[0.9]]), jnp.eye(1), jnp.eye(1), q=1e-2, r=1e-2, d=jnp.array([[2.0]])
    )
    us = jnp.array([[0.0], [1.0], [0.0], [2.0], [1.0], [0.0]])
    xs = [jnp.zeros(1)]
    for u in us[:-1]:
        xs.append(0.9 * xs[-1] + u)
    states = jnp.stack(xs)
    ys = states + 2.0 * us
    start = GaussianState(mean=states[0], cov=0.1 * jnp.eye(1))
    belief = kf.filter(start, us[:-1], ys[1:], us_now=us[1:])
    assert jnp.allclose(belief.mean, states[1:], atol=1e-12)
    with pytest.raises(ValueError, match="pass it as u_now"):
        kf.step(start, us[0], ys[1])


def test_lqr_needs_a_stabilizing_solution_and_a_positive_weight():
    # An undamped mode that the cost can't see leaves no feedback that's both optimal and
    # stable. Mixing the states hides it from a check of the residual alone.
    turn = np.array([[1.0, 2.0, 0.0], [0.0, 1.0, 3.0], [1.0, 0.0, 1.0]])
    back = np.linalg.inv(turn)
    a = turn @ np.array([[0.0, 1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, -1.0]]) @ back
    b = turn @ np.array([[0.0], [1.0], [1.0]])
    q = back.T @ np.diag([0.0, 0.0, 1.0]) @ back
    assert np.all(np.isnan(lqr(jnp.asarray(a), jnp.asarray(b), jnp.asarray(q), 1.0)[0]))
    one = jnp.ones((1, 1))
    assert np.isnan(care(one, one, 1.0, -10.0)).all()
    assert np.isnan(dare(1.2 * one, one, 1.0, -10.0)).all()


def test_c2d_of_a_very_fast_mode():
    model = StateSpace(
        jnp.array([[-1 / 3600, 1 / 3600], [0.0, -10.0]]),
        jnp.array([[0.0], [10.0]]),
        jnp.array([[1.0, 0.0]]),
        jnp.zeros((1, 1)),
    )
    discrete = c2d(model, 1e5)
    assert jnp.allclose(discrete.a, 0.0, atol=1e-11)
    assert jnp.allclose(discrete.b, 1.0)
