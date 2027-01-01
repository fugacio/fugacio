"""Dynamic optimization, estimation, and gradient-based controller tuning.

Each routine composes the differentiable integrator with the existing optimizers,
so the tests are end-to-end: optimal control must steer a double integrator to a
target state at minimum effort, estimation must recover a known rate constant from
its own simulated data, and the gradient PID tune must reduce the closed-loop IAE.
"""

from __future__ import annotations

import jax.numpy as jnp
import pytest

from fugacio.sim import iae, odeint, pi
from fugacio.sim.dynamics import estimate_dynamics, optimal_control, tune_pid


# --------------------------------------------------------------------------- #
# Optimal control
# --------------------------------------------------------------------------- #
def test_optimal_control_steers_double_integrator_to_rest() -> None:
    n = 21
    ts = jnp.linspace(0.0, 5.0, n)

    def dynamics(t: jnp.ndarray, x: jnp.ndarray, u: jnp.ndarray, theta: None) -> jnp.ndarray:
        accel = u[0] if jnp.ndim(u) else u
        return jnp.array([x[1], accel])

    def stage(t: jnp.ndarray, x: jnp.ndarray, u: jnp.ndarray, theta: None) -> jnp.ndarray:
        accel = u[0] if jnp.ndim(u) else u
        return 0.01 * accel**2

    def terminal(xf: jnp.ndarray, theta: None) -> jnp.ndarray:
        return 100.0 * (xf[0] - 1.0) ** 2 + 100.0 * xf[1] ** 2

    res = optimal_control(
        dynamics,
        jnp.array([0.0, 0.0]),
        ts,
        jnp.zeros(n - 1),
        stage,
        terminal_cost=terminal,
        bounds=(-5.0, 5.0),
        max_iter=120,
    )
    xf = res.trajectory[-1]
    assert float(xf[0]) == pytest.approx(1.0, abs=1e-2)  # reaches position target
    assert float(xf[1]) == pytest.approx(0.0, abs=1e-2)  # at rest
    assert res.u.shape == (n - 1,)


# --------------------------------------------------------------------------- #
# Parameter estimation
# --------------------------------------------------------------------------- #
def test_estimate_dynamics_recovers_rate_constant() -> None:
    k_true = 0.7
    ts = jnp.linspace(0.0, 6.0, 60)
    data = jnp.exp(-k_true * ts)  # noise-free first-order decay from y0 = 1

    def model(t: jnp.ndarray, y: jnp.ndarray, theta: dict) -> jnp.ndarray:
        return -theta["k"] * y

    res = estimate_dynamics(model, jnp.asarray(1.0), ts, data, {"k": jnp.asarray(0.2)}, max_iter=60)
    assert float(res.theta["k"]) == pytest.approx(k_true, rel=1e-3)
    assert float(res.cost) < 1e-10


def test_estimate_dynamics_with_observation_map() -> None:
    # Two-state model, only the first state is measured.
    k_true = 0.5
    ts = jnp.linspace(0.0, 8.0, 40)

    def model(t: jnp.ndarray, y: jnp.ndarray, theta: dict) -> jnp.ndarray:
        return jnp.array([-theta["k"] * y[0], theta["k"] * y[0]])

    truth = odeint(
        model, jnp.array([1.0, 0.0]), ts, {"k": jnp.asarray(k_true)}, method="rk4", substeps=4
    )
    data = truth[:, 0]
    res = estimate_dynamics(
        model,
        jnp.array([1.0, 0.0]),
        ts,
        data,
        {"k": jnp.asarray(0.2)},
        observe=lambda traj: traj[:, 0],
        max_iter=60,
    )
    assert float(res.theta["k"]) == pytest.approx(k_true, rel=1e-3)


# --------------------------------------------------------------------------- #
# Gradient-based PID tuning
# --------------------------------------------------------------------------- #
def test_tune_pid_reduces_iae() -> None:
    ts = jnp.linspace(0.0, 40.0, 201)
    kp, taup, sp = 2.0, 5.0, 1.0

    def response(gains: dict) -> jnp.ndarray:
        c = pi(kc=gains["kc"], tau_i=gains["tau_i"], u_min=-10.0, u_max=10.0)

        def rhs(t: jnp.ndarray, st: dict, th: None) -> dict:
            y, ic = st["y"], st["c"]
            u = c.output(ic, sp, y)
            return {"y": (-y + kp * u) / taup, "c": c.derivative(ic, sp, y)}

        st0 = {"y": jnp.asarray(0.0), "c": c.init_state(0.0)}
        return odeint(rhs, st0, ts, method="rk4", substeps=3)["y"]

    g0 = {"kc": jnp.asarray(0.5), "tau_i": jnp.asarray(8.0)}
    iae0 = float(iae(ts, response(g0), sp))
    res = tune_pid(
        response,
        g0,
        setpoint=sp,
        ts=ts,
        bounds=({"kc": 0.05, "tau_i": 0.5}, {"kc": 20.0, "tau_i": 50.0}),
        max_iter=60,
    )
    iae1 = float(iae(ts, response(res.x), sp))
    assert iae1 < iae0
    assert float(res.x["kc"]) > float(g0["kc"])  # tightened up the loop


# --------------------------------------------------------------------------- #
# Exactness and shape checks
# --------------------------------------------------------------------------- #
def _no_cost(t: jnp.ndarray, y: jnp.ndarray, u: jnp.ndarray, theta: None) -> jnp.ndarray:
    return u**2


def test_optimal_control_holds_each_input_over_its_own_interval() -> None:
    # The integral of a piecewise-constant input is exact for any Runge-Kutta method.
    ts = jnp.array([0.0, 0.5, 0.7, 2.0])
    u = jnp.array([1.0, -3.0, 2.0])
    res = optimal_control(lambda t, y, u, _: u, 0.0, ts, u, _no_cost, max_iter=0, substeps=1)
    assert jnp.allclose(res.trajectory, jnp.array([0.0, 0.5, -0.1, 2.5]), atol=1e-12)
    assert float(res.cost) == pytest.approx(0.5 + 9.0 * 0.2 + 4.0 * 1.3)


def test_optimal_control_finds_the_minimum_energy_move() -> None:
    # Minimize the integral of u^2 + w (y(1) - 1)^2 for y' = u: u = w / (1 + w) throughout.
    ts = jnp.linspace(0.0, 1.0, 6)
    res = optimal_control(
        lambda t, y, u, _: u,
        0.0,
        ts,
        jnp.zeros(5),
        _no_cost,
        terminal_cost=lambda y, _: 10.0 * (y - 1.0) ** 2,
    )
    assert bool(res.result.converged)
    assert jnp.allclose(res.u, 10.0 / 11.0, atol=1e-6)
    assert float(res.cost) == pytest.approx(10.0 / 11.0, abs=1e-9)


def test_mismatched_shapes_are_rejected() -> None:
    ts = jnp.linspace(0.0, 1.0, 6)
    with pytest.raises(ValueError, match="5 intervals"):
        optimal_control(lambda t, y, u, _: u, 0.0, ts, jnp.zeros(6), _no_cost)
    # A state of shape (1,) would otherwise broadcast against the data into a (6, 6) misfit.
    with pytest.raises(ValueError, match=r"predicts shape \(6, 1\)"):
        estimate_dynamics(lambda t, y, k: -k * y, jnp.ones(1), ts, jnp.exp(-ts), 0.2)
    with pytest.raises(ValueError, match="shape of ts"):
        tune_pid(lambda gains: gains * jnp.ones((6, 1)), 1.0, setpoint=1.0, ts=ts)


def test_tune_pid_reports_gains_on_their_bounds() -> None:
    # A pure integrator has no best gain: a higher one always rejects the load faster.
    ts = jnp.linspace(0.0, 60.0, 121)

    def response(gains: dict) -> jnp.ndarray:
        def rhs(t: jnp.ndarray, y: jnp.ndarray, _: None) -> jnp.ndarray:
            return (0.1 - gains["kc"] * y) / 5.0 + 0.01 * (gains["spare"] - 3.0) ** 2

        return odeint(rhs, jnp.asarray(0.0), ts)

    tuned = tune_pid(
        response,
        {"kc": 0.5, "spare": 2.0},
        setpoint=0.0,
        ts=ts,
        bounds=({"kc": 0.01, "spare": 0.0}, {"kc": 5.0, "spare": 9.0}),
    )
    assert bool(tuned.converged)
    assert float(tuned.x["kc"]) == 5.0
    assert float(tuned.at_bound["kc"]) == 1.0
    assert float(tuned.at_bound["spare"]) == 0.0
    assert float(tuned.x["spare"]) == pytest.approx(3.0, abs=0.01)
