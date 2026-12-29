"""Control and MPC against published examples, closed forms, and brute force."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy.optimize import minimize

from fugacio.sim import (
    PID,
    FOPDTModel,
    StateSpace,
    amigo,
    care,
    dare,
    dlqr,
    imc_tuning,
    kalman_gain,
    linear_mpc,
    linearize,
)

GOLDEN = 0.5 * (1.0 + np.sqrt(5.0))


# --------------------------------------------------------------------------- #
# Riccati equations and observers
# --------------------------------------------------------------------------- #
def test_riccati_benchmark_examples() -> None:
    """The first examples of the CAREX and DAREX collections, with exact solutions."""
    double = jnp.array([[0.0, 1.0], [0.0, 0.0]])
    x = care(double, jnp.array([[0.0], [1.0]]), jnp.array([1.0, 2.0]), 1.0)
    assert jnp.allclose(x, jnp.array([[2.0, 1.0], [1.0, 2.0]]), atol=1e-9)
    a, b = jnp.array([[4.0, 3.0], [-4.5, -3.5]]), jnp.array([[1.0], [-1.0]])
    q = jnp.array([[9.0, 6.0], [6.0, 4.0]])
    assert jnp.allclose(care(a, b, q, 1.0), (1.0 + np.sqrt(2.0)) * q, rtol=1e-8)
    assert jnp.allclose(dare(a, b, q, 1.0), GOLDEN * q, rtol=1e-8)


def test_the_textbook_double_integrator_regulator() -> None:
    gain, x = dlqr(jnp.array([[1.0, 1.0], [0.0, 1.0]]), jnp.array([[0.0], [1.0]]), 1.0, 1.0)
    assert jnp.allclose(gain, jnp.array([[0.4221, 1.2439]]), atol=1e-4)
    assert jnp.allclose(x, jnp.array([[2.9471, 2.3692], [2.3692, 4.6131]]), atol=1e-4)


@pytest.mark.parametrize("index", [0.01, 0.5, 5.0])
def test_kalman_gain_is_kalatas_alpha_beta_filter(index: float) -> None:
    """Tracking at a constant velocity, with alpha and beta in closed form (Kalata)."""
    dt = 0.5
    a, c = jnp.array([[1.0, dt], [0.0, 1.0]]), jnp.array([[1.0, 0.0]])
    push = jnp.array([[0.5 * dt**2], [dt]]) * index / dt**2
    gain, _ = kalman_gain(a, c, push @ push.T, jnp.eye(1))
    root = np.sqrt(index**2 + 8.0 * index)
    alpha = -(index**2 + 8.0 * index - (index + 4.0) * root) / 8.0
    beta = (index**2 + 4.0 * index - index * root) / 4.0
    assert jnp.allclose(gain[:, 0], jnp.array([alpha, beta / dt]), rtol=1e-6)


# --------------------------------------------------------------------------- #
# Tuning rules, judged by the loop that they give
# --------------------------------------------------------------------------- #
def _loop(controller: PID, model: FOPDTModel, w: np.ndarray) -> np.ndarray:
    s = 1j * w
    control = float(controller.kc) * (
        1.0 + 1.0 / (float(controller.tau_i) * s) + float(controller.tau_d) * s
    )
    lag = float(model.tau) * s + 1.0
    return control * float(model.gain) * np.exp(-float(model.dead_time) * s) / lag


def _maximum_sensitivity(controller: PID, model: FOPDTModel) -> float:
    w = np.logspace(-4, 3, 200_000)
    return float(np.max(1.0 / np.abs(1.0 + _loop(controller, model, w))))


@pytest.mark.parametrize("dead_time", [0.2, 1.0, 5.0, 20.0])
def test_amigo_reaches_its_design_robustness(dead_time: float) -> None:
    """The rules were fitted for a combined sensitivity of 1.4 on a batch of processes."""
    model = FOPDTModel(jnp.asarray(2.0), jnp.asarray(5.0), jnp.asarray(dead_time))
    for kind in ("PI", "PID"):
        found = _maximum_sensitivity(amigo(model, controller=kind), model)
        assert 1.15 < found < 1.6, (kind, dead_time, found)


def test_lambda_tuning_has_skogestads_margins() -> None:
    """With tau_c = L, the gain margin is pi and the phase margin 61.4 degrees."""
    model = FOPDTModel(jnp.asarray(0.5), jnp.asarray(8.0), jnp.asarray(2.0))
    tuned = imc_tuning(model, tau_c=model.dead_time)
    assert _maximum_sensitivity(tuned, model) == pytest.approx(1.59, abs=0.01)
    w = np.logspace(-3, 2, 400_000)
    loop = _loop(tuned, model, w)
    phase = np.unwrap(np.angle(loop))
    crossing = int(np.argmax(phase < -np.pi))
    assert 1.0 / abs(loop[crossing]) == pytest.approx(np.pi, abs=0.01)
    unit = int(np.argmax(np.abs(loop) < 1.0))
    assert np.degrees(np.pi + phase[unit]) == pytest.approx(61.4, abs=0.1)


# --------------------------------------------------------------------------- #
# Linearization of a plant
# --------------------------------------------------------------------------- #
def test_linearized_reactor_matches_the_hand_derived_matrices() -> None:
    """The exothermic CSTR of Seborg, Edgar, Mellichamp, and Doyle, in SI units."""
    q_v, volume, k0, e_r = 100.0 / 60e3, 0.1, 7.2e10 / 60.0, 8750.0
    heat, rho_cp, ua, c_feed, t_feed = 5e4, 1000.0 * 239.0, 5e4 / 60.0, 1000.0, 350.0

    def reactor(y: jax.Array, u: jax.Array, theta: None) -> jax.Array:
        c, t = y
        rate = k0 * jnp.exp(-e_r / t) * c
        dt = q_v / volume * (t_feed - t) + heat * rate / rho_cp + ua * (u - t) / (volume * rho_cp)
        return jnp.stack([q_v / volume * (c_feed - c) - rate, dt])

    # The book's nominal, unstable steady state: 0.5 mol/L, 350 K, and coolant at 300 K.
    at, coolant = jnp.array([500.0, 350.0]), jnp.asarray(300.0)
    ss = linearize(reactor, at, coolant)
    k = k0 * np.exp(-e_r / 350.0)
    slope = k * 500.0 * e_r / 350.0**2
    expected = np.array(
        [
            [-q_v / volume - k, -slope],
            [heat * k / rho_cp, -q_v / volume + heat * slope / rho_cp - ua / (volume * rho_cp)],
        ]
    )
    assert np.allclose(ss.a, expected, rtol=1e-10)
    assert np.allclose(ss.b[:, 0], [0.0, ua / (volume * rho_cp)], rtol=1e-10)
    assert float(jnp.max(jnp.real(jnp.linalg.eigvals(ss.a)))) > 0.0


# --------------------------------------------------------------------------- #
# The constrained controller, against a simulation of its own problem
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("seed", range(6))
def test_constrained_mpc_is_optimal_for_the_simulated_plant(seed: int) -> None:
    rng = np.random.default_rng(seed)
    n, m, p, horizon, moves = 3, 2, 2, 6, 3
    a = rng.normal(size=(n, n))
    a *= 0.95 / max(abs(np.linalg.eigvals(a)))
    b, c = rng.normal(size=(n, m)), rng.normal(size=(p, n))
    plant = StateSpace(*(jnp.asarray(v) for v in (a, b, c, np.zeros((p, m)))))
    mpc = linear_mpc(
        plant,
        q=jnp.array([1.0, 2.0]),
        r=0.1,
        s_du=0.2,
        horizon=horizon,
        control_horizon=moves,
        u_min=-0.5,
        u_max=0.6,
        du_max=0.4,
        y_max=0.3,
        soft_weight=50.0,
    )
    x0, last, setpoint = rng.normal(size=n), rng.uniform(-0.3, 0.3, m), rng.normal(size=p) * 0.5
    result = mpc.solve(jnp.asarray(x0), jnp.asarray(setpoint), jnp.asarray(last))
    assert bool(result.converged)
    x_end, u_end = np.asarray(result.x_target), np.asarray(result.u_target)
    terminal, q = np.asarray(mpc.p_terminal), np.diag([1.0, 2.0])

    def cost(flat: np.ndarray) -> float:
        u, x, previous, total = flat.reshape(moves, m), x0, last, 0.0
        for step in range(horizon):
            move = u[min(step, moves - 1)]
            if step < moves:
                total += 0.1 * np.sum((move - u_end) ** 2) + 0.2 * np.sum((move - previous) ** 2)
                previous = move
            x = a @ x + b @ move
            slack = np.maximum(c @ x - 0.3, 0.0)
            total += 50.0 * np.sum(slack) + 0.05 * np.sum(slack**2)
            if step < horizon - 1:
                total += (c @ x - setpoint) @ q @ (c @ x - setpoint)
        return float(total + (x - x_end) @ terminal @ (x - x_end))

    best = np.asarray(result.u_sequence)
    path = np.concatenate([last[None], best])
    assert np.all(best <= 0.6 + 1e-8) and np.all(best >= -0.5 - 1e-8)
    assert np.all(np.abs(np.diff(path, axis=0)) <= 0.4 + 1e-8)
    # No feasible direction improves the cost, and an independent solver finds nothing better.
    steps = np.kron(np.eye(moves) - np.eye(moves, k=-1), np.eye(m))
    offset = np.concatenate([last, np.zeros((moves - 1) * m)])
    rates = [
        {"type": "ineq", "fun": lambda u, s=s: 0.4 - s * (steps @ u - offset)} for s in (1.0, -1.0)
    ]
    found = minimize(
        cost,
        np.tile(last, moves),
        method="SLSQP",
        bounds=[(-0.5, 0.6)] * (moves * m),
        constraints=rates,
        options={"maxiter": 500, "ftol": 1e-12},
    )
    assert cost(best.ravel()) <= found.fun + 1e-6 * (1.0 + abs(found.fun))
