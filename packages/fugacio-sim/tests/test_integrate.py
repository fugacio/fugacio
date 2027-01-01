"""The differentiable ODE integration core: accuracy, order, and gradients.

The integrators are checked the way a numerical-methods text would: against the
closed-form solution of linear test problems, by measuring the empirical order of
convergence under step refinement, by confirming a conserved quantity stays
conserved, and (the point of the whole exercise) by checking that gradients
through the solve (both the scan-based :func:`odeint` and the discrete-adjoint
:func:`integrate`) match the analytic sensitivity and finite differences.
"""

from __future__ import annotations

import warnings
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from fugacio.sim import integrate, odeint, odeint_final, pi
from fugacio.sim.dynamics import FIXED_METHODS, ODEResult, StepSizeWarning
from fugacio.thermo.diagnostics import SolveStatus


def _decay_final(method: str, substeps: int, k: float = 1.0, t_final: float = 2.0) -> float:
    ts = jnp.array([0.0, t_final])
    traj = odeint(
        lambda t, y, th: -th * y, jnp.asarray(1.0), ts, k, method=method, substeps=substeps
    )
    return float(traj[-1])


def _order(method: str, coarse: int, fine: int, k: float = 1.0, t_final: float = 2.0) -> float:
    exact = jnp.exp(-k * t_final)
    e_coarse = abs(_decay_final(method, coarse) - float(exact))
    e_fine = abs(_decay_final(method, fine) - float(exact))
    return float(jnp.log(e_coarse / e_fine) / jnp.log(fine / coarse))


# --------------------------------------------------------------------------- #
# Accuracy and order of convergence
# --------------------------------------------------------------------------- #
def test_all_methods_recover_exponential_decay() -> None:
    exact = float(jnp.exp(-2.0))
    for method in FIXED_METHODS:
        # First-order Euler/implicit-Euler need the loosest band; the rest are far tighter.
        rel = 2e-2 if method in ("euler", "implicit_euler") else 1e-4
        got = _decay_final(method, substeps=200)
        assert got == pytest.approx(exact, rel=rel), method


@pytest.mark.parametrize(
    ("method", "lo", "hi"),
    [
        ("euler", 0.9, 1.15),
        ("rk4", 3.7, 4.3),
        ("implicit_euler", 0.9, 1.15),
        ("trapezoidal", 1.8, 2.2),
    ],
)
def test_empirical_order_of_convergence(method: str, lo: float, hi: float) -> None:
    assert lo <= _order(method, coarse=10, fine=20) <= hi


def test_dopri5_is_high_order_accurate() -> None:
    # Fifth order: a handful of steps already beats RK4 by orders of magnitude.
    exact = float(jnp.exp(-2.0))
    err_dopri5 = abs(_decay_final("dopri5", substeps=8) - exact)
    err_rk4 = abs(_decay_final("rk4", substeps=8) - exact)
    assert err_dopri5 < 1e-6
    assert err_dopri5 < err_rk4


def test_odeint_returns_full_trajectory_on_grid() -> None:
    ts = jnp.linspace(0.0, 3.0, 31)
    traj = odeint(lambda t, y, th: -y, jnp.asarray(1.0), ts, method="rk4", substeps=10)
    assert traj.shape == (31,)
    assert float(traj[0]) == pytest.approx(1.0)
    assert jnp.allclose(traj, jnp.exp(-ts), atol=1e-6)


def test_odeint_handles_pytree_state() -> None:
    ts = jnp.linspace(0.0, 1.0, 11)

    def rhs(t: jnp.ndarray, y: dict[str, jnp.ndarray], th: None) -> dict[str, jnp.ndarray]:
        return {"a": -y["a"], "b": 2.0 * y["b"]}

    traj = odeint(
        rhs, {"a": jnp.asarray(1.0), "b": jnp.asarray(1.0)}, ts, method="rk4", substeps=10
    )
    assert float(traj["a"][-1]) == pytest.approx(float(jnp.exp(-1.0)), rel=1e-6)
    assert float(traj["b"][-1]) == pytest.approx(float(jnp.exp(2.0)), rel=1e-5)


def test_odeint_raises_on_unknown_method() -> None:
    with pytest.raises(ValueError, match="unknown method"):
        odeint(lambda t, y, th: -y, jnp.asarray(1.0), jnp.array([0.0, 1.0]), method="nope")


def test_odeint_raises_on_bad_substeps() -> None:
    with pytest.raises(ValueError, match="substeps"):
        odeint(lambda t, y, th: -y, jnp.asarray(1.0), jnp.array([0.0, 1.0]), substeps=0)


# --------------------------------------------------------------------------- #
# Conservation
# --------------------------------------------------------------------------- #
def test_linear_exchange_conserves_total() -> None:
    # A <-> B first-order exchange: total A + B is invariant.
    def rhs(t: jnp.ndarray, y: jnp.ndarray, th: None) -> jnp.ndarray:
        a, b = y[0], y[1]
        return jnp.array([-0.7 * a + 0.3 * b, 0.7 * a - 0.3 * b])

    ts = jnp.linspace(0.0, 10.0, 101)
    traj = odeint(rhs, jnp.array([1.0, 0.0]), ts, method="rk4", substeps=10)
    totals = jnp.sum(traj, axis=1)
    assert jnp.allclose(totals, 1.0, atol=1e-9)


def test_undamped_oscillator_conserves_energy_with_rk4() -> None:
    def rhs(t: jnp.ndarray, y: jnp.ndarray, th: None) -> jnp.ndarray:
        return jnp.array([y[1], -y[0]])

    ts = jnp.linspace(0.0, 20.0, 51)
    traj = odeint(rhs, jnp.array([1.0, 0.0]), ts, method="rk4", substeps=40)
    energy = 0.5 * (traj[:, 0] ** 2 + traj[:, 1] ** 2)
    assert jnp.max(jnp.abs(energy - energy[0])) < 1e-5


# --------------------------------------------------------------------------- #
# Adaptive integrator
# --------------------------------------------------------------------------- #
def test_integrate_returns_oderesult_and_is_accurate() -> None:
    res = integrate(lambda t, y, th: -y, jnp.asarray(1.0), 0.0, 5.0, rtol=1e-8, atol=1e-10)
    assert isinstance(res, ODEResult)
    assert bool(res.converged)
    assert float(res.y) == pytest.approx(float(jnp.exp(-5.0)), rel=1e-6)
    assert int(res.n_accepted) >= 1


def test_integrate_tighter_tolerance_reduces_error() -> None:
    exact = float(jnp.exp(-5.0))
    loose = abs(
        float(integrate(lambda t, y, th: -y, jnp.asarray(1.0), 0.0, 5.0, rtol=1e-3, atol=1e-6).y)
        - exact
    )
    tight = abs(
        float(integrate(lambda t, y, th: -y, jnp.asarray(1.0), 0.0, 5.0, rtol=1e-9, atol=1e-12).y)
        - exact
    )
    assert tight < loose


def test_integrate_solves_nonlinear_logistic() -> None:
    # Logistic dy/dt = y (1 - y); analytic y(t) = y0 e^t / (1 - y0 + y0 e^t).
    y0 = 0.1
    res = integrate(
        lambda t, y, th: y * (1.0 - y), jnp.asarray(y0), 0.0, 4.0, rtol=1e-9, atol=1e-12
    )
    exact = y0 * jnp.exp(4.0) / (1.0 - y0 + y0 * jnp.exp(4.0))
    assert float(res.y) == pytest.approx(float(exact), rel=1e-6)


# --------------------------------------------------------------------------- #
# Gradients: AD through the solve vs analytic vs finite differences
# --------------------------------------------------------------------------- #
def test_odeint_gradient_wrt_parameter_matches_analytic() -> None:
    t_final = 2.0

    def final(k: jnp.ndarray) -> jnp.ndarray:
        return odeint_final(
            lambda t, y, th: -th * y, jnp.asarray(1.0), 0.0, t_final, k, method="rk4", steps=200
        )

    k = 0.8
    grad = float(jax.grad(final)(jnp.asarray(k)))
    analytic = -t_final * float(jnp.exp(-k * t_final))
    fd = float((final(jnp.asarray(k + 1e-5)) - final(jnp.asarray(k - 1e-5))) / 2e-5)
    assert grad == pytest.approx(analytic, rel=1e-5)
    assert grad == pytest.approx(fd, rel=1e-4)


def test_odeint_gradient_wrt_initial_state() -> None:
    t_final = 1.5

    def final(y0: jnp.ndarray) -> jnp.ndarray:
        return odeint_final(lambda t, y, th: -y, y0, 0.0, t_final, method="rk4", steps=100)

    grad = float(jax.grad(final)(jnp.asarray(1.0)))
    assert grad == pytest.approx(float(jnp.exp(-t_final)), rel=1e-6)


def test_integrate_continuous_adjoint_gradient_matches_analytic() -> None:
    t_final = 3.0

    def final(k: jnp.ndarray) -> jnp.ndarray:
        return integrate(
            lambda t, y, th: -th * y, jnp.asarray(1.0), 0.0, t_final, k, rtol=1e-9, atol=1e-12
        ).y

    k = 0.5
    grad = float(jax.grad(final)(jnp.asarray(k)))
    analytic = -t_final * float(jnp.exp(-k * t_final))
    fd = float((final(jnp.asarray(k + 1e-5)) - final(jnp.asarray(k - 1e-5))) / 2e-5)
    assert grad == pytest.approx(analytic, rel=1e-5)
    assert grad == pytest.approx(fd, rel=1e-4)


def test_integrate_adjoint_matches_odeint_reverse_mode() -> None:
    # The two integrators should give the same parameter gradient on the same ODE.
    t_final = 2.0

    def via_adaptive(k: jnp.ndarray) -> jnp.ndarray:
        return integrate(
            lambda t, y, th: -th * y, jnp.asarray(1.0), 0.0, t_final, k, rtol=1e-10, atol=1e-12
        ).y

    def via_scan(k: jnp.ndarray) -> jnp.ndarray:
        return odeint_final(
            lambda t, y, th: -th * y, jnp.asarray(1.0), 0.0, t_final, k, method="dopri5", steps=200
        )

    k = jnp.asarray(0.9)
    assert float(jax.grad(via_adaptive)(k)) == pytest.approx(float(jax.grad(via_scan)(k)), rel=1e-5)


# --------------------------------------------------------------------------- #
# Stiff steps, failures, and edge cases
# --------------------------------------------------------------------------- #
def _cubic_decay(t: jax.Array, y: jax.Array, theta: None) -> jax.Array:
    return -1e3 * y**3


def test_implicit_euler_solves_each_stiff_nonlinear_step() -> None:
    # Each step has exactly one real root, however long it is.
    y0, dt = 10.0, 0.2
    step = odeint_final(_cubic_decay, jnp.array([y0]), 0.0, dt, method="implicit_euler", steps=1)
    root = next(z.real for z in np.roots([1e3 * dt, 0.0, 1.0, -y0]) if abs(z.imag) < 1e-9)
    assert float(step[0]) == pytest.approx(root, rel=1e-9)
    fine = odeint_final(_cubic_decay, jnp.array([y0]), 0.0, dt, method="implicit_euler", steps=1000)
    assert float(fine[0]) == pytest.approx((1.0 / y0**2 + 2e3 * dt) ** -0.5, rel=5e-3)


def test_implicit_step_without_a_solution_is_nan() -> None:
    # y1 = 1 + 10 (y1^2 + 1) has no real root.
    grow = jnp.array([1.0])
    ts = jnp.array([0.0, 1e-3, 10.0, 10.001])
    with pytest.warns(StepSizeWarning, match="stops before t = 10, where a step of implicit_euler"):
        path = odeint(lambda t, y, _: y**2 + 1.0, grow, ts, method="implicit_euler")
    assert bool(jnp.all(jnp.isfinite(path[:2])))
    assert bool(jnp.all(jnp.isnan(path[2:])))


def test_tr_bdf2_settles_at_once_where_the_trapezoidal_rule_rings() -> None:
    def follow(t: jax.Array, y: jax.Array, theta: None) -> jax.Array:
        return -1e6 * (y - jnp.cos(t)) - jnp.sin(t)

    end = {
        method: float(odeint(follow, 1.5, jnp.linspace(0.0, 1.0, 11), method=method)[-1])
        for method in ("tr_bdf2", "trapezoidal")
    }
    assert end["tr_bdf2"] == pytest.approx(np.cos(1.0), abs=1e-8)
    assert abs(end["trapezoidal"] - np.cos(1.0)) > 0.4


@pytest.mark.parametrize(
    ("method", "step", "message"),
    [("rk4", 2.9, "step of rk4 is too long"), ("dopri5", 3.4, "a step of dopri5 failed")],
)
def test_a_step_that_is_too_long_gives_a_warning(method: str, step: float, message: str) -> None:
    """RK4 settles smoothly here, at a state that isn't steady."""

    def logistic(t: jax.Array, y: jax.Array, theta: None) -> jax.Array:
        return y * (1.0 - y)

    ts = step * jnp.arange(60)
    with pytest.warns(StepSizeWarning, match=message) as caught:
        path = odeint(logistic, 0.5, ts, method=method)
    assert caught[0].filename == __file__
    assert not abs(float(path[-1]) - 1.0) < 0.05
    assert bool(jnp.isfinite(path[-1])) == (method == "rk4")
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert float(odeint(logistic, 0.5, ts, method=method, substeps=2)[-1]) == pytest.approx(1.0)
        assert float(odeint(logistic, 0.5, ts, method="tr_bdf2")[-1]) == pytest.approx(1.0)


def test_a_clamped_loop_that_cycles_gives_a_warning() -> None:
    loop = pi(kc=15.0, tau_i=1.0, u_min=0.0, u_max=60.0)

    def rhs(t: jax.Array, s: dict[str, Any], theta: None) -> dict[str, Any]:
        out = loop.output(s["loop"], 35.0, s["y"])
        return {"y": out - s["y"], "loop": loop.derivative(s["loop"], 35.0, s["y"])}

    start = {"y": jnp.asarray(0.0), "loop": loop.init_state(0.0)}
    with pytest.warns(StepSizeWarning, match="too long"):
        cycle = odeint(rhs, start, 2.8 * jnp.arange(100), substeps=4)["y"]
    assert abs(float(cycle[-1]) - 35.0) > 5.0
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        settled = odeint(rhs, start, 2.8 * jnp.arange(100), substeps=40)["y"]
    assert float(settled[-1]) == pytest.approx(35.0, abs=1e-6)


@pytest.mark.parametrize("method", ["implicit_euler", "trapezoidal", "tr_bdf2"])
def test_implicit_gradients_cover_theta_and_closures(method: str) -> None:
    def final(k: jax.Array) -> jax.Array:
        def rhs(t: jax.Array, y: jax.Array, theta: jax.Array) -> jax.Array:
            return jnp.array([-k * y[0] ** 3, k * y[0] - theta * y[1]])

        ts = jnp.linspace(0.0, 1.0, 5)
        return odeint(rhs, jnp.array([1.0, 0.0]), ts, 2.0 * k, method=method)[-1, 1]

    slope = (final(jnp.asarray(3.0 + 1e-5)) - final(jnp.asarray(3.0 - 1e-5))) / 2e-5
    assert float(jax.grad(final)(3.0)) == pytest.approx(float(slope), rel=1e-6)
    assert float(jax.jacfwd(final)(3.0)) == pytest.approx(float(slope), rel=1e-6)


def test_integrate_gives_nan_when_it_cannot_reach_the_end() -> None:
    def final(k: jax.Array) -> ODEResult:
        return integrate(lambda t, y, _: -k * y, jnp.array([1.0]), 0.0, 5.0, max_steps=10)

    short = final(jnp.asarray(1.0))
    assert int(short.report.status) == int(SolveStatus.MAX_ITERATIONS)
    assert 0.0 < float(short.report.residual_norm) < 1.0
    assert bool(jnp.isnan(short.y[0]))
    assert bool(jnp.isnan(jax.grad(lambda k: final(k).y[0])(1.0)))
    # y' = y^2 blows up at t = 1.
    blown = integrate(lambda t, y, _: y**2, 1.0, 0.0, 2.0)
    assert int(blown.report.status) == int(SolveStatus.STALLED)
    assert float(blown.report.residual_norm) == pytest.approx(0.5, abs=1e-6)
    assert bool(jnp.isnan(blown.y))


def test_integrate_succeeds_on_its_last_allowed_step() -> None:
    n = int(integrate(lambda t, y, _: -y, 1.0, 0.0, 5.0).n_steps)
    assert bool(integrate(lambda t, y, _: -y, 1.0, 0.0, 5.0, max_steps=n).converged)


@pytest.mark.parametrize("span", [1e-13, 1e10])
def test_integrate_handles_any_time_scale(span: float) -> None:
    res = integrate(lambda t, y, _: -y / span, 1.0, span, 2.0 * span)
    assert float(res.y) == pytest.approx(float(jnp.exp(-1.0)), rel=1e-5)
    back = integrate(lambda t, y, _: -y / span, 1.0, 2.0 * span, span)
    assert float(back.y) == pytest.approx(float(jnp.exp(1.0)), rel=1e-5)


def test_integrate_gradient_is_accurate_for_a_process_that_settles() -> None:
    # Integrating this state backward in time amplifies any error by exp(50).
    def final(theta: jax.Array) -> jax.Array:
        def rhs(t: jax.Array, y: jax.Array, _: None) -> jax.Array:
            return -50.0 * (y - theta[0] * jnp.cos(t))

        return integrate(rhs, theta[3], theta[1], theta[2], rtol=1e-10, atol=1e-13).y

    def exact(theta: jax.Array) -> jax.Array:
        gain, t0, t1, y0 = theta

        def forced(t: jax.Array) -> jax.Array:
            return gain * 50.0 * (50.0 * jnp.cos(t) + jnp.sin(t)) / (50.0**2 + 1.0)

        return forced(t1) + (y0 - forced(t0)) * jnp.exp(-50.0 * (t1 - t0))

    for t1 in (0.02, 1.0):
        theta = jnp.array([2.0, 0.0, t1, 1.0])
        assert float(final(theta)) == pytest.approx(float(exact(theta)), rel=1e-8)
        assert jnp.allclose(jax.grad(final)(theta), jax.grad(exact)(theta), atol=1e-6)


def test_integrators_reject_malformed_problems() -> None:
    with pytest.raises(ValueError, match="must match the state"):
        odeint(lambda t, y, _: y[:1], jnp.ones(2), jnp.array([0.0, 1.0]))
    with pytest.raises(ValueError, match="must match the state"):
        integrate(lambda t, y, _: {"a": y["a"]}, {"a": 1.0, "b": 1.0}, 0.0, 1.0)
    with pytest.raises(ValueError, match="1-D"):
        odeint(lambda t, y, _: y, 1.0, jnp.ones((2, 2)))
    with pytest.raises(ValueError, match="positive"):
        integrate(lambda t, y, _: y, 1.0, 0.0, 1.0, max_steps=0)


def test_odeint_accepts_an_integer_state_and_traced_times() -> None:
    assert float(odeint(lambda t, y, _: -y, 1, jnp.array([0.0, 1.0]), substeps=20)[-1]) < 0.37
    slope = jax.grad(lambda t1: odeint_final(lambda t, y, _: -y, 1.0, 0.0, t1))(1.0)
    assert float(slope) == pytest.approx(-float(jnp.exp(-1.0)), rel=1e-6)


def test_euler_steps_beyond_the_stable_limit_give_a_warning() -> None:
    ts = jnp.linspace(0.0, 1.0, 21)
    with pytest.warns(StepSizeWarning, match="step of euler is too long"):
        odeint(lambda t, y, _: -50.0 * y, 1.0, ts, method="euler")
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        end = odeint(lambda t, y, _: -50.0 * y, 1.0, ts, method="euler", substeps=5)[-1]
    assert float(end) == pytest.approx(0.5**100, abs=1e-12)


@pytest.mark.parametrize("method", ["implicit_euler", "trapezoidal", "tr_bdf2"])
def test_a_failed_implicit_step_has_no_derivative(method: str) -> None:
    def final(a):
        def growth(t, y, a):
            return a * y**2

        return odeint_final(growth, jnp.array([1.0]), 0.0, 3.0, a, method=method, steps=1)[0]

    assert bool(jnp.isnan(final(1.0)))
    assert bool(jnp.isnan(jax.jacfwd(final)(1.0)))
    assert bool(jnp.isnan(jax.grad(final)(1.0)))


@pytest.mark.parametrize("method", ["rk4", "tr_bdf2"])
def test_a_single_precision_state_is_promoted(method: str) -> None:
    ts = jnp.linspace(0.0, 1.0, 3)

    def decay(t, y, a):
        return -a * y

    single, double = (
        odeint(decay, jnp.array([1.0], dtype), ts, 2.0, method=method)
        for dtype in (jnp.float32, jnp.float64)
    )
    assert single.dtype == jnp.float64
    assert jnp.array_equal(single, double)
