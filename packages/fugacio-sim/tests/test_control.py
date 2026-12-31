"""The control toolkit: PID, linear blocks, metrics, linearization, and tuning.

The blocks are checked against their closed-form responses, the PID against its
defining algebra (proportional/integral/derivative terms, bumpless start, and
back-calculation anti-windup), the metrics against hand-computed values, the
linearization against the analytic poles and DC gain of a known plant, and the
tuning rules against an FOPDT model identified back from a synthetic step. A
dedicated regression test guards the ``tau_i`` gradient, which a naive
``jnp.where`` in the anti-windup tracking time once poisoned with a NaN.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import pytest

from fugacio.sim import (
    iae,
    ise,
    itae,
    odeint,
    overshoot,
    rise_time,
    settling_time,
    step_info,
)
from fugacio.sim.control import (
    PID,
    StateSpace,
    bode,
    dc_gain,
    dead_band,
    first_order_ss,
    first_order_step,
    fit_fopdt,
    fopdt_step,
    is_controllable,
    is_observable,
    is_stable,
    lead_lag,
    linearize,
    pi,
    poles,
    rate_limit,
    saturate,
    second_order_ss,
    second_order_step,
)
from fugacio.sim.control.tuning import FOPDTModel, amigo, cohen_coon, imc_tuning, ziegler_nichols


# --------------------------------------------------------------------------- #
# Analytic linear blocks
# --------------------------------------------------------------------------- #
def test_first_order_step_matches_closed_form() -> None:
    t = jnp.linspace(0.0, 40.0, 81)
    y = first_order_step(t, gain=2.0, tau=4.0)
    assert jnp.allclose(y, 2.0 * (1.0 - jnp.exp(-t / 4.0)), atol=1e-12)
    assert float(y[-1]) == pytest.approx(2.0, rel=1e-3)  # settles to K*u after ~10 tau


def test_fopdt_step_is_flat_before_dead_time() -> None:
    t = jnp.linspace(0.0, 10.0, 101)
    y = fopdt_step(t, gain=1.5, tau=2.0, dead_time=3.0)
    assert jnp.all(y[t < 3.0] == 0.0)
    # After the delay it is a shifted first-order rise.
    late = t[t >= 3.0]
    assert jnp.allclose(
        fopdt_step(late, 1.5, 2.0, 3.0), 1.5 * (1.0 - jnp.exp(-(late - 3.0) / 2.0)), atol=1e-12
    )


def test_second_order_step_overshoots_when_underdamped() -> None:
    t = jnp.linspace(0.0, 30.0, 600)
    y = second_order_step(t, gain=1.0, wn=1.0, zeta=0.2)
    assert float(jnp.max(y)) > 1.3  # ~52% overshoot for zeta=0.2
    assert float(y[-1]) == pytest.approx(1.0, rel=1e-2)


def test_second_order_step_is_smooth_through_critical_damping() -> None:
    t = jnp.linspace(0.0, 12.0, 200)
    near = second_order_step(t, 1.0, 1.0, 0.999)
    crit = second_order_step(t, 1.0, 1.0, 1.0)
    over = second_order_step(t, 1.0, 1.0, 1.001)
    assert jnp.allclose(near, crit, atol=2e-3)
    assert jnp.allclose(over, crit, atol=2e-3)


def test_lead_lag_initial_and_final_values() -> None:
    t = jnp.linspace(0.0, 50.0, 200)
    y = lead_lag(t, gain=1.0, tau_lead=5.0, tau_lag=2.0)
    assert float(y[0]) == pytest.approx(5.0 / 2.0, rel=1e-6)  # instantaneous lead/lag ratio
    assert float(y[-1]) == pytest.approx(1.0, rel=1e-3)  # steady gain
    assert float(lead_lag(-1.0, gain=1.0, tau_lead=5.0, tau_lag=2.0)) == 0.0


def test_static_nonlinearities() -> None:
    assert float(saturate(5.0, 0.0, 1.0)) == 1.0
    assert float(saturate(-2.0, 0.0, 1.0)) == 0.0
    assert float(dead_band(0.3, 0.5)) == 0.0
    assert float(dead_band(1.0, 0.5)) == pytest.approx(0.5)
    assert float(rate_limit(10.0, 2.0)) == 2.0
    assert float(rate_limit(-10.0, 2.0)) == -2.0


# --------------------------------------------------------------------------- #
# PID controller algebra
# --------------------------------------------------------------------------- #
def test_p_only_output_is_proportional() -> None:
    c = PID(kc=2.0, u_bias=0.5)
    state = c.init_state(0.0)
    # reverse acting: u = bias + kc (sp - pv)
    assert float(c.output(state, setpoint=3.0, pv=1.0)) == pytest.approx(0.5 + 2.0 * 2.0)


def test_direct_action_flips_sign() -> None:
    rev = PID(kc=1.0, tau_i=jnp.inf, direction="reverse")
    dir_ = PID(kc=1.0, tau_i=jnp.inf, direction="direct")
    s = rev.init_state(0.0)
    assert float(rev.output(s, 2.0, 0.0)) == pytest.approx(2.0)
    assert float(dir_.output(s, 2.0, 0.0)) == pytest.approx(-2.0)


def test_init_state_is_bumpless() -> None:
    c = pi(kc=1.0, tau_i=5.0, u_bias=0.0)
    state = c.init_state(pv0=2.0, u0=0.7)
    # At sp = pv = pv0 the initial output equals the requested u0.
    assert float(c.output(state, setpoint=2.0, pv=2.0)) == pytest.approx(0.7)


def test_pi_eliminates_steady_state_offset_on_first_order_plant() -> None:
    c = pi(kc=1.0, tau_i=3.0)
    kp, taup, sp = 2.0, 5.0, 1.0

    def rhs(t: jnp.ndarray, st: dict, th: None) -> dict:
        y, ic = st["y"], st["c"]
        u = c.output(ic, sp, y)
        return {"y": (-y + kp * u) / taup, "c": c.derivative(ic, sp, y)}

    ts = jnp.linspace(0.0, 80.0, 401)
    st0 = {"y": jnp.asarray(0.0), "c": c.init_state(0.0)}
    traj = odeint(rhs, st0, ts, method="rk4", substeps=4)
    assert float(traj["y"][-1]) == pytest.approx(sp, abs=1e-3)  # zero offset


def test_back_calculation_limits_windup_when_saturated() -> None:
    c = pi(kc=1.0, tau_i=2.0, u_min=0.0, u_max=1.0)
    state = c.init_state(0.0)
    # Huge error drives the unsaturated output well past u_max -> output saturates.
    assert float(c.output(state, setpoint=100.0, pv=0.0)) == pytest.approx(1.0)
    di = c.derivative(state, setpoint=100.0, pv=0.0).i
    ki_e = c._ki() * (100.0 - 0.0)
    # Anti-windup subtracts a positive tracking term, so di is below ki*e.
    assert float(di) < float(ki_e)


def test_derivative_acts_on_measurement_not_setpoint() -> None:
    # gamma=0: a setpoint change must not change the derivative term (no kick).
    c = PID(kc=1.0, tau_i=jnp.inf, tau_d=2.0, beta=1.0, gamma=0.0)
    state = c.init_state(0.0)
    u_lo = c._unsaturated(state, setpoint=1.0, pv=0.5)
    u_hi = c._unsaturated(state, setpoint=2.0, pv=0.5)
    # The whole difference is the proportional setpoint term kc*beta*dsp = 1.0.
    assert float(u_hi - u_lo) == pytest.approx(1.0, rel=1e-9)


def test_pid_gains_are_differentiable_pytree() -> None:
    def loss(kc: jnp.ndarray) -> jnp.ndarray:
        c = pi(kc=kc, tau_i=4.0)
        return c.output(c.init_state(0.0), 1.0, 0.0)

    assert float(jax.grad(loss)(jnp.asarray(2.0))) == pytest.approx(1.0, rel=1e-9)


def test_pi_tau_i_gradient_is_finite_regression() -> None:
    """Regression: the anti-windup tracking time must not poison the tau_i gradient.

    A bare ``sqrt(tau_i * tau_d)`` in the auto tracking-time made ``d/dtau_i`` NaN
    for a PI controller (tau_d = 0) via ``jnp.where``'s unselected branch.
    """
    ts = jnp.linspace(0.0, 40.0, 201)
    kp, taup, sp = 2.0, 5.0, 1.0

    def closed_loop_iae(gains: dict) -> jnp.ndarray:
        c = pi(kc=gains["kc"], tau_i=gains["tau_i"], u_min=-10.0, u_max=10.0)

        def rhs(t: jnp.ndarray, st: dict, th: None) -> dict:
            y, ic = st["y"], st["c"]
            u = c.output(ic, sp, y)
            return {"y": (-y + kp * u) / taup, "c": c.derivative(ic, sp, y)}

        st0 = {"y": jnp.asarray(0.0), "c": c.init_state(0.0)}
        traj = odeint(rhs, st0, ts, method="rk4", substeps=3)
        return iae(ts, traj["y"], sp)

    grads = jax.grad(closed_loop_iae)({"kc": jnp.asarray(0.5), "tau_i": jnp.asarray(8.0)})
    assert jnp.isfinite(grads["kc"])
    assert jnp.isfinite(grads["tau_i"])


# --------------------------------------------------------------------------- #
# Time-domain metrics
# --------------------------------------------------------------------------- #
def test_error_integrals_on_constant_offset() -> None:
    t = jnp.linspace(0.0, 10.0, 1001)
    y = jnp.zeros_like(t)  # never reaches sp = 1
    assert float(iae(t, y, 1.0)) == pytest.approx(10.0, rel=1e-6)
    assert float(ise(t, y, 1.0)) == pytest.approx(10.0, rel=1e-6)
    assert float(itae(t, y, 1.0)) == pytest.approx(50.0, rel=1e-6)  # integral t dt = 50


def test_overshoot_and_settling_on_second_order() -> None:
    t = jnp.linspace(0.0, 40.0, 2000)
    y = second_order_step(t, gain=1.0, wn=1.0, zeta=0.3)
    os = float(overshoot(y, 1.0))
    analytic = float(jnp.exp(-0.3 * jnp.pi / jnp.sqrt(1 - 0.3**2)))
    assert os == pytest.approx(analytic, rel=0.05)
    assert float(settling_time(t, y, 1.0, tol=0.02)) > 0.0
    # A first-order lag enters the band after ln(50) time constants, between two samples.
    grid = jnp.linspace(0.0, 50.0, 101)
    lag = first_order_step(grid, 1.0, 5.0)
    assert float(settling_time(grid, lag, 1.0)) == pytest.approx(
        5.0 * float(jnp.log(50.0)), abs=0.02
    )
    assert jnp.isnan(settling_time(grid[:20], lag[:20], 1.0))  # the record ends too soon
    assert float(settling_time(grid, -lag, -1.0)) == pytest.approx(19.56, abs=0.02)
    assert float(rise_time(t, y, 1.0)) > 0.0


def test_step_info_bundle() -> None:
    t = jnp.linspace(0.0, 40.0, 2000)
    y = second_order_step(t, 1.0, 1.0, 0.5)
    info = step_info(t, y, 1.0)
    assert float(info.overshoot) > 0.0
    assert float(info.steady_state_error) == pytest.approx(0.0, abs=1e-2)
    assert float(info.iae) > 0.0


@pytest.mark.parametrize("start", [5.0, 5.0 + 1e-7])
def test_step_info_of_a_disturbance_response(start: float) -> None:
    # A pulse h x exp(1 - x), which peaks at h after one time constant.
    t = jnp.linspace(0.0, 60.0, 1201)
    for height in (3.0, -3.0):
        y = 5.0 + height * (t / 5.0) * jnp.exp(1.0 - t / 5.0)
        info = step_info(t, y.at[0].set(start), 5.0)
        assert float(info.peak_deviation) == pytest.approx(3.0, rel=1e-6)
        assert float(info.peak_time) == pytest.approx(5.0)
        gap = 3.0 * (info.settling_time / 5.0) * jnp.exp(1.0 - info.settling_time / 5.0)
        assert float(gap) == pytest.approx(0.02 * 3.0, rel=1e-3)
        assert jnp.isnan(info.overshoot) and jnp.isnan(info.rise_time)
        wider = settling_time(t, y, 5.0, size=6.0)
        assert float(wider) < float(info.settling_time)
    still = step_info(t, jnp.full_like(t, 5.0), 5.0)
    assert float(still.settling_time) == 0.0 and float(still.peak_deviation) == 0.0


# --------------------------------------------------------------------------- #
# Linearization and state-space analysis
# --------------------------------------------------------------------------- #
def test_linearize_recovers_second_order_poles_and_gain() -> None:
    wn, zeta, gain = 2.0, 0.4, 3.0
    a, b, c, _d = second_order_ss(gain, wn, zeta)

    def rhs(x: jnp.ndarray, u: jnp.ndarray, th: None) -> jnp.ndarray:
        return a @ x + b @ jnp.atleast_1d(u)

    ss = linearize(rhs, jnp.zeros(2), jnp.zeros(1), output=lambda x, u, th: c @ x)
    pol = poles(ss)
    expected = jnp.array(
        [-zeta * wn + 1j * wn * jnp.sqrt(1 - zeta**2), -zeta * wn - 1j * wn * jnp.sqrt(1 - zeta**2)]
    )
    assert jnp.allclose(jnp.sort_complex(pol), jnp.sort_complex(expected), atol=1e-8)
    assert float(dc_gain(ss)[0, 0]) == pytest.approx(gain, rel=1e-8)
    assert bool(is_stable(ss))


def test_second_order_block_is_controllable_and_observable() -> None:
    a, b, c, _d = second_order_ss(1.0, 1.0, 0.5)

    def rhs(x: jnp.ndarray, u: jnp.ndarray, th: None) -> jnp.ndarray:
        return a @ x + b @ jnp.atleast_1d(u)

    ss = linearize(rhs, jnp.zeros(2), jnp.zeros(1), output=lambda x, u, th: c @ x)
    assert bool(is_controllable(ss))
    assert bool(is_observable(ss))


def test_first_order_ss_dc_gain() -> None:
    a, b, c, _d = first_order_ss(gain=4.0, tau=2.0)

    def rhs(x: jnp.ndarray, u: jnp.ndarray, th: None) -> jnp.ndarray:
        return a @ x + b @ jnp.atleast_1d(u)

    ss = linearize(rhs, jnp.zeros(1), jnp.zeros(1), output=lambda x, u, th: c @ x)
    assert float(dc_gain(ss)[0, 0]) == pytest.approx(4.0, rel=1e-8)


# --------------------------------------------------------------------------- #
# FOPDT identification and tuning rules
# --------------------------------------------------------------------------- #
def test_fit_fopdt_recovers_known_model() -> None:
    t = jnp.linspace(0.0, 60.0, 300)
    y = fopdt_step(t, gain=2.5, tau=8.0, dead_time=3.0)
    model = fit_fopdt(t, y)
    assert float(model.gain) == pytest.approx(2.5, rel=1e-3)
    assert float(model.tau) == pytest.approx(8.0, rel=2e-2)
    assert float(model.dead_time) == pytest.approx(3.0, rel=5e-2)


def test_tuning_rules_give_positive_sane_gains() -> None:
    model = FOPDTModel(gain=jnp.asarray(2.0), tau=jnp.asarray(10.0), dead_time=jnp.asarray(1.0))
    for rule in (ziegler_nichols, cohen_coon, amigo):
        c = rule(model, controller="PI")
        assert float(c.kc) > 0.0
        assert float(c.tau_i) > 0.0
    imc = imc_tuning(model, controller="PI")
    # IMC integral time equals the process time constant for a PI controller.
    assert float(imc.tau_i) == pytest.approx(10.0, rel=1e-6)


def test_imc_smaller_tau_c_is_more_aggressive() -> None:
    model = FOPDTModel(gain=jnp.asarray(1.0), tau=jnp.asarray(5.0), dead_time=jnp.asarray(1.0))
    fast = imc_tuning(model, tau_c=0.5, controller="PI")
    slow = imc_tuning(model, tau_c=10.0, controller="PI")
    assert float(fast.kc) > float(slow.kc)


def test_fit_fopdt_works_in_any_units_and_differentiates() -> None:
    t = jnp.linspace(0.0, 1.0, 200)

    @jax.jit
    def fit(y: jax.Array, scale: jax.Array) -> FOPDTModel:
        return fit_fopdt(t * scale, y)

    for gain, scale in ((-2.5, 60.0), (1e-6, 3600.0), (1e6, 1e-3)):
        model = fit(3.0 + fopdt_step(t, gain, 0.13, 0.052), scale)
        assert float(model.gain) == pytest.approx(gain, rel=1e-6)
        assert float(model.tau) == pytest.approx(0.13 * scale, rel=1e-6)
        assert float(model.dead_time) == pytest.approx(0.052 * scale, rel=1e-6)
    assert bool(jnp.isnan(fit(jnp.ones(200), 1.0).tau))

    # Moving along the model family moves the fit by the same amount.
    truth = jnp.array([2.0, 0.13, 0.052])
    data, tangents = jax.jvp(lambda th: fopdt_step(t, *th), (truth,), (jnp.array([1.0, 0.5, 0.2]),))
    _, moved = jax.jvp(lambda y: jnp.stack(fit(y, 1.0)), (data,), (tangents,))
    assert jnp.allclose(moved, jnp.array([1.0, 0.5, 0.2]), atol=1e-6)
    pulled = jax.grad(lambda y: fit(y, 1.0).tau)(data)
    assert float(pulled @ tangents) == pytest.approx(0.5, abs=1e-6)


# --------------------------------------------------------------------------- #
# Damping, sampling, saturation, and scaling
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("zeta", [0.0, 0.99, 0.999, 1.0, 1.001, 1.01, 3.0])
def test_second_order_step_is_differentiable_in_damping(zeta: float) -> None:
    def response(z: jax.Array) -> jax.Array:
        return second_order_step(2.0, 1.0, 1.0, z)

    def rhs(t: jax.Array, y: jax.Array, _: None) -> jax.Array:
        return jnp.array([y[1], 1.0 - y[0] - 2.0 * zeta * y[1]])

    exact = odeint(rhs, jnp.zeros(2), jnp.array([0.0, 2.0]), method="dopri5", substeps=200)
    assert float(response(zeta)) == pytest.approx(float(exact[-1, 0]), abs=1e-10)
    slope = (response(zeta + 1e-5) - response(zeta - 1e-5)) / 2e-5
    assert float(slope) < -0.05
    assert float(jax.grad(response)(zeta)) == pytest.approx(float(slope), rel=1e-6)


def test_overdamped_step_does_not_overflow() -> None:
    assert float(second_order_step(1e4, 2.0, 1.0, 5.0)) == pytest.approx(2.0)


def test_proportional_controller_has_no_memory_of_saturation() -> None:
    c = PID(kc=1.0, u_min=0.0, u_max=1.0)
    state = c.init_state(0.0)
    for _ in range(20):
        _, state = c.step(state, 100.0, 0.0, 0.1)
    assert float(c.output(state, 0.5, 0.0)) == pytest.approx(0.5)


def test_setpoint_weights_start_bumpless_and_leave_no_bias() -> None:
    c = PID(kc=2.0, tau_i=5.0, tau_d=1.0, beta=0.5, gamma=0.7, direction="direct")
    assert float(c.output(c.init_state(3.0, u0=0.7), 3.0, 3.0)) == pytest.approx(0.7)
    # With no error for a long time, a PD controller returns to its bias.
    pd = PID(kc=1.0, tau_d=2.0, gamma=1.0, u_bias=0.3)
    state = pd.init_state(0.0)
    for _ in range(500):
        u, state = pd.step(state, 1.0, 1.0, 0.05)
    assert float(u) == pytest.approx(0.3, abs=1e-6)


def test_discrete_step_is_stable_at_a_long_sample_time() -> None:
    # The sample time is 100 filter time constants and 5 tracking time constants.
    c = PID(kc=1.0, tau_i=10.0, tau_d=0.1, tau_t=0.2, u_min=-5.0, u_max=5.0)
    state = c.init_state(0.0)
    for k in range(200):
        _, state = c.step(state, 1.0, 0.5 * (k % 2), 1.0)
    assert abs(float(state.x_d)) <= 0.5
    assert abs(float(state.i)) <= 10.0


def test_pid_rejects_an_unknown_direction() -> None:
    with pytest.raises(ValueError, match="direction"):
        PID(kc=1.0, direction="revrese")
    with pytest.raises(ValueError, match="n_filter"):
        PID(kc=1.0, n_filter=0.0)


def test_controllability_does_not_depend_on_units() -> None:
    # Six slow tanks in series: controllable from the first, observable from the last.
    a = 1e-4 * (jnp.eye(6, k=-1) - jnp.eye(6))
    units = 10.0 ** jnp.arange(6)
    chain = StateSpace(
        a=units[:, None] * a / units,
        b=units[:, None] * 1e-4 * jnp.eye(6)[:, :1],
        c=jnp.eye(6)[5:] / units,
        d=jnp.zeros((1, 1)),
    )
    assert bool(is_controllable(chain))
    assert bool(is_observable(chain))
    assert not bool(is_controllable(chain._replace(b=jnp.eye(6)[:, 5:])))
    assert not bool(is_observable(chain._replace(c=jnp.eye(6)[:1])))


def test_bode_phase_is_continuous() -> None:
    a = 1.0 * (jnp.eye(4, k=-1) - jnp.eye(4))
    chain = StateSpace(a=a, b=jnp.eye(4)[:, :1], c=jnp.eye(4)[3:], d=jnp.zeros((1, 1)))
    omega = jnp.logspace(-3, 3, 200)
    _, phase = bode(chain, omega)
    assert jnp.allclose(phase, -4.0 * jnp.degrees(jnp.arctan(omega)), atol=1e-6)
    with pytest.raises(ValueError, match="one input and one output"):
        bode(chain._replace(d=jnp.zeros((2, 1)), c=jnp.eye(4)[:2]), omega)


def test_linearize_checks_its_shapes() -> None:
    with pytest.raises(ValueError, match="1-D"):
        linearize(lambda y, u, th: -y, jnp.asarray(1.0), 0.0)
    with pytest.raises(ValueError, match="derivative of shape"):
        linearize(lambda y, u, th: y[:1], jnp.ones(2), 0.0)


def test_a_failed_response_has_no_settling_or_peak_time() -> None:
    t = jnp.arange(5.0)
    for y in ([1.0, jnp.nan, jnp.nan, jnp.nan, jnp.nan], [0.0, 1.0, 1.0, jnp.nan, jnp.nan]):
        info = step_info(t, jnp.array(y), 1.0)
        assert all(jnp.isnan(value) for value in info[:-1])
        assert jnp.isnan(settling_time(t, jnp.array(y), 1.0, size=1.0))
