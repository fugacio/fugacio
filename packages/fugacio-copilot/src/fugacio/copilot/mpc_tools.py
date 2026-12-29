"""Copilot tools for advanced process control (MPC + state estimation).

These expose `fugacio.sim.mpc` to the LLM design agent as deterministic,
JSON-in/JSON-out calculations over a *linear state-space* plant ``x+ = A x + B u``,
``y = C x``:

* ``lqr_design``: the infinite-horizon LQR gain and closed-loop poles for given
  state/input weights (discrete or continuous);
* ``kalman_design``: the steady-state Kalman filter gain, error covariance and
  estimator poles for given process/measurement noise;
* ``simulate_mpc``: run a constrained, offset-free linear MPC in closed loop
  against a setpoint (optionally with a constant output disturbance) and report the
  response/input trajectories and step metrics;
* ``tune_mpc_weights``: descend the closed-loop tracking cost on the MPC weights
  themselves, exploiting the differentiability of the controller's own QP.

Matrices are passed as nested lists; weights may be a scalar, a per-channel list
(diagonal), or a full matrix. Everything returned is plain Python (floats / lists)
so it serializes trivially for function calling.
"""

from __future__ import annotations

from typing import Any

import jax.numpy as jnp
from jax import Array

from fugacio.copilot.dynamics_tools import response_metrics, unsettled_note
from fugacio.copilot.registry import (
    JsonDict,
    ToolSpec,
    integer,
    number,
    numbers,
    parameters,
    positive,
)
from fugacio.sim import (
    StateSpace,
    closed_loop_cost,
    constant_setpoint,
    dlqr,
    kalman_gain,
    linear_feedback,
    linear_mpc,
    lqr,
    simulate_closed_loop,
    tune_mpc,
)


# --------------------------------------------------------------------------- #
# Input parsing
# --------------------------------------------------------------------------- #
def _matrix(value: Any, name: str, rows: int | None = None, columns: int | None = None) -> Array:
    """Check the shape of a matrix, and return it.

    Raises:
        ValueError: If the rows differ in length or the shape doesn't fit the model.
    """
    if len({len(row) for row in value}) != 1:
        raise ValueError(f"every row of {name} must have the same length")
    shape = (len(value), len(value[0]))
    wanted = (rows or shape[0], columns or shape[1])
    if shape != wanted:
        raise ValueError(
            f"{name} must be {wanted[0]} by {wanted[1]} to fit the other matrices, not "
            f"{shape[0]} by {shape[1]}"
        )
    return jnp.asarray(value, dtype=float)


def _weight(value: Any, name: str, dim: int, *, definite: bool) -> Array:
    """A symmetric weight from a number, a diagonal, or a full matrix.

    Raises:
        ValueError: If it isn't one of those, doesn't fit, or isn't positive (definite if
            ``definite``, otherwise semidefinite).
    """
    try:
        arr = jnp.asarray(value, dtype=float)
    except (TypeError, ValueError):
        arr = jnp.zeros((0,) * 3)
    if arr.shape == ():
        arr = arr * jnp.eye(dim)
    elif arr.shape == (dim,):
        arr = jnp.diag(arr)
    if arr.shape != (dim, dim) or not bool(jnp.allclose(arr, arr.T)):
        raise ValueError(
            f"{name} must be a number, a list of {dim}, or a symmetric {dim} by {dim} matrix"
        )
    least = float(jnp.min(jnp.linalg.eigvalsh(arr)))
    if not (least > 0.0 if definite else least >= -1e-12):
        raise ValueError(f"{name} must be positive {'definite' if definite else 'semidefinite'}")
    return arr


def _state_space(a: Any, b: Any, c: Any) -> StateSpace:
    n = len(a)
    a_m = _matrix(a, "a", n, n)
    b_m = _matrix(b, "b", n)
    c_m = _matrix(c, "c", None, n)
    return StateSpace(a=a_m, b=b_m, c=c_m, d=jnp.zeros((c_m.shape[0], b_m.shape[1])))


def _per_output(values: Any, name: str, outputs: int) -> Array:
    """A list with one number for each output."""
    if len(values) != outputs:
        raise ValueError(f"{name} needs one entry for each of the {outputs} outputs in c")
    return jnp.asarray(values, dtype=float)


def _input_limits(u_min: float | None, u_max: float | None) -> JsonDict:
    """Input limits that the resting plant, with inputs of zero, respects."""
    if (
        (u_min or 0.0) > 0.0
        or (0.0 if u_max is None else u_max) < 0.0
        or (u_min is not None and u_min == u_max)
    ):
        raise ValueError(
            "u_min must be zero or below and u_max zero or above, because inputs are measured "
            "from the operating point, and the two must differ"
        )
    given = {"u_min": u_min, "u_max": u_max}
    return {key: value for key, value in given.items() if value is not None}


def _check_time(continuous: bool, dt: float | None) -> None:
    if continuous and dt is None:
        raise ValueError("a continuous model needs a sample time dt (s)")


def _poles(matrix: Array, *, continuous: bool) -> tuple[list[float], bool]:
    """Eigenvalue diagnostics: magnitudes (discrete) or real parts (continuous), and stability."""
    eig = jnp.linalg.eigvals(matrix)
    if continuous:
        parts = [float(v) for v in jnp.real(eig)]
        return parts, bool(jnp.max(jnp.real(eig)) < 0.0)
    mags = [float(v) for v in jnp.abs(eig)]
    return mags, bool(jnp.max(jnp.abs(eig)) < 1.0)


# --------------------------------------------------------------------------- #
# Tool implementations
# --------------------------------------------------------------------------- #
def _lqr_design(
    a: Any,
    b: Any,
    q: Any,
    r: Any,
    continuous: bool = False,
) -> JsonDict:
    """Infinite-horizon LQR gain ``u = -K x`` and the closed-loop poles."""
    n = len(a)
    a_m = _matrix(a, "a", n, n)
    b_m = _matrix(b, "b", n)
    q_m = _weight(q, "q", n, definite=False)
    r_m = _weight(r, "r", b_m.shape[1], definite=True)
    if continuous:
        k, x = lqr(a_m, b_m, q_m, r_m)
    else:
        k, x = dlqr(a_m, b_m, q_m, r_m)
    _check_riccati(k, x, "the plant has an unstable state that no input reaches")
    poles, stable = _poles(a_m - b_m @ k, continuous=continuous)
    key = "pole_real_parts" if continuous else "pole_magnitudes"
    return {
        "gain": k.tolist(),
        "cost_to_go": x.tolist(),
        key: poles,
        "stable": stable,
        "continuous": bool(continuous),
    }


def _kalman_design(
    a: Any,
    c: Any,
    process_noise: Any,
    measurement_noise: Any,
) -> JsonDict:
    """Steady-state Kalman gain, prior error covariance and estimator poles."""
    n = len(a)
    a_m = _matrix(a, "a", n, n)
    c_m = _matrix(c, "c", None, n)
    qn = _weight(process_noise, "process_noise", n, definite=False)
    rn = _weight(measurement_noise, "measurement_noise", c_m.shape[0], definite=True)
    gain, cov = kalman_gain(a_m, c_m, qn, rn)
    _check_riccati(gain, cov, "the plant has an unstable state that no output shows")
    # Prior estimation-error dynamics e_{k+1} = A (I - L C) e_k.
    poles, stable = _poles(a_m @ (jnp.eye(n) - gain @ c_m), continuous=False)
    return {
        "gain": gain.tolist(),
        "error_covariance": cov.tolist(),
        "estimator_pole_magnitudes": poles,
        "stable": stable,
    }


def _check_riccati(gain: Array, solution: Array, cause: str) -> None:
    """Raise if the Riccati equation has no finite solution, and say why."""
    finite = bool(jnp.all(jnp.isfinite(gain)) and jnp.all(jnp.isfinite(solution)))
    if not finite or float(jnp.max(jnp.abs(solution))) > 1e15:
        raise ValueError(f"the design has no solution; probably {cause}")


def _thin(values: Array, points: int) -> list[float]:
    n = values.shape[0]
    idx = jnp.linspace(0, n - 1, min(int(points), n)).round().astype(int)
    return [float(values[i]) for i in idx]


def _build_mpc(
    model: StateSpace,
    q: Any,
    r: Any,
    horizon: int,
    control_horizon: int | None,
    s_du: float,
    constraints: JsonDict,
    discretize: bool,
    dt: float | None,
) -> Any:
    return linear_mpc(
        model,
        q=q,
        r=r,
        horizon=int(horizon),
        control_horizon=control_horizon,
        s_du=s_du,
        dt=dt,
        discretize=discretize,
        u_min=constraints.get("u_min", -jnp.inf),
        u_max=constraints.get("u_max", jnp.inf),
        du_max=constraints.get("du_max", jnp.inf),
        disturbance="output",
    )


def _simulate_mpc(
    a: Any,
    b: Any,
    c: Any,
    q: Any,
    r: Any,
    setpoint: Any,
    horizon: int = 15,
    control_horizon: int | None = None,
    s_du: float = 0.0,
    n_steps: int = 60,
    continuous: bool = False,
    dt: float | None = None,
    disturbance: Any | None = None,
    u_min: float | None = None,
    u_max: float | None = None,
    du_max: float | None = None,
    points: int = 41,
) -> JsonDict:
    """Simulate a constrained, offset-free linear MPC in closed loop to a setpoint."""
    _check_time(continuous, dt)
    if control_horizon is not None and control_horizon > horizon:
        raise ValueError(f"control_horizon must be at most the horizon of {horizon}")
    model = _state_space(a, b, c)
    n = model.a.shape[0]
    p = model.c.shape[0]
    q = _weight(q, "q", p, definite=False)
    r = _weight(r, "r", model.b.shape[1], definite=True)
    constraints = _input_limits(u_min, u_max)
    if du_max is not None:
        constraints["du_max"] = du_max
    mpc = _build_mpc(model, q, r, horizon, control_horizon, s_du, constraints, continuous, dt)
    sp = _per_output(setpoint, "setpoint", p)
    dist = _per_output([0.0] * p if disturbance is None else disturbance, "disturbance", p)
    a_d = jnp.asarray(mpc.a, dtype=float)
    b_d = jnp.asarray(mpc.b, dtype=float)
    c_d = jnp.asarray(mpc.c, dtype=float)

    def plant(x: Array, u: Array) -> Array:
        return a_d @ x + b_d @ u

    def measure(x: Array) -> Array:
        return c_d @ x + dist

    step, ctrl0 = linear_feedback(mpc, jnp.zeros(n))
    loop = simulate_closed_loop(
        plant,
        step,
        jnp.zeros(n),
        ctrl0,
        constant_setpoint(sp, int(n_steps)),
        dt=float(mpc.dt),
        measure=measure,
    )
    t = loop.t
    outputs = loop.outputs
    # An output that should stay put is judged against the largest step of the others.
    scale = float(jnp.max(jnp.abs(sp - outputs[0]))) or 1.0
    metrics = []
    notes = []
    for j in range(p):
        target = float(sp[j])
        own_step = abs(target - float(outputs[0, j]))
        info = response_metrics(t, outputs[:, j], target, scale=own_step or scale)
        metrics.append({"output": j, **info})
        if not info["settled"]:
            notes.append(unsettled_note(info, target, f"y[{j}]"))
    limits = _active_limits(loop.inputs[-1], constraints)
    if notes and limits:
        notes.append(
            f"At the end, {' and '.join(limits)}, so the controller can't push further. "
            "Widen the limit, or choose a setpoint within reach."
        )
    elif notes:
        notes.append("Try more steps, or a smaller input weight r.")
    result: JsonDict = {
        "time_s": _thin(t, points),
        "outputs": [_thin(outputs[:, j], points) for j in range(p)],
        "inputs": [_thin(loop.inputs[:, k], points) for k in range(model.b.shape[1])],
        "setpoint": [float(v) for v in sp],
        "final_output": [float(v) for v in outputs[-1]],
        "active_input_limits": limits,
        "settled": all(m["settled"] for m in metrics),
        "metrics": metrics,
    }
    if notes:
        result["note"] = " ".join(notes)
    return result


def _active_limits(u: Array, constraints: JsonDict) -> list[str]:
    """Which input limits hold the inputs ``u`` in place, in words."""
    active = []
    for k, value in enumerate(u.tolist()):
        for key, side in (("u_min", "lower"), ("u_max", "upper")):
            limit = constraints.get(key)
            if limit is not None and abs(value - limit) <= 1e-4 * max(1.0, abs(limit)):
                active.append(f"u[{k}] is at its {side} limit of {limit:g}")
    return active


def _tune_mpc_weights(
    a: Any,
    b: Any,
    c: Any,
    setpoint: Any,
    q0: float = 1.0,
    r0: float = 1.0,
    horizon: int = 12,
    n_steps: int = 40,
    effort_weight: float = 0.0,
    continuous: bool = False,
    dt: float | None = None,
    u_min: float | None = None,
    u_max: float | None = None,
    max_iter: int = 20,
) -> JsonDict:
    """Tune scalar output/input MPC weights ``(q, r)`` to minimize closed-loop cost.

    Descends the tracking ISE (plus an optional input-effort term) on the log of the
    weights (the gradient flows through the controller's own QP) and reports the
    cost before and after.
    """
    _check_time(continuous, dt)
    model = _state_space(a, b, c)
    n = model.a.shape[0]
    sp = _per_output(setpoint, "setpoint", model.c.shape[0])
    constraints = _input_limits(u_min, u_max)

    def simulate(log_w: Array) -> Any:
        mpc = _build_mpc(
            model,
            jnp.exp(log_w[0]),
            jnp.exp(log_w[1]),
            horizon,
            None,
            0.0,
            constraints,
            continuous,
            dt,
        )
        a_d = jnp.asarray(mpc.a, dtype=float)
        b_d = jnp.asarray(mpc.b, dtype=float)
        c_d = jnp.asarray(mpc.c, dtype=float)
        step, ctrl0 = linear_feedback(mpc, jnp.zeros(n))
        return simulate_closed_loop(
            lambda x, u: a_d @ x + b_d @ u,
            step,
            jnp.zeros(n),
            ctrl0,
            constant_setpoint(sp, int(n_steps)),
            measure=lambda x: c_d @ x,
        )

    def perf(loop: Any) -> Array:
        return closed_loop_cost(loop, error_weight=1.0, effort_weight=float(effort_weight))

    start = jnp.array([jnp.log(float(q0)), jnp.log(float(r0))])
    cost0 = float(perf(simulate(start)))
    res = tune_mpc(simulate, start, performance=perf, method="bfgs", max_iter=int(max_iter))
    cost1 = float(perf(simulate(res.x)))
    return {
        "initial": {"q": float(q0), "r": float(r0), "cost": cost0},
        "tuned": {
            "q": float(jnp.exp(res.x[0])),
            "r": float(jnp.exp(res.x[1])),
            "cost": cost1,
        },
        "iterations": int(res.n_iter),
        "improved": bool(cost1 <= cost0 + 1e-9),
    }


# --------------------------------------------------------------------------- #
# Registry
# --------------------------------------------------------------------------- #
def mpc_tool_specs() -> list[ToolSpec]:
    """Tools for LQR, Kalman filters, and model predictive control.

    Returns:
        The tools.
    """

    def matrix(description: str) -> JsonDict:
        return {
            "type": "array",
            "items": numbers("One row", high=50),
            "minItems": 1,
            "maxItems": 50,
            "description": f"{description}, as a list of rows",
        }

    def weight(description: str) -> JsonDict:
        return {
            "description": (
                f"{description}: a number for every channel, a list with one for each, or a "
                "full matrix as a list of rows"
            )
        }

    a = {"a": matrix("State matrix A (n by n)")}
    b = {"b": matrix("Input matrix B (n by m)")}
    c = {"c": matrix("Output matrix C (p by n)")}
    setpoint = {"setpoint": numbers("Setpoint of each output, from zero", high=50)}
    simulation: JsonDict = {
        "continuous": {
            "type": "boolean",
            "description": "Whether A and B describe dx/dt instead of the next sample",
        },
        "dt": positive("Sample time (s, default 1); a continuous model needs it"),
        "u_min": number("Lowest value of each input, zero or below"),
        "u_max": number("Highest value of each input, zero or above"),
    }
    return [
        ToolSpec(
            name="lqr_design",
            description=(
                "Infinite-horizon LQR state feedback u = -K x for a linear state-space model. "
                "Returns the gain, the Riccati cost-to-go, and the closed-loop poles "
                "(magnitudes in discrete time, real parts in continuous time)."
            ),
            parameters=parameters(
                a | b | {"q": weight("State weight Q"), "r": weight("Input weight R")},
                {
                    "continuous": {
                        "type": "boolean",
                        "description": "Whether the model is in continuous time (default false)",
                    }
                },
            ),
            run=_lqr_design,
        ),
        ToolSpec(
            name="kalman_design",
            description=(
                "Steady-state Kalman filter for x+ = A x + w, y = C x + v. Returns the update "
                "gain, the covariance of the predicted state, and the estimator's poles."
            ),
            parameters=parameters(
                a
                | c
                | {
                    "process_noise": weight("Covariance of w"),
                    "measurement_noise": weight("Covariance of v"),
                }
            ),
            run=_kalman_design,
        ),
        ToolSpec(
            name="simulate_mpc",
            description=(
                "Simulate a constrained linear model predictive controller that takes a plant "
                "from rest to an output setpoint, optionally against a constant output "
                "disturbance that it doesn't measure. It removes the steady-state offset "
                "unless an input limit is active, so check 'settled' and 'note'. Returns the "
                "trajectories and the step metrics (overshoot, settling time, IAE); the "
                "settling time is null if an output never settles."
            ),
            parameters=parameters(
                a
                | b
                | c
                | {"q": weight("Output weight Q"), "r": weight("Input weight R")}
                | setpoint,
                {
                    "horizon": integer("Prediction horizon (samples, default 15)", 1, 100),
                    "control_horizon": integer(
                        "Moves to optimize, at most horizon (default horizon)", 1, 100
                    ),
                    "s_du": number("Weight on input moves (default 0)", minimum=0),
                    "n_steps": integer("Samples to simulate (default 60)", 2, 1000),
                    "disturbance": numbers("Constant added to each measured output", high=50),
                    "du_max": positive("Largest input move in one sample"),
                    "points": integer("Samples to return (default 41)", 2, 201),
                    **simulation,
                },
            ),
            run=_simulate_mpc,
        ),
        ToolSpec(
            name="tune_mpc_weights",
            description=(
                "Tune a scalar output weight q and input weight r of the predictive controller "
                "by descending the integrated squared error of a setpoint step, plus an "
                "optional penalty on input effort. Returns the weights and the cost before and "
                "after."
            ),
            parameters=parameters(
                a | b | c | setpoint,
                {
                    "q0": positive("Output weight to start from (default 1)"),
                    "r0": positive("Input weight to start from (default 1)"),
                    "horizon": integer("Prediction horizon (samples, default 12)", 1, 50),
                    "n_steps": integer("Samples to simulate (default 40)", 2, 200),
                    "effort_weight": number("Penalty on squared input (default 0)", minimum=0),
                    "max_iter": integer("Iterations at most (default 20)", 1, 100),
                    **simulation,
                },
            ),
            run=_tune_mpc_weights,
        ),
    ]


__all__ = ["mpc_tool_specs"]
