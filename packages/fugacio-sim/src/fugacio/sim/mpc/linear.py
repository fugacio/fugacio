"""Linear and offset-free model predictive control.

Model predictive control replaces a fixed feedback law with an *optimization*
solved afresh every sample: predict the plant's response over a finite horizon,
choose the input sequence that minimizes a tracking-plus-effort cost subject to
the actuator and safety constraints, apply the first move, and repeat. It is the
workhorse of modern advanced process control precisely because it handles
multivariable interaction and hard constraints in one shot, which a PID loop
cannot.

This module builds the *condensed* QP (the optimizer decides the input sequence;
the states are eliminated by the prediction equations) so each step is a single
call to the differentiable `fugacio.sim.mpc.solve_qp_canonical`. Three pieces make it
production-grade rather than a textbook regulator:

* **A stabilizing terminal cost.** The terminal weight defaults to the discrete
  LQR cost-to-go (`fugacio.sim.mpc.dare`), so an *unconstrained* horizon-one
  controller reproduces the infinite-horizon LQR law exactly: the finite horizon
  inherits the LQR's nominal stability.
* **Offset-free tracking.** The model is augmented with a constant unmeasured
  disturbance, which a steady-state Kalman filter estimates. A steady-state target
  ``(x_ss, u_ss)`` is recomputed each step to cancel it, so the controlled outputs reach
  their setpoints with *zero steady-state error* under constant loads and plant/model
  mismatch. A setpoint that the input limits put out of reach still leaves an offset. So
  does a setpoint for more outputs than there are inputs, unless it's consistent.
* **Constraints.** Hard input magnitude and rate limits, plus optional *soft*
  output limits, whose slacks keep them from making the QP infeasible. The input
  limits can still conflict with each other, for example when the last input lies
  outside its limits by more than ``du_max``. The solve then fails, and says so.

Because the whole step is the differentiable QP, a gradient of a closed-loop
performance index flows straight through the controller's optimization (see
`fugacio.sim.mpc.tune_mpc`).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array
from jax.scipy.linalg import expm

from fugacio.sim.control.linearize import StateSpace
from fugacio.sim.mpc.riccati import _weight, dare, kalman_gain
from fugacio.sim.qp import _vector, solve_qp_canonical
from fugacio.thermo.diagnostics import SolveReport, nan_unless_converged, require_converged

ArrayLike = Array | float


def _to_floats(v: ArrayLike) -> list[float]:
    """Flatten a *static* bound (scalar or concrete array) to a list of Python floats.

    Constraint presence fixes the QP's structure, so it must be decided without a
    traced value: this reads the concrete bound (a scalar or array supplied by the
    caller, never a differentiated quantity) with pure Python so the controller can
    be *built inside* a traced function (e.g., gradient-based tuning via ``tune_mpc``).
    """
    data: Any = v.tolist() if hasattr(v, "tolist") else v  # concrete array -> Python floats
    if isinstance(data, (list, tuple)):
        return [x for item in data for x in _to_floats(item)]
    return [float(data)]


def _any_finite(v: ArrayLike) -> bool:
    """Whether *any* entry of a static bound is finite (a plain Python bool)."""
    return any(math.isfinite(x) for x in _to_floats(v))


# --------------------------------------------------------------------------- #
# Discretization
# --------------------------------------------------------------------------- #
def c2d(ss: StateSpace, dt: ArrayLike, *, method: str = "zoh") -> StateSpace:
    """Discretize a continuous `StateSpace` at sample time ``dt``.

    Zero-order-hold exactly via the matrix exponential of the augmented block
    ``[[A, B], [0, 0]]``: ``expm(.. * dt) = [[Ad, Bd], [0, I]]``. The output map
    ``(C, D)`` is unchanged. Differentiable in ``dt`` and the model matrices.

    Args:
        ss: The continuous system.
        dt: Sample time (s).
        method: ``"zoh"``, a zero-order hold, is the only one.

    Returns:
        The discrete system.
    """
    if method != "zoh":
        raise ValueError(f"unknown discretization method {method!r}; only 'zoh' is supported")
    a = jnp.asarray(ss.a, dtype=float)
    b = jnp.asarray(ss.b, dtype=float)
    n, m = a.shape[0], b.shape[1]
    upper = jnp.concatenate([a, b], axis=1)
    lower = jnp.zeros((m, n + m))
    block = jnp.concatenate([upper, lower], axis=0)
    # The default of 16 squarings gives NaN once a time constant is a few hundred thousand
    # times shorter than the sample time.
    phi = expm(block * jnp.asarray(dt, dtype=float), max_squarings=60)
    ad = phi[:n, :n]
    bd = phi[:n, n:]
    return StateSpace(
        a=ad, b=bd, c=jnp.asarray(ss.c, dtype=float), d=jnp.asarray(ss.d, dtype=float)
    )


# --------------------------------------------------------------------------- #
# Prediction matrices (condensed)
# --------------------------------------------------------------------------- #
class _Prediction(NamedTuple):
    """Predictions ``x_1 .. x_Np`` as affine functions of ``x_0``, ``d``, and the moves."""

    phi: Array  # (Np, n, n)      state to state
    delta: Array  # (Np, n, nd)   disturbance to state
    gamma: Array  # (Np, n, Nc*m)  moves to state
    d_diff: Array  # (Nc*m, Nc*m)  first-difference (move) operator


def _prediction(a: Array, b: Array, bd: Array, n_pred: int, n_ctrl: int) -> _Prediction:
    """Build the condensed prediction and move-difference matrices for the horizon."""
    n, m = b.shape

    def power(p: Array, _: Any) -> tuple[Array, Array]:
        return a @ p, p

    last, powers = jax.lax.scan(power, jnp.eye(n), None, length=n_pred)  # A^0 .. A^(Np-1)
    phi = jnp.concatenate([powers[1:], last[None]])
    delta = jnp.cumsum(powers @ bd, axis=0)
    # The input at time t reaches x_i through A^(i-1-t) B, and is move min(t, Nc - 1).
    lag = jnp.arange(n_pred)[:, None] - jnp.arange(n_pred)[None, :]
    impulse = jnp.where((lag >= 0)[..., None, None], (powers @ b)[jnp.maximum(lag, 0)], 0.0)
    held = jnp.sum(impulse[:, n_ctrl - 1 :], axis=1, keepdims=True)
    blocks = jnp.concatenate([impulse[:, : n_ctrl - 1], held], axis=1)  # (Np, Nc, n, m)
    gamma = blocks.transpose(0, 2, 1, 3).reshape(n_pred, n, n_ctrl * m)
    d_diff = jnp.eye(n_ctrl * m) - jnp.eye(n_ctrl * m, k=-m)
    return _Prediction(phi=phi, delta=delta, gamma=gamma, d_diff=d_diff)


# --------------------------------------------------------------------------- #
# Controller state and result
# --------------------------------------------------------------------------- #
class MPCState(NamedTuple):
    """Estimator + memory carried between controller steps.

    Attributes:
        x_hat: Current state estimate ``(n,)`` (the prior for this sample).
        d_hat: Disturbance estimate, one entry per output for the output model or per
            input for the input model (empty when disabled).
        u_prev: Last applied input ``(m,)`` (for the rate penalty/limit).
    """

    x_hat: Array
    d_hat: Array
    u_prev: Array


class MPCResult(NamedTuple):
    """Outcome of a single `LinearMPC.solve`.

    Attributes:
        u: The first input move to apply ``(m,)``.
        u_sequence: The full optimal move sequence ``(Nc, m)``.
        x_target: The steady-state target state ``(n,)``.
        u_target: The steady-state target input ``(m,)``.
        objective: Optimal QP objective value, without the terms that no move changes.
        report: A `fugacio.thermo.SolveReport` for the QP's full optimality conditions.
            Limits that contradict each other make it infeasible.
    """

    u: Array
    u_sequence: Array
    x_target: Array
    u_target: Array
    objective: Array
    report: SolveReport

    @property
    def converged(self) -> Array:
        """Whether the moves are optimal and meet the constraints."""
        return self.report.converged

    def check(self) -> None:
        """Raise a `ConvergenceError` when the QP wasn't solved."""
        require_converged(self.report, "linear MPC", ("optimality", "constraints"))


# --------------------------------------------------------------------------- #
# The controller
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class LinearMPC:
    """A condensed-QP linear MPC with offset-free tracking and constraints.

    Construct with `linear_mpc`, which discretizes (if needed), computes the
    LQR terminal cost and the disturbance-observer gain, and fills the bounds. The
    controller is discrete-time with sample period `dt`; drive a closed loop
    with `step` (estimate, optimize, advance) or query a one-shot optimal
    move with `solve`.
    """

    a: Array
    b: Array
    c: Array
    b_dist: Array
    c_dist: Array
    q: Array
    r: Array
    s_du: Array
    p_terminal: Array
    u_min: Array
    u_max: Array
    du_max: Array
    y_min: Array
    y_max: Array
    soft_weight: ArrayLike
    obs_gain: Array
    n_pred: int
    n_ctrl: int
    dt: ArrayLike
    has_rate_limit: bool
    has_output_limit: bool

    # -- dimensions ----------------------------------------------------------
    @property
    def n_state(self) -> int:
        """Number of plant states."""
        return self.a.shape[0]

    @property
    def n_input(self) -> int:
        """Number of manipulated inputs."""
        return self.b.shape[1]

    @property
    def n_output(self) -> int:
        """Number of controlled outputs."""
        return self.c.shape[0]

    @property
    def n_dist(self) -> int:
        """Number of estimated disturbances."""
        return self.b_dist.shape[1]

    # -- offset-free target --------------------------------------------------
    def target(self, r: Array, d_hat: Array) -> tuple[Array, Array]:
        """Steady state ``(x_ss, u_ss)`` that tracks ``r`` under the disturbance ``d_hat``.

        Among the steady states of the disturbed model, it's the one with the smallest
        ``q``-weighted tracking error. If several share it, it's the one with the smallest
        norm. The input limits don't enter.
        """
        n, m = self.n_state, self.n_input
        r = _vector(r, self.n_output, "r")
        steady = jnp.concatenate([jnp.eye(n) - self.a, -self.b], axis=1)
        steady_inv = jnp.linalg.pinv(steady)
        base = steady_inv @ (self.b_dist @ d_hat)
        free = jnp.eye(n + m) - steady_inv @ steady  # projects onto the steady states
        # The small shift only keeps the root defined for a zero weight.
        shift = 1e-12 * (1.0 + jnp.trace(self.q)) * jnp.eye(self.n_output)
        weight = jnp.linalg.cholesky(self.q + shift).T
        track = weight @ self.c @ free[:n]
        error = weight @ (r - self.c_dist @ d_hat - self.c @ base[:n])
        sol = base + free @ (jnp.linalg.pinv(track) @ error)
        return sol[:n], sol[n:]

    # -- the QP --------------------------------------------------------------
    def solve(self, x_hat: Array, r: Array, u_prev: Array, d_hat: Array | None = None) -> MPCResult:
        """Solve the MPC QP for the current estimate; return the optimal first move.

        Args:
            x_hat: Current state estimate ``(n,)``.
            r: Output setpoint ``(p,)``.
            u_prev: Previously applied input ``(m,)`` (rate reference).
            d_hat: Disturbance estimate ``(n_dist,)`` (defaults to zero).

        Returns:
            An `MPCResult`. A failed solve doesn't raise here, so check ``converged``.
        """
        m, p, np_, nc = self.n_input, self.n_output, self.n_pred, self.n_ctrl
        x_hat = _vector(x_hat, self.n_state, "x_hat")
        u_prev = _vector(u_prev, m, "u_prev")
        r = _vector(r, p, "r")
        d_hat = _vector(0.0 if d_hat is None else d_hat, self.n_dist, "d_hat")
        x_ss, u_ss = self.target(r, d_hat)

        pred = _prediction(self.a, self.b, self.b_dist, np_, nc)
        x_free = pred.phi @ x_hat + pred.delta @ d_hat
        y_free = x_free @ self.c.T + self.c_dist @ d_hat  # (Np, p)
        g_out = self.c @ pred.gamma  # (Np, p, Nc*m)
        gamma_n = pred.gamma[-1]
        move_ref = jnp.zeros((nc * m,)).at[:m].set(u_prev)

        # Penalize outputs y_1..y_{Np-1} as stages and x_Np with the terminal weight, so
        # the last stage isn't counted twice. With the LQR terminal cost, that makes the
        # unconstrained controller reproduce the LQR exactly.
        r_blk = jnp.kron(jnp.eye(nc), self.r)
        s_blk = jnp.kron(jnp.eye(nc), self.s_du)
        stage = g_out[:-1]
        h_u = 2.0 * (
            jnp.einsum("tpi,pq,tqj->ij", stage, self.q, stage)
            + r_blk
            + pred.d_diff.T @ s_blk @ pred.d_diff
            + gamma_n.T @ self.p_terminal @ gamma_n
        )
        g_u = 2.0 * (
            jnp.einsum("tpi,pq,tq->i", stage, self.q, y_free[:-1] - r)
            - r_blk @ jnp.tile(u_ss, nc)
            - pred.d_diff.T @ s_blk @ move_ref
            + gamma_n.T @ self.p_terminal @ (x_free[-1] - x_ss)
        )

        # Which limits exist fixes the size of the QP, so it's decided at build time.
        rows = [jnp.eye(nc * m)]
        lows = [jnp.tile(self.u_min, nc)]
        ups = [jnp.tile(self.u_max, nc)]
        if self.has_rate_limit:
            limit = jnp.tile(self.du_max, nc)
            rows.append(pred.d_diff)
            lows.append(move_ref - limit)
            ups.append(move_ref + limit)
        if self.has_output_limit:
            # One slack s >= 0 per predicted output: y_min - s <= y <= y_max + s.
            k = np_ * p
            g_mat = g_out.reshape(k, nc * m)
            free = y_free.ravel()
            soft = self.soft_weight
            h_u = jnp.block(
                [[h_u, jnp.zeros((nc * m, k))], [jnp.zeros((k, nc * m)), 2e-3 * soft * jnp.eye(k)]]
            )
            g_u = jnp.concatenate([g_u, soft * jnp.ones((k,))])
            rows = [jnp.concatenate([row, jnp.zeros((row.shape[0], k))], axis=1) for row in rows]
            rows.append(jnp.concatenate([g_mat, -jnp.eye(k)], axis=1))
            lows.append(jnp.full((k,), -jnp.inf))
            ups.append(jnp.tile(self.y_max, np_) - free)
            rows.append(jnp.concatenate([g_mat, jnp.eye(k)], axis=1))
            lows.append(jnp.tile(self.y_min, np_) - free)
            ups.append(jnp.full((k,), jnp.inf))
            rows.append(jnp.concatenate([jnp.zeros((k, nc * m)), jnp.eye(k)], axis=1))
            lows.append(jnp.zeros((k,)))
            ups.append(jnp.full((k,), jnp.inf))

        qp = solve_qp_canonical(
            h_u, g_u, jnp.concatenate(rows), jnp.concatenate(lows), jnp.concatenate(ups)
        )
        u_seq = qp.x[: nc * m].reshape(nc, m)
        return MPCResult(
            u=u_seq[0],
            u_sequence=u_seq,
            x_target=x_ss,
            u_target=u_ss,
            objective=qp.obj,
            report=qp.report,
        )

    # -- closed-loop estimator + step ---------------------------------------
    def init_state(
        self,
        x0: ArrayLike,
        u0: ArrayLike | None = None,
        d0: ArrayLike | None = None,
    ) -> MPCState:
        """Initial controller state (prior estimate and last input)."""
        return MPCState(
            x_hat=_vector(x0, self.n_state, "x0"),
            d_hat=_vector(0.0 if d0 is None else d0, self.n_dist, "d0"),
            u_prev=_vector(0.0 if u0 is None else u0, self.n_input, "u0"),
        )

    def estimate(self, state: MPCState, y_meas: Array) -> MPCState:
        """Correct the augmented ``[x; d]`` estimate from a new measurement (Kalman update)."""
        y_meas = _vector(y_meas, self.n_output, "y_meas")
        y_pred = self.c @ state.x_hat + self.c_dist @ state.d_hat
        correction = self.obs_gain @ (y_meas - y_pred)
        n = self.n_state
        return MPCState(
            x_hat=state.x_hat + correction[:n],
            d_hat=state.d_hat + correction[n:],
            u_prev=state.u_prev,
        )

    def step(self, state: MPCState, y_meas: Array, r: Array) -> tuple[Array, MPCState]:
        """One discrete controller iteration: estimate, optimize, advance the prior.

        Like `fugacio.sim.control.PID.step`, this returns ``(u, new_state)``, but it
        takes the measurement before the setpoint, where the PID takes the setpoint
        first. Here ``new_state`` carries the *predicted* prior estimate for the next
        sample. Drop into a closed-loop simulation (see
        `fugacio.sim.mpc.simulate_closed_loop`).

        A failed solve, such as one with contradictory limits, gives NaN in compiled code.

        Raises:
            ConvergenceError: If a concrete solve fails.
        """
        corrected = self.estimate(state, y_meas)
        res = self.solve(corrected.x_hat, r, corrected.u_prev, corrected.d_hat)
        res.check()
        u = nan_unless_converged(res.u, res.report)
        x_next = self.a @ corrected.x_hat + self.b @ u + self.b_dist @ corrected.d_hat
        return u, MPCState(x_hat=x_next, d_hat=corrected.d_hat, u_prev=u)


def _is_concrete(*values: Any) -> bool:
    return not any(isinstance(v, jax.core.Tracer) for v in jax.tree_util.tree_leaves(values))


def _augmented(a: Array, c: Array, b_dist: Array, c_dist: Array) -> tuple[Array, Array]:
    """The model ``[x; d]`` with a constant disturbance ``d``."""
    n, nd = b_dist.shape
    a_aug = jnp.block([[a, b_dist], [jnp.zeros((nd, n)), jnp.eye(nd)]])
    return a_aug, jnp.concatenate([c, c_dist], axis=1)


#: Where the z-transform of the plant gives its slow response. An integrator has none at 1.
_SLOW = 1.01


def _disturbance_model(a: Array, b: Array, c: Array, name: str) -> tuple[Array, Array]:
    """``(B_d, C_d)`` for a named disturbance model, after a detectability check."""
    (n, m), p = b.shape, c.shape[0]
    names = ("output", "input", "none")
    if name not in ("auto", *names):
        raise ValueError(f"unknown disturbance {name!r}; use 'auto' or one of {names}")

    def build(kind: str) -> tuple[Array, Array]:
        if kind == "output":
            return jnp.zeros((n, p)), jnp.eye(p)
        if kind == "none":
            return jnp.zeros((n, 0)), jnp.zeros((p, 0))
        if m <= p:
            return b, jnp.zeros((p, m))
        # The outputs can reveal only as many disturbances as there are outputs. Take the
        # directions of the inputs that move each output at a low frequency.
        slow = c @ jnp.linalg.solve(_SLOW * jnp.eye(n) - a, b)
        directions = slow / jnp.linalg.norm(slow, axis=1, keepdims=True)
        return b @ directions.T, jnp.zeros((p, p))

    if not _is_concrete(a, b, c):
        if name == "auto":
            raise ValueError(
                "disturbance='auto' inspects the model, which is traced here; "
                "pass 'output', 'input', or 'none'"
            )
        return build(name)
    with jax.ensure_compile_time_eval():
        for kind in ("output", "input") if name == "auto" else (name,):
            model = build(kind)
            a_aug, c_aug = _augmented(a, c, *model)
            gain, _ = kalman_gain(a_aug, c_aug, jnp.eye(a_aug.shape[0]), jnp.eye(p))
            if bool(jnp.all(jnp.isfinite(gain))):
                return model
    if name == "none":
        raise ValueError(
            "the outputs don't reveal every state that isn't stable, so no estimator works"
        )
    advice = {
        "output": "a plant that integrates needs disturbance='input'",
        "input": "try disturbance='output'",
        "auto": "disturbance='none' does without, at the cost of a steady offset",
    }
    raise ValueError(
        f"the outputs can't tell the disturbance (disturbance={name!r}) from the plant's own "
        f"states; {advice[name]}"
    )


def linear_mpc(
    model: StateSpace,
    *,
    q: ArrayLike,
    r: ArrayLike,
    horizon: int,
    control_horizon: int | None = None,
    s_du: ArrayLike = 0.0,
    dt: ArrayLike | None = None,
    discretize: bool = False,
    u_min: ArrayLike = -jnp.inf,
    u_max: ArrayLike = jnp.inf,
    du_max: ArrayLike = jnp.inf,
    y_min: ArrayLike = -jnp.inf,
    y_max: ArrayLike = jnp.inf,
    soft_weight: ArrayLike = 1e4,
    terminal: str = "lqr",
    disturbance: str = "auto",
    proc_noise: ArrayLike = 1e-2,
    dist_noise: ArrayLike = 1.0,
    meas_noise: ArrayLike = 1e-2,
) -> LinearMPC:
    """Assemble a `LinearMPC` from a state-space model and weights.

    Args:
        model: The plant `StateSpace`. Discrete by default; pass
            ``discretize=True`` with ``dt`` to ZOH-discretize a continuous model.
            The feedthrough ``D`` must be zero, because the controller picks its move
            after it has read the measurement. Setpoints and limits are in the model's
            own coordinates, so with a linearized plant, pass deviations from the
            operating point.
        q: Output tracking weight ``(p, p)`` (scalar/diagonal broadcast).
        r: Input weight ``(m, m)``.
        horizon: Prediction horizon ``Np`` (steps).
        control_horizon: Move (control) horizon ``Nc <= Np`` (defaults to ``Np``).
        s_du: Input-move (rate) weight ``(m, m)`` (default 0).
        dt: Sample time; required if ``discretize``, and recorded as 1.0 when omitted.
        discretize: Whether ``model`` is continuous and must be ZOH-discretized.
        u_min: Lower input-magnitude limit (vector).
        u_max: Upper input-magnitude limit (vector).
        du_max: Per-step input-rate limit (vector).
        y_min: Lower output limit, imposed as a *soft* (slack) constraint.
        y_max: Upper output limit, imposed as a *soft* (slack) constraint.
        soft_weight: Linear penalty on output-constraint slacks.
        terminal: Terminal cost, ``"lqr"`` (DARE cost-to-go, stabilizing) or
            ``"none"`` (use ``q`` mapped to states).
        disturbance: Where the estimated constant disturbance acts. ``"output"`` adds
            it to the outputs, which suits a stable plant. ``"input"`` adds it to the
            inputs, which also works for a plant that integrates. If there are more inputs
            than outputs, it adds one along the inputs that move each output. ``"auto"`` takes the
            first of the two that the outputs can reveal. ``"none"`` disables the
            disturbance model and leaves a steady offset under a load.
        proc_noise: Process-noise weight for the observer Kalman gain.
        dist_noise: Disturbance-state noise weight for the observer Kalman gain.
        meas_noise: Measurement-noise weight for the observer Kalman gain.

    Returns:
        A ready `LinearMPC`. In compiled code, a model that fails a check below gives
        a controller whose moves are NaN.

    Raises:
        ValueError: If shapes or options don't fit, ``D`` isn't zero, the outputs can't
            reveal the states and the disturbance, or the inputs can't stabilize the plant.
    """
    if horizon < 1:
        raise ValueError("horizon must be at least 1")
    if discretize and dt is None:
        raise ValueError("discretize=True requires dt")

    def discrete() -> StateSpace:
        exact = StateSpace(*(jnp.asarray(v, dtype=float) for v in model))
        return exact if dt is None or not discretize else c2d(exact, dt)

    # Keep a concrete model concrete, so that the checks below work inside a traced
    # function, such as one that tunes the weights.
    if _is_concrete(model, dt):
        with jax.ensure_compile_time_eval():
            a, b, c, d = discrete()
            feedthrough = bool(jnp.any(d != 0.0))
        if feedthrough:
            raise ValueError("linear_mpc doesn't support a model with feedthrough (nonzero D)")
    else:
        a, b, c, d = discrete()
    n, m, p = a.shape[0], b.shape[-1], c.shape[0]
    if (a.shape, b.shape, c.shape, d.shape) != ((n, n), (n, m), (p, n), (p, m)):
        raise ValueError(
            "the model needs matrices of shapes (n, n), (n, m), (p, n), and (p, m), "
            f"got {a.shape}, {b.shape}, {c.shape}, and {d.shape}"
        )
    for matrix in (a, b, c, d):
        if _is_concrete(matrix) and not np.all(np.isfinite(np.asarray(matrix))):
            raise ValueError(
                "the discrete model isn't finite; check the model's matrices and the sample time"
            )
    nc = horizon if control_horizon is None else int(control_horizon)
    if not 1 <= nc <= horizon:
        raise ValueError("control_horizon must be between 1 and horizon")

    q_mat = jnp.where(jnp.any(d != 0.0), jnp.nan, _weight(q, p, "q"))
    r_mat = _weight(r, m, "r")
    s_mat = _weight(s_du, m, "s_du")

    if terminal == "lqr":
        # State-space tracking weight is C^T Q C; terminal cost is its DARE cost-to-go.
        q_state = c.T @ q_mat @ c
        p_term = dare(a, b, q_state + 1e-9 * jnp.eye(n), r_mat)
    elif terminal == "none":
        p_term = c.T @ q_mat @ c
    else:
        raise ValueError(f"unknown terminal {terminal!r}; use 'lqr' or 'none'")

    if _is_concrete(p_term) and not bool(jnp.all(jnp.isfinite(p_term))):
        raise ValueError(
            "no feedback stabilizes the plant with these weights; r must be positive "
            "definite, and the inputs must reach every state that isn't stable"
        )

    b_dist, c_dist = _disturbance_model(a, b, c, disturbance)
    a_aug, c_aug = _augmented(a, c, b_dist, c_dist)
    noise = jnp.concatenate(
        [_vector(proc_noise, n, "proc_noise"), _vector(dist_noise, b_dist.shape[1], "dist_noise")]
    )
    obs_gain, _ = kalman_gain(a_aug, c_aug, noise, _vector(meas_noise, p, "meas_noise"))

    return LinearMPC(
        a=a,
        b=b,
        c=c,
        b_dist=b_dist,
        c_dist=c_dist,
        q=q_mat,
        r=r_mat,
        s_du=s_mat,
        p_terminal=p_term,
        u_min=_vector(u_min, m, "u_min"),
        u_max=_vector(u_max, m, "u_max"),
        du_max=_vector(du_max, m, "du_max"),
        y_min=_vector(y_min, p, "y_min"),
        y_max=_vector(y_max, p, "y_max"),
        soft_weight=soft_weight,
        obs_gain=obs_gain,
        n_pred=int(horizon),
        n_ctrl=nc,
        dt=1.0 if dt is None else dt,
        has_rate_limit=_any_finite(du_max),
        has_output_limit=_any_finite(y_min) or _any_finite(y_max),
    )


__all__ = [
    "LinearMPC",
    "MPCResult",
    "MPCState",
    "c2d",
    "linear_mpc",
]
