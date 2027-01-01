"""Riccati equations, LQR, and the steady-state Kalman gain: differentiably.

The algebraic Riccati equation is the algebraic heart of optimal control and
optimal estimation: the infinite-horizon LQR feedback law, the terminal cost that
makes a finite-horizon MPC stabilizing, and the steady-state Kalman filter all
reduce to its stabilizing solution. Fugacio needs those objects *inside* a
differentiable stack (an LQR terminal weight that depends on a model parameter,
a Kalman gain whose covariances are being tuned), so the solvers here are written
against `jax.numpy` and are differentiable end to end.

Both solvers converge quadratically, so a fixed number of doubling or Newton steps
reaches machine precision. Each is a plain `jax.lax.scan` of dense linear algebra, which
JAX differentiates in forward and reverse mode without a custom rule.

* **Discrete ARE** (`dare`) is solved by the structure-preserving doubling
  algorithm (SDA): each step doubles the effective horizon. A policy-evaluation step
  then removes the roundoff that the doubling accrued.
* **Continuous ARE** (`care`) is solved by the matrix-sign-function Newton
  iteration on the Hamiltonian with determinantal scaling, then the stabilizing
  solution is recovered by Roberts' least-squares extraction from the sign matrix.

Not every problem has a stabilizing solution: an unstable mode that the input can't reach
rules one out, and so does a mode on the stability boundary that the cost can't see. The
solvers check for one and return NaN if there's none.

From the stabilizing solution the gains are one linear solve away
(`dlqr`, `lqr`), and the steady-state Kalman gain
(`kalman_gain`) is the dual discrete problem: estimation is control run
backwards.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import jax.scipy.linalg
from jax import Array
from jax.scipy.linalg import expm

from fugacio.sim.qp import _vector
from fugacio.thermo._kernel import compile_function
from fugacio.thermo.implicit import gate_derivative

ArrayLike = Array | float

#: Doubling steps for the discrete problems. The horizon of 2**24 samples resolves closed
#: loops with a spectral radius up to about 1 - 1e-6. A longer horizon would only let
#: roundoff pass a marginally stable mode off as a stable one.
_DOUBLINGS = 24
#: Newton steps for the matrix sign function.
_SIGN_STEPS = 40


def _symm(m: Array) -> Array:
    """Symmetrize a matrix, suppressing the roundoff asymmetry the recursions accrue."""
    return 0.5 * (m + m.T)


def _weight(value: ArrayLike, size: int, name: str) -> Array:
    """A ``(size, size)`` weight from a scalar, a diagonal, or a full matrix."""
    w = jnp.asarray(value, dtype=float)
    if w.ndim < 2:
        return jnp.diag(_vector(w, size, name))
    if w.shape != (size, size):
        raise ValueError(f"{name} must have shape ({size}, {size}), got shape {w.shape}")
    return w


# --------------------------------------------------------------------------- #
# Discrete-time algebraic Riccati equation (structure-preserving doubling)
# --------------------------------------------------------------------------- #
@compile_function()
def dare(
    a: Array,
    b: Array,
    q: ArrayLike,
    r: ArrayLike,
) -> Array:
    """Stabilizing solution ``X`` of the discrete algebraic Riccati equation.

    Solves ``A^T X A - X - A^T X B (R + B^T X B)^{-1} B^T X A + Q = 0`` for the
    unique symmetric positive-semidefinite stabilizing solution. ``X`` is
    differentiable with respect to every input matrix.

    Args:
        a: State matrix ``(n, n)``.
        b: Input matrix ``(n, m)``.
        q: State weight ``(n, n)`` (symmetric PSD); a 1-D input is read as a
            diagonal, a scalar as ``q * I``.
        r: Input weight ``(m, m)`` (symmetric PD); same broadcasting as ``q``.

    Returns:
        The symmetric stabilizing solution ``X`` of shape ``(n, n)``, or NaN if the
        problem has none.
    """
    a = jnp.asarray(a, dtype=float)
    b = jnp.asarray(b, dtype=float)
    n = a.shape[0]
    q = _weight(q, n, "q")
    r = _weight(r, b.shape[1], "r")
    eye = jnp.eye(n)
    g0 = b @ jnp.linalg.solve(r, b.T)  # B R^{-1} B^T

    def step(
        carry: tuple[Array, Array, Array], _: object
    ) -> tuple[tuple[Array, Array, Array], None]:
        a_k, g_k, p_k = carry
        m = eye + g_k @ p_k
        minv_a = jnp.linalg.solve(m, a_k)  # (I + G P)^{-1} A
        minv_g = jnp.linalg.solve(m, g_k)  # (I + G P)^{-1} G
        a_next = a_k @ minv_a
        g_next = _symm(g_k + a_k @ minv_g @ a_k.T)
        p_next = _symm(p_k + a_k.T @ p_k @ minv_a)
        return (a_next, g_next, p_next), None

    (decay, _, p_star), _ = jax.lax.scan(step, (a, g0, _symm(q)), None, length=_DOUBLINGS)
    # Evaluate the resulting feedback policy exactly, by doubling its Lyapunov sum. The
    # cost is stationary in the policy, so its error enters only to second order.
    gain = jnp.linalg.solve(r + b.T @ p_star @ b, b.T @ p_star @ a)

    def evaluate(carry: tuple[Array, Array], _: object) -> tuple[tuple[Array, Array], None]:
        f_k, x_k = carry
        return (f_k @ f_k, _symm(x_k + f_k.T @ x_k @ f_k)), None

    stage = _symm(q + gain.T @ r @ gain)
    (_, x), _ = jax.lax.scan(evaluate, (a - b @ gain, stage), None, length=_DOUBLINGS)
    # The doubled transition matrix vanishes only if the closed loop is stable.
    stable = jnp.max(jnp.abs(decay)) < 1e-6
    ok = stable & _positive_definite(r)
    return _nan_unless_solved(x, riccati_residual_discrete(a, b, q, r, x), (a, b, q, r), ok)


def _positive_definite(r: Array) -> Array:
    return jnp.all(jnp.isfinite(jnp.linalg.cholesky(_symm(jax.lax.stop_gradient(r)))))


def _nan_unless_solved(
    x: Array, residual: Array, problem: tuple[Array, ...], stable: Array | bool = True
) -> Array:
    """``x`` if it solves the Riccati equation of ``(a, b, q, r)``, else NaN in value and slope."""
    scale = jnp.max(jnp.abs(x)) + jnp.max(jnp.abs(problem[2]))
    ok = jax.lax.stop_gradient(stable & (jnp.max(jnp.abs(residual)) <= 1e-6 * scale))
    # Mask before gating: a mask on top would discard the gate's derivative.
    return gate_derivative(jnp.where(ok, x, jnp.nan), ok, problem)


def dlqr(
    a: Array,
    b: Array,
    q: ArrayLike,
    r: ArrayLike,
) -> tuple[Array, Array]:
    """Discrete infinite-horizon LQR gain and cost-to-go.

    Returns ``(K, X)`` for the optimal state feedback ``u = -K x`` that minimizes
    ``sum_k x_k^T Q x_k + u_k^T R u_k`` subject to ``x_{k+1} = A x_k + B u_k``,
    with ``X`` the `dare` solution (the cost-to-go ``x_0^T X x_0``) and
    ``K = (R + B^T X B)^{-1} B^T X A``.

    Args:
        a: State matrix, shape ``(n, n)``.
        b: Input matrix, shape ``(n, m)``.
        q: Weight on the state, shape ``(n, n)``.
        r: Weight on the input, shape ``(m, m)``.

    Returns:
        ``(K, X)``: the gain, for ``u = -K x``, and the cost-to-go.
    """
    a = jnp.asarray(a, dtype=float)
    b = jnp.asarray(b, dtype=float)
    r = _weight(r, b.shape[1], "r")
    x = dare(a, b, q, r)
    k = jnp.linalg.solve(r + b.T @ x @ b, b.T @ x @ a)
    return k, x


# --------------------------------------------------------------------------- #
# Continuous-time algebraic Riccati equation (matrix sign function)
# --------------------------------------------------------------------------- #
def _matrix_sign(z: Array) -> Array:
    """Matrix sign function via the scaled Newton iteration ``S <- (cS + S^{-1}/c)/2``.

    Determinantal scaling ``c = |det S|^{-1/n}`` accelerates the (quadratically
    convergent) iteration; a fixed step count keeps it differentiable.
    """
    n = z.shape[0]

    def step(s: Array, _: object) -> tuple[Array, None]:
        s_inv = jnp.linalg.inv(s)
        det = jnp.abs(jnp.linalg.det(s))
        c = jnp.where(det > 0.0, det ** (-1.0 / n), 1.0)
        return 0.5 * (c * s + s_inv / c), None

    s_star, _ = jax.lax.scan(step, z, None, length=_SIGN_STEPS)
    return s_star


@compile_function()
def care(
    a: Array,
    b: Array,
    q: ArrayLike,
    r: ArrayLike,
) -> Array:
    """Stabilizing solution ``X`` of the continuous algebraic Riccati equation.

    Solves ``A^T X + X A - X B R^{-1} B^T X + Q = 0`` for the symmetric
    positive-semidefinite stabilizing solution via the matrix sign function of the
    Hamiltonian ``Z = [[A, -G], [-Q, -A^T]]`` (with ``G = B R^{-1} B^T``), followed
    by Roberts' least-squares extraction. Differentiable in every input matrix. The
    result is NaN if there's no stabilizing solution.

    Args:
        a: State matrix, shape ``(n, n)``.
        b: Input matrix, shape ``(n, m)``.
        q: Weight on the state, shape ``(n, n)``.
        r: Weight on the input, shape ``(m, m)``.

    Returns:
        The solution, shape ``(n, n)``.
    """
    a = jnp.asarray(a, dtype=float)
    b = jnp.asarray(b, dtype=float)
    n = a.shape[0]
    q = _weight(q, n, "q")
    r = _weight(r, b.shape[1], "r")
    g = b @ jnp.linalg.solve(r, b.T)
    ham = jnp.block([[a, -g], [-q, -a.T]])
    w = _matrix_sign(ham)
    eye = jnp.eye(n)
    w11, w12 = w[:n, :n], w[:n, n:]
    w21, w22 = w[n:, :n], w[n:, n:]
    lhs = jnp.concatenate([w12, w22 + eye], axis=0)
    rhs = -jnp.concatenate([w11 + eye, w21], axis=0)
    # By QR, because the derivative of an SVD is undefined for equal singular values, which
    # identical states that don't interact have.
    basis, upper = jnp.linalg.qr(lhs)
    x = _symm(jax.scipy.linalg.solve_triangular(upper, basis.T @ rhs))
    # Integrate the closed loop over the time that its fastest mode sets, and double it: the
    # result vanishes only if every mode decays.
    loop = jax.lax.stop_gradient(a - g @ x)
    size = jnp.max(jnp.sum(jnp.abs(loop), axis=1))
    decay = expm(loop / jnp.where(size > 0.0, size, 1.0))
    decay, _ = jax.lax.scan(lambda f, _: (f @ f, None), decay, None, length=_DOUBLINGS)
    ok = (jnp.max(jnp.abs(decay)) < 1e-6) & _positive_definite(r)
    return _nan_unless_solved(x, riccati_residual_continuous(a, b, q, r, x), (a, b, q, r), ok)


def lqr(
    a: Array,
    b: Array,
    q: ArrayLike,
    r: ArrayLike,
) -> tuple[Array, Array]:
    r"""Continuous infinite-horizon LQR gain and cost-to-go.

    Returns ``(K, X)`` for the optimal feedback ``u = -K x`` minimizing
    ``\int x^T Q x + u^T R u`` subject to ``x' = A x + B u``, with ``X`` the
    `care` solution and ``K = R^{-1} B^T X``.

    Args:
        a: State matrix, shape ``(n, n)``.
        b: Input matrix, shape ``(n, m)``.
        q: Weight on the state, shape ``(n, n)``.
        r: Weight on the input, shape ``(m, m)``.

    Returns:
        ``(K, X)``: the gain, for ``u = -K x``, and the cost-to-go.
    """
    a = jnp.asarray(a, dtype=float)
    b = jnp.asarray(b, dtype=float)
    r = _weight(r, b.shape[1], "r")
    x = care(a, b, q, r)
    k = jnp.linalg.solve(r, b.T @ x)
    return k, x


# --------------------------------------------------------------------------- #
# Steady-state Kalman filter (the dual discrete problem)
# --------------------------------------------------------------------------- #
def kalman_gain(
    a: Array,
    c: Array,
    qn: ArrayLike,
    rn: ArrayLike,
) -> tuple[Array, Array]:
    """Steady-state discrete Kalman filter gain and prior covariance.

    For ``x_{k+1} = A x_k + w_k`` with process covariance ``Qn`` and measurement
    ``y_k = C x_k + v_k`` with covariance ``Rn``, returns ``(L, P)`` where ``P`` is
    the stabilizing solution of the filtering Riccati equation (the steady-state
    *prior* error covariance) and ``L = P C^T (C P C^T + Rn)^{-1}`` is the
    a-posteriori update gain (``x_hat <- x_prior + L (y - C x_prior)``).

    Estimation is control run backwards: ``P`` is `dare` applied to the dual
    pair ``(A^T, C^T, Qn, Rn)``, so this shares the doubling solver and its
    differentiability.

    Args:
        a: State matrix, shape ``(n, n)``.
        c: Output matrix, shape ``(p, n)``.
        qn: Covariance of the process noise, shape ``(n, n)``.
        rn: Covariance of the measurement noise, shape ``(p, p)``.

    Returns:
        ``(L, P)``: the gain and the prior covariance.
    """
    a = jnp.asarray(a, dtype=float)
    c = jnp.asarray(c, dtype=float)
    qn = _weight(qn, a.shape[0], "qn")
    rn = _weight(rn, c.shape[0], "rn")
    p = dare(a.T, c.T, qn, rn)
    s = c @ p @ c.T + rn
    gain = jnp.linalg.solve(s.T, (p @ c.T).T).T  # P C^T S^{-1}
    return gain, p


def riccati_residual_discrete(a: Array, b: Array, q: ArrayLike, r: ArrayLike, x: Array) -> Array:
    """Residual ``A^T X A - X - A^T X B (R + B^T X B)^{-1} B^T X A + Q`` (zero at the solution).

    Useful as a self-contained correctness oracle: a valid DARE solution drives
    this matrix to zero with no external reference.

    Args:
        a: State matrix, shape ``(n, n)``.
        b: Input matrix, shape ``(n, m)``.
        q: Weight on the state, shape ``(n, n)``.
        r: Weight on the input, shape ``(m, m)``.
        x: Candidate solution, shape ``(n, n)``.

    Returns:
        The residual, shape ``(n, n)``.
    """
    a = jnp.asarray(a, dtype=float)
    b = jnp.asarray(b, dtype=float)
    q = _weight(q, a.shape[0], "q")
    r = _weight(r, b.shape[1], "r")
    x = jnp.asarray(x, dtype=float)
    btxb = r + b.T @ x @ b
    btxa = b.T @ x @ a
    return a.T @ x @ a - x - btxa.T @ jnp.linalg.solve(btxb, btxa) + q


def riccati_residual_continuous(a: Array, b: Array, q: ArrayLike, r: ArrayLike, x: Array) -> Array:
    """Residual ``A^T X + X A - X B R^{-1} B^T X + Q`` of the continuous ARE (zero at solution).

    Args:
        a: State matrix, shape ``(n, n)``.
        b: Input matrix, shape ``(n, m)``.
        q: Weight on the state, shape ``(n, n)``.
        r: Weight on the input, shape ``(m, m)``.
        x: Candidate solution, shape ``(n, n)``.

    Returns:
        The residual, shape ``(n, n)``.
    """
    a = jnp.asarray(a, dtype=float)
    b = jnp.asarray(b, dtype=float)
    q = _weight(q, a.shape[0], "q")
    r = _weight(r, b.shape[1], "r")
    x = jnp.asarray(x, dtype=float)
    g = b @ jnp.linalg.solve(r, b.T)
    return a.T @ x + x @ a - x @ g @ x + q


__all__ = [
    "care",
    "dare",
    "dlqr",
    "kalman_gain",
    "lqr",
    "riccati_residual_continuous",
    "riccati_residual_discrete",
]
