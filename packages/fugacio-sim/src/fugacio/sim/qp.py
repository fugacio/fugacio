"""A small, differentiable convex quadratic-program solver.

Every linear MPC step is a convex quadratic program (QP), and a *differentiable*
one lets you take a gradient of a closed-loop performance index straight through
the controller's optimization, so the MPC weights themselves can be tuned by
descent. Every step of `fugacio.sim.optimize.minimize` is a QP too.

These problems are small and dense, so the solver is a dense primal-dual
interior-point method on the canonical form
``min 0.5 z^T P z + q^T z  s.t.  l <= A z <= u``:

* **Equilibration.** The data are first scaled (Ruiz) so that every row and column of
  the KKT matrix has a magnitude near 1. Badly scaled variables, constraints, and
  objectives then take no more iterations than well-scaled ones.
* **Forward solve.** Mehrotra predictor-corrector steps typically converge in 10 to 20
  iterations. A final *polish* solves the equality-constrained KKT system on the
  identified active set, which is accurate to linear-solve precision.
* **Independent check.** A solution is accepted only if it satisfies the full KKT
  conditions: stationarity, feasibility, multipliers of the correct sign, and zero
  multipliers for the constraints that aren't active.
* **Derivatives.** Forward and reverse derivatives come from the implicit function
  theorem applied to the active-set KKT conditions, not from the iteration. They're
  one-sided where a constraint is active with a zero multiplier.

`solve_qp` takes an objective plus optional equality, inequality, and box
constraints. `solve_qp_canonical` takes the ``l <= A z <= u`` form directly.
"""

from __future__ import annotations

from typing import Any, NamedTuple

import jax
import jax.numpy as jnp
from jax import Array
from jax.scipy.linalg import lu_factor, lu_solve

from fugacio.thermo._kernel import compile_kernel
from fugacio.thermo.diagnostics import SolveReport, SolveStatus, require_converged
from fugacio.thermo.implicit import implicit_solution

ArrayLike = Array | float


def _vector(value: ArrayLike, size: int, name: str) -> Array:
    """A float vector of ``size`` entries; a scalar broadcasts."""
    v = jnp.asarray(value, dtype=float)
    if v.shape not in ((), (1,), (size,)):
        raise ValueError(f"{name} must be a scalar or have shape ({size},), got shape {v.shape}")
    return jnp.broadcast_to(v, (size,))


class QPSolution(NamedTuple):
    """Outcome of a QP solve.

    Attributes:
        x: The decision vector ``(n,)``. If the solve failed, it's the best attempt, and
            its derivatives are NaN.
        obj: Objective value ``0.5 x^T P x + q^T x`` at ``x``.
        multipliers: One multiplier per constraint row, which is positive when the upper
            side is active, negative when the lower side is, and zero otherwise.
        primal_residual: Largest constraint violation ``max(l - A x, A x - u, 0)``.
        dual_residual: Largest entry of the stationarity residual
            ``P x + q + A^T multipliers``.
        report: A `fugacio.thermo.SolveReport` for the full optimality conditions. Its
            residual is measured on the equilibrated problem.
    """

    x: Array
    obj: Array
    multipliers: Array
    primal_residual: Array
    dual_residual: Array
    report: SolveReport

    @property
    def converged(self) -> Array:
        """Whether ``x`` satisfies the full optimality conditions."""
        return self.report.converged

    def check(self) -> None:
        """Raise a `ConvergenceError` when the solve failed."""
        require_converged(self.report, "quadratic program", ("optimality", "constraints"))


class _Problem(NamedTuple):
    """The canonical data ``(P, q, A, l, u)``."""

    p: Array
    q: Array
    a: Array
    low: Array
    up: Array


class _Scaling(NamedTuple):
    """Equilibration ``x = d x'`` with row scales ``e`` and objective scale ``c``."""

    d: Array
    e: Array
    c: Array


# --------------------------------------------------------------------------- #
# Equilibration
# --------------------------------------------------------------------------- #
def _equilibrate(prob: _Problem) -> tuple[_Problem, _Scaling]:
    """Ruiz scaling of the KKT matrix, plus a scale for the objective."""
    n, m = prob.a.shape[1], prob.a.shape[0]
    p_abs, a_abs = jnp.abs(prob.p), jnp.abs(prob.a)

    def inverse_root(norm: Array) -> Array:
        return jnp.where(norm > 0.0, 1.0 / jnp.sqrt(jnp.where(norm > 0.0, norm, 1.0)), 1.0)

    def body(scales: tuple[Array, Array, Array], _: Any) -> tuple[tuple[Array, Array, Array], None]:
        d, e, c = scales
        ps = c * d[:, None] * p_abs * d
        rows = e[:, None] * a_abs * d
        d_new = d * inverse_root(
            jnp.maximum(jnp.max(ps, axis=0), jnp.max(rows, axis=0, initial=0.0))
        )
        e_new = e * inverse_root(jnp.max(rows, axis=1, initial=0.0))
        size = jnp.maximum(
            jnp.mean(jnp.max(d_new[:, None] * p_abs * d_new, axis=0)),
            jnp.max(jnp.abs(d_new * prob.q)),
        )
        return (d_new, e_new, jnp.where(size > 0.0, 1.0 / jnp.where(size > 0.0, size, 1.0), 1.0)), (
            None
        )

    start = (jnp.ones(n), jnp.ones(m), jnp.asarray(1.0))
    (d, e, c), _ = jax.lax.scan(body, start, None, length=10)
    scaled = _Problem(
        p=c * d[:, None] * prob.p * d,
        q=c * d * prob.q,
        a=e[:, None] * prob.a * d,
        low=e * prob.low,
        up=e * prob.up,
    )
    return scaled, _Scaling(d, e, c)


# --------------------------------------------------------------------------- #
# Optimality conditions
# --------------------------------------------------------------------------- #
def _kkt_error(prob: _Problem, x: Array, lam: Array) -> Array:
    """The scaled stationarity and constraint errors at ``(x, lam)``.

    The constraint error is the natural residual ``A x - clip(A x + lam, l, u)``. It's
    zero only if every row is feasible, every active row's multiplier has the correct
    sign, and every inactive row's multiplier is zero.
    """
    px, atl = prob.p @ x, prob.a.T @ lam
    size = jnp.max(jnp.maximum(jnp.maximum(jnp.abs(px), jnp.abs(prob.q)), jnp.abs(atl)))
    stationarity = jnp.max(jnp.abs(px + prob.q + atl)) / (1.0 + size)
    con = prob.a @ x
    target = jnp.clip(con + lam, prob.low, prob.up)
    rows = jnp.max(jnp.abs(con - target) / (1.0 + jnp.abs(target)), initial=0.0)
    return jnp.stack([stationarity, rows])


# --------------------------------------------------------------------------- #
# Primal-dual interior-point iteration
# --------------------------------------------------------------------------- #
class _Iterate(NamedTuple):
    x: Array
    y: Array  # multipliers of the equality rows
    sl: Array  # slack above the lower side
    su: Array  # slack below the upper side
    zl: Array  # multiplier of the lower side
    zu: Array  # multiplier of the upper side


def _interior_point(prob: _Problem, tol: float, max_iter: int) -> tuple[Array, ...]:
    """Mehrotra predictor-corrector march.

    Returns ``(x, lam, iterations, last_step, radius)``: the best point found, and the size
    of the box around the origin that the iteration proved to hold no feasible point.
    """
    p, q, a, low, up = prob
    n = a.shape[1]
    eq = low == up
    has_l = jnp.isfinite(low) & ~eq
    has_u = jnp.isfinite(up) & ~eq
    lo = jnp.where(jnp.isfinite(low), low, 0.0)
    hi = jnp.where(jnp.isfinite(up), up, 0.0)
    count = jnp.maximum(jnp.sum(has_l) + jnp.sum(has_u), 1)
    # A proximal shift keeps the system regular for a semidefinite P or dependent
    # equality rows. It changes the step, not the residuals that the steps drive to zero.
    shift = 1e-11

    def factor(weight: Array) -> tuple[tuple[Array, Array], Array]:
        """Factor ``[[P, A^T], [w A, -1]]``, with each row divided by ``1 + w``."""
        share = jnp.where(eq, 1.0, weight / (1.0 + weight))
        rest = jnp.where(eq, 0.0, 1.0 / (1.0 + weight))
        top = jnp.concatenate([p + shift * jnp.eye(n), a.T], axis=1)
        bottom = jnp.concatenate([share[:, None] * a, -jnp.diag(rest + shift * eq)], axis=1)
        return lu_factor(jnp.concatenate([top, bottom], axis=0)), rest

    def lam_of(it: _Iterate) -> Array:
        return jnp.where(eq, it.y, it.zu - it.zl)

    def mu_of(it: _Iterate) -> Array:
        return (jnp.sum(has_l * it.sl * it.zl) + jnp.sum(has_u * it.su * it.zu)) / count

    def newton(it: _Iterate, lu: Any, rest: Array, cl: Array, cu: Array) -> _Iterate:
        con = a @ it.x
        rl = con - it.sl - lo
        ru = con + it.su - hi
        dual = p @ it.x + q + a.T @ lam_of(it)
        offset = jnp.where(has_u, (it.zu * ru - cu) / it.su, 0.0) + jnp.where(
            has_l, (it.zl * rl + cl) / it.sl, 0.0
        )
        rhs = jnp.concatenate([-dual, jnp.where(eq, lo - con, -rest * offset)])
        step = lu_solve(lu, rhs)
        dx = step[:n]
        dcon = a @ dx
        dsl = jnp.where(has_l, dcon + rl, 0.0)
        dsu = jnp.where(has_u, -dcon - ru, 0.0)
        return _Iterate(
            x=dx,
            y=jnp.where(eq, step[n:], 0.0),
            sl=dsl,
            su=dsu,
            zl=jnp.where(has_l, -(cl + it.zl * dsl) / it.sl, 0.0),
            zu=jnp.where(has_u, -(cu + it.zu * dsu) / it.su, 0.0),
        )

    def longest(it: _Iterate, d: _Iterate) -> Array:
        """Largest step, up to 1, that keeps the slacks and multipliers nonnegative."""

        def limit(v: Array, dv: Array) -> Array:
            shrinking = dv < 0.0
            ratio = jnp.where(shrinking, -v / jnp.where(shrinking, dv, -1.0), jnp.inf)
            return jnp.min(ratio, initial=jnp.inf)

        bounds = [limit(it.sl, d.sl), limit(it.su, d.su), limit(it.zl, d.zl), limit(it.zu, d.zu)]
        return jnp.minimum(1.0, jnp.min(jnp.stack(bounds)))

    def move(it: _Iterate, d: _Iterate, alpha: Array) -> _Iterate:
        return jax.tree_util.tree_map(lambda v, dv: v + alpha * dv, it, d)

    def empty_radius(it: _Iterate) -> Array:
        """Size of the box that ``lam`` proves to hold no feasible point (Farkas).

        Every feasible point satisfies ``lam . (A x) <= support``. If the support value is
        negative, that takes an ``x`` of at least ``-support / |A^T lam|_1``.
        """
        lam = lam_of(it)
        support = jnp.sum(jnp.maximum(lam, 0.0) * hi + jnp.minimum(lam, 0.0) * lo)
        pull = jnp.sum(jnp.abs(a.T @ lam))
        return jnp.where(support < 0.0, -support / jnp.maximum(pull, 1e-300), 0.0)

    def error(it: _Iterate) -> Array:
        return jnp.max(_kkt_error(prob, it.x, lam_of(it)))

    # Start from the minimizer of the objective plus a unit penalty that pulls each row
    # toward its nearest feasible value, with slacks and multipliers well inside.
    unit = jnp.where(has_l | has_u, 1.0, 0.0)
    lu0, rest0 = factor(unit)
    start = lu_solve(lu0, jnp.concatenate([-q, jnp.where(eq, lo, rest0 * jnp.clip(0.0, low, up))]))
    con0 = a @ start[:n]
    width = jnp.where(has_l & has_u, hi - lo, jnp.inf)
    floor = jnp.minimum(1.0, 0.5 * width)
    init = _Iterate(
        x=start[:n],
        y=jnp.where(eq, start[n:], 0.0),
        sl=jnp.where(has_l, jnp.maximum(con0 - lo, floor), 1.0),
        su=jnp.where(has_u, jnp.maximum(hi - con0, floor), 1.0),
        zl=jnp.where(has_l, 1.0, 0.0),
        zu=jnp.where(has_u, 1.0, 0.0),
    )

    def cond(carry: tuple[Any, ...]) -> Array:
        _it, err, _best, best_err, i, alpha, _radius = carry
        return (best_err > tol) & jnp.isfinite(err) & (i < max_iter) & (alpha > 1e-10)

    def body(carry: tuple[Any, ...]) -> tuple[Any, ...]:
        it, _err, best, best_err, i, _alpha, radius = carry
        weight = jnp.where(has_l, it.zl / it.sl, 0.0) + jnp.where(has_u, it.zu / it.su, 0.0)
        lu, rest = factor(weight)
        mu = mu_of(it)
        affine = newton(it, lu, rest, it.sl * it.zl, it.su * it.zu)
        mu_affine = mu_of(move(it, affine, longest(it, affine)))
        sigma = jnp.clip(mu_affine / jnp.where(mu > 0.0, mu, 1.0), 0.0, 1.0) ** 3
        target = sigma * mu
        full = newton(
            it,
            lu,
            rest,
            it.sl * it.zl + affine.sl * affine.zl - target,
            it.su * it.zu + affine.su * affine.zu - target,
        )
        reach = longest(it, full)
        alpha = jnp.where(reach >= 1.0, 1.0, 0.995 * reach)
        moved = move(it, full, alpha)
        err = error(moved)
        better = err < best_err
        best = jax.tree_util.tree_map(lambda new, old: jnp.where(better, new, old), moved, best)
        best_err = jnp.where(better, err, best_err)
        return moved, err, best, best_err, i + 1, alpha, jnp.fmax(radius, empty_radius(moved))

    err0 = error(init)
    carry = (init, err0, init, err0, jnp.asarray(0), jnp.asarray(1.0), jnp.asarray(0.0))
    _, _, best, _, iterations, alpha, radius = jax.lax.while_loop(cond, body, carry)
    return best.x, lam_of(best), iterations, alpha, radius


# --------------------------------------------------------------------------- #
# Active-set KKT system (used by both the polish and the derivatives)
# --------------------------------------------------------------------------- #
class _ActiveSetJacobian(NamedTuple):
    """Active-set KKT matrix, solved by a pseudoinverse on the equilibrated system.

    The pseudoinverse gives the minimum-norm solution when the active rows are linearly
    dependent, so a degenerate vertex doesn't make the system singular.
    """

    matrix: Array
    rows: Array
    columns: Array

    def solve(self, rhs: Array) -> Array:
        scaled = self.rows[:, None] * self.matrix * self.columns
        return self.columns * (jnp.linalg.pinv(scaled) @ (self.rows * rhs))

    def scaled(self, rows: Array, columns: Array) -> _ActiveSetJacobian:
        return _ActiveSetJacobian(
            rows[:, None] * self.matrix * columns, self.rows / rows, self.columns / columns
        )

    def to_dense(self) -> Array:
        return self.matrix


def _active_set_matrix(p: Array, a: Array, active: Array) -> Array:
    """``[[P, A^T], [diag(act) A, diag(1 - act)]]``: an inactive row's multiplier is zero."""
    top = jnp.concatenate([p, a.T], axis=1)
    bottom = jnp.concatenate([active[:, None] * a, jnp.diag(1.0 - active)], axis=1)
    return jnp.concatenate([top, bottom], axis=0)


def _active_bound(prob: _Problem, lower: Array, upper: Array) -> Array:
    """The bound that each active row meets, and zero for the other rows."""
    # Products, unlike selections, pass on the nonfinite derivatives of a failed solve.
    low = jnp.where(jnp.isfinite(prob.low), prob.low, 0.0)
    up = jnp.where(jnp.isfinite(prob.up), prob.up, 0.0)
    return lower * low + upper * up


def _polish(prob: _Problem, active: Array, bound: Array) -> Array:
    """Solve the active-set KKT system by a regularized LU with iterative refinement.

    The regularization copes with a semidefinite ``P`` and dependent active rows, and the
    refinement removes its effect from the solution.
    """
    n = prob.p.shape[0]
    matrix = _active_set_matrix(prob.p, prob.a, active)
    shift = 1e-10 * jnp.concatenate([jnp.ones(n), -active])
    lu = lu_factor(matrix + jnp.diag(shift))
    rhs = jnp.concatenate([-prob.q, bound])
    z = lu_solve(lu, rhs)
    for _ in range(3):
        z = z + lu_solve(lu, rhs - matrix @ z)
    return z


def _active_set_residual(z: Array, theta: Any) -> Array:
    prob, lower, upper, _scaling = theta
    n = prob.p.shape[0]
    x, lam = z[:n], z[n:]
    active = lower + upper
    return jnp.concatenate(
        [
            prob.p @ x + prob.q + prob.a.T @ lam,
            active * (prob.a @ x) - _active_bound(prob, lower, upper) + (1.0 - active) * lam,
        ]
    )


def _active_set_jacobian(_z: Array, theta: Any) -> _ActiveSetJacobian:
    prob, lower, upper, scaling = theta
    # Row i of the lower block is the constraint when it's active and the multiplier when
    # it isn't, so its scale is that of a constraint or of an inverse multiplier.
    active = lower + upper
    lam_scale = scaling.e / scaling.c
    return _ActiveSetJacobian(
        _active_set_matrix(prob.p, prob.a, active),
        jnp.concatenate(
            [scaling.c * scaling.d, jnp.where(active > 0.0, scaling.e, 1.0 / lam_scale)]
        ),
        jnp.concatenate([scaling.d, lam_scale]),
    )


# --------------------------------------------------------------------------- #
# Public API
# --------------------------------------------------------------------------- #
def _solve(prob: _Problem, tol: float, max_iter: int) -> QPSolution:
    """Solve a checked problem."""
    n = prob.q.size
    data = jax.lax.stop_gradient(prob)
    scaled, scaling = _equilibrate(data)
    # The iteration needs some room below the acceptance tolerance for the polish to
    # identify the active set.
    x, lam, iterations, step, radius = _interior_point(scaled, 1e-2 * tol, max_iter)

    # Polish on the active set. A row is active where its multiplier outweighs its slack.
    con = scaled.a @ x
    eq = scaled.low == scaled.up
    lower = jnp.where(eq | ((lam < 0.0) & (-lam > con - scaled.low)), 1.0, 0.0)
    upper = jnp.where(~eq & (lam > 0.0) & (lam > scaled.up - con), 1.0, 0.0)
    active = lower + upper
    polished = _polish(scaled, active, _active_bound(scaled, lower, upper))
    x_polished, lam_polished = polished[:n], polished[n:]
    # Roundoff can leave a zero multiplier with the wrong sign.
    lam_polished = jnp.where(
        eq, lam_polished, jnp.clip(lam_polished, -1e300 * lower, 1e300 * upper)
    )
    infeasible = radius > 10.0 * (1.0 + jnp.max(jnp.abs(x)))
    error, error_polished = (
        _kkt_error(scaled, x, lam),
        _kkt_error(scaled, x_polished, lam_polished),
    )
    use = jnp.max(error_polished) <= jnp.maximum(jnp.max(error), 1e-13)
    x = jnp.where(use, x_polished, x)
    lam = jnp.where(use, lam_polished, lam)
    error = jnp.where(use, error_polished, error)

    report = _report(scaled, infeasible, error, iterations, step, tol)
    root = jnp.concatenate([scaling.d * x, scaling.e * lam / scaling.c])
    solution = implicit_solution(
        _active_set_residual,
        jax.lax.stop_gradient(root),
        (prob, lower, upper, scaling),
        report.converged,
        _active_set_jacobian,
    )
    x, lam = solution[:n], solution[n:]
    con = prob.a @ x
    violation = jnp.maximum(jnp.maximum(prob.low - con, con - prob.up), 0.0)
    return QPSolution(
        x=x,
        obj=0.5 * jnp.vdot(x, prob.p @ x) + jnp.vdot(prob.q, x),
        multipliers=lam,
        primal_residual=jax.lax.stop_gradient(jnp.max(violation, initial=0.0)),
        dual_residual=jax.lax.stop_gradient(jnp.max(jnp.abs(prob.p @ x + prob.q + prob.a.T @ lam))),
        report=report,
    )


_solve_kernel = compile_kernel(_solve, static_argnames=("tol", "max_iter"))


def solve_qp_canonical(
    p: ArrayLike,
    q: ArrayLike,
    a: ArrayLike,
    low: ArrayLike,
    up: ArrayLike,
    *,
    tol: float = 1e-8,
    max_iter: int = 60,
) -> QPSolution:
    """Minimize ``0.5 z^T P z + q^T z`` subject to ``low <= A z <= up``.

    Args:
        p: Positive-semidefinite Hessian ``(n, n)``. Only its symmetric part matters.
        q: Linear term ``(n,)``.
        a: Constraint matrix ``(m, n)``.
        low: Lower sides ``(m,)``; ``-inf`` leaves a row without one.
        up: Upper sides ``(m,)``; ``inf`` leaves a row without one. A row with equal
            sides is an equality.
        tol: Largest accepted error in the optimality conditions of the equilibrated
            problem.
        max_iter: Cap on interior-point iterations.

    Returns:
        A `QPSolution`. Its ``x`` and ``multipliers`` are differentiable in every datum,
        in forward and reverse mode.
    """
    if tol <= 0.0 or max_iter < 1:
        raise ValueError("tol must be positive and max_iter must be at least 1")
    p = jnp.atleast_2d(jnp.asarray(p, dtype=float))
    n = p.shape[0]
    if p.shape != (n, n):
        raise ValueError(f"p must be a square matrix, got shape {p.shape}")
    p = 0.5 * (p + p.T)
    q = _vector(q, n, "q")
    a = jnp.asarray(a, dtype=float)
    if a.ndim != 2 or a.shape[1] != n:
        raise ValueError(f"the constraint matrix must have {n} columns, got shape {a.shape}")
    m = a.shape[0]
    prob = _Problem(p, q, a, _vector(low, m, "low"), _vector(up, m, "up"))
    return _solve_kernel(prob, tol=float(tol), max_iter=int(max_iter))


def _report(
    scaled: _Problem, infeasible: Array, error: Array, iterations: Array, step: Array, tol: float
) -> SolveReport:
    """Grade the KKT error, and name the cause of a failure where it can be proved."""
    worst = jnp.max(error)
    finite = jnp.all(jnp.isfinite(error))
    crossed = jnp.any((scaled.low > scaled.up) | (scaled.low == jnp.inf) | (scaled.up == -jnp.inf))
    eigenvalues = jnp.linalg.eigvalsh(jnp.where(jnp.isfinite(scaled.p), scaled.p, 0.0))
    nonconvex = eigenvalues[0] < -1e-9 * jnp.maximum(1.0, eigenvalues[-1])
    status = jnp.where(worst <= tol, SolveStatus.CONVERGED, SolveStatus.MAX_ITERATIONS)
    status = jnp.where(infeasible & (worst > tol), SolveStatus.INFEASIBLE, status)
    status = jnp.where(finite, status, SolveStatus.NONFINITE)
    status = jnp.where(crossed, SolveStatus.INFEASIBLE, status)
    status = jnp.where(nonconvex, SolveStatus.INVALID_INPUT, status)
    return jax.lax.stop_gradient(SolveReport(status, iterations, worst, step, jnp.argmax(error)))


def _rows(
    matrix: ArrayLike | None, rhs: ArrayLike | None, n: int, names: tuple[str, str]
) -> tuple[Array, Array] | None:
    """Validate one ``(matrix, right-hand side)`` pair of constraints."""
    if matrix is None and rhs is None:
        return None
    if matrix is None or rhs is None:
        raise ValueError(f"pass {names[0]} and {names[1]} together")
    rows = jnp.asarray(matrix, dtype=float)
    rows = rows[None, :] if rows.ndim == 1 else rows
    if rows.ndim != 2 or rows.shape[1] != n:
        raise ValueError(f"{names[0]} must have {n} columns, got shape {rows.shape}")
    return rows, _vector(rhs, rows.shape[0], names[1])


def solve_qp(
    p: ArrayLike,
    q: ArrayLike,
    *,
    a_eq: ArrayLike | None = None,
    b_eq: ArrayLike | None = None,
    g_ineq: ArrayLike | None = None,
    h_ineq: ArrayLike | None = None,
    lb: ArrayLike | None = None,
    ub: ArrayLike | None = None,
    tol: float = 1e-8,
    max_iter: int = 60,
) -> QPSolution:
    """Solve ``min 0.5 z^T P z + q^T z`` with optional equality/inequality/box constraints.

    Args:
        p: Positive-semidefinite Hessian ``(n, n)``. Only its symmetric part matters.
        q: Linear term ``(n,)``.
        a_eq: Optional equality-constraint matrix ``A_eq`` in ``A_eq z = b_eq``.
        b_eq: Optional equality-constraint vector ``b_eq``.
        g_ineq: Optional inequality-constraint matrix ``G`` in ``G z <= h``.
        h_ineq: Optional inequality-constraint vector ``h``.
        lb: Optional lower box bound ``lb <= z`` (scalars broadcast).
        ub: Optional upper box bound ``z <= ub`` (scalars broadcast).
        tol: Largest accepted error in the optimality conditions of the equilibrated
            problem.
        max_iter: Cap on interior-point iterations.

    Returns:
        A `QPSolution`. The multipliers follow the order equalities, inequalities, box.
        A failure doesn't raise, so check ``converged`` or call ``check()``. The decision
        vector ``x`` is differentiable with respect to every datum.
    """
    p = jnp.atleast_2d(jnp.asarray(p, dtype=float))
    n = p.shape[0]
    rows, lows, ups = [], [], []
    equalities = _rows(a_eq, b_eq, n, ("a_eq", "b_eq"))
    if equalities is not None:
        rows.append(equalities[0])
        lows.append(equalities[1])
        ups.append(equalities[1])
    inequalities = _rows(g_ineq, h_ineq, n, ("g_ineq", "h_ineq"))
    if inequalities is not None:
        rows.append(inequalities[0])
        lows.append(jnp.full(inequalities[1].shape, -jnp.inf))
        ups.append(inequalities[1])
    if lb is not None or ub is not None:
        rows.append(jnp.eye(n))
        lows.append(_vector(-jnp.inf if lb is None else lb, n, "lb"))
        ups.append(_vector(jnp.inf if ub is None else ub, n, "ub"))
    return solve_qp_canonical(
        p,
        q,
        jnp.concatenate(rows) if rows else jnp.zeros((0, n)),
        jnp.concatenate(lows) if lows else jnp.zeros((0,)),
        jnp.concatenate(ups) if ups else jnp.zeros((0,)),
        tol=tol,
        max_iter=max_iter,
    )


__all__ = [
    "QPSolution",
    "solve_qp",
    "solve_qp_canonical",
]
