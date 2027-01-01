"""The search behind design specifications.

Newton's method starts from the caller's values. If it fails, for example because the
measurement doesn't change there, it starts again from better values between the bounds.
Units stay in their own compiled kernels: an ordinary call runs the search on the host, and
an enclosing `jax.jit` stages the same search.
"""

from __future__ import annotations

import warnings
from collections.abc import Callable
from functools import partial
from typing import Any, NamedTuple

import jax
import jax.numpy as jnp
from jax import Array

from fugacio.sim.numerics import newton_iterations, value_and_jacobian
from fugacio.thermo._iteration import known, primal_call
from fugacio.thermo.diagnostics import (
    ConvergenceError,
    FugacioWarning,
    SolveReport,
    SolveResult,
    SolveStatus,
    residual_report,
)
from fugacio.thermo.implicit import ResidualFn, implicit_solution
from fugacio.thermo.linear import DenseJacobian

#: Ratio of the bounds from which a variable is searched by its logarithm.
_WIDE = 20.0

#: Relative miss accepted where roundoff in the flowsheet keeps Newton from doing better.
_STALL = 1e-7

#: Points for each variable at which a search looks for a better start.
_SAMPLES = 32

#: Starts to try from a scattered set of points, if there's more than one variable.
_SCATTERED = 3

#: Width of a bracket, as a fraction of the bounds, and miss at which Newton takes over.
_NARROW, _NEAR = 1e-9, 1e-6

#: Steps with which targets move from what a start gives to what's wanted: the first one,
#: the least one, and how many to try.
_FIRST_MOVE, _LEAST_MOVE, _MOVES = 0.25, 1e-3, 40

Function = Callable[[Array], Array]
Loop = Callable[[Callable[[Any], Array], Callable[[Any], Any], Any], Any]


class Found(NamedTuple):
    """Where a search ended.

    Attributes:
        value: The best point.
        report: Report of the solve that found it, with the iterations of them all.
        least: Least residual that a search between the bounds came across, or NaN if
            none was needed.
        most: The greatest one.
    """

    value: Array
    report: SolveReport
    least: Array
    most: Array


def _host_loop(condition: Callable[[Any], Array], body: Callable[[Any], Any], state: Any) -> Any:
    while bool(condition(state)):
        state = body(state)
    return state


class _Sweep(NamedTuple):
    """State of a sweep. Places are fractions of the way between the bounds."""

    variable: Array  # the one that's being adjusted
    trial: Array  # its number of evaluations
    x: Array
    points: Array  # x after each variable
    misses: Array  # at the sampled places
    tried: Array  # which gaps between them have been searched
    low: Array  # the bracket
    high: Array
    at_low: Array
    best: Array  # the place with the least miss
    least_miss: Array
    least: Array  # range of every equation
    most: Array


def _sweep(
    f: Function, x0: Array, lower: Array, width: Array, loop: Loop
) -> tuple[Array, Array, Array]:
    """Adjust one variable at a time until its own equation holds.

    A measurement is often flat over part of its range. A drum below the bubble point has
    no vapor, for example, whatever its exact temperature. So this looks for a sign change,
    takes the one nearest to where it started, and narrows it down.

    Returns the point after each variable, and the least and greatest of ``f`` on the way.
    """
    places = jnp.linspace(0.0, 1.0, _SAMPLES)
    near = (x0 - lower) / jnp.where(width > 0.0, width, 1.0)
    gaps = _SAMPLES - 1

    def step(state: _Sweep) -> _Sweep:
        j, i, tried = state.variable, state.trial, state.tried
        sampling = i < _SAMPLES
        middle = 0.5 * (state.low + state.high)
        place = jnp.where(sampling, places[jnp.minimum(i, _SAMPLES - 1)], middle)
        # One evaluation serves both phases, so a flowsheet compiles only once here.
        every = f(state.x.at[j].set(lower[j] + width[j] * place))
        miss = every[j]
        misses = jnp.where(sampling, state.misses.at[i].set(miss, mode="drop"), state.misses)
        beyond = miss * state.at_low > 0.0
        low, high = jnp.where(beyond, middle, state.low), jnp.where(beyond, state.high, middle)
        at_low = jnp.where(beyond, miss, state.at_low)
        size = jnp.where(jnp.isfinite(miss), jnp.abs(miss), jnp.inf)
        closer = size < state.least_miss
        best, least_miss = jnp.where(closer, place, state.best), jnp.minimum(size, state.least_miss)

        # A sign change at a jump isn't a solution, so go on to the next one.
        change = (misses[:-1] * misses[1:] <= 0.0) & ~tried
        far = jnp.abs(0.5 * (places[:-1] + places[1:]) - near[j])
        nearest = jnp.argmin(jnp.where(change, far, jnp.inf))
        sampled = i >= _SAMPLES - 1
        ended = (i == _SAMPLES - 1) | (sampled & (high - low <= _NARROW))
        hit = sampled & (least_miss < _NEAR)
        done = hit | (ended & ~jnp.any(change))
        fresh = ended & ~done
        settled = state.x.at[j].set(lower[j] + width[j] * best)
        return _Sweep(
            variable=jnp.where(done, j + 1, j),
            trial=jnp.where(done, 0, i + 1),
            x=jnp.where(done, settled, state.x),
            points=jnp.where(done, state.points.at[j].set(settled), state.points),
            misses=misses,
            tried=jnp.where(done, False, tried.at[nearest].set(tried[nearest] | fresh)),
            low=jnp.where(fresh, places[nearest], low),
            high=jnp.where(fresh, places[nearest + 1], high),
            at_low=jnp.where(fresh, misses[nearest], at_low),
            best=best,
            least_miss=jnp.where(done, jnp.inf, least_miss),
            least=jnp.fmin(state.least, every),
            most=jnp.fmax(state.most, every),
        )

    first, zero, unknown = jnp.asarray(0), jnp.zeros(()), jnp.full_like(x0, jnp.nan)
    start = _Sweep(
        variable=first,
        trial=first,
        x=x0,
        points=jnp.zeros((x0.size, x0.size)),
        misses=jnp.full(_SAMPLES, jnp.nan),
        tried=jnp.zeros(gaps, dtype=bool),
        low=zero,
        high=zero,
        at_low=zero,
        best=zero,
        least_miss=jnp.asarray(jnp.inf),
        least=unknown,
        most=unknown,
    )
    end = loop(lambda state: state.variable < x0.size, step, start)
    return end.points, end.least, end.most


def _scatter(f: Function, lower: Array, width: Array, loop: Loop) -> tuple[Array, Array, Array]:
    """The best of many points between the bounds, and the least and greatest of ``f``."""
    # An additive sequence fills the box evenly without lining up along an axis.
    root = 2.0
    for _ in range(50):
        root = (1.0 + root) ** (1.0 / (lower.size + 1))
    steps = root ** -jnp.arange(1.0, lower.size + 1.0)
    index = jnp.arange(1.0, _SAMPLES * lower.size + 1.0)[:, None]
    points = lower + width * ((0.5 + index * steps) % 1.0)
    _, misses = loop(
        lambda state: state[0] < len(points),
        lambda state: (state[0] + 1, state[1].at[state[0]].set(f(points[state[0]]))),
        (jnp.asarray(0), jnp.full_like(points, jnp.nan)),
    )
    misses = jnp.where(jnp.isfinite(misses), misses, jnp.nan)
    # Equations count alike, whatever their units.
    size = jnp.nanmax(jnp.abs(misses), axis=0)
    total = jnp.sum((misses / jnp.where(size > 0.0, size, 1.0)) ** 2, axis=1)
    ranked = jnp.argsort(jnp.where(jnp.isfinite(total), total, jnp.inf))
    return points[ranked[:_SCATTERED]], jnp.nanmin(misses, axis=0), jnp.nanmax(misses, axis=0)


def _forgiving(f: Function, size: int, errors: list[Exception]) -> Function:
    """``f``, but NaN at a point where a unit raises, which goes on a list instead."""

    def tried(x: Array) -> Array:
        try:
            with warnings.catch_warnings():
                # What a unit says about a trial isn't about the answer.
                warnings.simplefilter("ignore", FugacioWarning)
                return f(x)
        except (ConvergenceError, ValueError) as error:
            errors.append(error)
            return jnp.full(size, jnp.nan)

    return tried


def _find(
    f: Callable[[Array, Any], Array],
    tol: float,
    max_iter: int,
    search: bool,
    params: Any,
    x0: Array,
    lower: Array,
    upper: Array,
) -> Found:
    """Detached solve of ``f(x, params) = 0``. ``search`` allows other starts."""
    n = x0.size
    host = known((params, x0, lower, upper))
    errors: list[Exception] = []
    scaled: Function = lambda x: f(x, params)  # noqa: E731
    if host:
        scaled = _forgiving(scaled, n, errors)
    loop: Loop = _host_loop if host else jax.lax.while_loop
    attempts = 1 if not search else 1 + n + (_SCATTERED if n > 1 else 0)

    def newton(start: Array, shift: Array | float = 0.0) -> SolveResult:
        solved = newton_iterations(
            lambda x, shift: scaled(x) - shift,
            lambda x, _: DenseJacobian(value_and_jacobian(scaled, x, n)[1]),
            start,
            shift,
            scale=jnp.ones(n),
            tolerance=tol,
            max_iterations=max_iter,
            lower=lower,
            upper=upper,
        )
        report = solved.report
        floor = (report.status == SolveStatus.STALLED) & (report.residual_norm <= _STALL)
        status = jnp.where(floor, SolveStatus.CONVERGED, report.status)
        return SolveResult(solved.value, report._replace(status=status))

    def follow(start: Array, spent: Array) -> SolveResult:
        """Solve for targets that move from what ``start`` gives to the wanted ones.

        ``spent`` is the number of iterations so far.
        """
        gap = scaled(start)

        def move(state: tuple) -> tuple:
            count, left, step, x, report, spent = state
            goal = jnp.maximum(left - step, 0.0)
            solved = newton(x, goal * gap)
            ok = solved.report.converged
            return (
                count + 1,
                jnp.where(ok, goal, left),
                jnp.where(ok, 2.0 * step, 0.25 * step),
                jnp.where(ok, solved.value, x),
                jax.tree_util.tree_map(
                    lambda new, old: jnp.where(ok, new, old), solved.report, report
                ),
                spent + solved.report.iterations,
            )

        zero = jnp.asarray(0)
        blank = residual_report(jnp.full(n, jnp.inf))
        first = (zero, jnp.asarray(1.0), jnp.asarray(_FIRST_MOVE), start, blank, spent)
        _, left, _, x, report, spent = loop(
            lambda state: (state[1] > 0.0) & (state[2] > _LEAST_MOVE) & (state[0] < _MOVES),
            move,
            first,
        )
        # On the way, only the moved targets are met.
        short = residual_report(left * gap, tol)
        report = jax.tree_util.tree_map(lambda a, b: jnp.where(left > 0.0, a, b), short, report)
        return SolveResult(x, report._replace(iterations=spent))

    def look(_: Any) -> tuple[Array, Array, Array]:
        # An open side reaches a little beyond the starting value.
        reach = 10.0 * jnp.maximum(jnp.abs(x0), 1.0)
        low = jnp.where(jnp.isfinite(lower), lower, x0 - reach)
        width = jnp.where(jnp.isfinite(upper), upper, x0 + reach) - low
        points, least, most = _sweep(scaled, x0, low, width, loop)
        if n > 1:
            more, lesser, greater = _scatter(scaled, low, width, loop)
            points = jnp.concatenate((points, more))
            least, most = jnp.fmin(least, lesser), jnp.fmax(most, greater)
        return points, least, most

    def attempt(state: tuple) -> tuple:
        i, best, spent, seen = state
        if host:
            seen = look(None) if int(i) == 1 else seen
        elif search:
            seen = jax.lax.cond(i == 1, look, lambda _: seen, None)
        begin = jnp.where(i == 0, x0, seen[0][jnp.maximum(i - 1, 0)])
        solved = newton(begin)
        if n > 1 and search:
            # One variable has its sign change already.
            again = (i > 0) & ~solved.report.converged
            used = solved.report.iterations
            if not host:
                solved = jax.lax.cond(again, follow, lambda *_: solved, begin, used)
            elif bool(again):
                solved = follow(begin, used)
        # A miss that isn't a number never beats another one.
        closer = solved.report.residual_norm < best.report.residual_norm
        better = (i == 0) | closer | ~jnp.isfinite(best.report.residual_norm)
        best = jax.tree_util.tree_map(lambda a, b: jnp.where(better, a, b), solved, best)
        return i + 1, best, spent + solved.report.iterations, seen

    unknown = jnp.full(n, jnp.nan)
    seen = jnp.broadcast_to(x0, (max(attempts - 1, 1), n)), unknown, unknown
    best = SolveResult(x0, residual_report(jnp.full(n, jnp.inf)))
    _, best, spent, (_, least, most) = loop(
        lambda state: (state[0] < attempts) & ~state[1].report.converged,
        attempt,
        (jnp.asarray(0), best, jnp.asarray(0), seen),
    )
    if errors and not bool(jnp.isfinite(best.report.residual_norm)):
        raise errors[0]  # Nothing worked anywhere, so this is what's wrong.
    return Found(best.value, best.report._replace(iterations=spent), least, most)


def solve_within(
    residual: ResidualFn,
    params: Any,
    u0: Array,
    *,
    tol: float,
    max_iter: int,
    scale: Array,
    lower: Array,
    upper: Array,
    search: bool = True,
) -> Found:
    """Solve ``residual(u, params) = 0`` from ``u0``, or from better starts between bounds.

    Args:
        residual: Square system of equations.
        params: Differentiable parameters of the residual.
        u0: First start.
        tol: Largest scaled residual of a solution.
        max_iter: Newton steps from each start.
        scale: Characteristic size of each residual.
        lower: Lower bounds.
        upper: Upper bounds.
        search: Whether to look for other starts if the first one fails.

    Returns:
        The best point, with the derivative of the solution in ``params``.

    Raises:
        ConvergenceError: If ``residual`` raises one at every point, in ordinary code.
        ValueError: If ``residual`` raises one at every point, in ordinary code.
    """
    # A variable that can change a lot in proportion, such as a pressure, is searched by its
    # logarithm. Boiling points, for example, then lie on an almost straight line.
    low, high = jax.lax.stop_gradient((lower, upper))
    wide = (low > 0.0) & (high > _WIDE * low)

    def to_search(u: Array, wide: Array) -> Array:
        return jnp.where(wide, jnp.log(jnp.where(wide, u, 1.0)), u)

    def to_value(x: Array, wide: Array) -> Array:
        return jnp.where(wide, jnp.exp(jnp.where(wide, x, 0.0)), x)

    def scaled(x: Array, given: tuple[Any, Array, Array]) -> Array:
        params, scale, wide = given
        return residual(to_value(x, wide), params) / scale

    found = primal_call(
        partial(_find, scaled, tol, max_iter, search),
        (
            (params, scale, wide),
            to_search(jnp.clip(u0, low, high), wide),
            to_search(low, wide),
            to_search(high, wide),
        ),
    )
    root = jnp.clip(to_value(found.value, wide), low, high)
    value = implicit_solution(residual, root, params, found.report.converged)
    return Found(value, found.report, found.least * scale, found.most * scale)
