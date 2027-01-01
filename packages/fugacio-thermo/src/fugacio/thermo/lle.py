"""Liquid-liquid equilibrium (LLE): two-liquid flash, tie-lines, and binodals.

Partially miscible liquids split into two phases ``I`` and ``II`` whose component
fugacities are equal. With an activity-coefficient model that equality is the
*isoactivity* condition

    x_i^I gamma_i(x^I, T) = x_i^II gamma_i(x^II, T),

i.e., ``K_i = x_i^II / x_i^I = gamma_i^I / gamma_i^II``,
closed by the same Rachford-Rice material balance as a vapor-liquid flash, with
the phase fraction ``psi`` now the mole fraction in phase ``II``:

    sum_i z_i (K_i - 1) / (1 + psi (K_i - 1)) = 0,
    x_i^I = z_i / (1 + psi (K_i - 1)),   x_i^II = K_i x_i^I.

The flash is stability-first. The tangent-plane search of
`fugacio.thermo.stability.liquid_stability` decides whether a split exists: an
established stable liquid is returned as one phase (``psi = 0``), and an unstable
one seeds the isoactivity iteration from its most negative trial phase, which
avoids the ever-present trivial solution ``x^I = x^II = z``. Two liquids can also have
equal activities without being the most stable pair, so the product is tested too. If it
would split again, or if the iteration fails, a descent on the Gibbs energy from the new
trial phase takes over. An iteration that still collapses onto the trivial solution is
reported as ``TRIVIAL``. The converged split is
differentiable in temperature, feed, and the model parameters via implicit
differentiation of the fixed point, so tie-lines move smoothly under a gradient,
which matters for solvent-selection optimization and parameter fitting to
mutual-solubility data.

Only an activity model can describe an LLE; Wilson's model is excluded by
construction (it has no miscibility gap), so use NRTL, UNIQUAC, or UNIFAC.
"""

from __future__ import annotations

from typing import Any, NamedTuple

import jax
import jax.numpy as jnp
from jax import Array

from fugacio.thermo._kernel import compile_function
from fugacio.thermo.activity.models import ActivityModel
from fugacio.thermo.diagnostics import (
    SolveReport,
    SolveStatus,
    canonical_report,
    nan_unless_converged,
    residual_report,
    with_status,
)
from fugacio.thermo.equilibrium import input_report, rachford_rice
from fugacio.thermo.implicit import fixed_point_with_info, gate_tree, implicit_solution
from fugacio.thermo.stability import liquid_stability

ArrayLike = Array | float


class LLEResult(NamedTuple):
    """Result of a two-liquid (LLE) flash.

    Attributes:
        psi: Mole fraction of the feed in liquid phase ``II``.
        x_i: Phase ``I`` (raffinate-like) mole fractions.
        x_ii: Phase ``II`` (extract-like) mole fractions.
        k: Distribution ratios ``K_i = x_i^II / x_i^I`` at the solution.
    """

    psi: Array
    x_i: Array
    x_ii: Array
    k: Array


class LLESolveResult(NamedTuple):
    """Two-liquid flash and its report."""

    value: LLEResult
    report: SolveReport


def _k_from_compositions(model: ActivityModel, t: ArrayLike, x_i: Array, x_ii: Array) -> Array:
    g_i = model.ln_gamma(x_i, t)
    g_ii = model.ln_gamma(x_ii, t)
    return jnp.exp(g_i - g_ii)


def _normalized(n: Array) -> Array:
    return n / jnp.sum(n)


def _split(z: Array, k: Array) -> LLEResult:
    psi = rachford_rice(z, k)
    denom = 1.0 + psi * (k - 1.0)
    x_i = z / denom
    x_ii = k * x_i
    return LLEResult(psi=psi, x_i=x_i / jnp.sum(x_i), x_ii=x_ii / jnp.sum(x_ii), k=k)


#: Distance below the tangent plane that makes a product of the flash unstable.
_UNSTABLE = 1e-7
#: Trial phases tried in turn when a split isn't the most stable one.
_RESCUES = 6


class _Split(NamedTuple):
    amounts: Array  # moles of each component in liquid II, for one mole of feed
    gibbs: Array  # Gibbs energy over RT, without the pure liquids


class _Descent(NamedTuple):
    trial: Array  # amounts to evaluate next, and how far they are from the best ones
    move: Array
    amounts: Array
    gibbs: Array
    moving: Array
    tries: Array


def _descend(model: ActivityModel, t: Array, z: Array, amounts: Array) -> _Split:
    """Minimize the Gibbs energy of two liquids, by Newton's method, from ``amounts``.

    Substitution doesn't contract near a critical composition, or for strongly interacting
    components. A descent on the Gibbs energy always ends in a minimum.
    """
    support = z > 0.0
    safe_z = jnp.where(support, z, 1.0)

    def potential(n: Array) -> Array:
        """Logarithm of the activity of each component."""
        total = jnp.sum(n)
        x = n / jnp.where(total > 0.0, total, 1.0)
        return jnp.where(support, jnp.log(jnp.where(x > 0.0, x, 1.0)) + model.ln_gamma(x, t), 0.0)

    def pull(second: Array) -> tuple[Array, tuple[Array, Array]]:
        """Gradient of the Gibbs energy, again for its derivative, and the energy itself."""
        first = z - second
        gains, losses = potential(second), potential(first)
        slope = gains - losses
        return slope, (slope, first @ losses + second @ gains)

    def step(state: _Descent) -> _Descent:
        """Evaluate the trial once, then go on from it, or halve the step to it."""
        jacobian, (slope, value) = jax.jacfwd(pull, has_aux=True)(state.trial)
        better = value <= state.gibbs + 1e-15 * (1.0 + jnp.abs(state.gibbs))
        second = jnp.where(better, state.trial, state.amounts)

        # With this scaling, the Hessian of an ideal mixture is near the identity.
        size = jnp.where(support, jnp.sqrt(second * (z - second) / safe_z), 0.0)
        hessian = jnp.where(jnp.outer(support, support), jacobian, 0.0) * jnp.outer(size, size)
        hessian = hessian + jnp.diag(jnp.where(support, 0.0, 1.0))
        values, vectors = jnp.linalg.eigh(0.5 * (hessian + hessian.T))
        curvature = jnp.maximum(jnp.abs(values), 1e-6)
        fresh = -size * (vectors @ ((vectors.T @ (size * slope)) / curvature))
        # Go at most 90% of the way to running out of a component in either liquid.
        room = jnp.where(fresh < 0.0, second, z - second)
        used = jnp.where(support, jnp.abs(fresh) / jnp.where(room > 0.0, room, 1.0), 0.0)
        fresh = fresh / jnp.maximum(1.0, jnp.max(used) / 0.9)

        move = jnp.where(better, fresh, 0.5 * state.move)
        largest = jnp.max(jnp.abs(move) / jnp.where(support, second, 1.0))
        moving = jnp.where(better, jnp.max(jnp.abs(slope)) > 1e-12, largest > 1e-14)
        return _Descent(
            trial=second + move,
            move=move,
            amounts=second,
            gibbs=jnp.where(better, value, state.gibbs),
            moving=moving,
            tries=state.tries + 1,
        )

    start = _Descent(
        amounts, jnp.zeros_like(z), amounts, jnp.asarray(jnp.inf), jnp.asarray(True), jnp.asarray(0)
    )
    end = jax.lax.while_loop(lambda state: state.moving & (state.tries < 200), step, start)
    return _Split(end.amounts, end.gibbs)


def _descend_from_trial(
    model: ActivityModel, t: Array, z: Array, second: Array, trial: Array
) -> Array:
    """Amounts in liquid II of the best split that has or replaces the phase ``trial``.

    ``trial`` is a phase that lowers the Gibbs energy of the split in ``second``. It's set
    against the rest of the feed, in a large and in a small amount, and the old split
    starts a descent too.
    """
    ratio = jnp.where(z > 0.0, z / jnp.where(trial > 0.0, trial, 1e-30), jnp.inf)
    most = jnp.min(ratio) * trial
    starts = jnp.clip(jnp.stack([0.9 * most, 0.3 * most, second]), 1e-9 * z, (1.0 - 1e-9) * z)
    ends = jax.vmap(lambda n: _descend(model, t, z, n))(starts)
    gibbs = jnp.where(jnp.isfinite(ends.gibbs), ends.gibbs, jnp.inf)
    return ends.amounts[jnp.argmin(gibbs)]


class _Search(NamedTuple):
    ln_k: Array
    second: Array  # moles of each component in liquid II, for one mole of feed
    trial: Array  # the phase that lowers the Gibbs energy the most
    two: Array  # whether ``ln_k`` is a converged split
    done: Array  # whether the last test found the phases stable
    report: SolveReport
    round: Array


@compile_function("tol", "max_iter")
def flash_lle_with_info(
    model: ActivityModel,
    t: ArrayLike,
    z: Array,
    *,
    k_guess: Array | None = None,
    tol: float = 1e-10,
    max_iter: int = 400,
) -> LLESolveResult:
    """Split feed ``z`` into two liquids at temperature ``t`` (isoactivity flash).

    Args:
        model: Liquid activity-coefficient model (must admit a miscibility gap).
        t: Temperature (K).
        z: Overall (feed) mole fractions; absent components stay absent.
        k_guess: Optional initial distribution ratios ``K_i``. If omitted, the
            tangent-plane stability test decides whether a split exists and seeds
            it.
        tol: Fixed-point convergence tolerance.
        max_iter: Maximum number of fixed-point iterations.

    Returns:
        The split and its report. An established stable liquid converges to one
        phase (``psi = 0``, both compositions equal to ``z``); a collapse onto the
        trivial solution from an unstable feed is ``TRIVIAL``. If the liquids would split
        again, as where three form, it's ``INFEASIBLE``.
    """
    z = jnp.asarray(z, dtype=float)
    t = jnp.asarray(t, dtype=float)
    support = z > 0
    theta = (model, t, z)
    fixed = jax.lax.stop_gradient(theta)

    def g(ln_k: Array, theta: Any) -> Array:
        model_, t_, z_ = theta
        state = _split(z_, jnp.exp(ln_k))
        return jnp.log(_k_from_compositions(model_, t_, state.x_i, state.x_ii))

    def seeded(k: Array) -> Array:
        return jnp.log(jnp.clip(jnp.where(support, k, 1.0), 1e-10, 1e10))

    def substitute(last: _Search) -> tuple[Array, Array, SolveReport]:
        """The split from the last trial phase, first by substitution, then by descent."""
        model_, t_, z_ = fixed

        def descended(_: None) -> Array:
            second = _descend_from_trial(model_, t_, z_, last.second, last.trial)
            x_i, x_ii = _normalized(z_ - second), _normalized(second)
            return jnp.log(_k_from_compositions(model_, t_, x_i, x_ii))

        start = jax.lax.cond(last.round == 0, lambda _: last.ln_k, descended, None)
        solved = fixed_point_with_info(g, fixed, start, tol, max_iter)
        trivial = jnp.max(jnp.where(support, jnp.abs(solved.value), 0.0)) < 1e-6
        report = with_status(solved.report, trivial, SolveStatus.TRIVIAL)
        return solved.value, report.converged, canonical_report(report)

    def search(last: _Search) -> _Search:
        """Round -1 tests the feed, and each later one splits it and tests the split."""
        model_, t_, z_ = fixed
        feed = (jnp.zeros_like(z_), jnp.asarray(False), last.report)
        ln_k, two, report = jax.lax.cond(last.round < 0, lambda _: feed, substitute, last)
        value = _split(z_, jnp.exp(ln_k))
        tested = liquid_stability(model_, t_, jnp.where(two, value.x_i, z_))
        stable = jnp.where(
            last.round < 0, tested.stable & tested.converged, two & (tested.tpd >= -_UNSTABLE)
        )
        return _Search(
            ln_k=jnp.where(
                last.round < 0, seeded(tested.trial / jnp.where(support, z_, 1.0)), ln_k
            ),
            second=jnp.where(two, value.psi * value.x_ii, 0.5 * z_),
            trial=tested.trial,
            two=two,
            done=stable,
            report=report,
            round=last.round + 1,
        )

    guessed = k_guess is not None
    k0 = jnp.asarray(k_guess if guessed else 1.0, dtype=float)
    found = jax.lax.while_loop(
        lambda carry: ~carry.done & (carry.round < _RESCUES),
        search,
        _Search(
            ln_k=jax.lax.stop_gradient(seeded(k0)),
            second=0.5 * fixed[2],
            trial=fixed[2],
            two=jnp.asarray(False),
            done=jnp.asarray(False),
            report=canonical_report(residual_report(jnp.zeros(1))),
            round=jnp.asarray(0 if guessed else -1),
        ),
    )

    def one_liquid(_: None) -> LLESolveResult:
        value = LLEResult(psi=jnp.zeros_like(t), x_i=z, x_ii=z, k=jnp.ones_like(z))
        return LLESolveResult(value, canonical_report(residual_report(jnp.zeros(1))))

    def two_liquids(_: None) -> LLESolveResult:
        ln_k = implicit_solution(lambda x, th: g(x, th) - x, found.ln_k, theta, found.two)
        report = with_status(found.report, found.two & ~found.done, SolveStatus.INFEASIBLE)
        return LLESolveResult(_split(z, jnp.exp(ln_k)), canonical_report(report))

    # Only the branch that applies is differentiated (a discarded failed split
    # would otherwise contribute a NaN derivative).
    result = jax.lax.cond(found.done & ~found.two, one_liquid, two_liquids, None)
    report = with_status(result.report, ~input_report(t, 1.0, z), SolveStatus.INVALID_INPUT)
    return LLESolveResult(gate_tree(result.value, report.converged, theta), report)


def flash_lle(
    model: ActivityModel,
    t: ArrayLike,
    z: Array,
    *,
    k_guess: Array | None = None,
    tol: float = 1e-10,
    max_iter: int = 400,
) -> LLEResult:
    """Two-liquid flash value; NaN when `flash_lle_with_info` reports failure.

    Args:
        model: Liquid activity model.
        t: Temperature (K).
        z: Overall mole fractions, shape ``(n,)``.
        k_guess: First estimate of the distribution ratios. ``None`` lets the stability test choose.
        tol: Largest residual in ``ln K``.
        max_iter: Largest number of iterations.

    Returns:
        The fraction of the second liquid, and the two compositions.
    """
    solved = flash_lle_with_info(model, t, z, k_guess=k_guess, tol=tol, max_iter=max_iter)
    return nan_unless_converged(solved.value, solved.report)


def unstable_composition(model: ActivityModel, t: ArrayLike) -> Array:
    """The composition at which a binary liquid is least stable.

    A gap can lie far from the middle: that of 1-butanol and water ends below 50%
    butanol. Where a liquid has to split, the activity of a component falls as more of it
    is added. This function looks for the steepest fall, or the smallest rise, on a grid.

    Args:
        model: Liquid activity model of two components.
        t: Temperature (K).

    Returns:
        Mole fraction of component 1. It lies inside the miscibility gap if there is one
        that's wider than the grid's spacing of 0.005. It carries no derivative.
    """
    model, t = jax.lax.stop_gradient((model, t))
    x1 = jnp.linspace(0.0025, 0.9975, 200)
    ln_gamma = jax.vmap(lambda x: model.ln_gamma(jnp.stack([x, 1.0 - x]), t)[0])(x1)
    rise = jnp.diff(jnp.log(x1) + ln_gamma)
    return 0.5 * (x1[:-1] + x1[1:])[jnp.argmin(rise)]


def binary_binodal(
    model: ActivityModel,
    t: ArrayLike,
    *,
    feed: ArrayLike | None = None,
    tol: float = 1e-10,
    max_iter: int = 400,
) -> tuple[Array, Array]:
    """Mutual-solubility (binodal) compositions of a binary at temperature ``t``.

    Returns ``(x1_phase_I, x1_phase_II)``, the mole fraction of component 1 in
    each conjugate liquid (the tie-line ends). Any ``feed`` inside the gap gives the
    same pair. Without a gap, or for a feed outside it, both are NaN.

    Args:
        model: Liquid activity model.
        t: Temperature (K).
        feed: Mole fraction of component 1 in a feed inside the gap. ``None`` finds one.
        tol: Largest residual in ``ln K``.
        max_iter: Largest number of iterations.

    Returns:
        The two mole fractions of component 1, the smaller one first.
    """
    feed = unstable_composition(model, t) if feed is None else feed
    z = jnp.asarray([feed, 1.0 - feed])
    solved = flash_lle_with_info(model, t, z, tol=tol, max_iter=max_iter)
    split = solved.report.converged & (solved.value.psi > 0) & (solved.value.psi < 1)
    first, second = solved.value.x_i[0], solved.value.x_ii[0]
    ends = jnp.minimum(first, second), jnp.maximum(first, second)
    report = with_status(solved.report, ~split, SolveStatus.INFEASIBLE)
    return nan_unless_converged(gate_tree(ends, split, (model, t)), report)


def tie_line(
    model: ActivityModel,
    t: ArrayLike,
    z: Array,
    *,
    tol: float = 1e-10,
    max_iter: int = 400,
) -> tuple[Array, Array, Array]:
    """One ternary tie-line through feed ``z``: ``(x_raffinate, x_extract, psi)``.

    A thin wrapper over `flash_lle` returning the two conjugate-phase
    compositions and the phase fraction, the unit of a ternary LLE diagram.

    Args:
        model: Liquid activity model.
        t: Temperature (K).
        z: Overall mole fractions, shape ``(n,)``.
        tol: Largest residual in ``ln K``.
        max_iter: Largest number of iterations.

    Returns:
        ``(x_raffinate, x_extract, psi)``, with the molar fraction ``psi`` of the extract.
    """
    res = flash_lle(model, t, z, tol=tol, max_iter=max_iter)
    return res.x_i, res.x_ii, res.psi


@compile_function("tol", "max_iter")
def binodal_curve(
    model: ActivityModel,
    t: ArrayLike,
    *,
    feed: ArrayLike | None = None,
    tol: float = 1e-10,
    max_iter: int = 400,
) -> tuple[Array, Array]:
    """Binary binodal branches over a temperature range.

    Maps `binary_binodal` across ``t`` and returns
    ``(x1_phase_I, x1_phase_II)`` arrays aligned with the input, the two branches
    of the solubility envelope that meet at the upper (or lower) critical solution
    temperature (NaN beyond it).

    Args:
        model: Liquid activity model.
        t: Temperatures (K), shape ``(m,)``.
        feed: Mole fraction of component 1 in a feed inside the gap. ``None`` finds one.
        tol: Largest residual in ``ln K``.
        max_iter: Largest number of iterations.

    Returns:
        The two mole fractions of component 1 at each temperature, the smaller ones first.
    """

    def one(t_i: Array) -> tuple[Array, Array]:
        return binary_binodal(model, t_i, feed=feed, tol=tol, max_iter=max_iter)

    return jax.vmap(one)(jnp.asarray(t))
