"""Find a chemical equilibrium, from any feed, at a temperature or an enthalpy.

The reactor and the reactive flash share this solver. Its unknowns are the
logarithm of every reacting species' amount, the extents, and the temperature if
the enthalpy is specified. The logarithms keep a species that's nearly used up
accurate, where ``feed + extent @ nu`` would lose it to roundoff.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, NamedTuple

import jax
import jax.numpy as jnp
from jax import Array

from fugacio.thermo._iteration import primal_call
from fugacio.thermo.components import get
from fugacio.thermo.diagnostics import SolveReport, SolveStatus, residual_report, with_status
from fugacio.thermo.implicit import implicit_solution

#: Trace of each reacting species (per mole of feed) that makes any feed feasible.
_TRACE = 1e-14
#: Amount (per mole of feed) below which a balance is judged absolutely.
_BALANCE_FLOOR = 1e-4
#: Log mole fractions of the step limits: a trace species, and how far it may grow at once.
_LN_TRACE, _LN_GROWN = -18.4, -9.21

#: Least curvature of the Gibbs energy, relative to an ideal mixture's, for a Newton step.
_LEAST_CURVATURE = 0.05


def temperature_range(components: tuple[str, ...]) -> tuple[float, float]:
    """Temperatures (K) that an energy balance over these components may reach.

    A heat capacity made of molecular vibrations keeps its physical limit at a high
    temperature. A polynomial soon loses its meaning above the range of its data.
    """
    correlations = [get(name).cp_ig for name in components]
    physical = all(c is not None and c.vibrations for c in correlations)
    return 50.0, (3500.0 if physical else 2000.0)


class Equilibrium(NamedTuple):
    """Amounts (mol/s), extents (mol/s), temperature (K), and the solve report."""

    n: Array
    extent: Array
    t: Array
    report: SolveReport


def chemical_equilibrium(
    ln_excess: Callable[[Array, Array, Any], Array],
    ln_k: Callable[[Array, Any], Array],
    enthalpy: Callable[[Array, Array, Any], Array] | None,
    nu: Array,
    feed: Array,
    t: Array,
    target: Array | None,
    parameters: Any,
    *,
    t_range: tuple[float, float],
    tol: float,
    max_iter: int,
    acceptable: Callable[[Array, Array, Any], Array] | None = None,
) -> Equilibrium:
    """Solve ``nu @ ln(a) = ln_k`` with ``n = feed + extent @ nu``.

    Args:
        ln_excess: ``(z, t, parameters)`` to the log ratio of each activity to its mole
            fraction in the whole mixture.
        ln_k: ``(t, parameters)`` to the log equilibrium constants.
        enthalpy: ``(n, t, parameters)`` to the enthalpy with formation (J), for an
            energy balance.
        nu: Stoichiometry ``(reactions, components)``.
        feed: Feed amounts (mol/s).
        t: Temperature (K), where the search starts if there's an energy balance.
        target: Enthalpy (J per mol of feed) of the products, or ``None`` at a given ``t``.
        parameters: Everything else that the functions depend on.
        t_range: Temperatures (K) that an energy balance may reach.
        tol: Scaled residual tolerance.
        max_iter: Cap on the iterations.
        acceptable: ``(z, t, parameters)`` to whether the phases of an equilibrium are
            stable. If they aren't, another equilibrium may have a lower Gibbs energy, so the
            search starts again from few reactants and from few products, and the lowest
            energy wins.
    """
    size, thermal = feed.size, enthalpy is not None
    count = nu.shape[0]
    total = jnp.where(jnp.sum(feed) > 0.0, jnp.sum(feed), 1.0)
    theta = {
        "nu": nu,
        "feed": feed / total,
        "t": t,
        "target": jnp.asarray(0.0) if target is None else target,
        "parameters": parameters,
    }

    def amounts(ln_n: Array, th: Any) -> tuple[Array, Array, Array]:
        """Amounts per mole of feed, the feed with its traces, and which species react."""
        reacting = jnp.any(th["nu"] != 0.0, axis=0)
        fed = th["feed"] + _TRACE * reacting
        # An inert species keeps its feed, which may be zero; its unknown is unused.
        return jnp.where(reacting, jnp.exp(ln_n), fed), fed, reacting

    def residual(state: Array, th: Any) -> Array:
        ln_n, extent = state[:size], state[size : size + count]
        temperature = state[-1] * 100.0 if thermal else th["t"]
        n, fed, reacting = amounts(ln_n, th)
        whole = jnp.sum(n)
        weight = jax.lax.stop_gradient(1.0 / (n + fed + _BALANCE_FLOOR))
        terms = [
            jnp.where(reacting, (n - fed - extent @ th["nu"]) * weight, ln_n),
            th["nu"]
            @ (
                jnp.where(reacting, ln_n - jnp.log(whole), 0.0)
                + ln_excess(n / whole, temperature, th["parameters"])
            )
            - ln_k(temperature, th["parameters"]),
        ]
        if thermal:
            assert enthalpy is not None
            gap = enthalpy(n, temperature, th["parameters"]) - th["target"]
            terms.append(jnp.atleast_1d(gap / 1e4))
        return jnp.concatenate(terms)

    def downhill(matrix: Array, nu: Array, inverse: Array, share: Array) -> Array:
        """Step matrix that lowers the Gibbs energy of the mixture.

        The Gibbs energy of an ideal mixture is convex in the extents, but that of a
        liquid that would rather split isn't. Newton's method then climbs, so leave the
        activity coefficients' share out of the matrix until the curvature is positive.
        """
        gaps = slice(size, size + count)
        ideal = jnp.where(inverse > 0.0, nu, 0.0) - jnp.sum(nu, axis=1)[:, None] * share
        convex = (ideal * inverse) @ nu.T
        curvature = (matrix[gaps, :size] * inverse) @ nu.T
        scale = 1.0 / jnp.sqrt(jnp.diag(convex))
        factor = jnp.linalg.cholesky(scale[:, None] * convex * scale + 1e-12 * jnp.eye(count))
        half = jax.scipy.linalg.solve_triangular(
            factor, scale[:, None] * (curvature + curvature.T) * scale / 2.0, lower=True
        )
        relative = jax.scipy.linalg.solve_triangular(factor, half.T, lower=True)
        curved = jnp.linalg.eigvalsh(relative)[0] > _LEAST_CURVATURE
        rows = jnp.where(curved, matrix[gaps, :size], ideal)
        return matrix.at[gaps, :size].set(rows)

    def iterate(th: Any) -> tuple[Array, Array, Array, Array]:
        """Newton's method with the step limits of the NASA CEA program.

        No major species changes by more than a factor of ``e**2`` in one step, the
        temperature changes by at most a fifth, and no trace species grows past a
        fraction of about 1e-4 (Gordon and McBride, NASA RP-1311, section 2.3). That
        makes any feed a good enough start for an ideal mixture. See `downhill` for others.
        """
        _, fed, reacting = amounts(jnp.zeros(size), th)
        start = jnp.concatenate(
            [
                jnp.log(jnp.where(reacting, jnp.maximum(fed, 1.0 / size), 1.0)),
                jnp.zeros(count),
                jnp.atleast_1d(jnp.clip(th["t"], *t_range) / 100.0) if thermal else jnp.zeros(0),
            ]
        )
        directions = jnp.eye(start.size)

        def cond(carry: tuple[Array, Array, Array, Array]) -> Array:
            _, error, _, i = carry
            return (error > tol) & (i < max_iter)

        def body(carry: tuple[Array, Array, Array, Array]) -> tuple[Array, Array, Array, Array]:
            state, _, _, i = carry
            value, push = jax.linearize(lambda x: residual(x, th), state)
            matrix = jax.vmap(push)(directions).T
            ln_n = state[:size]
            n, _, _ = amounts(ln_n, th)
            # Scale each balance by its own species, so that a trace isn't lost.
            own = jnp.where(reacting, 1.0 + _BALANCE_FLOOR / (n + fed), 1.0)
            share = jnp.where(reacting, n / jnp.sum(n), 0.0)
            matrix = downhill(matrix, th["nu"], jnp.where(reacting, 1.0 / n, 0.0), share)
            rows = jnp.concatenate([own, jnp.ones(count + thermal)])
            step = jnp.linalg.solve(rows[:, None] * matrix, -rows * value)
            d_ln_n = step[:size]
            d_ln_whole = jnp.sum(share * d_ln_n)
            ln_z = ln_n - jnp.log(jnp.sum(n))
            major = reacting & (ln_z > _LN_TRACE)
            change = jnp.max(jnp.where(major, jnp.abs(d_ln_n), 5.0 * jnp.abs(d_ln_whole)))
            if thermal:
                change = jnp.maximum(change, 10.0 * jnp.abs(step[-1] / state[-1]))
            growth = d_ln_n - d_ln_whole
            rising = reacting & ~major & (growth > 0.0)
            room = jnp.where(rising, (_LN_GROWN - ln_z) / jnp.where(rising, growth, 1.0), 1.0)
            damping = jnp.minimum(2.0 / jnp.maximum(change, 2.0), jnp.min(room))
            new = state + jnp.minimum(damping, 1.0) * step
            if thermal:
                new = new.at[-1].set(jnp.clip(new[-1], t_range[0] / 100.0, t_range[1] / 100.0))
            error = jnp.max(jnp.abs(value))
            # The last evaluation judges the state that's returned.
            new = jnp.where(error > tol, new, state)
            return new, error, jnp.max(jnp.abs(new - state)), i + 1

        def search(start: Array) -> tuple[Array, Array, Array, Array]:
            first = (start, jnp.asarray(jnp.inf), jnp.asarray(0.0), jnp.asarray(0))
            return jax.lax.while_loop(cond, body, first)

        if acceptable is None:
            return search(start)

        # Some species only on the left of the equations, or only on the right, may be scarce.
        lean = jnp.sign(jnp.sum(th["nu"], axis=0))
        scarce = jnp.stack([jnp.zeros(size), lean < 0.0, lean > 0.0]) * jnp.log(0.02)
        amounts_tried = jnp.concatenate([start[:size] + scarce[:1], scarce[1:]])
        starts = [start.at[:size].set(jnp.where(reacting, ln_n, 0.0)) for ln_n in amounts_tried]

        def energy(end: tuple[Array, Array, Array, Array]) -> tuple[Array, Array]:
            """Gibbs energy over RT per mole of feed, and whether the state is stable."""
            state, error, _, _ = end
            n, _, _ = amounts(state[:size], th)
            temperature = state[-1] * 100.0 if thermal else th["t"]
            z = n / jnp.sum(n)
            ln_a = jnp.log(jnp.where(n > 0.0, z, 1.0)) + ln_excess(z, temperature, th["parameters"])
            value = n @ jnp.where(n > 0.0, ln_a, 0.0)
            value = value - state[size : size + count] @ ln_k(temperature, th["parameters"])
            solved = (error <= tol) & jnp.isfinite(value)
            assert acceptable is not None
            stable = solved & acceptable(z, temperature, th["parameters"])
            return jnp.where(solved, value, jnp.inf), stable

        def again(carry: tuple[Any, Array, Array, Array]) -> tuple[Any, Array, Array, Array]:
            kept, least, _, k = carry
            end = search(jnp.stack(starts)[k])
            value, stable = energy(end)
            better = (k == 0) | (value < least)
            kept = jax.tree_util.tree_map(lambda new, old: jnp.where(better, new, old), end, kept)
            return kept, jnp.minimum(value, least), stable, k + 1

        empty = (start, jnp.asarray(jnp.inf), jnp.asarray(0.0), jnp.asarray(0))
        kept, _, _, _ = jax.lax.while_loop(
            lambda carry: ~carry[2] & (carry[3] < len(starts)),
            again,
            (empty, jnp.asarray(jnp.inf), jnp.asarray(False), jnp.asarray(0)),
        )
        return kept

    state, error, step, iterations = primal_call(iterate, (theta,))
    report = residual_report(error, tol, iterations=iterations, step_norm=step)
    solution = implicit_solution(residual, state, theta, report.converged)
    ln_n, extent = solution[:size], solution[size : size + count] * total
    found_t = solution[-1] * 100.0 if thermal else t
    if thermal:
        beyond = (found_t <= t_range[0] + 1e-6) | (found_t >= t_range[1] - 1e-6)
        report = with_status(report, ~report.converged & beyond, SolveStatus.OUT_OF_DOMAIN)
    # Keep the element balance exact where a difference can represent the amount.
    exact = feed + extent @ nu
    reacting = jnp.any(nu != 0.0, axis=0)
    traces = jnp.where(reacting, total * jnp.exp(ln_n), feed)
    return Equilibrium(jnp.where(exact > 1e-6 * total, exact, traces), extent, found_t, report)
