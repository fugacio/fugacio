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
from fugacio.thermo.implicit import bracketed_root_with_info, implicit_solution

#: Trace of each reacting species (per mole of feed) that makes any feed feasible.
_TRACE = 1e-14
#: Amount (per mole of feed) below which a balance is judged absolutely.
_BALANCE_FLOOR = 1e-4
#: Log mole fractions of the step limits: a trace species, and how far it may grow at once.
_LN_TRACE, _LN_GROWN = -18.4, -9.21

#: Logit of the extent's place in its range that a single reaction can reach, either way.
_FAR = 600.0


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
) -> Equilibrium:
    """Solve ``nu @ ln(a) = ln_k`` with ``n = feed + extent @ nu``.

    One reaction at a given temperature is a bracketed search, which can't miss: the log
    activities go from minus to plus infinity along the extent, even if they fall for a
    while because the liquid is unstable. Everything else is a joint Newton iteration.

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

    def iterate(th: Any) -> tuple[Array, Array, Array, Array]:
        """Newton's method with the step limits of the NASA CEA program.

        No major species changes by more than a factor of ``e**2`` in one step, the
        temperature changes by at most a fifth, and no trace species grows past a
        fraction of about 1e-4 (Gordon and McBride, NASA RP-1311, section 2.3). That
        makes any feed a good enough start.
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
            rows = jnp.concatenate([own, jnp.ones(count + thermal)])
            step = jnp.linalg.solve(rows[:, None] * matrix, -rows * value)
            share = jnp.where(reacting, n / jnp.sum(n), 0.0)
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

        first = (start, jnp.asarray(jnp.inf), jnp.asarray(0.0), jnp.asarray(0))
        return jax.lax.while_loop(cond, body, first)

    def along(place: Array, th: Any) -> Array:
        """The state of one reaction, at the logit of its extent's place in its range.

        Every amount is a sum of two terms that aren't negative, so one that's nearly
        used up keeps its digits.
        """
        row = th["nu"][0]
        fed = th["feed"] + _TRACE * (row != 0.0)
        reach = fed / jnp.where(row != 0.0, jnp.abs(row), 1.0)
        forward = jnp.min(jnp.where(row < 0.0, reach, jnp.inf))
        backward = jnp.min(jnp.where(row > 0.0, reach, jnp.inf))
        width = forward + backward
        left = jnp.where(
            row < 0.0,
            reach - forward + width * jax.nn.sigmoid(-place),
            reach - backward + width * jax.nn.sigmoid(place),
        )
        ln_n = jnp.where(row != 0.0, jnp.log(jnp.abs(row) * left), 0.0)
        extent = jnp.where(
            place > 0.0,
            forward - width * jax.nn.sigmoid(-place),
            width * jax.nn.sigmoid(place) - backward,
        )
        return jnp.append(ln_n, extent)

    if count == 1 and not thermal:
        solved = bracketed_root_with_info(
            lambda place, th: residual(along(place, th), th)[size],
            theta,
            jnp.asarray(-_FAR),
            jnp.asarray(_FAR),
            tol=1e-12,
            max_iter=max_iter,
            residual_tol=tol,
            relative_tol=0.0,
        )
        state, report = along(jax.lax.stop_gradient(solved.value), theta), solved.report
    else:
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
