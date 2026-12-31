"""Chemical-reaction equilibrium: solve for the equilibrium composition.

Given one or more reactions, a feed (in moles), and ``(T, P)``, this module finds
the extents of reaction that make each reaction's activity quotient equal to its
equilibrium constant ``K_j(T)`` (from `fugacio.thermo.reactions`). For a gas
phase the activity of species ``i`` is

* ``a_i = y_i P / P_ref`` for an ideal gas (``basis="ideal-gas"``), or
* ``a_i = y_i phi_i P / P_ref`` for a real gas, with fugacity coefficients
  ``phi_i`` from the cubic EOS (``basis="phi"``),

so the equilibrium condition for reaction ``j`` is
``sum_i nu_ij ln a_i = ln K_j(T)``.

The unknowns are the logarithms of the mole numbers together with the reaction
extents ``xi`` (one per reaction), tied by ``n = n_feed + xi . Nu``. Solving for
the logarithms keeps a species that is nearly used up accurate: a combustion
reaction leaves perhaps 1e-30 mol of fuel, which the difference
``n_feed + xi . Nu`` can't represent. The converged state is differentiated with
respect to ``T``, ``P``, and the feed by implicit differentiation (see
`fugacio.thermo.implicit`), so conversions and yields carry exact gradients.

The standard state is the ideal gas at ``P_ref`` (1 bar), matching the tabulated
formation data used to build ``K(T)``.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array

from fugacio.thermo._kernel import compile_function
from fugacio.thermo.constants import P_REF, R
from fugacio.thermo.diagnostics import (
    SolveReport,
    SolveStatus,
    nan_unless_converged,
    with_status,
)
from fugacio.thermo.eos import PR, CubicEOS, ln_phi_mixture
from fugacio.thermo.implicit import gate_tree, newton_system_with_info
from fugacio.thermo.reactions import Reaction, check_elements, delta_g_rxn, reaction_arrays

ArrayLike = Array | float

#: Trace of each reacting species (per mole of feed) that makes any feed feasible.
_TRACE = 1e-14
#: Amount (per mole of feed) below which a balance is judged absolutely.
_BALANCE_FLOOR = 1e-4
#: Log mole fractions of the CEA step limits: a trace species, and how far it may grow at once.
_LN_TRACE, _LN_GROWN = -18.4, -9.21
#: Largest exponent representable in double precision.
_MAX_LN = 709.0


class EquilibriumResult(NamedTuple):
    """Outcome of a reaction-equilibrium calculation.

    Attributes:
        extent: Equilibrium extent of each reaction (mol), shape ``(R,)``.
        moles: Equilibrium moles of each component, shape ``(n,)``.
        y: Equilibrium mole fractions, shape ``(n,)``.
        k: Equilibrium constant of each reaction at ``T``, shape ``(R,)``.
        report: The solve report; every other field is NaN when it fails.
    """

    extent: Array
    moles: Array
    y: Array
    k: Array
    report: SolveReport


def _as_list(reactions: Reaction | Sequence[Reaction]) -> list[Reaction]:
    return [reactions] if isinstance(reactions, Reaction) else list(reactions)


def _stack(reactions: Sequence[Reaction]) -> tuple[tuple[str, ...], np.ndarray]:
    components = reactions[0].components
    for r in reactions:
        if r.components != components:
            raise ValueError("all reactions must share the same component ordering")
    nu = np.stack([np.asarray(r.nu, dtype=float) for r in reactions])
    if np.linalg.matrix_rank(nu) < len(reactions):
        raise ValueError(
            "the reactions aren't independent: one is a combination of the others, so their "
            "extents have no unique solution; drop the redundant reaction"
        )
    return components, nu


def _ln_phi(
    y: Array,
    t: ArrayLike,
    p: ArrayLike,
    *,
    basis: str,
    eos: CubicEOS,
    tc: Array | None,
    pc: Array | None,
    omega: Array | None,
    kij: Array | None,
) -> Array:
    """Log fugacity coefficients of the gas, zero for ``basis="ideal-gas"``."""
    if basis == "ideal-gas":
        return jnp.zeros_like(y)
    if tc is None or pc is None or omega is None:
        raise ValueError("basis='phi' requires tc, pc, omega")
    ln_phi, _ = ln_phi_mixture(eos, t, p, y, tc, pc, omega, phase="vapor", kij=kij)
    return ln_phi


def _ln_k(nu_row: Array, t: ArrayLike, hf: Array, gf: Array, coeffs: tuple[Array, ...]) -> Array:
    return -delta_g_rxn(nu_row, t, hf, gf, *coeffs) / (R * jnp.asarray(t))


def _ideal_state(
    nu: Array, feed: Array, reacting: Array, ln_k: Array, ln_p: Array, tol: float, max_iter: int
) -> tuple[Array, Array]:
    """Solve the ideal-gas equilibrium from any feed, returning the state and iterations.

    This is Newton's method on the logarithms of the amounts and the extents, with
    the step limits of the NASA CEA program (Gordon and McBride, NASA RP-1311,
    section 2.3): no major species changes by more than a factor of ``e**2`` per
    step, and no trace species grows past a fraction of about 1e-4 in one step.
    """
    size = feed.size
    order = jnp.sum(nu, axis=1)
    start = jnp.log(jnp.where(reacting, jnp.maximum(feed, 1.0 / size), 1.0))

    def equations(state: Array) -> tuple[Array, Array, Array]:
        ln_n, extent = state[:size], state[size:]
        n = jnp.where(reacting, jnp.exp(ln_n), feed)
        total = jnp.sum(n)
        weight = 1.0 / (n + feed + _BALANCE_FLOOR)
        balance = jnp.where(reacting, (n - feed - extent @ nu) * weight, ln_n)
        action = nu @ ln_n + order * (ln_p - jnp.log(total)) - ln_k
        return jnp.concatenate([balance, action]), n, total

    def cond(carry: tuple[Array, Array]) -> Array:
        state, i = carry
        error = jnp.max(jnp.abs(equations(state)[0]))
        return (error > tol) & (i < max_iter)

    def body(carry: tuple[Array, Array]) -> tuple[Array, Array]:
        state, i = carry
        r, n, total = equations(state)
        # Scale each balance by its own species, so that a trace isn't lost.
        own = jnp.where(reacting, 1.0 / (n + feed), 1.0)
        diagonal = jnp.where(reacting, n * own, 1.0)
        share = jnp.where(reacting, n / total, 0.0)
        matrix = jnp.block(
            [
                [jnp.diag(diagonal), -(nu * own).T],
                [nu - order[:, None] * share, jnp.zeros((order.size, order.size))],
            ]
        )
        scale = jnp.where(reacting, own * (n + feed + _BALANCE_FLOOR), 1.0)
        step = jnp.linalg.solve(matrix, -r * jnp.concatenate([scale, jnp.ones_like(order)]))
        d_ln_n = step[:size]
        d_ln_total = jnp.sum(share * d_ln_n)
        ln_y = state[:size] - jnp.log(total)
        major = reacting & (ln_y > _LN_TRACE)
        change = jnp.max(jnp.where(major, jnp.abs(d_ln_n), 5.0 * jnp.abs(d_ln_total)))
        growth = d_ln_n - d_ln_total
        rising = reacting & ~major & (growth > 0.0)
        room = jnp.where(rising, (_LN_GROWN - ln_y) / jnp.where(rising, growth, 1.0), 1.0)
        damping = jnp.minimum(2.0 / jnp.maximum(change, 2.0), jnp.min(room))
        return state + jnp.minimum(damping, 1.0) * step, i + 1

    return jax.lax.while_loop(
        cond, body, (jnp.concatenate([start, jnp.zeros_like(order)]), jnp.asarray(0))
    )


def equilibrium(
    reactions: Reaction | Sequence[Reaction],
    n_feed: Array,
    t: ArrayLike,
    p: ArrayLike,
    *,
    basis: str = "ideal-gas",
    eos: CubicEOS = PR,
    tc: Array | None = None,
    pc: Array | None = None,
    omega: Array | None = None,
    kij: Array | None = None,
    tol: float = 1e-11,
    max_iter: int = 200,
) -> EquilibriumResult:
    """Solve for the equilibrium composition of a reacting gas mixture.

    Args:
        reactions: A single `Reaction` or several
            sharing the same component ordering.
        n_feed: Feed amounts per component (mol), shape ``(n,)``.
        t: Temperature (K).
        p: Pressure (Pa).
        basis: ``"ideal-gas"`` (``a_i = y_i P/P_ref``) or ``"phi"`` (EOS fugacity
            coefficients).
        eos: Cubic EOS used when ``basis="phi"``.
        tc: Component critical temperatures (K), required for ``"phi"``.
        pc: Component critical pressures (Pa), required for ``"phi"``.
        omega: Component acentric factors, required for ``"phi"``.
        kij: Optional binary interaction matrix for the EOS.
        tol: Convergence tolerance on the relative material balances and on
            ``ln Q - ln K``.
        max_iter: Iteration cap.

    Returns:
        An `EquilibriumResult` with extents, moles, mole fractions, ``K(T)``,
        and the solve report. Differentiable in ``t``, ``p``, and ``n_feed``. An
        unconverged solve or an invalid feed, temperature, or pressure is reported
        and its values are NaN. A feed may lack a reactant or a product: each
        reacting species is taken to be present at 1e-14 of the feed at least.

    Raises:
        ValueError: If ``basis`` is unknown, ``n_feed`` has the wrong shape, the
            critical constants that ``"phi"`` needs are missing, a reaction doesn't
            conserve every element, or the reactions aren't independent.
    """
    if basis not in ("ideal-gas", "phi"):
        raise ValueError(f"unknown basis {basis!r}; use 'ideal-gas' or 'phi'")
    components, coefficients = _stack(_as_list(reactions))
    for row in coefficients:
        check_elements(components, row)
    n_feed = jnp.asarray(n_feed, dtype=float)
    if n_feed.shape != (len(components),):
        raise ValueError(
            f"n_feed must have shape ({len(components)},), one amount per component, "
            f"not {n_feed.shape}"
        )
    return _equilibrium(
        tuple(tuple(float(c) for c in row) for row in coefficients),
        reaction_arrays(components),
        n_feed,
        t,
        p,
        basis=basis,
        eos=eos,
        tc=tc,
        pc=pc,
        omega=omega,
        kij=kij,
        tol=tol,
        max_iter=max_iter,
    )


@compile_function("rows", "basis", "eos", "tol", "max_iter")
def _equilibrium(
    rows: tuple[tuple[float, ...], ...],
    formation: tuple[Array, Array, Any],
    n_feed: Array,
    t: ArrayLike,
    p: ArrayLike,
    *,
    basis: str,
    eos: CubicEOS,
    tc: Array | None,
    pc: Array | None,
    omega: Array | None,
    kij: Array | None,
    tol: float,
    max_iter: int,
) -> EquilibriumResult:
    """Solve for the equilibrium of checked reactions, with coefficients ``rows``."""
    coefficients = np.array(rows)
    hf, gf, coeffs = formation
    theta = (jnp.asarray(t, dtype=float), jnp.asarray(p, dtype=float), n_feed)
    total = jnp.sum(n_feed)
    valid = (
        jnp.all(jnp.isfinite(n_feed) & (n_feed >= 0.0))
        & (total > 0.0)
        & jnp.isfinite(theta[0] + theta[1])
        & (theta[0] > 0.0)
        & (theta[1] > 0.0)
    )
    reacting = jnp.asarray(np.any(coefficients != 0.0, axis=0))
    nu = jnp.asarray(coefficients)
    size = n_feed.size

    def fractions(feed: Array) -> Array:
        """Feed per mole of feed, with a trace of every reacting species."""
        return feed / jnp.sum(feed) + _TRACE * reacting

    def ln_k(t_: Array) -> Array:
        return jnp.stack([_ln_k(row, t_, hf, gf, coeffs) for row in nu])

    def residual(state: Array, th: tuple[Array, Array, Array]) -> Array:
        t_, p_, feed = th
        ln_n, extent = state[:size], state[size:]
        z = fractions(feed)
        # An inert species keeps its feed, which may be zero; its unknown is unused.
        n = jnp.where(reacting, jnp.exp(ln_n), z)
        ln_total = jnp.log(jnp.sum(n))
        ln_a = ln_n - ln_total + jnp.log(p_ / P_REF)
        ln_a = ln_a + _ln_phi(
            n / jnp.sum(n), t_, p_, basis=basis, eos=eos, tc=tc, pc=pc, omega=omega, kij=kij
        )
        weight = jax.lax.stop_gradient(1.0 / (n + z + _BALANCE_FLOOR))
        balance = jnp.where(reacting, (n - z - extent @ nu) * weight, ln_n)
        return jnp.concatenate([balance, nu @ ln_a - ln_k(t_)])

    detached = jax.lax.stop_gradient(theta)
    start, steps = _ideal_state(
        nu,
        fractions(detached[2]),
        reacting,
        ln_k(detached[0]),
        jnp.log(detached[1] / P_REF),
        tol,
        max_iter,
    )
    solved = newton_system_with_info(residual, theta, start, tol, max_iter)
    report = with_status(solved.report, ~valid, SolveStatus.INVALID_INPUT)
    report = report._replace(iterations=report.iterations + steps)
    ln_n, extent = solved.value[:size], total * solved.value[size:]
    moles = jnp.where(reacting, total * jnp.exp(ln_n), n_feed)
    log_k = ln_k(theta[0])
    # A large exothermic reaction overflows K at ambient temperature.
    finite = log_k < _MAX_LN
    k = jnp.where(finite, jnp.exp(jnp.where(finite, log_k, 0.0)), jnp.inf)
    values = gate_tree((extent, moles, moles / jnp.sum(moles), k), report.converged, theta)
    extent, moles, y, k = nan_unless_converged(values, report)
    return EquilibriumResult(extent=extent, moles=moles, y=y, k=k, report=report)


def conversion(result: EquilibriumResult, n_feed: Array, component_index: int) -> Array:
    """Fractional conversion of a feed component, ``(n0 - n_eq) / n0``.

    Args:
        result: The equilibrium.
        n_feed: Amounts in the feed (mol), shape ``(n,)``.
        component_index: Position of the component.

    Returns:
        Fraction of the component that reacted.
    """
    n_feed = jnp.asarray(n_feed, dtype=float)
    n0 = n_feed[component_index]
    return (n0 - result.moles[component_index]) / n0


__all__ = [
    "EquilibriumResult",
    "conversion",
    "equilibrium",
]
