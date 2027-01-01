"""Wertheim (TPT1) association for PC-SAFT, with a differentiable site solve.

Hydrogen-bonding fluids (water, alcohols, amines) carry short-range, directional
association that the hard-chain and dispersion terms cannot capture. Fugacio uses
the two-site-type model: every molecule has ``n_A`` electron-acceptor (type A) and
``n_B`` electron-donor (type B) sites, and only A-B bonds form. By the symmetry of
that model all A sites on a component share one nonbonded fraction ``X_A`` and all B
sites share ``X_B``, so the unknowns collapse to two per component. This scheme
reproduces the Huang-Radosz ``2B`` (alcohols, water), ``3B``, and ``4C`` cases; a
pure self-bonding ``1A`` (e.g., carboxylic-acid dimerization) is out of scope.

The nonbonded fractions solve the Wertheim mass-action law

    X_{A,i} = 1 / (1 + rho_N sum_j x_j n_{B,j} X_{B,j} Delta_ij),
    X_{B,i} = 1 / (1 + rho_N sum_j x_j n_{A,j} X_{A,j} Delta_ij),

with the association strength
``Delta_ij = g_ij^hs sigma_ij^3 kappa_ij [exp(epsilon_ij^AB / T) - 1]`` and the
CR-1 combining rules for the unlike association energy and volume. The solution is
differentiated by the implicit function theorem. It's also a stationary point of the
energy `bond_energy`, so a first derivative of that energy needs no derivative of the
fractions, which saves most of the cost of association.
"""

from __future__ import annotations

from typing import Any, NamedTuple

import jax
import jax.numpy as jnp
from jax import Array

from fugacio.thermo._kernel import compile_function
from fugacio.thermo.constants import N_A
from fugacio.thermo.implicit import _parameter_direction, attach_rule
from fugacio.thermo.saft.parameters import SaftParameters, segment_diameter

ArrayLike = Array | float


class Bonds(NamedTuple):
    """What association needs at a temperature and composition, for any density.

    Attributes:
        strength: ``N_A sigma_ij^3 kappa_ij [exp(epsilon_ij^AB / T) - 1]`` (m^3/mol),
            shape ``(n, n)``. It lacks the contact value of the radial distribution.
        contact: ``d_i d_j / (d_i + d_j)`` (m), shape ``(n, n)``.
        sites_a: Moles of type-A sites per mole of mixture, by component.
        sites_b: Moles of type-B sites per mole of mixture, by component.
    """

    strength: Array
    contact: Array
    sites_a: Array
    sites_b: Array


def contact_value(contact: Array, zeta2: Array, zeta3: Array) -> Array:
    """Radial distribution ``g^hs`` of hard spheres at contact (Gross-Sadowski eq. 8).

    Args:
        contact: ``d_i d_j / (d_i + d_j)`` (m).
        zeta2: Packing moment ``zeta_2`` (1/m).
        zeta3: Packing fraction.

    Returns:
        ``g_ij``, with the shape of ``contact``.
    """
    free = 1.0 / (1.0 - zeta3)
    reach = contact * zeta2 * free
    return free * (1.0 + reach * (3.0 + 2.0 * reach))


def bonds(params: SaftParameters, d: Array, t: Array, x: Array) -> Bonds:
    """Association parameters of a mixture at a temperature, with the CR-1 rules.

    Args:
        params: PC-SAFT parameters.
        d: Segment diameters at ``t`` (m), shape ``(n,)``.
        t: Temperature (K).
        x: Mole fractions, shape ``(n,)``.

    Returns:
        The parameters.
    """
    sigma, eps, kappa = params.sigma, params.epsilon_ab, params.kappa_ab
    eps_ij = 0.5 * (eps[:, None] + eps[None, :])
    # sqrt has an infinite derivative at zero, and a non-associating component
    # has kappa = 0; the double where keeps nested implicit derivatives finite.
    product = kappa[:, None] * kappa[None, :]
    associating = product > 0.0
    root = jnp.where(associating, jnp.sqrt(jnp.where(associating, product, 1.0)), 0.0)
    mean = sigma[:, None] * sigma[None, :]
    # ``sigma_ij**3`` cancels between the volume and its combining rule.
    strength = N_A * root * mean * jnp.sqrt(mean) * jnp.expm1(eps_ij / t)
    contact = (d[:, None] * d[None, :]) / (d[:, None] + d[None, :])
    return Bonds(strength, contact, x * params.n_sites_a, x * params.n_sites_b)


def association_strength(params: SaftParameters, rho: ArrayLike, t: ArrayLike, x: Array) -> Array:
    """Association strength matrix ``Delta_ij`` (m^3) for every component pair.

    ``Delta_ij = g_ij^hs sigma_ij^3 kappa_ij [exp(epsilon_ij^AB / T) - 1]`` with the
    contact radial distribution at the mixture packing fraction and the CR-1
    combining rules for the unlike association parameters.

    Args:
        params: PC-SAFT parameter set.
        rho: Molar density (mol/m^3).
        t: Temperature (K).
        x: Mole fractions, shape ``(n,)``.

    Returns:
        The symmetric ``(n, n)`` association-strength matrix.
    """
    t = jnp.asarray(t, dtype=float)
    x = jnp.asarray(x, dtype=float)
    d = segment_diameter(params, t)
    coeff = (jnp.pi / 6.0) * N_A * jnp.asarray(rho, dtype=float)
    zeta2, zeta3 = (coeff * jnp.sum(x * params.m * d**k) for k in (2, 3))
    found = bonds(params, d, t, x)
    return contact_value(found.contact, zeta2, zeta3) * found.strength / N_A


#: Residual ``max |X - G(X)|`` accepted as a converged site solve.
_SITE_TOLERANCE = 1e-12
#: Substitutions before Newton's method, and the most steps of both.
_SITE_SWEEPS, _SITE_STEPS = 2, 56

#: ``(rho * Delta * N_A, sites_a, sites_b)`` of a site balance.
_Balance = tuple[Array, Array, Array]


def _acceptors(xb: Array, balance: _Balance) -> Array:
    bonding, _, sites_b = balance
    return 1.0 / (1.0 + bonding @ (sites_b * xb))


def _site_map(xb: Array, balance: _Balance) -> Array:
    """One substitution of the mass-action law, from the free B sites to themselves."""
    bonding, sites_a, _ = balance
    return 1.0 / (1.0 + bonding @ (sites_a * _acceptors(xb, balance)))


def _site_slope(xb: Array, balance: _Balance) -> Array:
    """The Jacobian of `_site_map`."""
    bonding, sites_a, sites_b = balance
    xa, image = _acceptors(xb, balance), _site_map(xb, balance)
    return image[:, None] ** 2 * (bonding * sites_a * xa**2) @ (bonding * sites_b)


def solve_sites(balance: _Balance) -> tuple[Array, Array]:
    """Solve the mass-action law for the fractions of free sites.

    Two substitutions from ``X = 1`` enter the basin. Then a damped Newton iteration
    (steps limited to keep every fraction in ``(0, 1]``) converges quadratically even for
    strongly associating liquids, where substitution alone contracts slowly.

    Args:
        balance: ``rho * Delta`` per mole of sites (symmetric, dimensionless), and the moles
            of A and B sites per mole of mixture.

    Returns:
        ``(X_A, X_B)`` by component. It's NaN if the solve misses its tolerance, so that a
        failed association term can't pass for a converged property.
    """
    frozen = jax.lax.stop_gradient(balance)
    n = balance[1].shape[0]

    def cond(carry: tuple[Array, Array, Array]) -> Array:
        _, r, i = carry
        size = jnp.max(jnp.abs(r))
        return (i < 1) | ((size > _SITE_TOLERANCE) & jnp.isfinite(size) & (i < _SITE_STEPS))

    def body(carry: tuple[Array, Array, Array]) -> tuple[Array, Array, Array]:
        x, r, i = carry
        newton = jnp.linalg.solve(jnp.eye(n) - _site_slope(x, frozen), r)
        dx = jnp.where(i < _SITE_SWEEPS, r, newton)
        limit = jnp.where(dx < 0.0, -0.9 * x / jnp.where(dx < 0.0, dx, -1.0), jnp.inf)
        x = jnp.clip(x + jnp.minimum(1.0, jnp.min(limit)) * dx, 1e-300, 1.0)
        return x, _site_map(x, frozen) - x, i + 1

    # A zero residual makes the first pass evaluate the start.
    x, r, _ = jax.lax.while_loop(cond, body, (jnp.ones(n), jnp.zeros(n), jnp.asarray(0)))
    x = jnp.where(jnp.max(jnp.abs(r)) <= _SITE_TOLERANCE, x, jnp.nan)
    xb = attach_rule(_sites_rule, x, balance)
    return _acceptors(xb, balance), xb


def _sites_rule(xb: Array, balance: _Balance, balance_dot: Any) -> Array:
    # Implicit function theorem on X = G(X, theta).
    direct = _parameter_direction(_site_map, xb, balance, balance_dot)
    return jnp.linalg.solve(jnp.eye(xb.shape[0]) - _site_slope(xb, balance), direct)


@compile_function()
def site_fractions(
    params: SaftParameters, rho: ArrayLike, t: ArrayLike, x: Array
) -> tuple[Array, Array]:
    """Nonbonded-site fractions ``(X_A, X_B)`` per component at ``(rho, T, x)``.

    Args:
        params: PC-SAFT parameter set.
        rho: Molar density (mol/m^3).
        t: Temperature (K).
        x: Mole fractions, shape ``(n,)``.

    Returns:
        ``(X_A, X_B)``: the fraction of type-A and type-B sites *not* bonded, each
        shape ``(n,)``. Differentiable with respect to state and parameters.
    """
    x, rho = jnp.asarray(x, dtype=float), jnp.asarray(rho, dtype=float)
    bonding = N_A * rho * association_strength(params, rho, t, x)
    return solve_sites((bonding, x * params.n_sites_a, x * params.n_sites_b))


def bond_energy(balance: _Balance, free: tuple[Array, Array]) -> Array:
    """Reduced association energy for any fractions of free sites.

    ``sum_i [n_{A,i} (ln X_{A,i} - X_{A,i} + 1) + n_{B,i} (ln X_{B,i} - X_{B,i} + 1)]
    - rho sum_ij n_{A,i} X_{A,i} n_{B,j} X_{B,j} Delta_ij`` (Michelsen and Hendriks). At the
    solution of the mass-action law, it's stationary in the fractions, and it equals
    Wertheim's association energy.

    Args:
        balance: As in `solve_sites`.
        free: ``(X_A, X_B)`` by component.

    Returns:
        The energy per mole of mixture, over ``RT``.
    """
    bonding, sites_a, sites_b = balance
    xa, xb = free
    entropy = jnp.sum(sites_a * (jnp.log(xa) - xa + 1.0) + sites_b * (jnp.log(xb) - xb + 1.0))
    return entropy - (sites_a * xa) @ bonding @ (sites_b * xb)


def alpha_association(params: SaftParameters, rho: ArrayLike, t: ArrayLike, x: Array) -> Array:
    """Association contribution ``alpha_assoc`` to the reduced residual Helmholtz energy.

    ``sum_i x_i [ n_{A,i}(ln X_{A,i} - X_{A,i}/2) + n_{B,i}(ln X_{B,i} - X_{B,i}/2)
    + (n_{A,i} + n_{B,i}) / 2 ]`` (Chapman-Gubbins-Jackson-Radosz).

    Args:
        params: PC-SAFT parameters.
        rho: Molar density (mol/m^3).
        t: Temperature (K).
        x: Mole fractions, shape ``(n,)``.

    Returns:
        The contribution, dimensionless.
    """
    x = jnp.asarray(x, dtype=float)
    xa, xb = site_fractions(params, rho, t, x)
    na, nb = params.n_sites_a, params.n_sites_b
    per_component = na * (jnp.log(xa) - 0.5 * xa) + nb * (jnp.log(xb) - 0.5 * xb) + 0.5 * (na + nb)
    return jnp.sum(x * per_component)


__all__ = [
    "alpha_association",
    "association_strength",
    "site_fractions",
]
