"""The PC-SAFT reduced residual Helmholtz energy ``alpha_res(rho, T, x)``.

PC-SAFT (Gross and Sadowski, *Ind. Eng. Chem. Res.* **2001**, 40, 1244) writes the
residual molar Helmholtz energy, divided by ``RT``, as a sum of physically
distinct contributions::

    alpha_res = alpha_hc + alpha_disp + alpha_assoc

* **hard chain** (``alpha_hc``): a Boublik-Mansoori-Carnahan-Starling-Leland
  hard-sphere reference plus the chain-formation term from Wertheim's first-order
  theory, built from the packing moments ``zeta_n`` and the contact radial
  distribution ``g_ij``;
* **dispersion** (``alpha_disp``): the perturbed-chain attractive term with the
  two universal-constant power series ``I_1(eta, mbar)`` and ``I_2(eta, mbar)``;
* **association** (``alpha_assoc``): Wertheim two-site (A/B) association, in
  `fugacio.thermo.saft.association`.

Exactly as for the reference multiparameter EOS
(`fugacio.thermo.helmholtz`), ``alpha_res`` is a *single scalar function* and
every PC-SAFT property is an autodiff derivative of it
(`fugacio.thermo.saft.properties`): one formula, every property, machine-precision
consistency by construction. It's written in two steps: `mixture` collects everything
that a temperature and composition determine, and `alpha_at` adds the density, so a
search for the density repeats only the second one. All lengths are in meters and the
number density is
``rho_N = N_A rho`` (per cubic meter), so the packing fraction ``eta = zeta_3`` and
the dispersion combinations are dimensionless.
"""

from __future__ import annotations

from typing import NamedTuple

import jax.numpy as jnp
from jax import Array

from fugacio.thermo.constants import N_A
from fugacio.thermo.saft.association import (
    Bonds,
    bond_energy,
    bonds,
    contact_value,
    solve_sites,
)
from fugacio.thermo.saft.parameters import (
    SaftParameters,
    epsilon_ij,
    segment_diameter,
    sigma_ij,
)

ArrayLike = Array | float

#: PC-SAFT universal dispersion constants ``a_0i, a_1i, a_2i`` (Gross-Sadowski 2001).
_A_CONST = jnp.array(
    [
        [0.9105631445, -0.3084016918, -0.0906148351],
        [0.6361281449, 0.1860531159, 0.4527842806],
        [2.6861347891, -2.5030047259, 0.5962700728],
        [-26.547362491, 21.419793629, -1.7241829131],
        [97.759208784, -65.255885330, -4.1302112531],
        [-159.59154087, 83.318680481, 13.776631870],
        [91.297774084, -33.746922930, -8.6728470368],
    ]
)

#: PC-SAFT universal dispersion constants ``b_0i, b_1i, b_2i`` (Gross-Sadowski 2001).
_B_CONST = jnp.array(
    [
        [0.7240946941, -0.5755498075, 0.0976883116],
        [2.2382791861, 0.6995095521, -0.2557574982],
        [-4.0025849485, 3.8925673390, -9.1558561530],
        [-21.003576815, -17.215471648, 20.642075974],
        [26.855641363, 192.67226447, -38.804430052],
        [206.55133841, -161.82646165, 93.626774077],
        [-355.60235612, -165.20769346, -29.666905585],
    ]
)


def number_density(rho: ArrayLike) -> Array:
    """Molecular number density ``rho_N = N_A rho`` (1/m^3) from molar ``rho`` (mol/m^3).

    Args:
        rho: Molar density (mol/m^3).

    Returns:
        Number density (1/m^3).
    """
    return N_A * jnp.asarray(rho, dtype=float)


class Mixture(NamedTuple):
    """What the Helmholtz energy needs at a temperature and composition, for any density.

    Attributes:
        packing: ``zeta_n / rho`` for ``n = 0..3``.
        spheres: ``3 zeta_1 zeta_2 / (zeta_0 rho)`` and ``zeta_2^3 / (zeta_0 zeta_3 rho)``.
        contact: ``d_i / 2`` (m), shape ``(n,)``.
        mbar: Mean segment number.
        chain: ``x_i (m_i - 1)``, shape ``(n,)``.
        dispersion: ``2 pi N_A m^2 eps sigma^3`` and ``pi N_A mbar m^2 eps^2 sigma^3``.
        series: Coefficients of ``I_1`` and ``I_2`` in the packing fraction, shape ``(2, 7)``.
        bonds: Association parameters, or ``None`` without association.
    """

    packing: Array
    spheres: tuple[Array, Array]
    contact: Array
    mbar: Array
    chain: Array
    dispersion: Array
    series: Array
    bonds: Bonds | None


def mixture(params: SaftParameters, t: ArrayLike, x: Array) -> Mixture:
    """Collect the terms of the Helmholtz energy that don't depend on the density.

    Args:
        params: PC-SAFT parameters.
        t: Temperature (K).
        x: Mole fractions, shape ``(n,)``.

    Returns:
        The terms.
    """
    t, x = jnp.asarray(t, dtype=float), jnp.asarray(x, dtype=float)
    d = segment_diameter(params, t)
    segments = x * params.m
    mbar = jnp.sum(segments)
    square = d * d
    powers = jnp.stack([jnp.ones_like(d), d, square, square * d])
    eps = epsilon_ij(params) / t
    energy = segments[:, None] * segments[None, :] * eps * sigma_ij(params) ** 3
    ratio = (mbar - 1.0) / mbar
    orders = jnp.stack([jnp.ones(()), ratio, ratio * (mbar - 2.0) / mbar])
    packing = (jnp.pi / 6.0) * N_A * (powers @ segments)
    s0, s1, s2, s3 = packing
    return Mixture(
        packing=packing,
        spheres=(3.0 * s1 * s2 / s0, s2**3 / (s0 * s3)),
        contact=0.5 * d,
        mbar=mbar,
        chain=x * (params.m - 1.0),
        dispersion=jnp.pi * N_A * jnp.stack([2.0 * jnp.sum(energy), mbar * jnp.sum(energy * eps)]),
        series=jnp.stack([_A_CONST @ orders, _B_CONST @ orders]),
        bonds=bonds(params, d, t, x) if params.associating else None,
    )


def _balance(mix: Mixture, rho: Array) -> tuple[Array, Array, Array]:
    """The mass-action law of the association sites at a density (see `solve_sites`)."""
    assert mix.bonds is not None
    strength, contact, sites_a, sites_b = mix.bonds
    g = contact_value(contact, rho * mix.packing[2], rho * mix.packing[3])
    return rho * g * strength, sites_a, sites_b


def free_sites(mix: Mixture, rho: Array) -> tuple[Array, Array] | None:
    """Fractions of unbonded A and B sites, or ``None`` without association.

    Args:
        mix: Terms of the mixture.
        rho: Molar density (mol/m^3).

    Returns:
        ``(X_A, X_B)`` by component.
    """
    return None if mix.bonds is None else solve_sites(_balance(mix, rho))


def alpha_at(mix: Mixture, rho: Array, free: tuple[Array, Array] | None) -> Array:
    """Reduced residual Helmholtz energy at a density.

    Its first derivatives at fixed ``free`` are those of the energy itself, because the
    energy is stationary in the fractions of free sites.

    Args:
        mix: Terms of the mixture.
        rho: Molar density (mol/m^3).
        free: Fractions of unbonded sites from `free_sites`.

    Returns:
        ``A_res / (n R T)``.
    """
    alpha = _hard_chain(mix, rho) - _dispersion(mix, rho)
    return alpha if free is None else alpha + bond_energy(_balance(mix, rho), free)


def _hard_chain(mix: Mixture, rho: Array) -> Array:
    _, _, z2, z3 = rho * mix.packing
    mixed, cubed = mix.spheres
    free = 1.0 / (1.0 - z3)
    a_hs = rho * free * (mixed + cubed * free)
    a_hs += (cubed / mix.packing[3] - 1.0) * jnp.log1p(-z3)
    return mix.mbar * a_hs - jnp.sum(mix.chain * jnp.log(contact_value(mix.contact, z2, z3)))


def _dispersion(mix: Mixture, rho: Array) -> Array:
    """The attraction, which `alpha_at` subtracts."""
    eta, mbar = rho * mix.packing[3], mix.mbar
    series = mix.series[:, 6]
    for k in range(5, -1, -1):
        series = series * eta + mix.series[:, k]
    free = 1.0 / (1.0 - eta)
    chains = eta * (20.0 + eta * (-27.0 + eta * (12.0 - 2.0 * eta))) * (free / (2.0 - eta)) ** 2
    c1 = 1.0 / (1.0 + mbar * eta * (8.0 - 2.0 * eta) * free**4 + (1.0 - mbar) * chains)
    return rho * (mix.dispersion[0] * series[0] + mix.dispersion[1] * c1 * series[1])


def zeta_moments(params: SaftParameters, rho: ArrayLike, t: ArrayLike, x: Array) -> Array:
    """The four packing moments ``zeta_0..zeta_3`` (Gross-Sadowski eq. 9).

    ``zeta_n = (pi/6) rho_N sum_i x_i m_i d_i^n`` with ``rho_N`` the number
    density and ``d_i(T)`` the segment diameter. ``zeta_3`` is the packing
    fraction ``eta``.

    Args:
        params: PC-SAFT parameters.
        rho: Molar density (mol/m^3).
        t: Temperature (K).
        x: Mole fractions, shape ``(n,)``.

    Returns:
        Array ``[zeta_0, zeta_1, zeta_2, zeta_3]``.
    """
    return jnp.asarray(rho, dtype=float) * mixture(params, t, x).packing


def alpha_hard_chain(params: SaftParameters, rho: ArrayLike, t: ArrayLike, x: Array) -> Array:
    """Hard-chain contribution ``alpha_hc`` to the reduced residual Helmholtz energy.

    The BMCSL hard-sphere reference scaled by the mean segment number, less the
    chain term ``sum_i x_i (m_i - 1) ln g_ii^hs`` (Gross-Sadowski eqs. 5-8).

    Args:
        params: PC-SAFT parameters.
        rho: Molar density (mol/m^3).
        t: Temperature (K).
        x: Mole fractions, shape ``(n,)``.

    Returns:
        The contribution, dimensionless.
    """
    return _hard_chain(mixture(params, t, x), jnp.asarray(rho, dtype=float))


def alpha_dispersion(params: SaftParameters, rho: ArrayLike, t: ArrayLike, x: Array) -> Array:
    """Dispersion contribution ``alpha_disp`` (Gross-Sadowski eqs. 16-19).

    Args:
        params: PC-SAFT parameters.
        rho: Molar density (mol/m^3).
        t: Temperature (K).
        x: Mole fractions, shape ``(n,)``.

    Returns:
        The contribution, dimensionless.
    """
    return -_dispersion(mixture(params, t, x), jnp.asarray(rho, dtype=float))


def alpha_residual(params: SaftParameters, rho: ArrayLike, t: ArrayLike, x: Array) -> Array:
    """Total PC-SAFT reduced residual Helmholtz energy ``A_res / (n R T)``.

    The sum of the hard-chain, dispersion, and (where active) association
    contributions, evaluated at molar density ``rho`` (mol/m^3), temperature
    ``t`` (K), and mole fractions ``x``.

    Args:
        params: PC-SAFT parameter set.
        rho: Molar density (mol/m^3).
        t: Temperature (K).
        x: Mole fractions, shape ``(n,)``.

    Returns:
        The dimensionless residual Helmholtz energy; every PC-SAFT property is an
        autodiff derivative of this scalar.
    """
    rho, mix = jnp.asarray(rho, dtype=float), mixture(params, t, x)
    return alpha_at(mix, rho, free_sites(mix, rho))


__all__ = [
    "alpha_dispersion",
    "alpha_hard_chain",
    "alpha_residual",
    "number_density",
    "zeta_moments",
]
