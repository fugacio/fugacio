"""Differentiable cubic equations of state (van der Waals, RK, SRK, Peng-Robinson).

All four classic cubics share one pressure-explicit form::

    P = R*T / (V - b)  -  a(T) / (V**2 + u*b*V + w*b**2)

and differ only in the constants ``(Omega_a, Omega_b, u, w)`` and the
temperature dependence of the attractive term ``a(T) = a_c * alpha(T_r)``. This
module implements that single generalized cubic and exposes the four families as
ready-made `PR`, `SRK`, `RK`, `VDW` specifications.

In dimensionless form the molar compressibility ``Z = P V / (R T)`` is the root
of::

    Z**3 - (1 + B - u*B) Z**2 + (A + w*B**2 - u*B - u*B**2) Z
        - (A*B + w*B**2 + w*B**3) = 0

with ``A = a P / (R T)**2`` and ``B = b P / (R T)``.

**Differentiability.** Selecting the physically correct root (smallest for a
liquid, largest for a vapor) is inherently non-smooth, so rather than
differentiate through the closed-form cubic solution we compute ``Z`` by the
analytic trigonometric/Cardano method and attach exact derivatives through the
*implicit function theorem* applied to the cubic residual (a `jax.custom_jvp`
rule). The result is clean, cheap gradients of ``Z`` (and therefore of every
downstream property and fugacity coefficient) with respect to ``T``, ``P``,
composition, and the EOS parameters themselves.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from functools import partial

import jax
import jax.numpy as jnp
from jax import Array

from fugacio.thermo.constants import R

ArrayLike = Array | float


@dataclass(frozen=True)
class CubicEOS:
    """Specification of a two-parameter cubic equation of state.

    Attributes:
        name: Human-readable name.
        omega_a: Attraction constant ``Omega_a`` in ``a_c = Omega_a R**2 Tc**2 / Pc``.
        omega_b: Repulsion constant ``Omega_b`` in ``b = Omega_b R Tc / Pc``.
        u: Linear coefficient of the cubic denominator ``V**2 + u b V + w b**2``.
        w: Constant coefficient of the cubic denominator.
        alpha_kind: Which ``alpha(T_r, omega)`` law to use
            (``"one"``, ``"rk"``, ``"soave"`` or ``"pr"``).
    """

    name: str
    omega_a: float
    omega_b: float
    u: float
    w: float
    alpha_kind: str


# The constants put the critical point of the equation exactly at Tc and Pc. The rounded
# values in most textbooks, such as 0.45724 and 0.07780, miss it by up to 0.1% in pressure.
_CUBE = 2.0 ** (1.0 / 3.0) - 1.0
_RK_A, _RK_B = 1.0 / (9.0 * _CUBE), _CUBE / 3.0
_ETA = 1.0 / (1.0 + math.cbrt(4.0 - math.sqrt(8.0)) + math.cbrt(4.0 + math.sqrt(8.0)))
_PR_A, _PR_B = (8.0 + 40.0 * _ETA) / (49.0 - 37.0 * _ETA), _ETA / (3.0 + _ETA)

#: Van der Waals (1873): the original cubic; no temperature dependence in ``a``.
VDW = CubicEOS("van der Waals", 27.0 / 64.0, 1.0 / 8.0, 0.0, 0.0, "one")
#: Redlich-Kwong (1949).
RK = CubicEOS("Redlich-Kwong", _RK_A, _RK_B, 1.0, 0.0, "rk")
#: Soave-Redlich-Kwong (1972): RK with an acentric-factor alpha function.
SRK = CubicEOS("Soave-Redlich-Kwong", _RK_A, _RK_B, 1.0, 0.0, "soave")
#: Peng-Robinson: the workhorse for vapor-liquid equilibria. It uses the 1976 equation, with
#: the 1978 alpha function for components with an acentric factor above 0.491.
PR = CubicEOS("Peng-Robinson", _PR_A, _PR_B, 2.0, -1.0, "pr")


def _root_alpha(eos: CubicEOS, t: ArrayLike, tc: ArrayLike, omega: ArrayLike) -> Array:
    """The signed square root of ``alpha(T_r)``.

    The Soave and Peng-Robinson root falls through zero far above the critical
    temperature, at ``T_r = 11`` for nitrogen. Taking ``sqrt(alpha)`` there would
    fold it back, which kinks ``a(T)`` of a mixture and makes its enthalpy jump.
    """
    tr = jnp.asarray(t) / tc
    if eos.alpha_kind == "one":
        return jnp.ones_like(tr)
    if eos.alpha_kind == "rk":
        return tr**-0.25
    if eos.alpha_kind == "soave":
        m = 0.480 + 1.574 * omega - 0.176 * omega**2
    elif eos.alpha_kind == "pr":
        omega = jnp.asarray(omega)
        light = 0.37464 + 1.54226 * omega - 0.26992 * omega**2
        # The 1978 revision, for components heavier than n-decane.
        heavy = 0.379642 + 1.48503 * omega - 0.164423 * omega**2 + 0.016666 * omega**3
        m = jnp.where(omega > 0.491, heavy, light)
    else:
        raise ValueError(f"unknown alpha_kind {eos.alpha_kind!r}")
    return 1.0 + m * (1.0 - jnp.sqrt(tr))


def alpha(eos: CubicEOS, t: ArrayLike, tc: ArrayLike, omega: ArrayLike) -> Array:
    """Temperature-dependent ``alpha(T_r)`` factor of the attractive term.

    Args:
        eos: Cubic equation of state, such as `fugacio.thermo.PR`.
        t: Temperature (K).
        tc: Critical temperatures (K).
        omega: Acentric factors.

    Returns:
        ``alpha(T_r)``, dimensionless.
    """
    return _root_alpha(eos, t, tc, omega) ** 2


def b_pure(eos: CubicEOS, tc: ArrayLike, pc: ArrayLike) -> Array:
    """Repulsive (co-volume) parameter ``b`` for one or more pure components (m^3/mol).

    Args:
        eos: Cubic equation of state, such as `fugacio.thermo.PR`.
        tc: Critical temperatures (K).
        pc: Critical pressures (Pa).

    Returns:
        Covolumes (m^3/mol).
    """
    return eos.omega_b * R * jnp.asarray(tc) / pc


def _cubic_coeffs(
    a_dimless: Array, b_dimless: Array, u: float, w: float
) -> tuple[Array, Array, Array]:
    """Return ``(p2, p1, p0)`` of ``Z**3 + p2 Z**2 + p1 Z + p0`` for given ``A``, ``B``."""
    big_a = a_dimless
    big_b = b_dimless
    p2 = -(1.0 + big_b - u * big_b)
    p1 = big_a + w * big_b**2 - u * big_b - u * big_b**2
    p0 = -(big_a * big_b + w * big_b**2 + w * big_b**3)
    return p2, p1, p0


@partial(jax.jit, static_argnums=(2, 3))
def _real_root(big_a: Array, big_b: Array, u: float, w: float, largest: Array | bool) -> Array:
    """Analytically select a real root of the compressibility cubic.

    ``largest=True`` returns the vapor-like (largest) root; otherwise the
    liquid-like (smallest root exceeding ``B``). The expression is NaN-safe in
    whichever branch is unused so it can be traced by JAX.
    """
    p2, p1, p0 = _cubic_coeffs(big_a, big_b, u, w)
    shift = p2 / 3.0
    p_dep = p1 - p2 * p2 / 3.0
    q_dep = 2.0 * p2**3 / 27.0 - p2 * p1 / 3.0 + p0
    half_q = q_dep / 2.0
    disc = half_q**2 + (p_dep / 3.0) ** 3

    # One real root (disc > 0): Cardano.
    sqrt_disc = jnp.sqrt(jnp.maximum(disc, 0.0))

    def cbrt(x: Array) -> Array:
        return jnp.sign(x) * jnp.abs(x) ** (1.0 / 3.0)

    z_cardano = cbrt(-half_q + sqrt_disc) + cbrt(-half_q - sqrt_disc) - shift

    # Three real roots (disc <= 0): the largest by the trigonometric method.
    p_neg = jnp.minimum(p_dep, -1e-300)
    amp = 2.0 * jnp.sqrt(-p_neg / 3.0)
    cos_arg = jnp.clip((3.0 * q_dep) / (2.0 * p_neg) * jnp.sqrt(-3.0 / p_neg), -1.0, 1.0)
    z_trig = amp * jnp.cos(jnp.arccos(cos_arg) / 3.0) - shift
    first = jnp.where(disc > 0.0, z_cardano, z_trig)

    # The other two follow from the quadratic that's left after dividing the first
    # one out. At a low pressure, the liquid root is of the order of ``B``: both
    # ``disc`` and a closed form that subtracts terms of order one lose it.
    divisor = jnp.where(first == 0.0, 1.0, first)
    product = -p0 / divisor
    half_sum = 0.5 * (p1 - product) / divisor
    spread = half_sum**2 - product
    second = half_sum + jnp.copysign(jnp.sqrt(jnp.maximum(spread, 0.0)), half_sum)
    third = product / jnp.where(second == 0.0, 1.0, second)
    roots = jnp.stack([first, second, third])
    real = jnp.stack([jnp.isfinite(first), spread >= 0.0, spread >= 0.0])
    gas = jnp.max(jnp.where(real, roots, -jnp.inf), axis=0)
    liquid = jnp.min(jnp.where(real & (roots > big_b), roots, jnp.inf), axis=0)
    z = jnp.where(largest, gas, jnp.where(jnp.isfinite(liquid), liquid, first))

    # Two Newton polish steps on the exact cubic to tighten the analytic root. They also
    # give the first three derivatives of the root if JAX drops the rule of
    # `compress_factor` (see `fugacio.thermo.implicit.attach_rule`).
    z = jax.lax.stop_gradient(z)
    for _ in range(2):
        f = z**3 + p2 * z**2 + p1 * z + p0
        fp = 3.0 * z**2 + 2.0 * p2 * z + p1
        # Keep the sign of a near-zero slope (a double root at the spinodal).
        fp = jnp.where(jnp.abs(fp) < 1e-12, jnp.where(fp < 0.0, -1e-12, 1e-12), fp)
        z = z - f / fp
    return z


@partial(jax.custom_jvp, nondiff_argnums=(2, 3))
def compress_factor(big_a: Array, big_b: Array, u: float, w: float, largest: Array | bool) -> Array:
    """Compressibility factor ``Z`` from the dimensionless ``A``, ``B`` (implicitly diff'd).

    Args:
        big_a: Dimensionless attraction ``a P / (R T)**2``.
        big_b: Dimensionless covolume ``b P / (R T)``.
        u: Constant ``u`` of the equation's denominator.
        w: Constant ``w`` of the equation's denominator.
        largest: Whether to return the largest real root (a vapor) or the smallest (a
            liquid). It can be traced, so that one compiled copy serves both.

    Returns:
        Compressibility factor.
    """
    return _real_root(big_a, big_b, u, w, largest)


@compress_factor.defjvp
def _compress_factor_jvp(
    u: float,
    w: float,
    primals: tuple[Array, Array, Array],
    tangents: tuple[Array, Array, Array],
) -> tuple[Array, Array]:
    big_a, big_b, largest = primals
    a_dot, b_dot, _ = tangents
    z = compress_factor(big_a, big_b, u, w, largest)
    p2, p1, _ = _cubic_coeffs(big_a, big_b, u, w)
    f_z = 3.0 * z**2 + 2.0 * p2 * z + p1
    f_a = z - big_b
    f_b = (
        z**2 * (u - 1.0)
        + z * (2.0 * w * big_b - u - 2.0 * u * big_b)
        - (big_a + 2.0 * w * big_b + 3.0 * w * big_b**2)
    )
    z_dot = -(f_a * a_dot + f_b * b_dot) / f_z
    return z, z_dot


def _departure_g(z: Array, big_b: Array, eos: CubicEOS) -> Array:
    """The ``g`` factor in ``ln(phi) = ... - (A/B) * g * (...)``.

    For the van der Waals family (where the cubic denominator is a perfect
    square) this is the limit ``g = B / Z``; otherwise it is the standard
    logarithmic term.
    """
    disc = eos.u**2 - 4.0 * eos.w
    if disc == 0.0:
        return big_b / z
    root = math.sqrt(disc)
    sigma = (eos.u + root) / 2.0
    epsilon = (eos.u - root) / 2.0
    return (1.0 / root) * jnp.log((z + sigma * big_b) / (z + epsilon * big_b))


def _a_pairs(
    eos: CubicEOS, t: ArrayLike, tc: Array, pc: Array, omega: Array, kij: Array | None
) -> Array:
    """The van der Waals pairs ``a_ij = (1 - k_ij) sqrt(a_i a_j)``, smooth in ``T``."""
    root = jnp.sqrt(eos.omega_a / pc) * R * tc * _root_alpha(eos, t, tc, omega)
    pairs = root[:, None] * root[None, :]
    return pairs if kij is None else (1.0 - kij) * pairs


def _ab_mixture(
    eos: CubicEOS,
    t: ArrayLike,
    p: ArrayLike,
    x: Array,
    tc: Array,
    pc: Array,
    omega: Array,
    kij: Array | None,
) -> tuple[Array, Array, Array, Array, Array, Array]:
    b_i = b_pure(eos, tc, pc)
    a_ij = _a_pairs(eos, t, tc, pc, omega, kij)
    a_mix = x @ a_ij @ x
    b_mix = x @ b_i
    rt = R * jnp.asarray(t)
    big_a = a_mix * jnp.asarray(p) / rt**2
    big_b = b_mix * jnp.asarray(p) / rt
    return big_a, big_b, a_ij, a_mix, b_mix, b_i


def is_vapor(phase: str | Array) -> bool | Array:
    """Whether a phase label means the vapor branch.

    Args:
        phase: ``"liquid"`` or ``"vapor"``. An array is taken as the answer itself.

    Returns:
        Whether it does.

    Raises:
        ValueError: If ``phase`` isn't ``"liquid"`` or ``"vapor"``.
    """
    if not isinstance(phase, str):
        return phase
    if phase not in ("liquid", "vapor"):
        raise ValueError(f"unknown phase {phase!r}; use 'liquid' or 'vapor'")
    return phase == "vapor"


def compressibility(
    eos: CubicEOS,
    t: ArrayLike,
    p: ArrayLike,
    x: Array,
    tc: Array,
    pc: Array,
    omega: Array,
    *,
    phase: str | Array = "vapor",
    kij: Array | None = None,
) -> Array:
    """Mixture compressibility factor ``Z`` for the requested ``phase``.

    Args:
        eos: Cubic equation of state, such as `fugacio.thermo.PR`.
        t: Temperature (K).
        p: Pressure (Pa).
        x: Mole fractions, shape ``(n,)``.
        tc: Critical temperatures (K).
        pc: Critical pressures (Pa).
        omega: Acentric factors.
        phase: ``"liquid"`` or ``"vapor"``.
        kij: Binary interaction matrix of the cubic equation, shape ``(n, n)``. ``None``
            means zeros.

    Returns:
        Compressibility factor.
    """
    big_a, big_b, *_ = _ab_mixture(eos, t, p, x, tc, pc, omega, kij)
    return compress_factor(big_a, big_b, eos.u, eos.w, is_vapor(phase))


def vapor_limit_pressure(
    eos: CubicEOS,
    t: ArrayLike,
    x: Array,
    tc: Array,
    pc: Array,
    omega: Array,
    *,
    kij: Array | None = None,
) -> Array:
    """The highest pressure at which the equation still has a vapor (Pa).

    Below the critical temperature of the mixture's one fluid, an isotherm rises to a
    maximum, where a vapor stops being mechanically stable. Above that pressure, the only
    root is a liquid. This returns the pressure at 90% of the density of the maximum, so that
    the vapor root there still has finite derivatives.

    Args:
        eos: Cubic equation of state, such as `fugacio.thermo.PR`.
        t: Temperature (K).
        x: Mole fractions, shape ``(n,)``.
        tc: Critical temperatures (K).
        pc: Critical pressures (Pa).
        omega: Acentric factors.
        kij: Binary interaction matrix of the cubic equation, shape ``(n, n)``. ``None``
            means zeros.

    Returns:
        The pressure, or infinity above the critical temperature, where there's no limit.
    """
    big_a, big_b, *_, b_mix, _ = _ab_mixture(eos, t, 1.0, x, tc, pc, omega, kij)
    q = big_a / big_b
    subcritical = q > eos.omega_a / eos.omega_b
    q = jnp.where(subcritical, q, 2.0 * eos.omega_a / eos.omega_b)

    # With eta = b / V, the slope of the isotherm is zero where q * rise(eta) = 1.
    def rise(eta: Array) -> Array:
        denominator = 1.0 + eos.u * eta + eos.w * eta**2
        return eta * (2.0 + eos.u * eta) * (1.0 - eta) ** 2 / denominator**2

    def newton(eta: Array, q: Array) -> Array:
        value, slope = jax.jvp(rise, (eta,), (jnp.ones_like(eta),))
        return eta - (value - 1.0 / q) / slope

    # The steps climb toward the root from zero and never pass it.
    fixed = jax.lax.stop_gradient(q)
    eta = jax.lax.fori_loop(0, 10, lambda _, eta: newton(eta, fixed), jnp.zeros_like(q))
    # Two more steps give the first and second derivatives of the root.
    eta = 0.9 * newton(newton(jax.lax.stop_gradient(eta), q), q)
    reduced = eta / (1.0 - eta) - q * eta**2 / (1.0 + eos.u * eta + eos.w * eta**2)
    return jnp.where(subcritical, reduced * R * jnp.asarray(t) / b_mix, jnp.inf)


def ln_phi_mixture(
    eos: CubicEOS,
    t: ArrayLike,
    p: ArrayLike,
    x: Array,
    tc: Array,
    pc: Array,
    omega: Array,
    *,
    phase: str | Array = "vapor",
    kij: Array | None = None,
) -> tuple[Array, Array]:
    """Log fugacity coefficients ``ln(phi_i)`` of every component, and ``Z``.

    Uses the van der Waals one-fluid mixing rule with binary interaction
    parameters ``kij`` (defaults to all zeros).

    Args:
        eos: Cubic equation of state, such as `fugacio.thermo.PR`.
        t: Temperature (K).
        p: Pressure (Pa).
        x: Mole fractions, shape ``(n,)``.
        tc: Critical temperatures (K).
        pc: Critical pressures (Pa).
        omega: Acentric factors.
        phase: ``"liquid"`` or ``"vapor"``.
        kij: Binary interaction matrix of the cubic equation, shape ``(n, n)``. ``None``
            means zeros.

    Returns:
        ``(ln_phi, Z)`` where ``ln_phi`` is a 1-D array aligned with ``x``.
    """
    x = jnp.asarray(x)
    big_a, big_b, a_ij, _, b_mix, b_i = _ab_mixture(eos, t, p, x, tc, pc, omega, kij)
    z = compress_factor(big_a, big_b, eos.u, eos.w, is_vapor(phase))
    g = _departure_g(z, big_b, eos)
    sum_term = a_ij @ x
    b_ratio = b_i / b_mix
    # A / a_mix is written out, since the attraction can vanish at a high temperature.
    attraction = 2.0 * sum_term / (b_mix * R * jnp.asarray(t)) - b_ratio * big_a / big_b
    ln_phi = b_ratio * (z - 1.0) - jnp.log(z - big_b) - g * attraction
    return ln_phi, z


def ln_phi_pure(
    eos: CubicEOS,
    t: ArrayLike,
    p: ArrayLike,
    tc: ArrayLike,
    pc: ArrayLike,
    omega: ArrayLike,
    *,
    phase: str = "vapor",
) -> tuple[Array, Array]:
    """Log fugacity coefficient and ``Z`` of a single pure component.

    Args:
        eos: Cubic equation of state, such as `fugacio.thermo.PR`.
        t: Temperature (K).
        p: Pressure (Pa).
        tc: Critical temperatures (K).
        pc: Critical pressures (Pa).
        omega: Acentric factors.
        phase: ``"liquid"`` or ``"vapor"``.

    Returns:
        ``(ln phi, Z)``.
    """
    ln_phi, z = ln_phi_mixture(
        eos,
        t,
        p,
        jnp.asarray([1.0]),
        jnp.asarray([tc]),
        jnp.asarray([pc]),
        jnp.asarray([omega]),
        phase=phase,
    )
    return ln_phi[0], z


def molar_volume(
    eos: CubicEOS,
    t: ArrayLike,
    p: ArrayLike,
    x: Array,
    tc: Array,
    pc: Array,
    omega: Array,
    *,
    phase: str | Array = "vapor",
    kij: Array | None = None,
) -> Array:
    """Mixture molar volume ``V = Z R T / P`` (m^3/mol).

    Args:
        eos: Cubic equation of state, such as `fugacio.thermo.PR`.
        t: Temperature (K).
        p: Pressure (Pa).
        x: Mole fractions, shape ``(n,)``.
        tc: Critical temperatures (K).
        pc: Critical pressures (Pa).
        omega: Acentric factors.
        phase: ``"liquid"`` or ``"vapor"``.
        kij: Binary interaction matrix of the cubic equation, shape ``(n, n)``. ``None``
            means zeros.

    Returns:
        Molar volume (m^3/mol).
    """
    z = compressibility(eos, t, p, x, tc, pc, omega, phase=phase, kij=kij)
    return z * R * jnp.asarray(t) / jnp.asarray(p)


def pressure(
    eos: CubicEOS,
    t: ArrayLike,
    v: ArrayLike,
    x: Array,
    tc: Array,
    pc: Array,
    omega: Array,
    *,
    kij: Array | None = None,
) -> Array:
    """Pressure from the explicit cubic EOS at given ``T`` and molar volume ``V``.

    Args:
        eos: Cubic equation of state, such as `fugacio.thermo.PR`.
        t: Temperature (K).
        v: Molar volume (m^3/mol).
        x: Mole fractions, shape ``(n,)``.
        tc: Critical temperatures (K).
        pc: Critical pressures (Pa).
        omega: Acentric factors.
        kij: Binary interaction matrix of the cubic equation, shape ``(n, n)``. ``None``
            means zeros.

    Returns:
        Pressure (Pa).
    """
    x = jnp.asarray(x)
    b_i = b_pure(eos, tc, pc)
    a_ij = _a_pairs(eos, t, tc, pc, omega, kij)
    a_mix = x @ a_ij @ x
    b_mix = x @ b_i
    v = jnp.asarray(v)
    return R * jnp.asarray(t) / (v - b_mix) - a_mix / (v**2 + eos.u * b_mix * v + eos.w * b_mix**2)
