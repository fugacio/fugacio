"""Linear dynamic blocks and analytic step responses for control studies.

These are the small building blocks of classical process control: first- and
second-order lags, the first-order-plus-dead-time (FOPDT) model that almost every
tuning rule is built on, lead-lag compensators, and the static nonlinearities
(saturation, dead band, rate limit) that real actuators impose. Each linear block
is offered two ways:

* an **analytic step response** (closed form), handy for plotting, for fitting an
  FOPDT model, and for checking the numerical integrators; and
* a **state-space realization** (``A, B, C, D`` arrays), so the block can be
  dropped into a dynamic simulation and integrated with everything else.

Everything is `jax.numpy`, hence differentiable in the block parameters
(gain, time constants, damping), the basis for gradient-based identification.
"""

from __future__ import annotations

import jax.numpy as jnp
from jax import Array

from fugacio.sim.numerics import clamp

ArrayLike = Array | float


# --------------------------------------------------------------------------- #
# Analytic step responses
# --------------------------------------------------------------------------- #
def first_order_step(t: ArrayLike, gain: ArrayLike, tau: ArrayLike, *, u: ArrayLike = 1.0) -> Array:
    """Response of ``K/(tau s + 1)`` to a step of size ``u`` at ``t = 0``.

    ``y(t) = K u (1 - exp(-t/tau))`` for ``t >= 0``.

    Args:
        t: Times (s).
        gain: Steady-state gain.
        tau: Time constant (s).
        u: Size of the input step.

    Returns:
        The response at each time.
    """
    t = jnp.asarray(t)
    resp = jnp.asarray(gain) * jnp.asarray(u) * (1.0 - jnp.exp(-clamp(t, 0.0) / jnp.asarray(tau)))
    return jnp.where(t < 0.0, 0.0, resp)


def fopdt_step(
    t: ArrayLike, gain: ArrayLike, tau: ArrayLike, dead_time: ArrayLike, *, u: ArrayLike = 1.0
) -> Array:
    """Response of a first-order-plus-dead-time process to a step of size ``u``.

    ``y(t) = K u (1 - exp(-(t - L)/tau))`` for ``t >= L`` (the dead time ``L``),
    else ``0``. The workhorse model for PID tuning.

    Args:
        t: Times (s).
        gain: Steady-state gain.
        tau: Time constant (s).
        dead_time: Dead time (s).
        u: Size of the input step.

    Returns:
        The response at each time.
    """
    t = jnp.asarray(t)
    shifted = t - jnp.asarray(dead_time)
    resp = (
        jnp.asarray(gain)
        * jnp.asarray(u)
        * (1.0 - jnp.exp(-clamp(shifted, 0.0) / jnp.asarray(tau)))
    )
    return jnp.where(shifted < 0.0, 0.0, resp)


def second_order_step(
    t: ArrayLike, gain: ArrayLike, wn: ArrayLike, zeta: ArrayLike, *, u: ArrayLike = 1.0
) -> Array:
    """Step response of ``K wn^2 / (s^2 + 2 zeta wn s + wn^2)`` (size ``u``).

    The response and its derivatives are continuous in ``zeta`` through critical damping.

    Args:
        t: Times (s).
        gain: Steady-state gain.
        wn: Natural frequency (rad/s).
        zeta: Damping ratio.
        u: Size of the input step.

    Returns:
        The response at each time.
    """
    # With T = wn t and x = T^2 (1 - zeta^2), the response is
    # 1 - exp(-zeta T) (C(x) + zeta T S(x)), where C(x) = cos(sqrt(x)) and
    # S(x) = sin(sqrt(x)) / sqrt(x) are analytic, also where x changes its sign.
    zeta = jnp.asarray(zeta, dtype=float)
    scaled = jnp.asarray(wn) * clamp(jnp.asarray(t, dtype=float), 0.0)
    decay = zeta * scaled
    x = scaled**2 * (1.0 - zeta**2)

    near = jnp.where(jnp.abs(x) < 0.1, x, 0.0)
    cos_series, sin_series = jnp.ones_like(near), jnp.ones_like(near)
    for k in range(6, 0, -1):
        cos_series = 1.0 - near * cos_series / ((2 * k - 1) * (2 * k))
        sin_series = 1.0 - near * sin_series / ((2 * k) * (2 * k + 1))
    critical = jnp.exp(-decay) * (cos_series + decay * sin_series)

    root = jnp.sqrt(jnp.where(x >= 0.1, x, 1.0))
    under = jnp.exp(-decay) * (jnp.cos(root) + decay * jnp.sin(root) / root)

    # Combine the exponents first: cosh alone would overflow.
    root = jnp.sqrt(jnp.where(x <= -0.1, -x, 1.0))
    over = 0.5 * (
        (1.0 + decay / root) * jnp.exp(root - decay) + (1.0 - decay / root) * jnp.exp(-root - decay)
    )
    rest = jnp.where(x >= 0.1, under, jnp.where(x <= -0.1, over, critical))
    return jnp.asarray(gain) * jnp.asarray(u) * (1.0 - rest)


# --------------------------------------------------------------------------- #
# State-space realizations (for embedding in a dynamic simulation)
# --------------------------------------------------------------------------- #
def first_order_ss(gain: ArrayLike, tau: ArrayLike) -> tuple[Array, Array, Array, Array]:
    """State-space ``(A, B, C, D)`` of ``K/(tau s + 1)`` (one state).

    Args:
        gain: Steady-state gain.
        tau: Time constant (s).

    Returns:
        ``(A, B, C, D)``.
    """
    tau = jnp.asarray(tau)
    a = jnp.array([[-1.0]]) / tau
    b = jnp.array([[1.0]]) / tau
    c = jnp.asarray(gain).reshape(1, 1)
    d = jnp.zeros((1, 1))
    return a, b, c, d


def second_order_ss(
    gain: ArrayLike, wn: ArrayLike, zeta: ArrayLike
) -> tuple[Array, Array, Array, Array]:
    """State-space ``(A, B, C, D)`` of the standard second-order block (two states).

    Args:
        gain: Steady-state gain.
        wn: Natural frequency (rad/s).
        zeta: Damping ratio.

    Returns:
        ``(A, B, C, D)``.
    """
    wn = jnp.asarray(wn)
    zeta = jnp.asarray(zeta)
    a = jnp.array([[0.0, 1.0], [0.0, 0.0]])
    a = a.at[1, 0].set(-(wn**2)).at[1, 1].set(-2.0 * zeta * wn)
    b = jnp.array([[0.0], [1.0]]) * (wn**2)
    c = jnp.zeros((1, 2)).at[0, 0].set(jnp.asarray(gain))
    d = jnp.zeros((1, 1))
    return a, b, c, d


def lead_lag(
    t: ArrayLike, gain: ArrayLike, tau_lead: ArrayLike, tau_lag: ArrayLike, *, u: ArrayLike = 1.0
) -> Array:
    """Step response of a lead-lag compensator ``K (tau_lead s + 1)/(tau_lag s + 1)``.

    Args:
        t: Times (s).
        gain: Steady-state gain.
        tau_lead: Lead time constant (s).
        tau_lag: Lag time constant (s).
        u: Size of the input step.

    Returns:
        The response at each time. It's zero before the step, and jumps to
        ``gain * u * tau_lead / tau_lag`` at time zero.
    """
    after = clamp(t, 0.0)
    k = jnp.asarray(gain) * jnp.asarray(u)
    tl = jnp.asarray(tau_lead)
    tg = jnp.asarray(tau_lag)
    response = k * (1.0 - (1.0 - tl / tg) * jnp.exp(-after / tg))
    return jnp.where(jnp.asarray(t) < 0.0, 0.0, response)


# --------------------------------------------------------------------------- #
# Static actuator nonlinearities (differentiable a.e.)
# --------------------------------------------------------------------------- #
def saturate(u: ArrayLike, u_min: ArrayLike, u_max: ArrayLike) -> Array:
    """Clamp ``u`` to ``[u_min, u_max]``.

    Args:
        u: The input.
        u_min: Lower limit.
        u_max: Upper limit.

    Returns:
        The limited input.
    """
    return clamp(u, u_min, u_max)


def dead_band(e: ArrayLike, width: ArrayLike) -> Array:
    """Symmetric dead band of total width ``2*width`` centered at zero.

    Args:
        e: The error.
        width: Half of the band's width, in the units of ``e``.

    Returns:
        The error outside the band, or zero inside it.
    """
    e = jnp.asarray(e)
    w = jnp.asarray(width)
    return jnp.where(e >= w, e - w, jnp.where(e <= -w, e + w, 0.0))


def rate_limit(du_desired: ArrayLike, max_rate: ArrayLike) -> Array:
    """Limit a desired rate of change to ``+/- max_rate``.

    Args:
        du_desired: Desired rate of change.
        max_rate: Largest rate of change.

    Returns:
        The limited rate.
    """
    return clamp(du_desired, -jnp.asarray(max_rate), max_rate)


__all__ = [
    "dead_band",
    "first_order_ss",
    "first_order_step",
    "fopdt_step",
    "lead_lag",
    "rate_limit",
    "saturate",
    "second_order_ss",
    "second_order_step",
]
