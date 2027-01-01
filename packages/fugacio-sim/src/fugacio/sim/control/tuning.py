"""PID tuning rules and first-order-plus-dead-time model identification.

Classical tuning is a two-step recipe: reduce the process to a first-order-plus-
dead-time (FOPDT) model ``K e^{-L s} / (tau s + 1)``, then apply a correlation
that maps ``(K, tau, L)`` to PID gains. This module provides both halves:

* `fit_fopdt` identifies ``(K, tau, L)`` from a measured step response by
  differentiable least squares (reusing `fugacio.sim.least_squares`); and
* the tuning rules, `ziegler_nichols`, `cohen_coon`,
  `imc_tuning` (lambda tuning), and `amigo`, turn an FOPDT model
  into a ready `PID`.

For a closed-loop, performance-index-optimal tune that exploits the fully
differentiable plant, see `fugacio.sim.dynamics.tune_pid`, which descends an
IAE/ISE objective on the gains directly.
"""

from __future__ import annotations

from typing import NamedTuple

import jax.numpy as jnp
from jax import Array

from fugacio.sim.control.blocks import fopdt_step
from fugacio.sim.control.pid import PID
from fugacio.sim.numerics import clamp
from fugacio.sim.optimize import least_squares
from fugacio.thermo._kernel import compile_function

ArrayLike = Array | float


class FOPDTModel(NamedTuple):
    """A first-order-plus-dead-time process model ``K e^{-L s} / (tau s + 1)``.

    Attributes:
        gain: Steady-state gain ``K`` (output units per input unit).
        tau: Time constant ``tau`` (s).
        dead_time: Dead time / transport delay ``L`` (s).
    """

    gain: Array
    tau: Array
    dead_time: Array


@compile_function()
def fit_fopdt(
    t: Array,
    y: Array,
    u_step: ArrayLike = 1.0,
    *,
    guess: FOPDTModel | None = None,
) -> FOPDTModel:
    """Identify an FOPDT model from a step response ``(t, y)`` to an input step ``u_step``.

    Fits ``(K, tau, L)`` by Levenberg-Marquardt least squares against the analytic
    FOPDT step response, in units of the record's length and of the response's span. A
    data-driven initial guess is used when ``guess`` is omitted (gain from the final
    value; ``tau`` and ``L`` from the 28.3% / 63.2% response times).

    Args:
        t: Sample times (s), measured from the step.
        y: Response, which starts at its value before the step.
        u_step: Size of the input step.
        guess: Optional starting point.

    Returns:
        The model, differentiable in every argument but ``guess``. It's NaN if the response ends
        where it started or the fit runs out of iterations. Its derivatives are also NaN
        where the best dead time falls exactly on a sample, because the fit isn't smooth
        there.
    """
    t = jnp.asarray(t, dtype=float)
    y = jnp.asarray(y, dtype=float)
    length = jnp.max(jnp.abs(t))
    span = y[-1] - y[0]
    frac = (y - y[0]) / jnp.where(span == 0.0, 1.0, span)
    if guess is None:
        t632 = t[jnp.argmax(frac >= 0.632)] / length
        t283 = t[jnp.argmax(frac >= 0.283)] / length
        tau0 = jnp.maximum(1.5 * (t632 - t283), 1e-3)
        x0 = jnp.stack([jnp.ones(()), tau0, jnp.maximum(t632 - tau0, 0.0)])
    else:
        gain = guess.gain * jnp.asarray(u_step) / span
        x0 = jnp.stack([gain, guess.tau / length, guess.dead_time / length])
    # The logarithms keep the times positive.
    x0 = x0.at[1:].set(jnp.log(x0[1:] + jnp.array([0.0, 1e-3])))

    def unpack(x: Array) -> FOPDTModel:
        return FOPDTModel(x[0], jnp.exp(x[1]), jnp.maximum(jnp.exp(x[2]) - 1e-3, 0.0))

    def residual(x: Array, record: tuple[Array, Array]) -> Array:
        times, response = record
        return fopdt_step(times, *unpack(x)) - response

    fit = least_squares(residual, x0, (t / length, frac), max_iter=200)
    x, fitted = fit.x, (span != 0.0) & fit.converged
    gain, tau, dead_time = unpack(jnp.where(fitted, x, jnp.nan))
    return FOPDTModel(
        gain=gain * span / jnp.asarray(u_step), tau=tau * length, dead_time=dead_time * length
    )


def _l(model: FOPDTModel) -> Array:
    # Floor the dead time so tuning rules that divide by it stay finite for a
    # delay-free process (a tiny effective delay ~ one integration step).
    return clamp(model.dead_time, 1e-3 * jnp.asarray(model.tau) + 1e-6)


def ziegler_nichols(model: FOPDTModel, *, controller: str = "PID", **kwargs: ArrayLike) -> PID:
    """Ziegler-Nichols open-loop (reaction-curve) tuning from an FOPDT model.

    ``controller`` is ``"P"``, ``"PI"`` or ``"PID"``. Aggressive (quarter-amplitude
    decay) tuning, a classic baseline, often detuned in practice. Extra
    keywords, such as output limits, go to `PID`.

    Args:
        model: First-order-plus-dead-time model of the process.
        controller: ``"P"``, ``"PI"``, or ``"PID"``.
        **kwargs: Other fields of `PID`.

    Returns:
        The controller.
    """
    k, tau, lag = jnp.asarray(model.gain), jnp.asarray(model.tau), _l(model)
    r = tau / (k * lag)
    if controller == "P":
        return PID(kc=r, tau_i=jnp.inf, tau_d=0.0, **kwargs)  # type: ignore[arg-type]
    if controller == "PI":
        return PID(kc=0.9 * r, tau_i=3.33 * lag, tau_d=0.0, **kwargs)  # type: ignore[arg-type]
    if controller == "PID":
        return PID(kc=1.2 * r, tau_i=2.0 * lag, tau_d=0.5 * lag, **kwargs)  # type: ignore[arg-type]
    raise ValueError(f"controller must be 'P', 'PI' or 'PID', got {controller!r}")


def cohen_coon(model: FOPDTModel, *, controller: str = "PID", **kwargs: ArrayLike) -> PID:
    """Cohen-Coon tuning from an FOPDT model (better than ZN for larger ``L/tau``).

    ``controller`` is ``"PI"`` or ``"PID"``. Extra keywords go to `PID`.

    Args:
        model: First-order-plus-dead-time model of the process.
        controller: ``"PI"`` or ``"PID"``.
        **kwargs: Other fields of `PID`.

    Returns:
        The controller.
    """
    k, tau, lag = jnp.asarray(model.gain), jnp.asarray(model.tau), _l(model)
    ratio = lag / tau
    if controller == "PI":
        kc = (1.0 / k) * (tau / lag) * (0.9 + ratio / 12.0)
        tau_i = lag * (30.0 + 3.0 * ratio) / (9.0 + 20.0 * ratio)
        return PID(kc=kc, tau_i=tau_i, tau_d=0.0, **kwargs)  # type: ignore[arg-type]
    if controller == "PID":
        kc = (1.0 / k) * (tau / lag) * (4.0 / 3.0 + ratio / 4.0)
        tau_i = lag * (32.0 + 6.0 * ratio) / (13.0 + 8.0 * ratio)
        tau_d = lag * 4.0 / (11.0 + 2.0 * ratio)
        return PID(kc=kc, tau_i=tau_i, tau_d=tau_d, **kwargs)  # type: ignore[arg-type]
    raise ValueError(f"controller must be 'PI' or 'PID', got {controller!r}")


def imc_tuning(
    model: FOPDTModel,
    *,
    tau_c: ArrayLike | None = None,
    controller: str = "PI",
    **kwargs: ArrayLike,
) -> PID:
    """Internal-model-control (lambda) tuning from an FOPDT model.

    ``tau_c`` is the desired closed-loop time constant; it defaults to
    ``max(0.1 tau, 0.8 L)``, the usual choice for a fast loop. A larger ``tau_c``, such as
    ``max(tau, 8 L)``, gives a slower but more robust one. ``controller`` is ``"PI"`` or
    ``"PID"``. Extra keywords go to `PID`.

    Args:
        model: First-order-plus-dead-time model of the process.
        tau_c: Closed-loop time constant (s). Defaults to ``max(0.1 tau, 0.8 L)``.
        controller: ``"PI"`` or ``"PID"``.
        **kwargs: Other fields of `PID`.

    Returns:
        The controller.
    """
    k, tau, lag = jnp.asarray(model.gain), jnp.asarray(model.tau), _l(model)
    tc = clamp(0.8 * lag, 0.1 * tau) if tau_c is None else jnp.asarray(tau_c)
    if controller == "PI":
        return PID(kc=tau / (k * (tc + lag)), tau_i=tau, tau_d=0.0, **kwargs)  # type: ignore[arg-type]
    if controller == "PID":
        kc = (tau + 0.5 * lag) / (k * (tc + 0.5 * lag))
        tau_i = tau + 0.5 * lag
        tau_d = tau * lag / (2.0 * tau + lag)
        return PID(kc=kc, tau_i=tau_i, tau_d=tau_d, **kwargs)  # type: ignore[arg-type]
    raise ValueError(f"controller must be 'PI' or 'PID', got {controller!r}")


def amigo(model: FOPDTModel, *, controller: str = "PI", **kwargs: ArrayLike) -> PID:
    """AMIGO (Astrom-Hagglund) robust tuning from an FOPDT model.

    ``controller`` is ``"PI"`` or ``"PID"``. Extra keywords go to `PID`.

    Args:
        model: First-order-plus-dead-time model of the process.
        controller: ``"PI"`` or ``"PID"``.
        **kwargs: Other fields of `PID`.

    Returns:
        The controller.
    """
    k, tau, lag = jnp.asarray(model.gain), jnp.asarray(model.tau), _l(model)
    if controller == "PI":
        kc = (1.0 / k) * (0.15 + (0.35 - lag * tau / (lag + tau) ** 2) * (tau / lag))
        tau_i = 0.35 * lag + (13.0 * lag * tau**2) / (tau**2 + 12.0 * lag * tau + 7.0 * lag**2)
        return PID(kc=kc, tau_i=tau_i, tau_d=0.0, **kwargs)  # type: ignore[arg-type]
    if controller == "PID":
        kc = (1.0 / k) * (0.2 + 0.45 * tau / lag)
        tau_i = (0.4 * lag + 0.8 * tau) / (lag + 0.1 * tau) * lag
        tau_d = 0.5 * lag * tau / (0.3 * lag + tau)
        return PID(kc=kc, tau_i=tau_i, tau_d=tau_d, **kwargs)  # type: ignore[arg-type]
    raise ValueError(f"controller must be 'PI' or 'PID', got {controller!r}")


__all__ = [
    "FOPDTModel",
    "amigo",
    "cohen_coon",
    "fit_fopdt",
    "imc_tuning",
    "ziegler_nichols",
]
