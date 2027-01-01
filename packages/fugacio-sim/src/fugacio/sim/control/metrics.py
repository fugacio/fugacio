"""Time-domain performance metrics for a response trajectory.

Given a sampled response ``(t, y)`` toward a setpoint, these compute the figures
of merit an engineer actually tunes for: overshoot, rise and settling time, and
the error integrals (IAE / ISE / ITAE). The error integrals are smooth functionals
of the trajectory, so they are the natural (and differentiable) objectives for
gradient-based controller tuning (`fugacio.sim.dynamics.tune_pid`); the
event-style metrics (overshoot, settling time) are primarily for reporting.

Measure ``t`` from the step. `itae`, `peak_time`, and `settling_time` use it as it is.

A response to a disturbance starts at its setpoint, so there's no step to compare it with.
The metrics take it for one if its first sample is within a thousandth of its largest
deviation from the setpoint. Its settling band is then a fraction of that deviation, its
peak is where the deviation is largest, and it has no overshoot or rise time.
"""

from __future__ import annotations

from typing import NamedTuple

import jax.numpy as jnp
from jax import Array

from fugacio.sim.numerics import clamp, only_if, smallest

ArrayLike = Array | float


#: A response starts at its setpoint if it's this close, as a fraction of its peak deviation.
_AT_SETPOINT = 1e-3


def _step(y: Array, sp: Array, start: Array) -> tuple[Array, Array, Array]:
    """The signed step, the largest deviation, and whether there's a step at all."""
    span = sp - start
    deviation = peak_deviation(y, sp)
    return span, deviation, jnp.abs(span) > _AT_SETPOINT * deviation


def peak_deviation(y: Array, setpoint: ArrayLike) -> Array:
    """Largest distance from the setpoint, ``max |y - sp|``.

    It measures how far a disturbance pushes a controlled variable. After a setpoint
    change, it's usually the step itself.

    Args:
        y: The response, shape ``(n,)``.
        setpoint: The setpoint, in the units of ``y``.

    Returns:
        The deviation, in the units of ``y``.
    """
    return -smallest(-jnp.abs(y - jnp.asarray(setpoint)))


def _trapz(y: Array, t: Array) -> Array:
    return jnp.trapezoid(y, t)


def iae(t: Array, y: Array, setpoint: ArrayLike) -> Array:
    """Integral of the absolute error, ``integral |sp - y| dt``.

    Args:
        t: Times (s), shape ``(n,)``.
        y: The response, shape ``(n,)``.
        setpoint: The setpoint, in the units of ``y``.

    Returns:
        The integral, in the units of ``y`` times s.
    """
    return _trapz(jnp.abs(jnp.asarray(setpoint) - y), t)


def ise(t: Array, y: Array, setpoint: ArrayLike) -> Array:
    """Integral of the squared error, ``integral (sp - y)^2 dt``.

    Args:
        t: Times (s), shape ``(n,)``.
        y: The response, shape ``(n,)``.
        setpoint: The setpoint, in the units of ``y``.

    Returns:
        The integral, in the units of ``y`` squared times s.
    """
    return _trapz((jnp.asarray(setpoint) - y) ** 2, t)


def itae(t: Array, y: Array, setpoint: ArrayLike) -> Array:
    """Integral of time-weighted absolute error, ``integral t |sp - y| dt``.

    Args:
        t: Times (s), shape ``(n,)``.
        y: The response, shape ``(n,)``.
        setpoint: The setpoint, in the units of ``y``.

    Returns:
        The integral, in the units of ``y`` times s^2.
    """
    return _trapz(t * jnp.abs(jnp.asarray(setpoint) - y), t)


def overshoot(y: Array, setpoint: ArrayLike, *, y0: ArrayLike | None = None) -> Array:
    """Fractional overshoot of the peak beyond the setpoint (0 if none).

    ``(y_peak - sp) / (sp - y0)`` for a positive step; ``y0`` defaults to the first
    sample. Returns 0 when the response doesn't exceed the setpoint.

    Args:
        y: The response, shape ``(n,)``.
        setpoint: The setpoint, in the units of ``y``.
        y0: Value before the step. Defaults to the first sample.

    Returns:
        The overshoot, as a fraction of the step, or NaN if the response starts at the
        setpoint.
    """
    sp = jnp.asarray(setpoint)
    start = y[0] if y0 is None else jnp.asarray(y0)
    span, _, stepped = _step(y, sp, start)
    direction = jnp.sign(span)
    peak = jnp.where(direction >= 0, -smallest(-y), smallest(y))
    os = (peak - sp) * direction / jnp.where(stepped, jnp.abs(span), 1.0)
    return only_if(stepped, clamp(os, 0.0), y, sp, start)


def peak_time(t: Array, y: Array, setpoint: ArrayLike) -> Array:
    """Time of the response extremum in the step direction.

    For a response that starts at the setpoint, it's the time of the largest deviation.

    Args:
        t: Times (s), shape ``(n,)``.
        y: The response, shape ``(n,)``.
        setpoint: The setpoint, in the units of ``y``.

    Returns:
        Time (s).
    """
    sp = jnp.asarray(setpoint)
    span, deviation, stepped = _step(y, sp, y[0])
    extremum = jnp.where(span >= 0, jnp.argmax(y), jnp.argmin(y))
    peak = t[jnp.where(stepped, extremum, jnp.argmax(jnp.abs(y - sp)))]
    return only_if(jnp.isfinite(deviation), peak, t, y, sp)


def rise_time(
    t: Array, y: Array, setpoint: ArrayLike, *, lo: float = 0.1, hi: float = 0.9
) -> Array:
    """Time to rise from ``lo`` to ``hi`` fraction of the step.

    It's NaN if the response never gets there, or if it starts at the setpoint.

    Args:
        t: Times (s), shape ``(n,)``.
        y: The response, shape ``(n,)``.
        setpoint: The setpoint, in the units of ``y``.
        lo: First fraction of the step.
        hi: Second fraction of the step.

    Returns:
        Time (s).
    """
    sp = jnp.asarray(setpoint)
    start = y[0]
    span, _, stepped = _step(y, sp, start)
    frac = (y - start) / jnp.where(stepped, span, 1.0)
    t_lo = _first_crossing_time(t, frac, lo)
    t_hi = _first_crossing_time(t, frac, hi)
    return only_if(stepped, t_hi - t_lo, t, y, sp)


def settling_time(
    t: Array, y: Array, setpoint: ArrayLike, *, tol: float = 0.02, size: ArrayLike | None = None
) -> Array:
    """Time when the response enters the ``+/- tol`` band around the setpoint for good.

    The band is ``tol * size`` to each side. The size is that of the step, ``|sp - y0|``,
    or that of the largest deviation if the response starts at the setpoint. A better
    controller then has a narrower band, so pass one ``size`` to compare controllers under
    the same disturbance.

    The entry is interpolated between samples. The result is NaN if the record ends
    outside the band, because the response may never settle, or if any sample is NaN.

    Args:
        t: Times (s), shape ``(n,)``.
        y: The response, shape ``(n,)``.
        setpoint: The setpoint, in the units of ``y``.
        tol: Half-width of the band, as a fraction of ``size``.
        size: Size of the response, in the units of ``y``.

    Returns:
        Time (s).
    """
    sp = jnp.asarray(setpoint)
    gap = jnp.abs(y - sp)
    if size is None:
        span, deviation, stepped = _step(y, sp, y[0])
        size = jnp.where(stepped, jnp.abs(span), deviation)
    band = tol * jnp.asarray(size)
    outside = gap > band
    last = jnp.max(jnp.where(outside, jnp.arange(t.shape[0]), 0))
    after = jnp.minimum(last + 1, t.shape[0] - 1)
    # Interpolate the signed error, which can cross the whole band between two samples.
    side = jnp.sign(y[last] - sp)
    start, end = side * (y[last] - sp), side * (y[after] - sp)
    drop = jnp.where(start > end, start - end, 1.0)
    entry = t[last] + clamp((start - band) / drop, 0.0, 1.0) * (t[after] - t[last])
    settled = jnp.where(jnp.any(outside), entry, t[0])
    return only_if(~outside[-1] & jnp.all(jnp.isfinite(gap)), settled, t, y, sp)


def steady_state_error(y: Array, setpoint: ArrayLike) -> Array:
    """Offset of the final value from the setpoint, ``sp - y[-1]``.

    Args:
        y: The response, shape ``(n,)``.
        setpoint: The setpoint, in the units of ``y``.

    Returns:
        The offset, in the units of ``y``.
    """
    return jnp.asarray(setpoint) - y[-1]


def _first_crossing_time(t: Array, frac: Array, level: float) -> Array:
    """Linear-interpolated time at which ``frac`` first reaches ``level``."""
    reached = frac >= level
    idx = jnp.argmax(reached)
    idx = jnp.clip(idx, 1, t.shape[0] - 1)
    f0, f1 = frac[idx - 1], frac[idx]
    t0, t1 = t[idx - 1], t[idx]
    w = clamp((level - f0) / (f1 - f0 + 1e-30), 0.0, 1.0)
    interp = t0 + w * (t1 - t0)
    return only_if(jnp.any(reached), interp, t, frac)


class StepInfo(NamedTuple):
    """A bundle of step-response metrics.

    Attributes:
        overshoot: Fractional overshoot beyond the setpoint, or NaN without a step.
        peak_time: Time of the response extremum.
        rise_time: 10-90% rise time, or NaN without a step.
        settling_time: 2% settling time, or NaN if the record ends before that.
        steady_state_error: Final offset ``sp - y[-1]``.
        iae: Integral of absolute error.
        peak_deviation: Largest distance from the setpoint.
    """

    overshoot: Array
    peak_time: Array
    rise_time: Array
    settling_time: Array
    steady_state_error: Array
    iae: Array
    peak_deviation: Array


def step_info(
    t: Array,
    y: Array,
    setpoint: ArrayLike,
    *,
    settle_tol: float = 0.02,
    size: ArrayLike | None = None,
) -> StepInfo:
    """Summarize the response ``(t, y)`` to a setpoint change or to a disturbance.

    A response to a disturbance starts at its setpoint, so it has no overshoot or rise
    time. See `settling_time` for the band that it settles into.

    Args:
        t: Times (s), shape ``(n,)``.
        y: The response, shape ``(n,)``.
        setpoint: The setpoint, in the units of ``y``.
        settle_tol: Half-width of the settling band, as a fraction of ``size``.
        size: Size of the response, in the units of ``y``. Defaults to the step, or to the
            largest deviation if there's no step.

    Returns:
        The metrics.
    """
    return StepInfo(
        overshoot=overshoot(y, setpoint),
        peak_time=peak_time(t, y, setpoint),
        rise_time=rise_time(t, y, setpoint),
        settling_time=settling_time(t, y, setpoint, tol=settle_tol, size=size),
        steady_state_error=steady_state_error(y, setpoint),
        iae=iae(t, y, setpoint),
        peak_deviation=peak_deviation(y, setpoint),
    )


__all__ = [
    "StepInfo",
    "iae",
    "ise",
    "itae",
    "overshoot",
    "peak_deviation",
    "peak_time",
    "rise_time",
    "settling_time",
    "steady_state_error",
    "step_info",
]
