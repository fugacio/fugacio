"""Operating limits shared by the unit kernels and the process-case audit.

Each rule is a traceable predicate, so a unit evaluated inside a compiled
flowsheet reports a violated limit (and returns NaN outputs) while an eager
call raises a `ValueError` naming the rule. The saved-case audit
(`fugacio.sim.cases.results`) evaluates the same predicates on solved
streams, so a limit can't be enforced in one place and forgotten in another.
"""

from __future__ import annotations

from collections.abc import Sequence

import jax
import jax.numpy as jnp
from jax import Array

from fugacio.thermo._shapes import require_scalar
from fugacio.thermo.components import get
from fugacio.thermo.diagnostics import (
    ConvergenceError,
    FugacioWarning,
    SolveStatus,
    residual_report,
    warn_caller,
    with_status,
)

ArrayLike = Array | float

#: Pressure tolerance (Pa) for "no pressure rise" and "no pressure drop" rules.
PRESSURE_TOLERANCE = 1e-4

#: Relative pressure by which a column feed may fall short of its stage, for rounded inputs.
FEED_PRESSURE_TOLERANCE = 1e-3

#: Tolerance on a set of split fractions summing to one.
FRACTION_TOLERANCE = 1e-10

#: Largest vapor fraction a liquid-only machine (a pump) accepts at its inlet.
LIQUID_INLET_VAPOR_FRACTION = 1e-7

NO_PRESSURE_RISE = "a unit without shaft work can't raise pressure (outlet above inlet)"
NO_PRESSURE_DROP = "compression equipment requires an outlet pressure at least the inlet pressure"
EXPANSION_ONLY = "an expander requires an outlet pressure at most the inlet pressure"
FEED_BELOW_STAGE = "a column feed needs at least the pressure of its stage; pump or compress it"
COLUMN_PRESSURE_FALLS = "the pressure of a column can't fall from one stage to the next below"
PRESSURE_LEFT = "the pressure drop leaves no pressure at the outlet"
SPLIT_FRACTIONS = "split fractions must each lie in [0, 1] and sum to one"
RECOVERIES = "component recoveries must each lie in [0, 1]"
LIQUID_INLET = "the liquid-pump model requires a liquid inlet; use a compressor for vapor"

WORK_FOR_PRESSURE = (
    "this property model gives a liquid the same energy at any pressure, so its pressure "
    "change shows no work; use a pump to raise the pressure of a liquid, or a model with "
    "a compressible liquid, such as peng-robinson"
)

#: Below this pressure (Pa), a value in bar, kPa, or atm is the likelier explanation.
LOW_PRESSURE = 1000.0

#: No process runs above this pressure (Pa), which is 10,000 bar.
HIGH_PRESSURE = 1e9

#: Below this reduced temperature, nearly every substance is a solid.
LOW_REDUCED_TEMPERATURE = 0.35

#: No molecule lasts above this temperature (K).
HIGHEST_TEMPERATURE = 1e4

TOO_HOT = "no molecule lasts at {:g} K; temperatures are in K, and pressures in Pa"

#: A molar volume (m^3/mol) below that of any fluid.
_LEAST_VOLUME = 1e-6


def pressure_not_raised(p_in: ArrayLike, p_out: ArrayLike) -> Array:
    """Valves, expanders, separators, and mixers can't raise pressure.

    Args:
        p_in: Inlet pressure (Pa).
        p_out: Outlet pressure (Pa).

    Returns:
        Whether the limit holds.
    """
    return jnp.asarray(p_out) <= jnp.asarray(p_in) + PRESSURE_TOLERANCE


def feed_enters(p_feed: ArrayLike, p_stage: ArrayLike) -> Array:
    """A feed flows into a column only from a pressure at least that of its stage.

    Args:
        p_feed: Pressure of the feed (Pa).
        p_stage: Pressure of the stage (Pa).

    Returns:
        Whether the limit holds.
    """
    short = 1.0 - FEED_PRESSURE_TOLERANCE
    return jnp.asarray(p_feed) >= short * jnp.asarray(p_stage) - PRESSURE_TOLERANCE


def pressure_not_lowered(p_in: ArrayLike, p_out: ArrayLike) -> Array:
    """Pumps and compressors can't lower pressure.

    Args:
        p_in: Inlet pressure (Pa).
        p_out: Outlet pressure (Pa).

    Returns:
        Whether the limit holds.
    """
    return jnp.asarray(p_out) >= jnp.asarray(p_in) - PRESSURE_TOLERANCE


def split_fractions_valid(fractions: ArrayLike) -> Array:
    """Conservative split: fractions in ``[0, 1]`` summing to one.

    Args:
        fractions: Fraction of the feed in each outlet.

    Returns:
        Whether the limit holds.
    """
    f = jnp.asarray(fractions)
    return jnp.all((f >= 0) & (f <= 1)) & (jnp.abs(jnp.sum(f) - 1.0) <= FRACTION_TOLERANCE)


def recoveries_valid(recoveries: ArrayLike) -> Array:
    """Per-component recoveries in ``[0, 1]`` (the complement leaves the other outlet).

    Args:
        recoveries: Fraction of each component in one outlet.

    Returns:
        Whether the limit holds.
    """
    r = jnp.asarray(recoveries)
    return jnp.all((r >= 0) & (r <= 1))


def liquid_inlet(vapor_fraction: ArrayLike) -> Array:
    """A liquid-only machine's inlet is (within roundoff) all liquid.

    Args:
        vapor_fraction: Molar vapor fraction of the inlet.

    Returns:
        Whether the limit holds.
    """
    return jnp.asarray(vapor_fraction) <= LIQUID_INLET_VAPOR_FRACTION


def work_matches_pressure(work: ArrayLike, p_in: ArrayLike, p_out: ArrayLike) -> Array:
    """Reversible work is the volume times the change in pressure, so it can't be zero.

    Args:
        work: Reversible work (J/mol).
        p_in: Inlet pressure (Pa).
        p_out: Outlet pressure (Pa).

    Returns:
        Whether the limit holds.
    """
    # The first term keeps roundoff in the energy balance from failing a small change.
    least = _LEAST_VOLUME * jnp.abs(jnp.asarray(p_out) - jnp.asarray(p_in))
    return 1e-3 + jnp.abs(jnp.asarray(work)) >= least


class UnlikelyStateWarning(FugacioWarning):
    """A temperature or a pressure looks like a value in another unit."""


def _critical_temperature(name: str) -> float | None:
    try:
        return get(name).tc
    except (KeyError, AttributeError, ValueError):
        return None


def unlikely_state(
    components: Sequence[str] = (), *, t: float | None = None, p: float | None = None
) -> list[str]:
    """Say which values of a state look like another unit.

    A number carries no unit, so a pressure in bar passes every check and gives a sound answer
    to the wrong question. Such states do exist, so this is advice.

    Args:
        components: Names of the components, which tell where everything freezes.
        t: Temperature (K).
        p: Pressure (Pa).

    Returns:
        One phrase for each suspicious value.
    """
    found = []
    if t is not None:
        known = [tc for name in components if (tc := _critical_temperature(name)) is not None]
        coldest = LOW_REDUCED_TEMPERATURE * min(known) if known else 100.0
        if 0.0 < t < coldest:
            found.append(
                f"{t:g} K, or {t - 273.15:.4g} °C, where everything here is likely to be solid. "
                f"Temperatures are in K: {t:g} °C is {t + 273.15:g}"
            )
    if p is not None and 0.0 < p < LOW_PRESSURE:
        found.append(
            f"{p:g} Pa, a deep vacuum. Pressures are in Pa: 1 bar is 100000, and 1 kPa is 1000"
        )
    if p is not None and p > HIGH_PRESSURE:
        found.append(f"{p:g} Pa, or {p / 1e5:,.0f} bar, far above any process. Pressures are in Pa")
    return found


def warn_unlikely_state(
    label: str,
    components: Sequence[str] = (),
    *,
    t: ArrayLike | None = None,
    p: ArrayLike | None = None,
) -> None:
    """Warn if a concrete state looks like values in another unit.

    Args:
        label: What the state belongs to, for the message.
        components: Names of its components.
        t: Temperature (K), if there's one.
        p: Pressure (Pa), if there's one.
    """
    for name, value in (("temperature", t), ("pressure", p)):
        if value is None or isinstance(value, jax.core.Tracer) or jnp.ndim(value) > 0:
            continue
        number = float(value)
        given = {"t": number} if name == "temperature" else {"p": number}
        for phrase in unlikely_state(components, **given):
            warn_caller(UnlikelyStateWarning(f"{label}: the {name} is {phrase}."))


def require(ok: Array, message: str) -> Array:
    """Raise `ValueError` for a concrete violated rule; return the flag for tracing.

    Args:
        ok: Whether the rule holds.
        message: The error message.

    Returns:
        ``ok``.

    Raises:
        ValueError: If ``ok`` is concretely false.
    """
    if not isinstance(ok, jax.core.Tracer) and not bool(ok):
        raise ValueError(message)
    return ok


def require_state(
    unit: str,
    components: Sequence[str] = (),
    *,
    t: ArrayLike | None = None,
    p: ArrayLike | None = None,
) -> None:
    """Raise for a concrete temperature or pressure that no fluid can have.

    One that looks like a value in another unit gets an `UnlikelyStateWarning`.

    Args:
        unit: Name of the unit operation, for the message.
        components: Names of its components, for the warning.
        t: Temperature (K), if one was given.
        p: Pressure (Pa), if one was given.

    Raises:
        ConvergenceError: If either one is concretely zero, negative, infinite, or NaN, or
            the temperature is above `HIGHEST_TEMPERATURE`. A flowsheet reports it as a
            failure of the unit.
        ValueError: If either one is an array of several values.
    """
    for name, value, of in (("temperature", t, "kelvins"), ("pressure", p, "pascals")):
        if value is None or isinstance(value, jax.core.Tracer):
            continue
        require_scalar(name, value)
        number = float(value)
        hot = name == "temperature" and HIGHEST_TEMPERATURE < number < float("inf")
        if hot or not 0.0 < number < float("inf"):
            report = residual_report(jnp.asarray([jnp.inf]))
            report = with_status(report, jnp.asarray(True), SolveStatus.INVALID_INPUT)
            hint = f"The {name} must be a positive number of {of}, not {number:g}"
            if hot:
                hint = f"There, {TOO_HOT.format(number)}"
            raise ConvergenceError(report, unit, (name,), hint)
    warn_unlikely_state(unit, components, t=t, p=p)


__all__ = [
    "EXPANSION_ONLY",
    "FEED_BELOW_STAGE",
    "FEED_PRESSURE_TOLERANCE",
    "FRACTION_TOLERANCE",
    "HIGHEST_TEMPERATURE",
    "HIGH_PRESSURE",
    "LIQUID_INLET",
    "LIQUID_INLET_VAPOR_FRACTION",
    "LOW_PRESSURE",
    "LOW_REDUCED_TEMPERATURE",
    "NO_PRESSURE_DROP",
    "NO_PRESSURE_RISE",
    "PRESSURE_LEFT",
    "PRESSURE_TOLERANCE",
    "RECOVERIES",
    "SPLIT_FRACTIONS",
    "TOO_HOT",
    "WORK_FOR_PRESSURE",
    "UnlikelyStateWarning",
    "feed_enters",
    "liquid_inlet",
    "pressure_not_lowered",
    "pressure_not_raised",
    "recoveries_valid",
    "require",
    "require_state",
    "split_fractions_valid",
    "unlikely_state",
    "warn_unlikely_state",
    "work_matches_pressure",
]
