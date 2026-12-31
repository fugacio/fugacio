"""Operating limits shared by the unit kernels and the process-case audit.

Each rule is a traceable predicate, so a unit evaluated inside a compiled
flowsheet reports a violated limit (and returns NaN outputs) while an eager
call raises a `ValueError` naming the rule. The saved-case audit
(`fugacio.sim.cases.results`) evaluates the same predicates on solved
streams, so a limit can't be enforced in one place and forgotten in another.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
from jax import Array

from fugacio.thermo._shapes import require_scalar
from fugacio.thermo.diagnostics import (
    ConvergenceError,
    SolveStatus,
    residual_report,
    with_status,
)

ArrayLike = Array | float

#: Pressure tolerance (Pa) for "no pressure rise" and "no pressure drop" rules.
PRESSURE_TOLERANCE = 1e-4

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


def require_state(unit: str, *, t: ArrayLike | None = None, p: ArrayLike | None = None) -> None:
    """Raise for a concrete temperature or pressure that no fluid can have.

    Args:
        unit: Name of the unit operation, for the message.
        t: Temperature (K), if one was given.
        p: Pressure (Pa), if one was given.

    Raises:
        ConvergenceError: If either one is concretely zero, negative, infinite, or NaN. A
            flowsheet reports it as a failure of the unit.
        ValueError: If either one is an array of several values.
    """
    for name, value, of in (("temperature", t, "kelvins"), ("pressure", p, "pascals")):
        if value is None or isinstance(value, jax.core.Tracer):
            continue
        require_scalar(name, value)
        number = float(value)
        if not 0.0 < number < float("inf"):
            report = residual_report(jnp.asarray([jnp.inf]))
            report = with_status(report, jnp.asarray(True), SolveStatus.INVALID_INPUT)
            hint = f"The {name} must be a positive number of {of}, not {number:g}"
            raise ConvergenceError(report, unit, (name,), hint)


__all__ = [
    "EXPANSION_ONLY",
    "FEED_BELOW_STAGE",
    "FRACTION_TOLERANCE",
    "LIQUID_INLET",
    "LIQUID_INLET_VAPOR_FRACTION",
    "NO_PRESSURE_DROP",
    "NO_PRESSURE_RISE",
    "PRESSURE_LEFT",
    "PRESSURE_TOLERANCE",
    "RECOVERIES",
    "SPLIT_FRACTIONS",
    "WORK_FOR_PRESSURE",
    "liquid_inlet",
    "pressure_not_lowered",
    "pressure_not_raised",
    "recoveries_valid",
    "require",
    "require_state",
    "split_fractions_valid",
    "work_matches_pressure",
]
