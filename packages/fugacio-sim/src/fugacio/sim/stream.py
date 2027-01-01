"""Material streams: the data passed between flowsheet unit operations.

A `Stream` carries per-component molar flows together with temperature and
pressure and an optional resolved vapor inventory. It is registered as a JAX
pytree (both inventories, ``T``, and ``P`` are differentiable leaves while the
component *names* are static metadata) so an
entire flowsheet built from streams remains end-to-end differentiable. You can
take a gradient of any downstream quantity with respect to a feed flow,
temperature, or pressure.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array

import fugacio.sim.unit_limits as limits
from fugacio.thermo.components import canonical_name
from fugacio.thermo.diagnostics import (
    SolveReport,
    SolveStatus,
    nan_unless_converged,
    require_converged,
    residual_report,
)

if TYPE_CHECKING:
    from fugacio.sim.properties import Model

ArrayLike = Array | float


@jax.jit
def flow_floor(total: ArrayLike) -> Array:
    """The smallest flow (mol/s) worth telling from zero, for scaling errors: at most 1.

    A plant with less than 1 mol/s of ``total`` feed gets that instead, so that its errors
    aren't lost next to a flow that it doesn't have.

    Args:
        total: Everything that enters the plant (mol/s).

    Returns:
        The flow to compare errors with (mol/s).
    """
    return jnp.where(jnp.asarray(total) > 0.0, jnp.minimum(total, 1.0), 1.0)


def _state_report(n: Array, t: Array, p: Array, vapor_n: Array) -> SolveReport:
    """Grade the inventories and the state of a stream."""
    finite = jnp.all(jnp.isfinite(n)) & jnp.all(jnp.isfinite(vapor_n))
    finite &= jnp.all(jnp.isfinite(t)) & jnp.all(jnp.isfinite(p))
    slack = 1e-10 * jnp.maximum(1.0, jnp.sum(jnp.abs(n)))  # The roundoff of a large flow.
    phase_valid = jnp.all(vapor_n == -1.0) | (
        jnp.all(vapor_n >= -slack) & jnp.all(vapor_n <= n + slack)
    )
    valid = jnp.array([jnp.all(n >= -slack), jnp.all(t > 0), jnp.all(p > 0), phase_valid])
    return residual_report(
        jnp.where(finite, jnp.where(valid, 0.0, 1.0), jnp.nan),
        failure=SolveStatus.INVALID_INPUT,
    )


def _concrete(value: ArrayLike) -> np.ndarray | None:
    return None if isinstance(value, jax.core.Tracer) else np.asarray(value)


def _check_inventory(z: Array, flow: ArrayLike) -> None:
    """Reject concrete fractions and flows that can't describe a stream; traced ones pass."""
    fractions, total = _concrete(z), _concrete(flow)
    if fractions is not None:
        if not np.all(np.isfinite(fractions)) or np.any(fractions < 0):
            raise ValueError(f"mole fractions must be nonnegative numbers; got {fractions}")
        if abs(fractions.sum() - 1.0) > 1e-8:
            raise ValueError(f"mole fractions must add up to 1, not {fractions.sum():.10g}")
    if total is not None and not np.all(np.isfinite(total) & (total >= 0)):
        raise ValueError(f"the stream's flow must be nonnegative; got {total}")


def _check_state(z: Array, flow: ArrayLike, t: ArrayLike, p: ArrayLike) -> None:
    """Reject concrete values that can't describe a stream; traced values pass."""
    _check_inventory(z, flow)
    for label, value in (("temperature", _concrete(t)), ("pressure", _concrete(p))):
        if value is not None and not np.all(np.isfinite(value) & (value > 0)):
            raise ValueError(f"the stream's {label} must be positive; got {value}")
    hottest = _concrete(t)
    if hottest is not None and np.any(hottest > limits.HIGHEST_TEMPERATURE):
        raise ValueError(limits.TOO_HOT.format(float(np.max(hottest))))


def component_index(components: Sequence[str], component: int | str) -> int:
    """Position of a component, given by name or already by position.

    Args:
        components: Component names, in order.
        component: Component name or position.

    Returns:
        Position of the component, from 0.

    Raises:
        ValueError: If there's no such component.
    """
    if isinstance(component, str):
        names = [canonical_name(c) for c in components]
        if canonical_name(component) in names:
            return names.index(canonical_name(component))
    elif -len(components) <= component < len(components):
        return component % len(components)
    raise ValueError(f"there's no component {component!r} among {', '.join(components)}")


@dataclass(frozen=True)
class Stream:
    """A process stream of fixed composition basis.

    Attributes:
        n: Per-component molar flow rates (mol/s), 1-D array aligned with ``components``.
        t: Temperature (K).
        p: Pressure (Pa).
        components: Canonical component names (static metadata).
        vapor_n: Per-component vapor flows for an explicitly resolved state.
            A negative sentinel means that a PT flash determines the state.
            This extra inventory preserves saturation quality between units.
    """

    n: Array
    t: Array
    p: Array
    components: tuple[str, ...]
    vapor_n: Array | None = None

    def __post_init__(self) -> None:
        """Give unresolved and resolved streams the same JAX pytree structure."""
        if self.vapor_n is None:
            object.__setattr__(self, "vapor_n", -jnp.ones_like(self.n))

    @property
    def report(self) -> SolveReport:
        """Check finite physical inventories, state, and phase bookkeeping."""
        return _state_report(self.n, self.t, self.p, jnp.asarray(self.vapor_n))

    def check(self) -> None:
        """Raise for an invalid concrete stream; compiled callers inspect ``report``."""
        require_converged(
            self.report, "stream", ("component flows", "temperature", "pressure", "phase inventory")
        )

    @property
    def phase_known(self) -> Array:
        """Whether explicit vapor component flows determine the phase split."""
        return jnp.all(jnp.asarray(self.vapor_n) >= 0.0)

    def scaled(self, fraction: ArrayLike) -> Stream:
        """Scale material and phase inventories by the same flow fraction."""
        vapor = jnp.where(self.phase_known, jnp.asarray(self.vapor_n) * fraction, -1.0)
        return Stream(self.n * fraction, self.t, self.p, self.components, vapor)

    def reordered(self, components: tuple[str, ...]) -> Stream:
        """Reorder a stream's material and phase inventories without changing it.

        Raises:
            ValueError: If the requested basis has missing or repeated components.
        """
        if len(set(components)) != len(components) or set(components) != set(self.components):
            raise ValueError("component reordering requires the same unique component names")
        order = jnp.asarray([self.components.index(c) for c in components])
        return Stream(self.n[order], self.t, self.p, components, jnp.asarray(self.vapor_n)[order])

    @property
    def total(self) -> Array:
        """Total molar flow rate (mol/s)."""
        return jnp.sum(self.n)

    @property
    def z(self) -> Array:
        """Mole fractions (the flow normalized to sum to one; all zero for an empty stream)."""
        total = jnp.sum(self.n)
        return self.n / jnp.where(total > 0.0, total, 1.0)

    @classmethod
    def from_fractions(
        cls,
        components: tuple[str, ...],
        z: Array,
        flow: ArrayLike,
        t: ArrayLike,
        p: ArrayLike,
        *,
        phase: str | None = None,
    ) -> Stream:
        """Build a PT stream, optionally selecting a known liquid or vapor branch.

        Use ``phase`` to distinguish saturated liquid and saturated vapor, which
        have the same temperature and pressure. For a partially vaporized state,
        use `from_ph` or `from_ps`.

        Args:
            components: Component names.
            z: Mole fractions, one per component. They can't be negative, and must
                add up to 1.
            flow: Total molar flow (mol/s).
            t: Temperature (K).
            p: Pressure (Pa).
            phase: ``"liquid"``, ``"vapor"``, or ``None`` to leave the phase open.

        Raises:
            ValueError: If ``phase`` isn't liquid, vapor, or None; if ``z`` doesn't
                match a list of distinct components; or if a concrete fraction, flow,
                temperature, or pressure is invalid.
        """
        if phase not in (None, "liquid", "vapor"):
            raise ValueError("phase must be 'liquid', 'vapor', or None")
        z = jnp.asarray(z, dtype=float)
        if (
            z.shape != (len(components),)
            or not components
            or len(set(components)) != len(components)
        ):
            raise ValueError("fractions must match a nonempty unique component basis")
        _check_state(z, flow, t, p)
        limits.warn_unlikely_state("stream", components, t=t, p=p)
        n = z * jnp.asarray(flow)
        return cls(
            n=n,
            t=jnp.asarray(t, dtype=float),
            p=jnp.asarray(p, dtype=float),
            components=tuple(components),
            vapor_n=None if phase is None else (n if phase == "vapor" else jnp.zeros_like(n)),
        )

    @classmethod
    def from_ph(
        cls,
        components: tuple[str, ...],
        z: Array,
        flow: ArrayLike,
        p: ArrayLike,
        h: ArrayLike,
        *,
        model: Model = None,
    ) -> Stream:
        """Build a stream from pressure and molar enthalpy (Pa, J/mol).

        ``model`` sets the property package and its enthalpy reference.
        The phase split is retained even on a pure fluid's saturation line.

        Raises:
            ValueError: If a concrete fraction or flow is invalid.
            ConvergenceError: If a concrete flash fails.
        """
        from fugacio.sim.properties import resolve_package

        pkg = resolve_package(components, model)
        z, flow, p = (jnp.asarray(value, dtype=float) for value in (z, flow, p))
        _check_inventory(z, flow)
        solved = pkg.flash_ph_with_info(p, h, z)
        require_converged(solved.report, "PH stream")
        result = nan_unless_converged(solved.value, solved.report)
        return cls(
            z * flow,
            result.t,
            p,
            tuple(components),
            result.beta * flow * result.y,
        )

    @classmethod
    def from_ps(
        cls,
        components: tuple[str, ...],
        z: Array,
        flow: ArrayLike,
        p: ArrayLike,
        s: ArrayLike,
        *,
        model: Model = None,
    ) -> Stream:
        """Build a stream from pressure and molar entropy (Pa, J/mol/K).

        Raises:
            ValueError: If a concrete fraction or flow is invalid.
            ConvergenceError: If a concrete flash fails.
        """
        from fugacio.sim.properties import resolve_package

        pkg = resolve_package(components, model)
        z, flow, p = (jnp.asarray(value, dtype=float) for value in (z, flow, p))
        _check_inventory(z, flow)
        solved = pkg.flash_ps_with_info(p, s, z)
        require_converged(solved.report, "PS stream")
        result = nan_unless_converged(solved.value, solved.report)
        return cls(
            z * flow,
            result.t,
            p,
            tuple(components),
            result.beta * flow * result.y,
        )


jax.tree_util.register_dataclass(
    Stream,
    data_fields=["n", "t", "p", "vapor_n"],
    meta_fields=["components"],
)
