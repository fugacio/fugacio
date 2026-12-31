"""Process streams for heat integration: the data the pinch targets act on.

A `HeatStream` is the heat-integration view of a process stream: a duty
that must be supplied (a *cold* stream, heated from a low supply to a high target
temperature) or removed (a *hot* stream, cooled from a high supply to a low
target). Under the usual constant-heat-capacity assumption a stream is fully
described by its supply and target temperatures and its **heat-capacity
flowrate** ``CP = m * cp`` (W/K); the duty is then ``CP * |Ts - Tt|``.

The stream is a registered JAX pytree (temperatures, ``CP`` and the film
coefficient are differentiable leaves; the name is static metadata), so every
pinch target downstream (minimum utilities, the pinch temperature, the area
and capital targets) is differentiable with respect to the stream data.

`heat_stream` builds a `HeatStream` straight from a
`Stream` and a target temperature, taking the duty
(and hence ``CP``) from the two-phase-aware stream enthalpy in
`fugacio.sim.properties`, so the heat-integration model inherits the real
thermodynamics of the flowsheet.
"""

from __future__ import annotations

from dataclasses import dataclass

import jax
import jax.numpy as jnp
from jax import Array

from fugacio.sim.properties import Model, enthalpy_flow
from fugacio.sim.stream import Stream

ArrayLike = Array | float

#: Default film heat-transfer coefficient (W/m^2/K) when none is supplied. A
#: middling value for a process fluid; override per stream for area targeting.
DEFAULT_FILM_COEFFICIENT = 500.0
#: Default film coefficient of a hot or cold utility (W/m^2/K), typical of condensing
#: steam and of water at a high velocity.
DEFAULT_UTILITY_FILM_COEFFICIENT = 5000.0


def require(valid: Array | bool, message: str) -> None:
    """Raise ``ValueError(message)`` unless ``valid``; a traced value can't be checked.

    Args:
        valid: Whether the rule holds.
        message: The error message.
    """
    if not isinstance(valid, jax.core.Tracer) and not bool(valid):
        raise ValueError(message)


@dataclass(frozen=True)
class HeatStream:
    """A stream carrying a sensible-heat duty for heat integration.

    Attributes:
        t_supply: Supply (inlet) temperature (K).
        t_target: Target (outlet) temperature (K).
        cp: Heat-capacity flowrate ``CP = m * cp`` (W/K), assumed constant
            between supply and target. Always positive.
        h: Film heat-transfer coefficient (W/m^2/K) for area targeting.
        name: Stream label (static metadata).

    A stream is **hot** (a heat source, to be cooled) when ``t_supply >
    t_target`` and **cold** (a heat sink, to be heated) otherwise.
    """

    t_supply: Array
    t_target: Array
    cp: Array
    h: Array
    name: str

    @property
    def is_hot(self) -> Array:
        """Whether this is a hot stream (supply hotter than target)."""
        return self.t_supply > self.t_target

    @property
    def duty(self) -> Array:
        """Magnitude of the stream duty ``CP * |Ts - Tt|`` (W)."""
        return self.cp * jnp.abs(self.t_supply - self.t_target)

    @property
    def t_hot(self) -> Array:
        """The higher of the supply and target temperatures (K)."""
        return jnp.maximum(self.t_supply, self.t_target)

    @property
    def t_cold(self) -> Array:
        """The lower of the supply and target temperatures (K)."""
        return jnp.minimum(self.t_supply, self.t_target)


jax.tree_util.register_dataclass(
    HeatStream,
    data_fields=["t_supply", "t_target", "cp", "h"],
    meta_fields=["name"],
)


def make_heat_stream(
    t_supply: ArrayLike,
    t_target: ArrayLike,
    cp: ArrayLike,
    *,
    h: ArrayLike = DEFAULT_FILM_COEFFICIENT,
    name: str = "",
) -> HeatStream:
    """Build a `HeatStream` from supply/target temperatures and ``CP``.

    Args:
        t_supply: Supply temperature (K).
        t_target: Target temperature (K).
        cp: Heat-capacity flowrate ``CP`` (W/K). It's positive for hot and cold streams
            alike, because the temperatures say which one it is.
        h: Film heat-transfer coefficient (W/m^2/K), positive.
        name: Optional label.

    Returns:
        A `HeatStream` with array-valued leaves.

    Raises:
        ValueError: If a concrete temperature isn't finite, ``cp`` is negative or not
            finite, or ``h`` isn't positive.
    """
    stream = HeatStream(
        t_supply=jnp.asarray(t_supply, dtype=float),
        t_target=jnp.asarray(t_target, dtype=float),
        cp=jnp.asarray(cp, dtype=float),
        h=jnp.asarray(h, dtype=float),
        name=name,
    )
    label = f"stream {name!r}" if name else "stream"
    require(
        jnp.isfinite(stream.t_supply) & jnp.isfinite(stream.t_target),
        f"{label}: the supply and target temperatures must be finite",
    )
    require(
        jnp.isfinite(stream.cp) & (stream.cp >= 0.0),
        f"{label}: cp must be a finite, positive number of W/K, for a cold stream too",
    )
    require(stream.h > 0.0, f"{label}: the film coefficient h must be positive")
    return stream


def heat_stream(
    stream: Stream,
    t_target: ArrayLike,
    *,
    h: ArrayLike = DEFAULT_FILM_COEFFICIENT,
    name: str = "",
    model: Model = None,
) -> HeatStream:
    """Extract a `HeatStream` from a process `Stream` and a target ``T``.

    The duty is the enthalpy change of the stream between its temperature and
    ``t_target`` at constant pressure, phase changes included. The constant ``CP`` is the
    duty divided by the temperature span, so latent heat is spread evenly over the
    span. Differentiable in the stream state. A pure fluid that only condenses or boils
    has no span, so give it a target one kelvin away.

    Args:
        stream: The process stream at its supply temperature.
        t_target: Target temperature to heat/cool the stream to (K).
        h: Film heat-transfer coefficient (W/m^2/K).
        name: Optional label.
        model: Property package, which should be the one the flowsheet uses. ``None``
            means Peng-Robinson over the stream's components.

    Returns:
        A `HeatStream`; hot if ``stream.t > t_target``, cold otherwise.
    """
    t_supply = stream.t
    t_tgt = jnp.asarray(t_target, dtype=float)
    target_stream = Stream(n=stream.n, t=t_tgt, p=stream.p, components=stream.components)
    duty = jnp.abs(enthalpy_flow(stream, model=model) - enthalpy_flow(target_stream, model=model))
    span = jnp.abs(t_supply - t_tgt)
    cp = duty / jnp.where(span > 1e-9, span, 1.0)
    return make_heat_stream(t_supply, t_tgt, cp, h=h, name=name)


def utility_range(
    given: ArrayLike | tuple[ArrayLike, ArrayLike] | None, default: ArrayLike, *, hot: bool
) -> tuple[Array, Array]:
    """Inlet and outlet temperature (K) of a utility, from one temperature or a pair.

    Args:
        given: One temperature, or the inlet and outlet temperatures (K). ``None`` uses the
            default.
        default: Temperature to use without a given one (K).
        hot: Whether the utility heats.

    Returns:
        ``(t_in, t_out)`` of the utility (K).

    Raises:
        ValueError: If a hot utility warms up or a cold one cools down.
    """
    pair = given if isinstance(given, (tuple, list)) else (given, given)
    if given is None:
        pair = (default, default)
    t_in, t_out = (jnp.asarray(t, dtype=float) for t in pair)
    label = "hot utility has to leave colder" if hot else "cold utility has to leave warmer"
    require((t_in >= t_out) if hot else (t_in <= t_out), f"a {label} than it enters")
    return t_in, t_out


def stack(streams: list[HeatStream]) -> tuple[Array, Array, Array, Array]:
    """Stack a list of streams into ``(t_supply, t_target, cp, h)`` arrays of shape ``(n,)``.

    Args:
        streams: Hot and cold process streams.

    Returns:
        The arrays, in K, W/K, and W/m^2/K.
    """
    if not streams:
        raise ValueError("need at least one stream")
    t_supply = jnp.stack([jnp.asarray(s.t_supply, dtype=float) for s in streams])
    t_target = jnp.stack([jnp.asarray(s.t_target, dtype=float) for s in streams])
    cp = jnp.stack([jnp.asarray(s.cp, dtype=float) for s in streams])
    h = jnp.stack([jnp.asarray(s.h, dtype=float) for s in streams])
    return t_supply, t_target, cp, h
