"""Dynamic unit operations: holdups carried as ODE states.

A steady-state unit (in `fugacio.sim.units`) maps inlet streams to outlet
streams instantaneously. A *dynamic* unit has memory (inventory of material and
energy), so its outlets depend on accumulated holdup, and its behavior is an
ODE. Every model here follows the same recipe, which keeps the differentiable
index at one and reuses the existing thermodynamics:

* the **state** is a conserved inventory (component mole holdups, and an energy
  state where temperature moves): these are exactly the quantities with a clean
  balance ``d(holdup)/dt = in - out + generation``;
* the **constitutive relations** (phase split, density, reaction rate, pressure)
  are evaluated *instantaneously* from the current holdup using the steady-state
  kernels in `fugacio.thermo`, so a dynamic flash reuses the package flash, a
  dynamic reactor reuses the reaction thermochemistry and rate laws, and so on.

Each unit exposes `DynamicUnit.initial_state` and
`DynamicUnit.evaluate`; the latter returns the state derivative, the outlet
streams, and a dictionary of measurements (level, temperature, pressure,
composition). Controllers can read only the ones that `DynamicUnit.measured` returns,
which follow from the state alone. Manipulated variables (valve openings, duties,
jacket temperatures, product draws) are supplied per call through a ``controls``
mapping, defaulting to each unit's configured value, or to 0 (closed) for a valve
opening. A unit lists the names it understands in `DynamicUnit.manipulated` and rejects
any other. The whole thing is `jax.numpy`, so a dynamic flowsheet assembled from these
units integrates and differentiates as one system.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, ClassVar, NamedTuple

import jax
import jax.numpy as jnp
from jax import Array

from fugacio.sim import unit_limits as limits
from fugacio.sim.numerics import clamp, only_if
from fugacio.sim.properties import (
    Model,
    _composition,
    _resolve,
    enthalpy_flow,
    resolve_package,
)
from fugacio.sim.stream import Stream
from fugacio.thermo import liquid_density
from fugacio.thermo.constants import R
from fugacio.thermo.ideal import cp_ig
from fugacio.thermo.reactions import Reaction, delta_h_rxn, reaction_arrays

ArrayLike = Array | float
Controls = Mapping[str, Array]


#: Weir constant of Francis' formula, ``Q = 1.84 L h^1.5`` (m^0.5/s).
_WEIR = 1.84

#: Shortest time (s) in which a pump can empty a holdup. An empty tank then passes on what
#: flows in. A pump that stopped at exactly zero holdup would leave an implicit method without a
#: solution, because the tank would neither keep the inflow nor pump it away.
_EMPTYING = 1e-3


class UnitStep(NamedTuple):
    """What a dynamic unit returns from `DynamicUnit.evaluate`.

    Attributes:
        dstate: Time derivative of the unit state (same pytree structure as state).
        outlets: Outlet streams, in the unit's documented order.
        measurements: Named scalar measurements (level, temperature, pressure,
            composition, ...) exposed to controllers and reporting.
    """

    dstate: Any
    outlets: tuple[Stream, ...]
    measurements: dict[str, Array]


def _warm_components(components: tuple[str, ...]) -> None:
    """Populate the cached component-constant table eagerly, at construction time.

    `fugacio.sim.properties._resolve` memoizes its (static) physical-constant
    arrays. If its first call happened *inside* a traced integration the cache would
    capture tracers and leak; warming it here (when the unit is built, outside any
    trace) guarantees the cached arrays are plain constants by the time the dynamic
    solver runs.
    """
    _resolve(components)


def _control(controls: Controls | None, key: str, default: ArrayLike) -> Array:
    """Read a manipulated variable from ``controls`` (or fall back to ``default``)."""
    if controls is not None and key in controls:
        return jnp.asarray(controls[key])
    return jnp.asarray(default)


def _sum_inlets(inlets: Sequence[Stream], components: tuple[str, ...]) -> Array:
    """Total component molar inflow (mol/s) over the inlet streams."""
    for s in inlets:
        if tuple(s.components) != tuple(components):
            raise ValueError(
                f"an inlet has components {tuple(s.components)}, but the unit has "
                f"{tuple(components)}; use Stream.reordered if only the order differs"
            )
    return sum((s.n for s in inlets), jnp.zeros((len(components),)))


def _initial(value: ArrayLike | None, components: tuple[str, ...], default: ArrayLike) -> Array:
    """An initial state vector with one entry per component."""
    size = len(components)
    if value is None:
        return jnp.broadcast_to(jnp.asarray(default, dtype=float), (size,))
    v = jnp.asarray(value, dtype=float)
    if v.shape != (size,):
        raise ValueError(f"the initial state must have shape ({size},), got shape {v.shape}")
    ok = limits.require(jnp.all(v >= 0.0), "an initial amount can't be negative")
    return only_if(ok, v, v)


def _sizes(unit: Any, positive: tuple[str, ...], not_negative: tuple[str, ...] = ()) -> None:
    """Raise a `ValueError` for a concrete size of ``unit`` that can't exist."""
    for field_name in (*positive, *not_negative):
        value = getattr(unit, field_name)
        if value is None:
            continue
        value = jnp.asarray(value, dtype=float)
        zero_too = field_name in not_negative
        limits.require(
            jnp.all(value >= 0.0) if zero_too else jnp.all(value > 0.0),
            f"{field_name} of unit {unit.name!r} "
            + ("can't be negative" if zero_too else "must be positive"),
        )


def _pumped(wanted: Array, holdup: Array) -> Array:
    """Flow that a pump draws, which can't empty the holdup faster than in ``_EMPTYING``."""
    return clamp(jnp.minimum(wanted, holdup / _EMPTYING), 0.0)


def _root(x: Array) -> Array:
    """``sqrt(max(x, 0))``, with a zero derivative where ``x`` isn't positive."""
    return jnp.where(x > 0.0, jnp.sqrt(jnp.where(x > 0.0, x, 1.0)), 0.0)


def _one_of(name: str, value: str, choices: tuple[str, ...]) -> None:
    if value not in choices:
        raise ValueError(f"{name} must be one of {choices}, got {value!r}")


class DynamicUnit(ABC):
    """Abstract base class for a dynamic unit operation.

    Attributes:
        name: The unit's name in a flowsheet.
        feedthrough: Whether the outlets depend on the inlets at the same instant. A
            unit whose outlets follow from its state and its manipulated variables alone
            sets this to ``False``, and can then close a recycle. Its `evaluate` must
            accept an empty tuple of inlets, and give the same outlets as with them.
    """

    name: str
    feedthrough: ClassVar[bool] = True

    @property
    def manipulated(self) -> tuple[str, ...]:
        """Names of the manipulated variables that ``controls`` can hold."""
        return ()

    def check_controls(self, controls: Mapping[str, Any] | None) -> None:
        """Raise a `ValueError` if ``controls`` holds a name that the unit doesn't know."""
        unknown = sorted(set(controls or ()) - set(self.manipulated))
        if unknown:
            valid = ", ".join(map(repr, self.manipulated)) or "none"
            raise ValueError(
                f"unit {self.name!r} has no manipulated variable {unknown[0]!r}; "
                f"valid names: {valid}"
            )

    @abstractmethod
    def initial_state(self) -> Any:
        """Return the initial state pytree for this unit."""

    @abstractmethod
    def evaluate(
        self,
        state: Any,
        inlets: tuple[Stream, ...],
        controls: Controls | None = None,
        theta: Any = None,
    ) -> UnitStep:
        """Return the state derivative, outlet streams and measurements at ``state``."""

    @abstractmethod
    def measured(self, state: Any) -> dict[str, Array]:
        """State-only measurements (level, T, P, composition) available to controllers.

        These depend on the unit state alone, not on the inlet streams, so a
        controller can read them before the units are advanced, which keeps the
        instantaneous control algebra explicit (see `DynamicFlowsheet`).
        """


# --------------------------------------------------------------------------- #
# Liquid surge / level tank (mass + composition dynamics)
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class LevelTank(DynamicUnit):
    """An isothermal, well-mixed liquid surge tank with level and composition dynamics.

    State is the per-component liquid holdup ``N`` (mol). The liquid leaves either
    at a commanded molar flow (``outlet="pump"``, manipulated variable ``"flow"``)
    or through a valve whose discharge follows a Torricelli law
    (``outlet="valve"``, manipulated variable ``"opening"`` in ``[0, 1]``); the
    outlet always carries the well-mixed holdup composition, at the tank's own ``t`` (K),
    whatever the temperature of the inlet. The liquid level is
    inferred from the holdup volume and the tank cross-sectional ``area`` using the
    real liquid density.

    An empty tank has no level, and only what flows in can leave it. With an explicit method,
    the integration step in which a pump runs it dry can overdraw it by up to that step's flow,
    which leaves a slightly negative state. The material balance still closes. The implicit
    methods don't overdraw it.

    A tank with a ``height`` (m) overflows above it, over a weir of ``weir_length`` (m), and
    then has a second outlet for the overflow. The head over the weir settles within
    seconds in a small tank, so keep the integration step short, or use an implicit
    method. Without a ``height``, the level can rise without limit.

    Manipulated variables: ``"flow"`` (mol/s, pump mode), which defaults to
    ``flow_setpoint``, or ``"opening"`` (0 to 1, valve mode), which defaults to 0, so a
    valve that nothing drives stays shut. Measurements: ``level`` (m), ``volume`` (m^3),
    ``holdup`` (mol), and ``outlet_flow`` and ``overflow`` (mol/s, reported only).
    """

    name: str
    components: tuple[str, ...]
    area: ArrayLike = 1.0
    t: ArrayLike = 298.15
    p: ArrayLike = 101325.0
    outlet: str = "pump"
    valve_cv: ArrayLike = 1.0
    flow_setpoint: ArrayLike = 0.0
    n0: Array | None = field(default=None)
    height: ArrayLike | None = None
    weir_length: ArrayLike = 1.0
    feedthrough: ClassVar[bool] = False

    def __post_init__(self) -> None:
        _one_of("outlet", self.outlet, ("pump", "valve"))
        _sizes(self, ("area", "t", "p", "height", "weir_length"), ("valve_cv",))
        _warm_components(self.components)

    @property
    def manipulated(self) -> tuple[str, ...]:
        """``"flow"`` in pump mode, or ``"opening"`` in valve mode."""
        return ("flow",) if self.outlet == "pump" else ("opening",)

    def initial_state(self) -> Array:
        """Return ``n0``, or 1 mol of each component."""
        return _initial(self.n0, self.components, 1.0)

    def _molar_volume(self, n: Array) -> Array:
        _, _, _, mw, _ = _resolve(self.components)
        z = _composition(n)
        rho_mass = liquid_density(list(self.components), jnp.asarray(self.t), z)
        molar_mass = jnp.sum(z * mw) * 1e-3
        return molar_mass / rho_mass

    def _volume(self, n: Array) -> Array:
        """Liquid volume (m^3). An empty tank starts to fill with what's added to it."""
        total = jnp.sum(n)
        pure = jax.vmap(self._molar_volume)(jnp.eye(n.shape[0]))
        return jnp.where(total > 0.0, total * self._molar_volume(n), n @ pure)

    def measured(self, state: Array) -> dict[str, Array]:
        """Return the measurements that controllers can read."""
        n = clamp(state, 0.0)
        total = jnp.sum(n)
        volume = self._volume(n)
        return {"level": volume / jnp.asarray(self.area), "volume": volume, "holdup": total}

    def evaluate(
        self,
        state: Array,
        inlets: tuple[Stream, ...],
        controls: Controls | None = None,
        theta: Any = None,
    ) -> UnitStep:
        """Return the state derivative, outlet streams, and all measurements."""
        self.check_controls(controls)
        n = clamp(state, 0.0)
        total = jnp.sum(n)
        v_molar = self._molar_volume(n)
        volume = self._volume(n)
        level = volume / jnp.asarray(self.area)

        if self.outlet == "pump":
            f_out = _pumped(_control(controls, "flow", self.flow_setpoint), total)
        else:
            opening = clamp(_control(controls, "opening", 0.0), 0.0, 1.0)
            f_out = jnp.asarray(self.valve_cv) * opening * _root(level) / v_molar
        f_out = jnp.where(total > 0.0, clamp(f_out, 0.0), 0.0)

        flows = [f_out * _composition(n)]
        if self.height is not None:
            # Francis' formula for a sharp-crested weir, in SI units.
            head = level - jnp.asarray(self.height)
            spill = _WEIR * jnp.asarray(self.weir_length) * clamp(head, 0.0) * _root(head)
            flows.append(spill / v_molar * _composition(n))
        dn = _sum_inlets(inlets, self.components) - sum(flows)
        t, p = jnp.asarray(self.t), jnp.asarray(self.p)
        outlets = tuple(Stream(f, t, p, self.components, jnp.zeros_like(f)) for f in flows)
        meas = {
            "level": level,
            "volume": volume,
            "holdup": total,
            "outlet_flow": f_out,
        }
        if self.height is not None:
            meas["overflow"] = jnp.sum(flows[1])
        return UnitStep(dstate=dn, outlets=outlets, measurements=meas)


# --------------------------------------------------------------------------- #
# Constant-holdup blending tank (composition dynamics)
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class MixingTank(DynamicUnit):
    """A constant-holdup, perfectly mixed blending tank (composition first-order lag).

    With a fixed molar holdup ``holdup`` and equal in/out flow, the outlet
    composition relaxes toward the (instantaneous) inlet composition with a time
    constant equal to the residence time ``holdup / inlet_flow``. State is the
    mole-fraction vector ``x``. The tank is isothermal at ``t``, whatever its inlets'
    temperatures.

    Measurements: ``frac`` (the mole-fraction vector), and ``residence_time`` and
    ``inlet_flow`` (both reported only). To control one component's fraction, use
    ``measurement=("tank", "frac", i)``.
    """

    name: str
    components: tuple[str, ...]
    holdup: ArrayLike = 1.0
    t: ArrayLike = 298.15
    p: ArrayLike = 101325.0
    x0: Array | None = field(default=None)

    def __post_init__(self) -> None:
        _sizes(self, ("holdup", "t", "p"))

    def initial_state(self) -> Array:
        """Return ``x0``, or equal mole fractions."""
        x = _initial(self.x0, self.components, 1.0 / len(self.components))
        ok = limits.require(
            jnp.abs(jnp.sum(x) - 1.0) <= 1e-6,
            f"x0 of unit {self.name!r} must be mole fractions that sum to one",
        )
        return only_if(ok, x, x)

    def measured(self, state: Array) -> dict[str, Array]:
        """Return the measurements that controllers can read."""
        return {"frac": state}

    def evaluate(
        self,
        state: Array,
        inlets: tuple[Stream, ...],
        controls: Controls | None = None,
        theta: Any = None,
    ) -> UnitStep:
        """Return the state derivative, outlet streams, and all measurements."""
        self.check_controls(controls)
        x = state
        inflow = _sum_inlets(inlets, self.components)
        f_in = jnp.sum(inflow)
        dx = (inflow - f_in * x) / jnp.asarray(self.holdup)
        outlet = Stream(
            n=f_in * x, t=jnp.asarray(self.t), p=jnp.asarray(self.p), components=self.components
        )
        meas = {
            "residence_time": jnp.asarray(self.holdup) / f_in,
            "inlet_flow": f_in,
            "frac": x,
        }
        return UnitStep(dstate=dx, outlets=(outlet,), measurements=meas)


# --------------------------------------------------------------------------- #
# Stirred thermal mass (temperature dynamics)
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class ThermalMass(DynamicUnit):
    """A heated/cooled, well-mixed stirred tank: lumped temperature dynamics.

    A fixed molar ``holdup`` is heated by a duty ``Q`` (manipulated variable ``"duty"``,
    W), exchanges enthalpy with the inlet flow, and loses heat to ambient through ``ua``
    (W/K). State is the bulk temperature ``T``; the outlet carries the inlet flows at
    ``T``.

    Enthalpies come from ``model``, a property package (Peng-Robinson by default). The
    contents stay in one ``phase``, ``"liquid"`` or ``"vapor"``, so the tank never boils
    or condenses, whatever its temperature. An inlet can be in any phase. The contents
    have the composition of the total inflow, or equal mole fractions when nothing flows.

    Manipulated variable: ``"duty"`` (W). Measurements: ``temperature`` and ``duty``
    (reported only).
    """

    name: str
    components: tuple[str, ...]
    holdup: ArrayLike = 100.0
    ua: ArrayLike = 0.0
    t_ambient: ArrayLike = 298.15
    p: ArrayLike = 101325.0
    duty_setpoint: ArrayLike = 0.0
    t0: ArrayLike = 298.15
    model: Model = None
    phase: str = "liquid"

    def __post_init__(self) -> None:
        _one_of("phase", self.phase, ("liquid", "vapor"))
        _sizes(self, ("holdup", "p", "t0", "t_ambient"), ("ua",))
        _warm_components(self.components)

    @property
    def manipulated(self) -> tuple[str, ...]:
        """``"duty"``."""
        return ("duty",)

    def initial_state(self) -> Array:
        """Return ``t0``."""
        return jnp.asarray(self.t0, dtype=float)

    def measured(self, state: Array) -> dict[str, Array]:
        """Return the measurements that controllers can read."""
        return {"temperature": state}

    def evaluate(
        self,
        state: Array,
        inlets: tuple[Stream, ...],
        controls: Controls | None = None,
        theta: Any = None,
    ) -> UnitStep:
        """Return the state derivative, outlet streams, and all measurements."""
        self.check_controls(controls)
        temp, p = state, jnp.asarray(self.p, dtype=float)
        pkg = resolve_package(self.components, self.model)
        inflow = _sum_inlets(inlets, self.components)
        z = _composition(inflow)
        h, cp = jax.jvp(
            lambda t: pkg.enthalpy(t, p, z, phase=self.phase), (temp,), (jnp.ones_like(temp),)
        )
        h_in = sum((enthalpy_flow(s, model=pkg) for s in inlets), jnp.asarray(0.0))
        q = _control(controls, "duty", self.duty_setpoint)
        loss = jnp.asarray(self.ua) * (temp - jnp.asarray(self.t_ambient))
        dt = (h_in - jnp.sum(inflow) * h + q - loss) / (jnp.asarray(self.holdup) * cp)
        outlet = Stream(
            n=inflow,
            t=temp,
            p=p,
            components=self.components,
            vapor_n=inflow if self.phase == "vapor" else jnp.zeros_like(inflow),
        )
        return UnitStep(dstate=dt, outlets=(outlet,), measurements={"temperature": temp, "duty": q})


# --------------------------------------------------------------------------- #
# Continuous stirred-tank reactor (composition + temperature dynamics)
# --------------------------------------------------------------------------- #
class CSTRState(NamedTuple):
    """Dynamic CSTR state: concentrations (mol/m^3) and temperature (K)."""

    c: Array
    t: Array


@dataclass(frozen=True)
class DynamicCSTR(DynamicUnit):
    """A non-isothermal, constant-volume liquid CSTR: the canonical control plant.

    Works in concentration space: state is the vector of species concentrations
    ``C`` (mol/m^3) and the reactor temperature ``T``. The reactor has volume
    ``volume`` and a constant volumetric throughput ``q``, so the residence time is
    ``volume / q``. The energy balance carries the heat of reaction (from
    `fugacio.thermo.delta_h_rxn`) and a jacket term ``UA (T_jacket - T)`` with
    a constant volumetric heat capacity ``rho_cp`` (J/m^3/K). Exothermic operation
    reproduces the classic ignition/extinction and limit-cycle behavior, which is
    why this is *the* reactor-control benchmark.

    Several inlets enter at their mixed temperature, which is their mean weighted by
    molar flow times ideal-gas heat capacity.

    Manipulated variables: ``"jacket_t"`` (K) and ``"q"`` (m^3/s). Measurements:
    ``temperature``, ``concentration``, and ``heat_release`` (reported only).
    """

    name: str
    components: tuple[str, ...]
    reactions: Reaction | Sequence[Reaction]
    rate_laws: Any
    volume: ArrayLike = 1.0
    q: ArrayLike = 1.0
    rho_cp: ArrayLike = 4.0e6
    ua: ArrayLike = 0.0
    jacket_t: ArrayLike = 298.15
    p: ArrayLike = 101325.0
    c0: Array | None = field(default=None)
    t0: ArrayLike = 298.15
    feedthrough: ClassVar[bool] = False

    def __post_init__(self) -> None:
        _sizes(self, ("volume", "rho_cp", "t0", "jacket_t", "p"), ("q", "ua"))

    @property
    def manipulated(self) -> tuple[str, ...]:
        """``"jacket_t"`` and ``"q"``."""
        return ("jacket_t", "q")

    def _reactions(self) -> list[Reaction]:
        rxns = self.reactions
        return [rxns] if isinstance(rxns, Reaction) else list(rxns)

    def _nu(self) -> Array:
        return jnp.stack([jnp.asarray(r.nu) for r in self._reactions()])

    def initial_state(self) -> CSTRState:
        """Return ``c0`` (or an empty mixture) and ``t0``."""
        c0 = _initial(self.c0, self.components, 0.0)
        return CSTRState(c=c0, t=jnp.asarray(self.t0, dtype=float))

    def measured(self, state: CSTRState) -> dict[str, Array]:
        """Return the measurements that controllers can read."""
        return {"temperature": state.t, "concentration": state.c}

    def evaluate(
        self,
        state: CSTRState,
        inlets: tuple[Stream, ...],
        controls: Controls | None = None,
        theta: Any = None,
    ) -> UnitStep:
        """Return the state derivative, outlet streams, and all measurements."""
        self.check_controls(controls)
        nu = self._nu()
        laws = (
            list(self.rate_laws) if isinstance(self.rate_laws, (list, tuple)) else [self.rate_laws]
        )
        hf, _gf, coeffs = reaction_arrays(list(self.components))
        q = _control(controls, "q", self.q)
        jacket_t = _control(controls, "jacket_t", self.jacket_t)
        v = jnp.asarray(self.volume)

        inflow = _sum_inlets(inlets, self.components)
        # Mix the inlets relative to the reactor's temperature, which a missing or empty
        # inlet then leaves unchanged.
        cp = cp_ig(state.t, *coeffs)
        flow = jnp.sum(inflow * cp)
        excess = sum((jnp.sum(s.n * cp) * (s.t - state.t) for s in inlets), jnp.asarray(0.0))
        rise = excess / jnp.where(flow > 0.0, flow, 1.0)

        # A rate law has no slope at a concentration of exactly zero, so leave a trace.
        conc = clamp(state.c, 0.0) + 1e-30
        rates = jnp.stack([law.rate(state.t, conc) for law in laws])
        gen = rates @ nu
        dc = (inflow - q * state.c) / v + gen

        dh = jnp.stack([delta_h_rxn(nu[j], state.t, hf, *coeffs) for j in range(nu.shape[0])])
        heat_release = -v * jnp.sum(rates * dh)
        jacket = jnp.asarray(self.ua) * (jacket_t - state.t)
        c_th = jnp.asarray(self.rho_cp) * v
        dtemp = (q / v) * rise + (heat_release + jacket) / c_th

        out = state.c * q
        outlet = Stream(
            n=out,
            t=state.t,
            p=jnp.asarray(self.p),
            components=self.components,
            vapor_n=jnp.zeros_like(out),
        )
        meas = {
            "temperature": state.t,
            "concentration": state.c,
            "heat_release": heat_release,
        }
        return UnitStep(dstate=CSTRState(c=dc, t=dtemp), outlets=(outlet,), measurements=meas)


# --------------------------------------------------------------------------- #
# Gas receiver / surge drum (pressure dynamics)
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class GasReceiver(DynamicUnit):
    """An isothermal gas surge drum: pressure builds and decays with the inventory.

    State is the component mole holdup ``N`` of gas in a fixed ``volume``; the
    pressure follows the ideal-gas law ``P = (sum N) R T / V``. Gas leaves either
    at a commanded flow (``outlet="flow"``, manipulated variable ``"flow"``) or
    through a valve to a downstream pressure ``p_down`` (``outlet="valve"``,
    manipulated variable ``"opening"``), giving the textbook pressure-control plant.

    Manipulated variables: ``"flow"`` (mol/s) or ``"opening"`` (0 to 1, closed by
    default). Measurements: ``pressure``, ``holdup``, and ``outlet_flow`` (reported only).
    """

    name: str
    components: tuple[str, ...]
    volume: ArrayLike = 1.0
    t: ArrayLike = 298.15
    outlet: str = "valve"
    valve_cv: ArrayLike = 1.0e-3
    p_down: ArrayLike = 101325.0
    flow_setpoint: ArrayLike = 0.0
    n0: Array | None = field(default=None)
    feedthrough: ClassVar[bool] = False

    def __post_init__(self) -> None:
        _one_of("outlet", self.outlet, ("valve", "flow"))
        _sizes(self, ("volume", "t"), ("valve_cv", "p_down"))

    @property
    def manipulated(self) -> tuple[str, ...]:
        """``"flow"`` in flow mode, or ``"opening"`` in valve mode."""
        return ("flow",) if self.outlet == "flow" else ("opening",)

    def initial_state(self) -> Array:
        """Return ``n0``, or an equimolar gas at 101,325 Pa."""
        n_total = 101325.0 * jnp.asarray(self.volume) / (R * jnp.asarray(self.t))
        return _initial(self.n0, self.components, n_total / len(self.components))

    def measured(self, state: Array) -> dict[str, Array]:
        """Return the measurements that controllers can read."""
        total = jnp.sum(clamp(state, 0.0))
        return {
            "pressure": total * R * jnp.asarray(self.t) / jnp.asarray(self.volume),
            "holdup": total,
        }

    def evaluate(
        self,
        state: Array,
        inlets: tuple[Stream, ...],
        controls: Controls | None = None,
        theta: Any = None,
    ) -> UnitStep:
        """Return the state derivative, outlet streams, and all measurements."""
        self.check_controls(controls)
        n = clamp(state, 0.0)
        total = jnp.sum(n)
        pressure = total * R * jnp.asarray(self.t) / jnp.asarray(self.volume)

        if self.outlet == "flow":
            f_out = _pumped(_control(controls, "flow", self.flow_setpoint), total)
        else:
            opening = clamp(_control(controls, "opening", 0.0), 0.0, 1.0)
            f_out = jnp.asarray(self.valve_cv) * opening * _root(pressure - self.p_down)
        f_out = jnp.where(total > 0.0, clamp(f_out, 0.0), 0.0)

        out = f_out * _composition(n)
        dn = _sum_inlets(inlets, self.components) - out
        outlet = Stream(
            n=out,
            t=jnp.asarray(self.t),
            p=pressure,
            components=self.components,
            vapor_n=out,
        )
        meas = {"pressure": pressure, "holdup": total, "outlet_flow": f_out}
        return UnitStep(dstate=dn, outlets=(outlet,), measurements=meas)


# --------------------------------------------------------------------------- #
# Dynamic flash drum (separation dynamics)
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class DynamicFlash(DynamicUnit):
    """An isothermal-isobaric flash drum with liquid holdup and equilibrium vapor.

    State is the per-component liquid holdup ``M`` (mol). The vapor drawn off is in
    instantaneous phase equilibrium with the well-mixed holdup (its composition is
    the equilibrium vapor of the package's PT flash on the holdup at ``(T, P)``, or the
    first vapor that it would release if it's below its bubble point)
    and leaves at a commanded rate; the liquid product leaves at the holdup
    composition. Nothing leaves an empty drum. This captures the composition response of
    a separator to feed and draw disturbances while reusing the rigorous equilibrium.
    ``model`` is the property package (Peng-Robinson by default); a failed flash makes the
    vapor composition NaN.

    The outlets are the vapor and then the liquid.

    Manipulated variables: ``"vapor_draw"`` (mol/s), ``"liquid_draw"`` (mol/s).
    Measurements: ``holdup``, ``x`` (liquid composition), and ``y`` (vapor composition,
    reported only).
    """

    name: str
    components: tuple[str, ...]
    t: ArrayLike = 298.15
    p: ArrayLike = 101325.0
    model: Model = None
    vapor_draw: ArrayLike = 0.0
    liquid_draw: ArrayLike = 0.0
    m0: Array | None = field(default=None)
    feedthrough: ClassVar[bool] = False

    def __post_init__(self) -> None:
        _sizes(self, ("t", "p"))
        _warm_components(self.components)

    @property
    def manipulated(self) -> tuple[str, ...]:
        """``"vapor_draw"`` and ``"liquid_draw"``."""
        return ("vapor_draw", "liquid_draw")

    def initial_state(self) -> Array:
        """Return ``m0``, or 1 mol of each component."""
        return _initial(self.m0, self.components, 1.0)

    def measured(self, state: Array) -> dict[str, Array]:
        """Return the measurements that controllers can read."""
        m = clamp(state, 0.0)
        return {"holdup": jnp.sum(m), "x": _composition(m)}

    def evaluate(
        self,
        state: Array,
        inlets: tuple[Stream, ...],
        controls: Controls | None = None,
        theta: Any = None,
    ) -> UnitStep:
        """Return the state derivative, outlet streams, and all measurements."""
        self.check_controls(controls)
        m = clamp(state, 0.0)
        total = jnp.sum(m)
        x = _composition(m)
        pkg = resolve_package(self.components, self.model)
        # Below the bubble point, this is the incipient vapor, so it's continuous where the
        # drum settles.
        y = pkg.flash_pt(jnp.asarray(self.t), jnp.asarray(self.p), x).y
        v_draw = clamp(_control(controls, "vapor_draw", self.vapor_draw), 0.0)
        l_draw = clamp(_control(controls, "liquid_draw", self.liquid_draw), 0.0)
        # Nothing leaves an empty drum, and both draws fall off together as it empties.
        drawn = v_draw + l_draw
        open_ = drawn > 0.0
        # With both shut, the share is that of a draw that just opens.
        shut = jnp.where(total > 0.0, 1.0, 0.0)
        share = jnp.where(open_, _pumped(drawn, total) / jnp.where(open_, drawn, 1.0), shut)
        v_draw, l_draw = share * v_draw, share * l_draw
        # A vapor that isn't drawn can't affect the balance, even if it doesn't exist.
        exists = jnp.all(jnp.isfinite(y))
        boiled = v_draw * jnp.where(exists | (v_draw > 0.0), y, 0.0)
        dm = _sum_inlets(inlets, self.components) - boiled - l_draw * x
        t, p = jnp.asarray(self.t), jnp.asarray(self.p)
        vapor = Stream(boiled, t, p, self.components, vapor_n=boiled)
        liquid = Stream(l_draw * x, t, p, self.components, vapor_n=jnp.zeros_like(x))
        meas = {"holdup": total, "x": x, "y": y}
        return UnitStep(dstate=dm, outlets=(vapor, liquid), measurements=meas)


__all__ = [
    "CSTRState",
    "DynamicCSTR",
    "DynamicFlash",
    "DynamicUnit",
    "GasReceiver",
    "LevelTank",
    "MixingTank",
    "ThermalMass",
    "UnitStep",
]
