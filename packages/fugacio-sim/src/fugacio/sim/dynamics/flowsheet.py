"""Assemble dynamic units and control loops into one differentiable flowsheet ODE.

`DynamicFlowsheet` is the dynamic counterpart of
`fugacio.sim.Flowsheet`: register time-varying feeds, connect dynamic units
port-to-port, and close control loops, then `DynamicFlowsheet.simulate` over
a time horizon. Internally the whole plant (every unit holdup *and* every
controller's integral/derivative state) is concatenated into a single state
pytree with one global right-hand side, which is handed to the differentiable
`fugacio.sim.dynamics.odeint`. The result is end-to-end differentiable: you
can take a gradient of any trajectory feature (a settling time proxy, an off-spec
integral, a peak temperature) with respect to controller gains, setpoints, feed
schedules, equipment parameters, or the initial state. Pass such values through
``theta``, or build the flowsheet inside the function that you differentiate.

There's no tear solver, because a holdup breaks a recycle. The outlets of a `LevelTank`,
for example, follow from its contents, so they're known before its inlets are. Units are
ordered so that such outlets are evaluated first, and the order in which you add units
doesn't matter. A loop in which every unit passes its inlets straight through (see
`DynamicUnit.feedthrough`) has nothing to break it, and is rejected.

Controlled measurements (level, temperature, pressure, composition) are functions of
unit state alone, so the controller outputs for the instant are computed first, then the
units are advanced with those manipulated variables, keeping the instantaneous
system explicit and cheap.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import Any, NamedTuple

import jax
import jax.numpy as jnp
from jax import Array

from fugacio.sim.control.pid import PID
from fugacio.sim.dynamics.integrate import odeint
from fugacio.sim.dynamics.units import DynamicUnit
from fugacio.sim.numerics import is_traced
from fugacio.sim.stream import Stream

ArrayLike = Array | float

#: A feed is either a fixed `Stream` or a callable ``(t, theta) -> Stream``.
FeedSpec = Stream | Callable[[Array, Any], Stream]
#: A measurement reference: ``(unit, key)``, ``(unit, key, index)`` for a vector
#: measurement, or a callable ``measurements -> scalar``.
MeasurementSpec = Any
#: A setpoint: a constant or a callable ``(t, theta) -> value``.
SetpointSpec = ArrayLike | Callable[[Array, Any], Array]


@dataclass
class _Unit:
    unit: DynamicUnit
    inputs: tuple[str, ...]


@dataclass
class _Loop:
    pid: PID
    measurement: MeasurementSpec
    setpoint: SetpointSpec
    actuator: tuple[str, str]
    u0: ArrayLike | None


@dataclass
class _Manip:
    unit: str
    mv: str
    fn: Callable[[Array, Any], Array]


class DynamicResult(NamedTuple):
    """Trajectory returned by `DynamicFlowsheet.simulate`.

    Attributes:
        ts: Output times (shape ``(T,)``).
        states: Per-unit state trajectory (a dict ``name -> state`` with a leading
            time axis on every leaf).
        measurements: Per-unit measurement trajectory (a dict ``name -> {key: ...}``).
        controls: Manipulated-variable trajectory (a dict ``"unit.mv" -> values``).
    """

    ts: Array
    states: dict[str, Any]
    measurements: dict[str, dict[str, Array]]
    controls: dict[str, Array]

    def measurement(self, unit: str, key: str) -> Array:
        """Trajectory of a named measurement for a unit."""
        return self.measurements[unit][key]


def _eval_feed(spec: FeedSpec, t: Array, theta: Any) -> Stream:
    feed = spec(t, theta) if callable(spec) else spec
    return replace(feed, n=jnp.asarray(feed.n))


def _eval_setpoint(spec: SetpointSpec, t: Array, theta: Any) -> Array:
    return jnp.asarray(spec(t, theta)) if callable(spec) else jnp.asarray(spec)


def _read_measurement(spec: MeasurementSpec, meas: dict[str, dict[str, Array]]) -> Array:
    if callable(spec):
        return jnp.asarray(spec(meas))
    unit, key, *rest = spec
    if key not in meas.get(unit, {}):
        known = [(name, k) for name, values in meas.items() for k in values]
        raise ValueError(f"no controller can read {(unit, key)!r}; available: {known}")
    value = meas[unit][key]
    if rest:
        index, count = int(rest[0]), value.shape[0] if value.ndim else 0
        if not -count <= index < count:
            raise ValueError(
                f"{(unit, key)!r} has {count} entries, so a controller can't read index {index}"
            )
        value = value[index]
    return value


def _scalar(value: Array, what: str) -> Array:
    """``value`` with no dimensions, or an error if it has more than one entry."""
    if value.size != 1:
        raise ValueError(f"{what} must be a single number, but it has shape {value.shape}")
    return jnp.reshape(value, ())


def _check_feeds(feeds: Mapping[str, FeedSpec], ts: Array, theta: Any) -> None:
    """Raise a `ValueError` for a concrete feed with a negative flow at an output time."""
    for name, spec in feeds.items():
        flows = jax.vmap(lambda t, spec=spec: _eval_feed(spec, t, theta).n)(ts)
        if not is_traced(flows) and bool(jnp.any(flows < 0.0)):
            when = float(ts[int(jnp.argmax(jnp.any(flows < 0.0, axis=1)))])
            raise ValueError(
                f"feed {name!r} has a negative flow at t = {when:.4g}; to withdraw material, use "
                "an outlet of a unit"
            )


@dataclass
class DynamicFlowsheet:
    """A declarative dynamic flowsheet: feeds, dynamic units, and control loops.

    Example::

        fs = DynamicFlowsheet()
        fs.feed("feed", feed_stream)                       # constant or (t, theta) -> Stream
        fs.add(tank, inputs=["feed"])                      # a LevelTank named "tank"
        fs.control(pid, measurement=("tank", "level"),     # level controller ...
                   setpoint=2.0, actuator=("tank", "flow"))# ... manipulating outlet flow
        result = fs.simulate(ts=jnp.linspace(0, 100, 201))
        level = result.measurement("tank", "level")

    Reference another unit's outlet as ``"unit.port"`` (port index) and a feed by its
    name. Units can be added in any order, and can form a recycle if at least one unit in
    the loop has outlets that don't depend on its inlets.
    """

    feeds: dict[str, FeedSpec] = field(default_factory=dict)
    units: dict[str, _Unit] = field(default_factory=dict)
    loops: list[_Loop] = field(default_factory=list)
    manips: list[_Manip] = field(default_factory=list)

    def feed(self, name: str, spec: FeedSpec) -> DynamicFlowsheet:
        """Register a feed stream (a fixed `Stream` or ``(t, theta) -> Stream``).

        Raises:
            ValueError: If the name is taken.
        """
        self._claim(name, "feed")
        self.feeds[name] = spec
        return self

    def add(self, unit: DynamicUnit, *, inputs: Sequence[str] = ()) -> DynamicFlowsheet:
        """Register a dynamic ``unit`` with its inlet sources (feeds or ``"unit.port"``).

        Raises:
            ValueError: If the name is taken or contains a period, or if ``inputs`` is a
                single string.
        """
        self._claim(unit.name, "unit")
        if "." in unit.name:
            raise ValueError(f"unit name {unit.name!r} can't contain a period")
        if isinstance(inputs, str):
            raise ValueError(f"inputs must be a list of sources, such as [{inputs!r}]")
        self.units[unit.name] = _Unit(unit=unit, inputs=tuple(inputs))
        return self

    def _claim(self, name: str, kind: str) -> None:
        if name in self.feeds or name in self.units:
            raise ValueError(f"duplicate {kind} name {name!r}")

    def control(
        self,
        pid: PID,
        *,
        measurement: MeasurementSpec,
        setpoint: SetpointSpec,
        actuator: tuple[str, str],
        u0: ArrayLike | None = None,
    ) -> DynamicFlowsheet:
        """Close a feedback loop: ``pid`` drives ``actuator`` to hold ``measurement``.

        Args:
            pid: The controller.
            measurement: ``(unit, key)`` or ``(unit, key, index)`` for one of the values
                that the unit's `DynamicUnit.measured` returns, or a function of the
                dictionary of all of them.
            setpoint: A constant or a function ``(t, theta) -> value``.
            actuator: ``(unit, name)`` of the manipulated variable.
            u0: Controller output to start from. It defaults to the controller's bias.

        Returns:
            The flowsheet. An unknown name raises an error when you simulate it.
        """
        self.loops.append(
            _Loop(pid=pid, measurement=measurement, setpoint=setpoint, actuator=actuator, u0=u0)
        )
        return self

    def manipulate(self, unit: str, mv: str, fn: Callable[[Array, Any], Array]) -> DynamicFlowsheet:
        """Drive a manipulated variable open-loop from a schedule ``fn(t, theta)``."""
        self.manips.append(_Manip(unit=unit, mv=mv, fn=fn))
        return self

    # ------------------------------------------------------------------ #
    # Structure
    # ------------------------------------------------------------------ #
    def _plan(self) -> tuple[list[str], list[str]]:
        """Check the wiring, and order the units for evaluation.

        Returns the units in order, and those whose outlets must be evaluated before their
        inlets are known.
        """
        needs = {name: self._upstream(name, u.inputs) for name, u in self.units.items()}
        self._check_sharing()
        self._check_actuators()
        order: list[str] = []
        early: list[str] = []
        waiting = list(self.units)
        while waiting:
            known = {*order, *early}
            ready = next((name for name in waiting if needs[name] <= known), None)
            if ready is not None:
                order.append(ready)
                waiting.remove(ready)
                continue
            missing = {source for name in waiting for source in needs[name] - known}
            source = next(
                (n for n in waiting if n in missing and not self.units[n].unit.feedthrough), None
            )
            if source is None:
                raise ValueError(
                    "every unit in the loop "
                    + " -> ".join(
                        self._loop(waiting[0], {name: needs[name] - known for name in waiting})
                    )
                    + " passes its inlets straight through, so its flows aren't defined; add a "
                    "unit with an independent outlet flow, such as a LevelTank"
                )
            early.append(source)
        return order, early

    def _upstream(self, name: str, inputs: tuple[str, ...]) -> set[str]:
        """The units that feed ``name``, after checking that every source exists."""
        found = set()
        for source in inputs:
            if source in self.feeds:
                continue
            unit, _, port = source.partition(".")
            if unit not in self.units or not (port == "" or port.isdecimal()):
                known = ", ".join([*self.feeds, *(f"{u}.0" for u in self.units)])
                raise ValueError(f"unit {name!r} has unknown source {source!r}; known: {known}")
            found.add(unit)
        return found

    def _check_sharing(self) -> None:
        """Check that no stream goes to two inlets, which would use its material twice."""
        used: dict[str, str] = {}
        for name, unit in self.units.items():
            for source in unit.inputs:
                key = source if source in self.feeds or "." in source else f"{source}.0"
                if key in used:
                    raise ValueError(
                        f"{source!r} feeds {used[key]!r} and {name!r}, which would use its "
                        "material twice; give each its own feed or outlet"
                    )
                used[key] = name

    @staticmethod
    def _loop(start: str, needs: dict[str, set[str]]) -> list[str]:
        """Units along one closed loop, each feeding the next."""
        path = [start]
        while True:
            source = min(needs[path[-1]])
            if source in path:
                return [source, *reversed(path[path.index(source) :])]
            path.append(source)

    def _check_actuators(self) -> None:
        """Check that every manipulated variable exists and has only one driver."""
        driven = [loop.actuator for loop in self.loops] + [(m.unit, m.mv) for m in self.manips]
        for unit, mv in driven:
            if unit not in self.units:
                raise ValueError(f"no unit {unit!r} to manipulate; units: {', '.join(self.units)}")
            self.units[unit].unit.check_controls({mv: None})
            if driven.count((unit, mv)) > 1:
                raise ValueError(f"{unit}.{mv} is driven more than once")

    # ------------------------------------------------------------------ #
    # State assembly
    # ------------------------------------------------------------------ #
    def initial_state(self, t0: ArrayLike = 0.0, theta: Any = None) -> dict[str, Any]:
        """Build the global initial state (unit holdups + controller states)."""
        state: dict[str, Any] = {name: u.unit.initial_state() for name, u in self.units.items()}
        meas = self._measure(state)
        for i, loop in enumerate(self.loops):
            pv0 = _scalar(_read_measurement(loop.measurement, meas), self._reads(loop))
            state[f"__ctrl_{i}"] = loop.pid.init_state(pv0, loop.u0)
        return state

    @staticmethod
    def _reads(loop: _Loop) -> str:
        """Name of what a controller reads, for an error message."""
        return (
            f"the measurement for the controller of {'.'.join(loop.actuator)}, which can have an "
            "index as in ('tank', 'frac', 0),"
        )

    def _measure(self, state: dict[str, Any]) -> dict[str, dict[str, Array]]:
        return {name: u.unit.measured(state[name]) for name, u in self.units.items()}

    def _resolve_source(
        self, src: str, feeds_now: dict[str, Stream], outlets: dict[str, tuple[Stream, ...]]
    ) -> Stream:
        if src in feeds_now:
            return feeds_now[src]
        unit_name, _, port = src.partition(".")
        ports = outlets[unit_name]
        index = int(port) if port else 0
        if index >= len(ports):
            raise ValueError(f"unit {unit_name!r} has {len(ports)} outlets, so there's no {src!r}")
        return ports[index]

    def _evaluate(
        self, t: Array, state: dict[str, Any], theta: Any
    ) -> tuple[dict[str, Any], dict[str, dict[str, Array]], dict[str, Array]]:
        """One instant: returns ``(dstate, measurements, control_outputs)``."""
        order, early = self._plan()
        meas = self._measure(state)
        controls_by_unit: dict[str, dict[str, Array]] = {name: {} for name in self.units}
        control_outputs: dict[str, Array] = {}
        ctrl_deriv: dict[str, Any] = {}
        for i, loop in enumerate(self.loops):
            pid_state = state[f"__ctrl_{i}"]
            pv = _scalar(_read_measurement(loop.measurement, meas), self._reads(loop))
            sp = _scalar(
                _eval_setpoint(loop.setpoint, t, theta),
                f"the setpoint of the controller of {'.'.join(loop.actuator)}",
            )
            u = loop.pid.output(pid_state, sp, pv)
            unit_name, mv = loop.actuator
            controls_by_unit[unit_name][mv] = u
            control_outputs[f"{unit_name}.{mv}"] = u
            ctrl_deriv[f"__ctrl_{i}"] = loop.pid.derivative(pid_state, sp, pv)
        for m in self.manips:
            val = _scalar(jnp.asarray(m.fn(t, theta)), f"the value of {m.unit}.{m.mv}")
            controls_by_unit[m.unit][m.mv] = val
            control_outputs[f"{m.unit}.{m.mv}"] = val

        feeds_now = {name: _eval_feed(spec, t, theta) for name, spec in self.feeds.items()}
        outlets: dict[str, tuple[Stream, ...]] = {}
        dstate: dict[str, Any] = {}
        for name in early:
            unit = self.units[name].unit
            outlets[name] = unit.evaluate(state[name], (), controls_by_unit[name], theta).outlets
        for name in order:
            unit_entry = self.units[name]
            inlets = tuple(
                self._resolve_source(src, feeds_now, outlets) for src in unit_entry.inputs
            )
            step = unit_entry.unit.evaluate(state[name], inlets, controls_by_unit[name], theta)
            outlets[name] = step.outlets
            dstate[name] = step.dstate
            meas[name] = step.measurements
        dstate.update(ctrl_deriv)
        return dstate, meas, control_outputs

    def rhs(self, t: Array, state: dict[str, Any], theta: Any = None) -> dict[str, Any]:
        """Global state derivative ``d(state)/dt`` (the function handed to the integrator)."""
        dstate, _, _ = self._evaluate(t, state, theta)
        return dstate

    def simulate(
        self,
        ts: Array,
        *,
        y0: dict[str, Any] | None = None,
        theta: Any = None,
        method: str = "rk4",
        substeps: int = 4,
    ) -> DynamicResult:
        """Integrate the flowsheet over the output grid ``ts`` and return a `DynamicResult`.

        Args:
            ts: Strictly increasing output times.
            y0: Optional global initial state (defaults to each unit's initial state,
                with each controller starting at its bias). The start is bumpless only
                if the plant begins at a steady state and at its setpoints.
            theta: Differentiable parameter pytree threaded to feeds, setpoints,
                manipulations and units.
            method: Integration method (see `fugacio.sim.dynamics.odeint`). Choose
                ``"tr_bdf2"`` for a plant with parts much faster than the output times.
            substeps: Inner steps per output interval.

        The returned trajectories of measurements and controller outputs are
        recomputed from the state trajectory, so they are differentiable in
        ``theta`` and ``y0`` as well. If an integration step fails, they're NaN from
        there on.

        Warns:
            StepSizeWarning: If an eager simulation stops at NaN, or if its steps are too
                long for an explicit method, which can then settle at a wrong state.

        Raises:
            ValueError: If there's no unit, a source, an actuator, or a measurement doesn't
                exist, an actuator has two drivers, a stream goes to two inlets, a recycle has
                no holdup to break it, a controller reads a vector, a feed is negative, or
                ``y0`` doesn't match the plant.
        """
        if not self.units:
            raise ValueError("the flowsheet has no units; add at least one with .add(...)")
        ts = jnp.asarray(ts, dtype=float)
        state0 = self.initial_state(ts[0], theta)
        if y0 is not None:
            if set(y0) != set(state0):
                raise ValueError(f"y0 must have the keys {sorted(state0)}, got {sorted(y0)}")
            state0 = y0
        _check_feeds(self.feeds, ts, theta)
        traj = odeint(self.rhs, state0, ts, theta, method=method, substeps=substeps)

        def snapshot(
            t: Array, state: dict[str, Any]
        ) -> tuple[dict[str, dict[str, Array]], dict[str, Array]]:
            _, meas, controls = self._evaluate(t, state, theta)
            return meas, controls

        meas_traj, controls_traj = jax.vmap(snapshot)(ts, traj)
        return DynamicResult(ts=ts, states=traj, measurements=meas_traj, controls=controls_traj)


__all__ = ["DynamicFlowsheet", "DynamicResult"]
