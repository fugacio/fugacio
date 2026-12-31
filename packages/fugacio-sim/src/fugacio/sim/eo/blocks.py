"""Physical unit declarations for simultaneous process equations.

Built-in blocks call the same unit kernels as sequential execution. Their
connection equations include material, temperature, pressure, and resolved
vapor inventory. Custom blocks can supply explicit residual equations and
auxiliary variables through the Block protocol.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field, fields, replace
from typing import Any, ClassVar

import jax
import jax.numpy as jnp
from jax import Array

from fugacio.sim import units
from fugacio.sim.graph import stream_vector
from fugacio.sim.heat_exchanger import ZONES, HeatExchangerResult
from fugacio.sim.heat_exchanger import heat_exchanger as _heat_exchanger_unit
from fugacio.sim.properties import Model, resolve_package
from fugacio.sim.reactive import reactive_flash
from fugacio.sim.reactors import cstr, equilibrium_reactor, pfr, stoichiometric_reactor
from fugacio.sim.separations import decanter, three_phase_flash
from fugacio.sim.stream import Stream
from fugacio.thermo import PropertyPackage
from fugacio.thermo.reaction_system import ReactionSet

ArrayLike = Array | float

#: A unit specification that is either a literal value or a string key resolved
#: against the parameter mapping passed to the solver (so an operating condition
#: can be made a differentiable parameter, or the manipulated variable of a
#: design spec, simply by naming it).
Spec = float | Array | str


@dataclass(frozen=True)
class Scales:
    """Characteristic scales that nondimensionalize the EO residual system.

    Stream flows, temperatures, and pressures are divided by ``flow``,
    ``temperature``, and ``pressure`` so the Newton system is well conditioned.

    Attributes:
        flow: Characteristic molar flow (mol/s).
        temperature: Characteristic temperature (K).
        pressure: Characteristic pressure (Pa).
    """

    flow: float = 1.0
    temperature: float = 100.0
    pressure: float = 1.0e5


@dataclass(frozen=True)
class Context:
    """Static (non-differentiated) data shared by every block during a solve.

    Attributes:
        components: The flowsheet's component names (shared by all streams).
        scales: Residual / variable scales (see `Scales`).
        model: Property package used for every equilibrium / property call;
            ``None`` selects Peng-Robinson over ``components``.
    """

    components: tuple[str, ...]
    scales: Scales = field(default_factory=Scales)
    model: Model = None

    @property
    def n_components(self) -> int:
        """Number of components (the per-stream material-balance count)."""
        return len(self.components)

    @property
    def package(self) -> PropertyPackage:
        """The resolved property package every block evaluates properties with."""
        return resolve_package(self.components, self.model)


def resolve(spec: Spec, params: Mapping[str, Any]) -> Array:
    """Resolve a `Spec` to a JAX array.

    A string is looked up in ``params`` (so the value can be a differentiable
    parameter or a design-spec unknown); anything else is treated as a literal.

    Args:
        spec: A literal value or a key into ``params``.
        params: The parameter mapping passed to the solver.

    Returns:
        The resolved value as a float array.

    Raises:
        ValueError: if ``spec`` is a string with no entry in ``params``.
    """
    if isinstance(spec, str):
        if spec not in params:
            given = sorted(name for name in params if not name.startswith("@"))
            raise ValueError(
                f"no value for parameter {spec!r}; the solve was given {given or 'none'}"
            )
        return jnp.asarray(params[spec], dtype=float)
    return jnp.asarray(spec, dtype=float)


def _given(params: Mapping[str, Any], **specs: Spec | None) -> dict[str, Any]:
    """The resolved specifications that were given; the unit supplies its own defaults."""
    return {name: resolve(spec, params) for name, spec in specs.items() if spec is not None}


@dataclass(frozen=True)
class Block:
    """Base class for an equation-oriented unit block.

    A block names its inlet and outlet streams (by the keys used in the
    flowsheet) and supplies the equations relating them. Outlet streams are
    unknowns of the global EO system; each block "defines" its outlet streams by
    contributing exactly enough residual equations.

    The built-in blocks take the same names and defaults as the sequential units, apart
    from ``check``, ``tol``, and the other settings of a unit's own solver.

    Attributes:
        inlets: Inlet stream names, or one name (each a feed or another block's outlet).
        outlets: Outlet stream names defined by this block, or one name.
    """

    #: Names of the ports, for blocks that have a fixed number of them.
    inlet_ports: ClassVar[tuple[str, ...] | None] = None
    outlet_ports: ClassVar[tuple[str, ...] | None] = None

    inlets: tuple[str, ...]
    outlets: tuple[str, ...]

    def __post_init__(self) -> None:
        """Accept one name for one port, and check the ports and specifications."""
        for side, ports in (("inlets", self.inlet_ports), ("outlets", self.outlet_ports)):
            names = getattr(self, side)
            names = (names,) if isinstance(names, str) else tuple(names)
            object.__setattr__(self, side, names)
            if ports is not None and len(names) != len(ports):
                raise ValueError(
                    f"{type(self).__name__} {side} must be ({', '.join(ports)}), got {names}"
                )
        for name, value in self._specifications().items():
            if callable(value):
                raise TypeError(
                    f"{type(self).__name__} {name} must be a number or the name of a parameter, "
                    "such as 'T'; an equation-oriented block doesn't take a function"
                )

    def _specifications(self) -> dict[str, Any]:
        """The value of every field annotated as a `Spec`."""
        return {
            spec.name: getattr(self, spec.name)
            for spec in fields(self)
            if spec.type in ("Spec", "Spec | None", Spec, Spec | None)
        }

    def residual_dependencies(self, ctx: Context) -> tuple[tuple[str, ...], tuple[str, ...]] | None:
        """Declare stream and auxiliary dependencies, or return None for all unknowns.

        This is a structural contract for every equation and operating point,
        not an observation of zeros at one state. Built-in blocks depend on
        their ports and owned auxiliaries. Custom classes, including subclasses
        of built-ins, default to all unknowns unless they override this method.
        Freed operating parameters are always included by the assembler.
        """
        if type(self).__module__ == __name__:
            return self.inlets + self.outlets, tuple(self.aux_scales(ctx))
        return None

    def name_literals(self, prefix: str) -> tuple[Block, dict[str, Any]]:
        """Replace literal specifications with parameter names, and return their values.

        The solver keys its compiled equations on the renamed block, so a new
        literal value doesn't compile again, and a literal that's being
        differentiated reaches the implicit derivative. It covers every field
        annotated as a `Spec`; override it if specifications hide elsewhere.
        """
        given = self._specifications()
        values = {k: v for k, v in given.items() if v is not None and not isinstance(v, str)}
        names: dict[str, Any] = {name: prefix + name for name in values}
        return replace(self, **names), {names[name]: value for name, value in values.items()}

    def aux_scales(self, ctx: Context) -> dict[str, float]:
        """Auxiliary unknowns introduced by the block, mapped to their scale.

        Built-in blocks keep their internal solves in the common physical
        kernels. A custom block can declare an additional variable here so the
        flowsheet allocates an unknown, then add its defining equation in
        `residuals` and include it in `n_residuals`.
        """
        return {}

    def n_residuals(self, ctx: Context) -> int:
        """Number of residual equations this block contributes."""
        return len(self.outlets) * (2 * ctx.n_components + 2)

    def aux_init(
        self, streams: Mapping[str, Stream], params: Mapping[str, Any], ctx: Context
    ) -> dict[str, Array]:
        """Initial values for the block's auxiliary unknowns (unscaled)."""
        return {}

    def forward(
        self, streams: Mapping[str, Stream], params: Mapping[str, Any], ctx: Context
    ) -> dict[str, Stream]:
        """Evaluate the unit explicitly, returning its outlet streams.

        Reuses the sequential-modular unit operation, so it is the reference the
        EO residuals are built to reproduce. Used to seed the EO solve.
        """
        raise NotImplementedError

    def residuals(
        self,
        streams: Mapping[str, Stream],
        aux: Mapping[str, Array],
        params: Mapping[str, Any],
        ctx: Context,
    ) -> Array:
        """Compare shared stream coordinates against the physical unit kernel.

        Custom residual units can override this and ``n_residuals``. Built-in
        units have one implementation of their physics, shared with ordinary
        Python functions and saved process cases.
        """
        predicted = self.forward(streams, params, ctx)
        c, sc = ctx.n_components, ctx.scales
        scales = jnp.asarray([*[sc.flow] * c, sc.temperature, sc.pressure, *[sc.flow] * c])
        return jnp.concatenate(
            [
                (stream_vector(streams[name]) - stream_vector(predicted[name])) / scales
                for name in self.outlets
            ]
        )

    def feasible(
        self,
        streams: Mapping[str, Stream],
        aux: Mapping[str, Array],
        params: Mapping[str, Any],
        ctx: Context,
    ) -> Array:
        """Whether a solved block state is physically realizable (checked after solving).

        The equations can have solutions no equipment achieves (a heat
        exchanger with a temperature cross). A block that can tell overrides
        this; the flowsheet reports an infeasible solution as not converged.
        """
        return jnp.asarray(True)


@dataclass(frozen=True)
class Mixer(Block):
    """Adiabatic (or isothermal) mixer: combine inlet streams into one outlet.

    Flows add component-by-component. With ``t`` unset the outlet temperature is
    set by an *adiabatic* energy balance (total enthalpy in equals total enthalpy
    out); set ``t`` to fix the outlet temperature. The outlet pressure defaults to
    the lowest inlet pressure, or is fixed by ``p``.

    Attributes:
        t: Optional outlet temperature spec (literal or parameter key); ``None``
            selects the adiabatic energy balance.
        p: Optional outlet pressure spec; ``None`` uses the minimum inlet pressure.
    """

    outlet_ports = ("outlet",)

    t: Spec | None = None
    p: Spec | None = None

    def forward(
        self, streams: Mapping[str, Stream], params: Mapping[str, Any], ctx: Context
    ) -> dict[str, Stream]:
        """Evaluate via `fugacio.sim.units.mix`."""
        ins = [streams[name] for name in self.inlets]
        out = units.mix(ins, **_given(params, t=self.t, p=self.p), model=ctx.model)
        return {self.outlets[0]: out}


@dataclass(frozen=True)
class Splitter(Block):
    """Flow splitter: one inlet to several outlets sharing composition and state.

    Attributes:
        fractions: Per-outlet split fractions (literal sequence/array or a
            parameter key), one per name in ``outlets``.
    """

    inlet_ports = ("feed",)

    fractions: Spec

    def forward(
        self, streams: Mapping[str, Stream], params: Mapping[str, Any], ctx: Context
    ) -> dict[str, Stream]:
        """Evaluate via `fugacio.sim.units.splitter`."""
        feed = streams[self.inlets[0]]
        outs = units.splitter(feed, resolve(self.fractions, params))
        return dict(zip(self.outlets, outs, strict=True))


@dataclass(frozen=True)
class Heater(Block):
    """Heater/cooler on a temperature, duty, or vapor-fraction specification.

    Provide exactly one of ``t_out``, ``duty``, and ``vapor_fraction``.

    Attributes:
        t_out: Outlet temperature spec (K).
        duty: Heat-duty spec (W), positive for heat added.
        vapor_fraction: Outlet molar vapor-fraction spec, between 0 and 1.
        dp: Pressure drop (Pa).
    """

    inlet_ports = ("feed",)
    outlet_ports = ("outlet",)

    t_out: Spec | None = None
    duty: Spec | None = None
    vapor_fraction: Spec | None = None
    dp: Spec = 0.0

    def __post_init__(self) -> None:
        """Validate that exactly one specification is given."""
        super().__post_init__()
        if sum(v is not None for v in (self.t_out, self.duty, self.vapor_fraction)) != 1:
            raise ValueError("Heater requires exactly one of t_out, duty, or vapor_fraction")

    def forward(
        self, streams: Mapping[str, Stream], params: Mapping[str, Any], ctx: Context
    ) -> dict[str, Stream]:
        """Evaluate via `fugacio.sim.units.heater`."""
        given = _given(
            params,
            t_out=self.t_out,
            duty=self.duty,
            vapor_fraction=self.vapor_fraction,
            dp=self.dp,
        )
        res = units.heater(streams[self.inlets[0]], **given, model=ctx.model)
        return {self.outlets[0]: res.outlet}


@dataclass(frozen=True)
class Valve(Block):
    """Isenthalpic (Joule-Thomson) pressure letdown to ``p_out``.

    Attributes:
        p_out: Outlet pressure spec (Pa).
    """

    inlet_ports = ("feed",)
    outlet_ports = ("outlet",)

    p_out: Spec

    def forward(
        self, streams: Mapping[str, Stream], params: Mapping[str, Any], ctx: Context
    ) -> dict[str, Stream]:
        """Evaluate via `fugacio.sim.units.valve`."""
        feed = streams[self.inlets[0]]
        out = units.valve(feed, resolve(self.p_out, params), model=ctx.model)
        return {self.outlets[0]: out}


@dataclass(frozen=True)
class Pump(Block):
    """Incompressible-liquid pump to ``p_out`` with an isentropic-equivalent efficiency.

    Attributes:
        p_out: Outlet pressure spec (Pa).
        efficiency: Pump efficiency in ``(0, 1]``; the lost work heats the outlet.
    """

    inlet_ports = ("feed",)
    outlet_ports = ("outlet",)

    p_out: Spec
    efficiency: Spec = 0.75

    def forward(
        self, streams: Mapping[str, Stream], params: Mapping[str, Any], ctx: Context
    ) -> dict[str, Stream]:
        """Evaluate via `fugacio.sim.units.pump`."""
        feed = streams[self.inlets[0]]
        res = units.pump(
            feed,
            resolve(self.p_out, params),
            efficiency=resolve(self.efficiency, params),
            model=ctx.model,
        )
        return {self.outlets[0]: res.outlet}


@dataclass(frozen=True)
class Compressor(Block):
    """Adiabatic compressor to ``p_out`` with an isentropic ``efficiency``.

    Attributes:
        p_out: Outlet pressure spec (Pa).
        efficiency: Isentropic efficiency in ``(0, 1]``.
    """

    inlet_ports = ("feed",)
    outlet_ports = ("outlet",)

    p_out: Spec
    efficiency: Spec = 0.75

    def forward(
        self, streams: Mapping[str, Stream], params: Mapping[str, Any], ctx: Context
    ) -> dict[str, Stream]:
        """Evaluate via `fugacio.sim.units.compressor`."""
        res = units.compressor(
            streams[self.inlets[0]],
            resolve(self.p_out, params),
            efficiency=resolve(self.efficiency, params),
            model=ctx.model,
        )
        return {self.outlets[0]: res.outlet}


@dataclass(frozen=True)
class Turbine(Block):
    """Adiabatic turbine (expander) to ``p_out`` with an isentropic ``efficiency``.

    Attributes:
        p_out: Outlet pressure spec (Pa).
        efficiency: Isentropic efficiency in ``(0, 1]``.
    """

    inlet_ports = ("feed",)
    outlet_ports = ("outlet",)

    p_out: Spec
    efficiency: Spec = 0.85

    def forward(
        self, streams: Mapping[str, Stream], params: Mapping[str, Any], ctx: Context
    ) -> dict[str, Stream]:
        """Evaluate via `fugacio.sim.units.turbine`."""
        res = units.turbine(
            streams[self.inlets[0]],
            resolve(self.p_out, params),
            efficiency=resolve(self.efficiency, params),
            model=ctx.model,
        )
        return {self.outlets[0]: res.outlet}


@dataclass(frozen=True)
class Flash(Block):
    """Isothermal-isobaric two-phase flash: one inlet to vapor and liquid outlets.

    ``outlets`` must be ``(vapor, liquid)``. The common flash kernel
    determines the phase split and the connection equations retain both
    products' resolved inventories, temperatures, and pressures.

    Attributes:
        t: Drum temperature spec (K).
        p: Drum pressure spec (Pa).
    """

    inlet_ports = ("feed",)
    outlet_ports = ("vapor", "liquid")

    t: Spec
    p: Spec

    def forward(
        self, streams: Mapping[str, Stream], params: Mapping[str, Any], ctx: Context
    ) -> dict[str, Stream]:
        """Evaluate via `fugacio.sim.units.flash_drum`."""
        feed = streams[self.inlets[0]]
        t, p = resolve(self.t, params), resolve(self.p, params)
        return dict(zip(self.outlets, units.flash_drum(feed, t, p, model=ctx.model), strict=True))


@dataclass(frozen=True)
class AdiabaticFlash(Block):
    """Two-phase drum at a set pressure and duty; its temperature follows.

    ``outlets`` must be ``(vapor, liquid)``.

    Attributes:
        p: Drum pressure spec (Pa).
        duty: Heat added (W); zero is adiabatic.
    """

    inlet_ports = ("feed",)
    outlet_ports = ("vapor", "liquid")

    p: Spec
    duty: Spec = 0.0

    def forward(
        self, streams: Mapping[str, Stream], params: Mapping[str, Any], ctx: Context
    ) -> dict[str, Stream]:
        """Evaluate via `fugacio.sim.units.adiabatic_flash`."""
        feed, p = streams[self.inlets[0]], resolve(self.p, params)
        res = units.adiabatic_flash(feed, p, duty=resolve(self.duty, params), model=ctx.model)
        return dict(zip(self.outlets, res.outlets, strict=True))


@dataclass(frozen=True)
class Decanter(Block):
    """Liquid-liquid settler.

    ``outlets`` must be ``(liquid_i, liquid_ii)``, richest in the first component first.

    Attributes:
        t: Decanter temperature spec (K); defaults to the feed's.
    """

    inlet_ports = ("feed",)
    outlet_ports = ("liquid_i", "liquid_ii")

    t: Spec | None = None

    def forward(
        self, streams: Mapping[str, Stream], params: Mapping[str, Any], ctx: Context
    ) -> dict[str, Stream]:
        """Evaluate via `fugacio.sim.separations.decanter`."""
        feed = streams[self.inlets[0]]
        liquids = decanter(feed, model=ctx.model, **_given(params, t=self.t))
        return dict(zip(self.outlets, liquids, strict=True))


@dataclass(frozen=True)
class ThreePhaseFlash(Block):
    """Vapor-liquid-liquid drum.

    ``outlets`` must be ``(vapor, liquid_i, liquid_ii)``.

    Attributes:
        t: Drum temperature spec (K).
        p: Drum pressure spec (Pa).
    """

    inlet_ports = ("feed",)
    outlet_ports = ("vapor", "liquid_i", "liquid_ii")

    t: Spec
    p: Spec

    def forward(
        self, streams: Mapping[str, Stream], params: Mapping[str, Any], ctx: Context
    ) -> dict[str, Stream]:
        """Evaluate via `fugacio.sim.separations.three_phase_flash`."""
        feed = streams[self.inlets[0]]
        t, p = resolve(self.t, params), resolve(self.p, params)
        phases = three_phase_flash(feed, t, p, model=ctx.model)
        return dict(zip(self.outlets, phases, strict=True))


@dataclass(frozen=True)
class ComponentSeparator(Block):
    """Idealized separator with a per-component recovery to the top product.

    ``outlets`` must be ``(top, bottom)``. ``split_to_top`` is a
    per-component fraction sent to the top; the remainder leaves in the bottom.

    Attributes:
        split_to_top: Per-component recovery to the top (sequence/array or key).
        top_t: Optional top-product temperature (defaults to the feed's).
        top_p: Optional top-product pressure (defaults to the feed's).
        bottom_t: Optional bottom-product temperature (defaults to the feed's).
        bottom_p: Optional bottom-product pressure (defaults to the feed's).
    """

    inlet_ports = ("feed",)
    outlet_ports = ("top", "bottom")

    split_to_top: Spec
    top_t: Spec | None = None
    top_p: Spec | None = None
    bottom_t: Spec | None = None
    bottom_p: Spec | None = None

    def forward(
        self, streams: Mapping[str, Stream], params: Mapping[str, Any], ctx: Context
    ) -> dict[str, Stream]:
        """Evaluate via `fugacio.sim.units.component_separator`."""
        top, bottom = units.component_separator(
            streams[self.inlets[0]],
            resolve(self.split_to_top, params),
            **_given(
                params,
                top_t=self.top_t,
                top_p=self.top_p,
                bottom_t=self.bottom_t,
                bottom_p=self.bottom_p,
            ),
        )
        return {self.outlets[0]: top, self.outlets[1]: bottom}


_EXCHANGER_SPECS = ("duty", "t_hot_out", "t_cold_out", "min_approach", "ua")


@dataclass(frozen=True)
class HeatExchanger(Block):
    """Two-sided exchanger: a hot and a cold stream coupled by one duty.

    ``inlets`` must be ``(hot_in, cold_in)`` and ``outlets`` ``(hot_out,
    cold_out)``. The same kernel as `fugacio.sim.heat_exchanger` determines duty
    and phase inventories from exactly one closing specification.

    Attributes:
        duty: Duty spec (W), or ``None``.
        t_hot_out: Hot outlet temperature spec (K), or ``None``.
        t_cold_out: Cold outlet temperature spec (K), or ``None``.
        min_approach: Smallest temperature approach spec (K), or ``None``.
        ua: Size spec ``UA`` (W/K), or ``None``.
        dp_hot: Hot-side pressure drop (Pa).
        dp_cold: Cold-side pressure drop (Pa).
        flow: ``"counter"`` or ``"parallel"``.
        zones: Number of equal-duty zones. Bubble and dew points divide them further.
    """

    inlet_ports = ("hot", "cold")
    outlet_ports = ("hot_out", "cold_out")

    duty: Spec | None = None
    t_hot_out: Spec | None = None
    t_cold_out: Spec | None = None
    min_approach: Spec | None = None
    ua: Spec | None = None
    dp_hot: Spec = 0.0
    dp_cold: Spec = 0.0
    flow: str = "counter"
    zones: int = ZONES

    def __post_init__(self) -> None:
        """Validate that exactly one closing specification is given."""
        super().__post_init__()
        if sum(getattr(self, name) is not None for name in _EXCHANGER_SPECS) != 1:
            raise ValueError(f"HeatExchanger requires exactly one of {', '.join(_EXCHANGER_SPECS)}")
        if self.flow not in ("counter", "parallel"):
            raise ValueError("flow must be 'counter' or 'parallel'")
        if self.zones < 1:
            raise ValueError("zones must be at least 1")

    def _spec_kwargs(self, params: Mapping[str, Any]) -> dict[str, Any]:
        for name in _EXCHANGER_SPECS:
            spec = getattr(self, name)
            if spec is not None:
                return {name: resolve(spec, params)}
        raise AssertionError("unreachable")  # pragma: no cover

    def _solve(
        self, streams: Mapping[str, Stream], params: Mapping[str, Any], ctx: Context
    ) -> HeatExchangerResult:
        """Retain the shared kernel's physical and specification acceptance report."""
        return _heat_exchanger_unit(
            streams[self.inlets[0]],
            streams[self.inlets[1]],
            dp_hot=resolve(self.dp_hot, params),
            dp_cold=resolve(self.dp_cold, params),
            flow=self.flow,
            zones=self.zones,
            model=ctx.model,
            check=False,
            **self._spec_kwargs(params),
        )

    def forward(
        self, streams: Mapping[str, Stream], params: Mapping[str, Any], ctx: Context
    ) -> dict[str, Stream]:
        """Evaluate via `fugacio.sim.heat_exchanger.heat_exchanger`."""
        res = self._solve(streams, params, ctx)
        return {self.outlets[0]: res.hot_out, self.outlets[1]: res.cold_out}

    def feasible(
        self,
        streams: Mapping[str, Stream],
        aux: Mapping[str, Array],
        params: Mapping[str, Any],
        ctx: Context,
    ) -> Array:
        """Reject a failed unit solve even if its best outlet state matches the graph."""
        return self._solve(streams, params, ctx).report.converged


@dataclass(frozen=True)
class _Reactor(Block):
    """What the reactors share: a reaction set, and an energy specification.

    ``reactions`` can name a parameter that holds a
    `fugacio.thermo.reaction_system.ReactionSet`, so its rate constants can be
    differentiated or estimated like any other setting.
    """

    inlet_ports: ClassVar[tuple[str, ...] | None] = ("feed",)
    outlet_ports: ClassVar[tuple[str, ...] | None] = ("outlet",)

    reactions: Any

    def __post_init__(self) -> None:
        """Validate the reactions and the energy specification."""
        super().__post_init__()
        if not isinstance(self.reactions, str | ReactionSet):
            options = {
                name: getattr(self, name)
                for name in ("rate_laws", "phase", "rate_basis")
                if getattr(self, name, None) is not None
            }
            system = ReactionSet.from_reactions(self.reactions, **options)
            object.__setattr__(self, "reactions", system)
            if "rate_laws" in options:
                object.__setattr__(self, "rate_laws", None)
        if getattr(self, "rate_laws", None) is not None:
            raise ValueError("a ReactionSet already supplies its rate laws")
        if getattr(self, "t_out", None) is not None and getattr(self, "duty", None) is not None:
            raise ValueError(f"{type(self).__name__} takes t_out or duty, not both")

    def name_literals(self, prefix: str) -> tuple[Block, dict[str, Any]]:
        """Name the reaction set too, so that new rate constants don't compile again."""
        block, values = super().name_literals(prefix)
        if not isinstance(self.reactions, str):
            values[prefix + "reactions"] = self.reactions
            changes: dict[str, Any] = {"reactions": prefix + "reactions"}
            block = replace(block, **changes)
        return block, values

    def _system(self, params: Mapping[str, Any]) -> ReactionSet:
        if not isinstance(self.reactions, str):
            system: ReactionSet = self.reactions
            return system
        if not isinstance(params.get(self.reactions), ReactionSet):
            raise ValueError(f"parameter {self.reactions!r} must hold a ReactionSet")
        found: ReactionSet = params[self.reactions]
        return found


@dataclass(frozen=True)
class StoichiometricReactor(_Reactor):
    """Reactor with a specified extent or conversion, and no rate or equilibrium.

    Attributes:
        reactions: One reaction, several, a `ReactionSet`, or the name of a parameter.
        extent: Extent spec of each reaction (mol/s).
        conversion: Instead of ``extent``, the fractional conversion of each reaction's
            ``key`` reactant.
        key: The key reactant of each reaction, by name or index. A single reaction's
            default is its limiting reactant.
        t_out: Outlet temperature spec (K); the default is the feed's.
        duty: Heat added (W) instead of ``t_out``; zero is adiabatic.
        dp: Pressure drop (Pa).
    """

    extent: Spec | None = None
    conversion: Spec | None = None
    key: Any = None
    t_out: Spec | None = None
    duty: Spec | None = None
    dp: Spec = 0.0

    def __post_init__(self) -> None:
        """Validate that the extent or the conversion is given."""
        super().__post_init__()
        if (self.extent is None) == (self.conversion is None):
            raise ValueError("StoichiometricReactor requires exactly one of extent or conversion")

    def forward(
        self, streams: Mapping[str, Stream], params: Mapping[str, Any], ctx: Context
    ) -> dict[str, Stream]:
        """Evaluate via `fugacio.sim.reactors.stoichiometric_reactor`."""
        result = stoichiometric_reactor(
            streams[self.inlets[0]],
            self._system(params),
            key=self.key,
            model=ctx.model,
            **_given(
                params,
                extent=self.extent,
                conversion=self.conversion,
                t_out=self.t_out,
                duty=self.duty,
                dp=self.dp,
            ),
        )
        return {self.outlets[0]: result.outlet}


@dataclass(frozen=True)
class EquilibriumReactor(_Reactor):
    """Reactor whose outlet is at chemical equilibrium in one phase.

    Attributes:
        reactions: One reaction, several, a `ReactionSet`, or the name of a parameter.
        t_out: Outlet temperature spec (K); the default is the feed's.
        duty: Heat added (W) instead of ``t_out``; zero is adiabatic.
        dp: Pressure drop (Pa).
        phase: Reacting phase, ``"vapor"`` or ``"liquid"``. A `ReactionSet` has its own.
    """

    t_out: Spec | None = None
    duty: Spec | None = None
    dp: Spec = 0.0
    phase: str = "vapor"

    def forward(
        self, streams: Mapping[str, Stream], params: Mapping[str, Any], ctx: Context
    ) -> dict[str, Stream]:
        """Evaluate via `fugacio.sim.reactors.equilibrium_reactor`."""
        given = _given(params, t_out=self.t_out, duty=self.duty, dp=self.dp)
        result = equilibrium_reactor(
            streams[self.inlets[0]], self._system(params), model=ctx.model, **given
        )
        return {self.outlets[0]: result.outlet}


@dataclass(frozen=True)
class CSTR(_Reactor):
    """Continuous stirred-tank reactor.

    Attributes:
        reactions: One reaction, several, a `ReactionSet`, or the name of a parameter.
        volume: Volume of the reacting phase (m^3).
        rate_laws: One rate law per reaction, unless ``reactions`` has them.
        t_out: Outlet temperature spec (K); the default is the feed's.
        duty: Heat added (W) instead of ``t_out``; zero is adiabatic.
        t_init: Temperature (K) where an energy balance starts; it selects one of
            several steady states.
        dp: Pressure drop (Pa).
        phase: Reacting phase, ``"vapor"`` or ``"liquid"``. A `ReactionSet` has its own.
        rate_basis: What the rate laws depend on. A `ReactionSet` has its own.
    """

    volume: Spec
    rate_laws: Any = None
    t_out: Spec | None = None
    duty: Spec | None = None
    t_init: Spec | None = None
    dp: Spec = 0.0
    phase: str = "vapor"
    rate_basis: str = "concentration"

    def forward(
        self, streams: Mapping[str, Stream], params: Mapping[str, Any], ctx: Context
    ) -> dict[str, Stream]:
        """Evaluate via `fugacio.sim.reactors.cstr`."""
        given = _given(params, t_out=self.t_out, duty=self.duty, t_init=self.t_init, dp=self.dp)
        volume = resolve(self.volume, params)
        result = cstr(
            streams[self.inlets[0]], self._system(params), volume, model=ctx.model, **given
        )
        return {self.outlets[0]: result.outlet}


@dataclass(frozen=True)
class PFR(_Reactor):
    """Plug-flow reactor, integrated along its volume inside the block.

    Attributes:
        reactions: One reaction, several, a `ReactionSet`, or the name of a parameter.
        volume: Volume of the reacting phase (m^3).
        rate_laws: One rate law per reaction, unless ``reactions`` has them.
        t_out: Temperature spec (K) of an isothermal reactor; the default is the feed's.
        duty: Heat added (W) evenly along the volume instead of ``t_out``; zero is
            adiabatic.
        dp: Pressure drop (Pa), even along the volume.
        phase: Reacting phase, ``"vapor"`` or ``"liquid"``. A `ReactionSet` has its own.
        rate_basis: What the rate laws depend on. A `ReactionSet` has its own.
        steps: Number of points in the profile, as in `fugacio.sim.reactors.pfr`.
    """

    volume: Spec
    rate_laws: Any = None
    t_out: Spec | None = None
    duty: Spec | None = None
    dp: Spec = 0.0
    phase: str = "vapor"
    rate_basis: str = "concentration"
    steps: int = 64

    def forward(
        self, streams: Mapping[str, Stream], params: Mapping[str, Any], ctx: Context
    ) -> dict[str, Stream]:
        """Evaluate via `fugacio.sim.reactors.pfr`."""
        given = _given(params, t_out=self.t_out, duty=self.duty, dp=self.dp)
        result = pfr(
            streams[self.inlets[0]],
            self._system(params),
            resolve(self.volume, params),
            steps=self.steps,
            model=ctx.model,
            **given,
        )
        return {self.outlets[0]: result.outlet}


@dataclass(frozen=True)
class ReactiveFlash(_Reactor):
    """Isothermal drum at chemical and vapor-liquid equilibrium.

    ``outlets`` must be ``(vapor, liquid)``.

    Attributes:
        reactions: One reaction, several, a `ReactionSet`, or the name of a parameter.
        t: Drum temperature spec (K).
        p: Drum pressure spec (Pa).
    """

    outlet_ports = ("vapor", "liquid")

    t: Spec
    p: Spec

    def forward(
        self, streams: Mapping[str, Stream], params: Mapping[str, Any], ctx: Context
    ) -> dict[str, Stream]:
        """Evaluate via `fugacio.sim.reactive.reactive_flash`."""
        feed, system = streams[self.inlets[0]], self._system(params)
        t, p = resolve(self.t, params), resolve(self.p, params)
        result = reactive_flash(feed, system, t, p, model=ctx.model)
        return dict(zip(self.outlets, result.outlets, strict=True))


_COLUMN_SPECS = (
    "reflux_ratio",
    "distillate_rate",
    "bottoms_rate",
    "boilup_ratio",
    "reflux_rate",
    "condenser_duty",
    "reboiler_duty",
)
_COLUMN_VALUES = ("p_top", "p_bottom", "reflux_temperature")


@dataclass(frozen=True)
class Column(Block):
    """Rigorous MESH column embedded as a procedural block.

    ``outlets`` must be ``(distillate, bottoms)``; every inlet is a column feed
    whose stage is given by ``feed_stages`` (aligned with ``inlets``). The
    block's equations state that the outlet streams equal the products of
    `fugacio.sim.distillation.rigorous_column` at the current inlets and
    parameters. The column is converged inside every residual evaluation and
    differentiated implicitly, so the global Newton system stays small (the
    products only) while the column itself keeps its own well-conditioned
    simultaneous-correction solve.

    Attributes:
        feed_stages: Feed stage (1 = top) of every inlet.
        n_stages: Number of equilibrium stages including condenser and reboiler.
        p: Column pressure spec (Pa), unless ``p_top`` and ``p_bottom`` give a profile.
        specs: Column specifications as ``(kind, value)`` pairs, where ``kind``
            is one of ``"reflux_ratio"``, ``"distillate_rate"``,
            ``"bottoms_rate"``, ``"boilup_ratio"``, ``"reflux_rate"``,
            ``"condenser_duty"``, ``"reboiler_duty"`` and ``value`` is a `Spec`.
            To reach a purity, free one of the values with a design specification.
        condenser: ``"total"``, ``"partial"``, or ``None``.
        reboiler: ``"kettle"`` or ``None``.
        efficiency: Murphree vapor efficiency.
        options: Extra keyword arguments forwarded to `rigorous_column`, such as
            ``stage_duties``. They're fixed numbers, and the block has no side draws.
        p_top: Pressure spec of the top stage (Pa).
        p_bottom: Pressure spec of the bottom stage (Pa).
        reflux_temperature: Temperature spec of a subcooled reflux (K).
    """

    outlet_ports = ("distillate", "bottoms")

    feed_stages: tuple[int, ...]
    n_stages: int
    p: Spec | None = None
    specs: tuple[tuple[str, Spec], ...] = ()
    condenser: str | None = "total"
    reboiler: str | None = "kettle"
    efficiency: Spec = 1.0
    options: Mapping[str, Any] = field(default_factory=dict)
    p_top: Spec | None = None
    p_bottom: Spec | None = None
    reflux_temperature: Spec | None = None

    def __post_init__(self) -> None:
        """Validate the topology."""
        super().__post_init__()
        if len(self.feed_stages) != len(self.inlets):
            raise ValueError("one feed stage is needed per inlet")
        for name, _ in self.specs:
            if name not in _COLUMN_SPECS:
                known = ", ".join(_COLUMN_SPECS)
                raise ValueError(f"a Column block can't specify {name!r}; choose from {known}")
        if self.options.get("side_draws"):
            raise ValueError("a Column block has no side draws; use a Flowsheet instead")
        own = [name for name in ("p", *_COLUMN_VALUES) if name in self.options]
        if own:
            raise ValueError(f"give {own[0]} to the Column block itself, not in its options")
        if any(isinstance(v, jax.core.Tracer) for v in jax.tree_util.tree_leaves(self.options)):
            raise ValueError("the options of a Column block are fixed and have no derivatives")

    def name_literals(self, prefix: str) -> tuple[Block, dict[str, Any]]:
        """Name the values of ``specs`` too."""
        block, values = super().name_literals(prefix)
        assert isinstance(block, Column)
        pairs = []
        for i, (kind, value) in enumerate(self.specs):
            if not isinstance(value, str):
                values[f"{prefix}specs{i}"] = value
                value = f"{prefix}specs{i}"
            pairs.append((kind, value))
        return replace(block, specs=tuple(pairs)), values

    def _solve(self, streams: Mapping[str, Stream], params: Mapping[str, Any], ctx: Context) -> Any:
        from fugacio.sim import distillation as dist

        feeds = [
            dist.ColumnFeed(streams[name], stage)
            for name, stage in zip(self.inlets, self.feed_stages, strict=True)
        ]
        specs = [
            dist.ColumnSpec(kind=kind, value=resolve(value, params)) for kind, value in self.specs
        ]
        return dist.rigorous_column(
            feeds,
            self.n_stages,
            **_given(params, p=self.p, **{name: getattr(self, name) for name in _COLUMN_VALUES}),
            condenser=self.condenser,
            reboiler=self.reboiler,
            specs=specs,
            efficiency=resolve(self.efficiency, params),
            model=ctx.model,
            **dict(self.options),
        )

    def forward(
        self, streams: Mapping[str, Stream], params: Mapping[str, Any], ctx: Context
    ) -> dict[str, Stream]:
        """Evaluate via `fugacio.sim.distillation.rigorous_column`."""
        res = self._solve(streams, params, ctx)
        return {self.outlets[0]: res.distillate, self.outlets[1]: res.bottoms}
