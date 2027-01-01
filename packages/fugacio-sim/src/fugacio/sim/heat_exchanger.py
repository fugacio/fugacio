"""Two-sided heat exchanger: a hot and a cold stream coupled by one duty.

The `fugacio.sim.units.heater` block moves heat between a stream and an
unspecified utility. A real exchanger couples *two* process streams, and the
plant-level questions (how much area, what approach temperatures, which side
pinches, what happens to the cold outlet when the hot inlet changes) need both
sides in one model. `heat_exchanger` provides that: an energy balance shared by
the two streams, outlet states from each side's own property package (so a
steam-heated reboiler can run IAPWS-95 on one side and Peng-Robinson on the
other), and a rating/design relation ``Q = UA * LMTD`` that handles phase change
by integrating the duty in zones.

One specification closes the model. It can be the duty, either outlet
temperature, a minimum approach temperature (the pinch specification of heat
integration), or the exchanger size ``UA`` (or ``area`` with a coefficient
``u``), in which case the duty is the root of ``UA * LMTD(Q) = Q``. The
bracketed solver of `fugacio.thermo.implicit` finds that root, so the whole
exchanger is differentiable with respect to both inlets, the size, and the
pressure drops. The root exists for any size, because the driving force falls
to zero where the two curves pinch.

Counter-current and parallel (co-current) arrangements are supported. The
temperature-duty curves of both streams are sampled at intermediate duties, and where
either stream starts or stops boiling, each through the package's isenthalpic flash.
The log-mean driving force is applied zone by zone, the standard treatment for
exchangers with a phase change on either side.
"""

from __future__ import annotations

from collections.abc import Sequence
from functools import lru_cache, partial
from typing import Any, NamedTuple

import jax
import jax.numpy as jnp
from jax import Array, lax

from fugacio.sim import unit_limits as limits
from fugacio.sim.economics import lmtd
from fugacio.sim.numerics import clamp, smallest
from fugacio.sim.properties import Model, molar_enthalpy, resolve_package
from fugacio.sim.stream import Stream
from fugacio.sim.units import warn_if_unstable
from fugacio.thermo import PropertyPackage
from fugacio.thermo._iteration import is_traced
from fugacio.thermo._kernel import compile_kernel
from fugacio.thermo.acceptance import PhysicalAcceptanceWarning
from fugacio.thermo.constants import R
from fugacio.thermo.diagnostics import (
    SolveReport,
    SolveStatus,
    nan_unless_converged,
    require_converged,
    residual_report,
    warn_caller,
    with_status,
)
from fugacio.thermo.implicit import bracketed_root_with_info

ArrayLike = Array | float


class HeatExchangerResult(NamedTuple):
    """Converged two-sided exchanger.

    Attributes:
        hot_out: Hot-side outlet `Stream`.
        cold_out: Cold-side outlet `Stream`.
        duty: Heat transferred from the hot to the cold stream (W, positive).
        ua: Overall ``U A`` the duty requires (W/K).
        lmtd: Effective log-mean temperature difference ``Q / UA`` (K).
        area: Heat-transfer area (m^2) when ``u`` was given, else ``nan``.
        approach_hot_end: Temperature approach at the hot-inlet end (K).
        approach_cold_end: Temperature approach at the hot-outlet end (K).
        min_approach: Smallest approach at any zone boundary (K).
        hot_curve: Hot-side temperatures at the zone boundaries (K), inlet first.
        cold_curve: Cold-side temperatures at the same positions (K).
        duty_fraction: Share of the duty that the hot side has given up at each position.
        report: Solve report; failed if the specification couldn't be met.
    """

    hot_out: Stream
    cold_out: Stream
    duty: Array
    ua: Array
    lmtd: Array
    area: Array
    approach_hot_end: Array
    approach_cold_end: Array
    min_approach: Array
    hot_curve: Array
    cold_curve: Array
    duty_fraction: Array
    report: SolveReport

    @property
    def converged(self) -> Array:
        """Whether energy, feasibility, and the requested specification all close."""
        return self.report.converged

    @property
    def outlets(self) -> tuple[Stream, Stream]:
        """``(hot_out, cold_out)``, so a flowsheet retains this exchanger's report."""
        return self.hot_out, self.cold_out

    def check(self) -> None:
        """Raise if a capped duty or failed flash misses the specification."""
        require_converged(
            self.report,
            "heat exchanger",
            ("hot energy", "cold energy", "specification", "temperature crossing"),
        )


#: Default number of zones. One would miss the pinch where a stream starts to boil.
ZONES = 4

#: Temperature difference by which two curves cross rather than touch (K).
_CROSSING = 0.01

#: Positions along the exchanger, at least, where a finished result is checked. A single
#: zone needs more, because it has no boundary at the bubble and dew points.
_CHECKED, _CHECKED_SINGLE = 16, 40

_FLOW_FLOOR = 1.0e-12
"""Molar flow below which a side is treated as empty (mol/s)."""


def _nonempty(stream: Stream) -> Stream:
    """Give an empty stream a trace of uniform composition for property evaluation.

    A recycle seeded with zero flow has no composition; every activity or EOS
    model would return NaN for it. A trace at ``_FLOW_FLOOR`` exchanges no heat
    to any tolerance but keeps the curves finite, so a loop can start empty.
    """
    total = jnp.sum(stream.n)
    trace = jnp.full_like(stream.n, _FLOW_FLOOR / stream.n.shape[0])
    n = jnp.where(total > _FLOW_FLOOR, stream.n, trace)
    return Stream(
        n=n,
        t=stream.t,
        p=stream.p,
        components=stream.components,
        vapor_n=jnp.where(total > _FLOW_FLOOR, jnp.asarray(stream.vapor_n), -1.0),
    )


def _state(pkg: PropertyPackage, stream: Stream, h_molar: Array, p: Array) -> tuple[Array, Array]:
    """Temperature, and the vapor of each component per mole of the stream."""
    state = pkg.flash_ph(p, h_molar, stream.z, t_init=stream.t)
    return state.t, state.beta * state.y


def _outlet_stream(
    pkg: PropertyPackage, stream: Stream, temperature: Array, pressure: Array, vapor: Array
) -> Stream:
    """The outlet with the phases that the curve's flash found.

    The temperature alone doesn't give them where a stream boils over a narrow range, as a
    pure fluid does.
    """
    vapor_n = vapor * stream.total
    state = (temperature, pressure, stream.components)
    if pkg.n_components > 1:
        liquid = Stream(stream.n - vapor_n, *state, jnp.zeros_like(vapor_n))
        warn_if_unstable(pkg, Stream(vapor_n, *state, vapor_n), liquid)
    return Stream(stream.n, *state, vapor_n)


@partial(compile_kernel, static_argnames=("flow",))
def _curves(
    q: Array,
    frac: Array,
    flow: str,
    hot: Stream,
    cold: Stream,
    pkg_h: PropertyPackage,
    pkg_c: PropertyPackage,
    h_hot_in: Array,
    h_cold_in: Array,
    p_hot_out: Array,
    p_cold_out: Array,
) -> tuple[Array, Array, Array, Array]:
    """Hot and cold temperatures along the exchanger, and the vapor in both outlets.

    Position 0 is the hot inlet. The hot stream has given up ``frac[k]`` of the
    duty at position ``k``; counter-current, the cold stream there has absorbed
    ``1 - frac[k]`` of it (it enters at the far end), parallel it has
    absorbed ``frac[k]``. Pressure drops are distributed linearly in each
    stream's flow direction; the inlet endpoints retain their supplied states. The vapor
    is that of each component, per mole of the stream.
    """
    zones = frac.size - 1
    cold_frac = (1.0 - frac) if flow == "counter" else frac
    # An empty side (a recycle seeded with zero flow) exchanges no heat; the
    # floor keeps its molar enthalpy finite instead of dividing by zero.
    n_hot = jnp.maximum(hot.total, _FLOW_FLOOR)
    n_cold = jnp.maximum(cold.total, _FLOW_FLOOR)

    # Compatible property models can share one sequential flash body. Keep
    # each side's coefficients and stream state dynamic, including when the
    # two packages have different parameter values. Flatten before stacking so
    # a package constructor never sees an artificial leading batch dimension.
    hot_leaves, hot_tree = jax.tree_util.tree_flatten((pkg_h, hot, h_hot_in, p_hot_out, -q / n_hot))
    cold_leaves, cold_tree = jax.tree_util.tree_flatten(
        (pkg_c, cold, h_cold_in, p_cold_out, q / n_cold)
    )
    # Some jaxlib wheels don't expose PyTreeDef's comparison types to mypy.
    hot_structure: object = hot_tree
    cold_structure: object = cold_tree
    numeric = (Array, jax.core.Tracer, float, int)
    compatible = hot_structure == cold_structure and all(
        isinstance(a, numeric)
        and isinstance(b, numeric)
        and jnp.shape(a) == jnp.shape(b)
        and jnp.asarray(a).dtype == jnp.asarray(b).dtype
        for a, b in zip(hot_leaves, cold_leaves, strict=True)
    )
    cold_outlet = zones + 1 if flow == "counter" else -1
    if compatible:
        sides = [jnp.stack((a, b)) for a, b in zip(hot_leaves, cold_leaves, strict=True)]

        def state(position: tuple[Array, Array]) -> tuple[Array, Array]:
            side, fraction = position
            pkg, stream, enthalpy, p_out, change = jax.tree_util.tree_unflatten(
                hot_tree, [leaf[side] for leaf in sides]
            )
            pressure = stream.p + fraction * (p_out - stream.p)
            return lax.cond(
                fraction == 0.0,
                lambda _: (stream.t, jnp.zeros_like(stream.n)),
                lambda _: _state(pkg, stream, enthalpy + fraction * change, pressure),
                None,
            )

        positions = (jnp.repeat(jnp.arange(2), zones + 1), jnp.concatenate((frac, cold_frac)))
        t, vapor = lax.map(state, positions)
        return t[: zones + 1], t[zones + 1 :], vapor[zones], vapor[cold_outlet]

    def hot_state(fr: Array) -> tuple[Array, Array]:
        pressure = hot.p + fr * (p_hot_out - hot.p)
        return lax.cond(
            fr == 0.0,
            lambda _: (hot.t, jnp.zeros_like(hot.n)),
            lambda _: _state(pkg_h, hot, h_hot_in - fr * q / n_hot, pressure),
            None,
        )

    def cold_state(fr: Array) -> tuple[Array, Array]:
        pressure = cold.p + fr * (p_cold_out - cold.p)
        return lax.cond(
            fr == 0.0,
            lambda _: (cold.t, jnp.zeros_like(cold.n)),
            lambda _: _state(pkg_c, cold, h_cold_in + fr * q / n_cold, pressure),
            None,
        )

    # `lax.map` (a scan) compiles each side's isenthalpic flash once and runs it
    # sequentially over the positions; a Python loop would emit ``zones + 1``
    # copies of the nested solver and `vmap` would turn its phase-regime `switch`
    # into a `select` that evaluates non-existent phases.
    t_h, hot_vapor = lax.map(hot_state, frac)
    t_c, cold_vapor = lax.map(cold_state, cold_frac)
    return t_h, t_c, hot_vapor[-1], cold_vapor[0 if flow == "counter" else -1]


@compile_kernel
def _bends(pkg: PropertyPackage, stream: Stream, h_in: Array, p: Array) -> Array:
    """Heat to the bubble point and to the dew point of a stream (J/mol).

    The temperature bends sharply there, so an approach is often smallest there. It's zero
    where there's no such point, above the critical pressure for example.
    """
    heats = []
    for solve, phase in (
        (pkg.bubble_temperature_with_info, "liquid"),
        (pkg.dew_temperature_with_info, "vapor"),
    ):
        solved = solve(p, stream.z)
        found = solved.report.converged
        t = jnp.where(found, solved.value.value, stream.t)
        heat = pkg.enthalpy(t, p, stream.z, phase=phase) - h_in
        heats.append(jnp.where(found & jnp.isfinite(heat), heat, 0.0))
    return jnp.stack(heats)


def _positions(q: Array, zones: int, flow: str, bends: tuple[Array, Array] | None) -> Array:
    """Zone boundaries, as fractions of the duty that the hot side has given up."""
    even = jnp.linspace(0.0, 1.0, zones + 1)
    if bends is None:
        return even
    hot, cold = (heat / jnp.where(q > 0.0, q, 1.0) for heat in bends)
    given = jnp.concatenate((-hot, 1.0 - cold if flow == "counter" else cold))
    return jnp.sort(jnp.concatenate((even, jnp.clip(given, 0.0, 1.0))))


def _driving_force(frac: Array, t_h: Array, t_c: Array) -> Array:
    """Effective temperature difference over the zones (K).

    This is the harmonic mean of the zones' log-mean differences, weighted by their
    duties, so ``Q = UA * difference``. It falls to zero where the curves pinch, and the size
    of a crossing continues it below zero.
    """
    dt = t_h - t_c
    safe = jnp.maximum(dt, 1e-12)
    zones = 1.0 / jnp.sum(jnp.diff(frac) / lmtd(safe[:-1], safe[1:]))
    closest = jnp.min(dt)
    return jnp.where(closest > 0.0, zones, closest)


@compile_kernel
def _reach(pkg: PropertyPackage, stream: Stream, p: Array, t: Array) -> tuple[Array, Array]:
    """The temperature nearest ``t`` that the model covers, and whether it falls short of ``t``.

    An activity model has no liquid above a critical temperature, and a reference fluid
    has a published range. The other stream can be outside both.
    """
    at, p_, z, far = lax.stop_gradient((stream.t, p, stream.z, t))
    inside = pkg.in_domain(far, p_, z)

    def halve(carry: tuple[Array, Array, Array]) -> tuple[Array, Array, Array]:
        near, out, i = carry
        middle = 0.5 * (near + out)
        ok = pkg.in_domain(middle, p_, z)
        return jnp.where(ok, middle, near), jnp.where(ok, out, middle), i + 1

    edge, _, _ = lax.while_loop(
        lambda carry: ~inside & (carry[2] < 60), halve, (at, far, jnp.asarray(0))
    )
    # A flash needs room on both sides of its answer.
    return jnp.where(inside, t, edge + 1e-6 * (at - edge)), ~inside


def _report(
    pkg_h: PropertyPackage,
    pkg_c: PropertyPackage,
    hot: Stream,
    cold: Stream,
    hot_out: Stream,
    cold_out: Stream,
    q: Array,
    miss: Array,
    dt: Array,
    outside: Array,
) -> SolveReport:
    """Audit the solved state without linearizing diagnostic-only properties.

    Reports carry no derivatives. Detach their inputs before evaluating the
    energy balances: stopping the finished report is too late for eager AD,
    which would already have linearized both outlet enthalpy calculations.
    Preserve opaque custom packages while detaching registered array leaves.
    """
    pkg_h, pkg_c, hot, cold, hot_out, cold_out, q, miss, dt = jax.tree_util.tree_map(
        lambda x: lax.stop_gradient(x) if isinstance(x, Array | jax.core.Tracer) else x,
        (pkg_h, pkg_c, hot, cold, hot_out, cold_out, q, miss, dt),
    )

    def scale(side: Stream) -> Array:
        """The duty, or the thermal energy of the stream if that's larger."""
        return jnp.maximum(jnp.abs(q), side.total * R * side.t)

    # An empty stream has no composition, and no temperature worth comparing.
    empty = jnp.minimum(hot.total, cold.total) <= _FLOW_FLOOR
    hot, cold, hot_out, cold_out = (_nonempty(side) for side in (hot, cold, hot_out, cold_out))
    errors = jnp.array(
        [
            (
                hot.total
                * (molar_enthalpy(hot, model=pkg_h) - molar_enthalpy(hot_out, model=pkg_h))
                - q
            )
            / scale(hot),
            (
                cold.total
                * (molar_enthalpy(cold_out, model=pkg_c) - molar_enthalpy(cold, model=pkg_c))
                - q
            )
            / scale(cold),
            miss,
            jnp.where(empty, 0.0, jnp.maximum(-jnp.min(dt), 0.0) / 300.0),
        ]
    )
    report = residual_report(errors, tol=1e-6, failure=SolveStatus.INFEASIBLE)
    covered = pkg_h.in_domain(hot.t, hot.p, hot.z) & pkg_c.in_domain(cold.t, cold.p, cold.z)
    return with_status(report, ~report.converged & (outside | ~covered), SolveStatus.OUT_OF_DOMAIN)


def closest_approach(
    hot: Stream,
    cold: Stream,
    outlets: Sequence[Stream],
    duty: Array,
    *,
    flow: str,
    zones: int,
    model_hot: PropertyPackage,
    model_cold: PropertyPackage,
) -> float:
    """Find the smallest temperature difference between the zone boundaries of a solution.

    Args:
        hot: Hot inlet.
        cold: Cold inlet.
        outlets: Hot and cold outlets.
        duty: Heat exchanged (W).
        flow: Flow arrangement.
        zones: Number of zones that it was solved with.
        model_hot: Property package of the hot side.
        model_cold: Property package of the cold side.

    Returns:
        The difference (K), negative if the curves cross. It's infinite if a side is empty.
    """
    if min(float(hot.total), float(cold.total)) <= _FLOW_FLOOR:
        return float("inf")
    enthalpies = molar_enthalpy(hot, model=model_hot), molar_enthalpy(cold, model=model_cold)
    # The same number of positions at a time as in the solve reuses its compiled curves.
    positions = _CHECKED if zones > 1 else _CHECKED_SINGLE
    zones += 4 if zones > 1 else 0
    grids = -(-positions // zones)
    closest = float("inf")
    for shift in range(1, grids + 1):
        frac = jnp.minimum((jnp.arange(zones + 1) + shift / grids) / zones, 1.0)
        ends = (*enthalpies, *(outlet.p for outlet in outlets))
        t_h, t_c, *_ = _curves(duty, frac, flow, hot, cold, model_hot, model_cold, *ends)
        closest = min(closest, float(jnp.min(t_h - t_c)))
    return closest


def crossing(closest: float) -> str:
    """Say that the curves cross between two zone boundaries.

    Args:
        closest: What `closest_approach` returned (K).

    Returns:
        The message, or an empty string if they don't cross.
    """
    if not closest < -_CROSSING:
        return ""
    return (
        f"the hot side falls {-closest:.3g} K below the cold side between two zone boundaries, so "
        "no exchanger can have this duty; raise zones"
    )


@lru_cache(maxsize=64)
def _curve_functions(spec: str, zones: int, flow: str) -> tuple[Any, Any]:
    """Stable callbacks share the same compiled curves at every duty trial."""

    def curves(q: Array, th: Any) -> tuple[Array, Array, Array, Array, Array]:
        bends, pkg_h, pkg_c, hot, cold, hh, hc, ph, pc = th
        frac = _positions(q, zones, flow, bends)
        return frac, *_curves(q, frac, flow, hot, cold, pkg_h, pkg_c, hh, hc, ph, pc)

    def residual(frac: Array, th: Any) -> Array:
        """Positive while the exchanger can transfer more than ``frac`` of the duty cap."""
        th_curves, q_max, target = th
        at, t_h, t_c, *_ = curves(frac * q_max, th_curves)
        if spec == "min_approach":
            inlets = jnp.abs(th_curves[3].t - th_curves[4].t)
            return (smallest(t_h - t_c) - target) / jnp.where(inlets > 0.0, inlets, 1.0)
        return target * _driving_force(at, t_h, t_c) / q_max - frac

    return curves, residual


def _solve(
    pkg_h: PropertyPackage,
    pkg_c: PropertyPackage,
    hot: Stream,
    cold: Stream,
    value: Array,
    dp_hot: Array,
    dp_cold: Array,
    *,
    spec: str,
    zones: int,
    flow: str,
    tol: float,
) -> tuple[Array, tuple[Array, Array, Array, Array, Array], Array, Array, Array, Array]:
    """Duty, what `_curves` returns, the outlet pressures, and the missed specification.

    The miss is zero when the exchanger meets its specification. Otherwise, the
    duty is as close as the second law and the property models allow. The last result
    says whether the limit of a property model is in the way.
    """
    p_hot_out = hot.p - dp_hot
    p_cold_out = cold.p - dp_cold
    h_hot_in = molar_enthalpy(hot, model=pkg_h)
    h_cold_in = molar_enthalpy(cold, model=pkg_c)

    # Second-law duty cap: hot cooled to the cold inlet, cold heated to the hot inlet.
    # Either stops early if its property model does.
    t_hot_end, hot_ends = _reach(pkg_h, hot, p_hot_out, cold.t)
    t_cold_end, cold_ends = _reach(pkg_c, cold, p_cold_out, hot.t)
    q_hot_max = hot.total * (h_hot_in - pkg_h.mixture_enthalpy(t_hot_end, p_hot_out, hot.z))
    q_cold_max = cold.total * (pkg_c.mixture_enthalpy(t_cold_end, p_cold_out, cold.z) - h_cold_in)
    q_max = jnp.maximum(smallest(jnp.stack([q_hot_max, q_cold_max])), 1e-9)
    outside = jnp.where(q_hot_max < q_cold_max, hot_ends, cold_ends)

    curves, residual = _curve_functions(spec, zones, flow)
    bends = None
    if zones > 1:
        # A mean pressure is exact unless the side has a pressure drop.
        bends = (
            hot.total * _bends(pkg_h, hot, h_hot_in, 0.5 * (hot.p + p_hot_out)),
            cold.total * _bends(pkg_c, cold, h_cold_in, 0.5 * (cold.p + p_cold_out)),
        )
    states = (hot, cold, h_hot_in, h_cold_in, p_hot_out, p_cold_out)
    theta_curves: Any = (bends, pkg_h, pkg_c, *states)

    if spec in ("ua", "min_approach"):
        # Size or approach spec: a monotone scalar root in the duty fraction.
        lo, hi = jnp.asarray(0.0), jnp.asarray(1.0)
        root = bracketed_root_with_info(
            residual, (theta_curves, q_max, value), lo, hi, tol, 200, gate=False
        )
        # A size far beyond what the pinch allows has a root that's too steep to
        # resolve by its residual, but the bracket still pins down the duty.
        bracketed = root.report.status != SolveStatus.INVALID_INPUT
        found = root.report.converged | (bracketed & (root.report.step_norm <= tol))
        inlets = hot.t - cold.t
        room = inlets > value if spec == "min_approach" else inlets * value > 0.0
        # An empty side (a recycle that hasn't started) has no heat to exchange, so any
        # size or approach is met at zero duty.
        empty = jnp.minimum(hot.total, cold.total) <= _FLOW_FLOOR
        # At equal inlet temperatures nothing moves, and the derivatives are those of the
        # side where nothing can.
        found, room = found & ~empty & (inlets > 0.0), room & ~empty
        q = jnp.where(found, root.value, jnp.where(room, 1.0, 0.0)) * q_max
        # At the duty cap, one end pinches. It takes an infinite size to get there, so
        # a size whose root is out of reach differs from the cap by roundoff only. The
        # limit of a property model isn't a pinch.
        capped = (room & ~outside) | empty
        # A size at equal inlet temperatures moves nothing, and that's exact.
        capped = capped | ((spec == "ua") & (inlets == 0.0))
        miss = jnp.where(found | (capped & (value >= 0.0)), 0.0, 1.0)
    else:
        if spec == "duty":
            wanted = value
        elif spec == "t_hot_out":
            t, short = _reach(pkg_h, hot, p_hot_out, value)
            wanted = hot.total * (h_hot_in - pkg_h.mixture_enthalpy(t, p_hot_out, hot.z))
        else:
            t, short = _reach(pkg_c, cold, p_cold_out, value)
            wanted = cold.total * (pkg_c.mixture_enthalpy(t, p_cold_out, cold.z) - h_cold_in)
        q = clamp(wanted, 0.0, q_max)
        miss = jnp.abs(q - wanted) / jnp.maximum(jnp.abs(wanted), 1e-3 * q_max)
        if spec == "duty":
            outside = outside & (wanted > q_max)
        else:
            outside = short | (outside & (wanted > q_max))
            miss = jnp.where(short, 1.0, miss)
    return q, curves(q, theta_curves), p_hot_out, p_cold_out, miss, outside


def heat_exchanger(
    hot: Stream,
    cold: Stream,
    *,
    duty: ArrayLike | None = None,
    t_hot_out: ArrayLike | None = None,
    t_cold_out: ArrayLike | None = None,
    min_approach: ArrayLike | None = None,
    ua: ArrayLike | None = None,
    area: ArrayLike | None = None,
    u: ArrayLike | None = None,
    dp_hot: ArrayLike = 0.0,
    dp_cold: ArrayLike = 0.0,
    flow: str = "counter",
    zones: int = ZONES,
    model: Model = None,
    model_hot: Model = None,
    model_cold: Model = None,
    tol: float = 1e-9,
    check: bool = True,
) -> HeatExchangerResult:
    """Exchange heat between a hot and a cold stream under one specification.

    Exactly one of ``duty``, ``t_hot_out``, ``t_cold_out``, ``min_approach``,
    ``ua``, or ``area`` (with ``u``) must be given. The duty is always positive
    (heat flows from ``hot`` to ``cold``) and is capped by the second law: the
    cold outlet cannot exceed the hot inlet nor the hot outlet drop below the
    cold inlet.

    With ``check=False``, a specification that can't be met gives the closest duty
    that the two ends allow, and ``result.report`` says that it's infeasible. A
    flowsheet can use that while a recycle is still far from its solution.

    Args:
        hot: Hot inlet stream.
        cold: Cold inlet stream.
        duty: Heat transferred (W).
        t_hot_out: Hot outlet temperature (K).
        t_cold_out: Cold outlet temperature (K).
        min_approach: Minimum temperature approach (K) between the two curves;
            the duty is raised until the tighter end (or interior zone boundary)
            reaches it.
        ua: Exchanger size ``U A`` (W/K); the duty is solved from ``Q = UA * LMTD``.
        area: Heat-transfer area (m^2), used with ``u``.
        u: Overall heat-transfer coefficient (W/m^2/K); with ``area`` gives
            ``ua`` and also reports the ``area`` a duty spec requires.
        dp_hot: Hot-side pressure drop (Pa).
        dp_cold: Cold-side pressure drop (Pa).
        flow: ``"counter"`` (default) or ``"parallel"``.
        zones: Number of equal-duty zones that the driving force is integrated over. The
            bubble and dew points of both streams divide them further, because a stream
            that boils or condenses often pinches there. One zone looks at the two ends
            alone, which suits streams that keep their phase.
        model: Property package for both sides (see
            `fugacio.sim.models.package_for`); defaults to Peng-Robinson.
        model_hot: Hot-side package overriding ``model``.
        model_cold: Cold-side package overriding ``model``.
        tol: Tolerance of the duty root solve (relative to the duty cap).
        check: Raise if a concrete exchanger can't meet its specification. In compiled
            code, a failure gives NaN outlets instead.

    Returns:
        A `HeatExchangerResult`, differentiable with respect to both inlets,
        the specification, the pressure drops, and the packages.

    Raises:
        ValueError: if the specification is missing or ambiguous, or ``flow`` /
            ``zones`` are invalid; or if ``check`` is true and a pressure drop is negative.
        ConvergenceError: if a concrete exchanger fails and ``check`` is true.

    Warns:
        PhysicalAcceptanceWarning: If the curves of a concrete exchanger cross between
            two zone boundaries, so that no real one can have this duty.
    """
    if flow not in ("counter", "parallel"):
        raise ValueError(f"flow must be 'counter' or 'parallel', got {flow!r}")
    if zones < 1:
        raise ValueError("zones must be at least 1")
    given = [
        s
        for s, v in (
            ("duty", duty),
            ("t_hot_out", t_hot_out),
            ("t_cold_out", t_cold_out),
            ("min_approach", min_approach),
            ("ua", ua),
            ("area", area),
        )
        if v is not None
    ]
    if len(given) != 1:
        raise ValueError(
            "heat_exchanger needs exactly one of duty, t_hot_out, t_cold_out, min_approach, "
            f"ua, or area (with u); got {given or 'none'}"
        )
    if area is not None and u is None:
        raise ValueError("an area specification needs the coefficient u as well")
    if check:
        limits.require_state("heat exchanger", hot.components, t=t_hot_out)
        limits.require_state("heat exchanger", cold.components, t=t_cold_out)
        for dp in (dp_hot, dp_cold):
            limits.require(
                jnp.asarray(dp) >= 0.0, "heat exchanger: a pressure drop can't be negative"
            )

    hot, cold = jax.tree_util.tree_map(lambda x: jnp.asarray(x, dtype=float), (hot, cold))
    pkg_h = resolve_package(hot.components, model_hot if model_hot is not None else model)
    pkg_c = resolve_package(cold.components, model_cold if model_cold is not None else model)
    if duty is not None:
        spec, value = "duty", duty
    elif t_hot_out is not None:
        spec, value = "t_hot_out", t_hot_out
    elif t_cold_out is not None:
        spec, value = "t_cold_out", t_cold_out
    elif min_approach is not None:
        spec, value = "min_approach", min_approach
    elif ua is not None:
        spec, value = "ua", ua
    else:
        spec, value = "ua", jnp.asarray(area, dtype=float) * jnp.asarray(u, dtype=float)

    q, (frac, t_h, t_c, hot_vapor, cold_vapor), p_hot_out, p_cold_out, miss, outside = _solve(
        pkg_h,
        pkg_c,
        _nonempty(hot),
        _nonempty(cold),
        jnp.asarray(value, dtype=float),
        jnp.asarray(dp_hot, dtype=float),
        jnp.asarray(dp_cold, dtype=float),
        spec=spec,
        zones=zones,
        flow=flow,
        tol=tol,
    )
    t_cold_end = t_c[0] if flow == "counter" else t_c[-1]
    hot_out = _outlet_stream(pkg_h, hot, t_h[-1], p_hot_out, hot_vapor)
    cold_out = _outlet_stream(pkg_c, cold, t_cold_end, p_cold_out, cold_vapor)
    dt = t_h - t_c
    force = _driving_force(frac, t_h, t_c)
    open_ = force > 0.0
    size = jnp.where(open_, q / jnp.where(open_, force, 1.0), jnp.where(q > 0.0, jnp.inf, 0.0))
    if spec == "ua":
        size = jnp.where(miss > 0.0, size, value)
    report = _report(pkg_h, pkg_c, hot, cold, hot_out, cold_out, q, miss, dt, outside)
    dropped = (jnp.asarray(dp_hot) >= 0.0) & (jnp.asarray(dp_cold) >= 0.0)
    report = with_status(report, ~dropped, SolveStatus.INVALID_INPUT)
    result = HeatExchangerResult(
        hot_out=hot_out,
        cold_out=cold_out,
        duty=q,
        ua=size,
        lmtd=jnp.where(q > 0.0, q / jnp.where(size > 0.0, size, 1.0), force),
        area=size / jnp.asarray(u, dtype=float) if u is not None else jnp.asarray(jnp.nan),
        approach_hot_end=dt[0],
        approach_cold_end=dt[-1],
        min_approach=smallest(dt),
        hot_curve=t_h,
        cold_curve=t_c,
        duty_fraction=frac,
        report=report,
    )
    if check:
        result.check()
    known = (hot, cold, pkg_h, pkg_c, result)
    if not is_traced(known) and bool(report.converged):
        closest = closest_approach(
            hot,
            cold,
            result.outlets,
            q,
            flow=flow,
            zones=zones,
            model_hot=pkg_h,
            model_cold=pkg_c,
        )
        if found := crossing(closest):
            warn_caller(PhysicalAcceptanceWarning(f"heat exchanger: {found}"))
    if not check:
        return result
    solved = nan_unless_converged(tuple(result[:-1]), result.report)
    return result._replace(**dict(zip(result._fields, solved, strict=False)))


__all__ = ["HeatExchangerResult", "heat_exchanger"]
