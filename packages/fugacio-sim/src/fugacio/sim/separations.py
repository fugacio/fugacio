"""Liquid-liquid and three-phase separators.

These complement the vapor-liquid blocks in `fugacio.sim.units` for feeds with two
liquids. They take any property package: an activity-coefficient (gamma-phi) one for
polar liquids at low pressure, or an equation of state for water with natural gas:

* `decanter`: a liquid-liquid separator (settling tank) that splits one feed
  into two conjugate liquid products via the stability-first isoactivity flash;
* `three_phase_flash`: a vapor + two-liquid (V-L-L) separator for heterogeneous
  systems (water/organic decantation, heteroazeotropic columns, wet gas).

Both follow the unit contract: an eager call raises on failure (with a hint
naming the separator that does apply), and a traced call returns NaN products.
The ``*_with_info`` forms add the duty and the solve report. Every product is a
differentiable `Stream`; flows carry gradients with respect to the operating
``T``, ``P``, the feed, and the package's parameters.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, NamedTuple

import jax
import jax.numpy as jnp
from jax import Array

from fugacio.sim import unit_limits as limits
from fugacio.sim.properties import (
    Model,
    _composition,
    _phase_enthalpy_flow,
    enthalpy_flow,
    resolve_package,
)
from fugacio.sim.stream import Stream
from fugacio.sim.units import (
    _STABILITY_TOLERANCE,
    _checked,
    _converged,
    _f,
    _outlet_stability_impl,
    _outlet_stability_kernel,
    _run,
    _state_report,
)
from fugacio.thermo._kernel import compile_kernel
from fugacio.thermo.acceptance import PhysicalAcceptanceWarning
from fugacio.thermo.diagnostics import (
    ConvergenceError,
    SolveReport,
    SolveStatus,
    nan_unless_converged,
    require_converged,
    warn_caller,
)
from fugacio.thermo.implicit import gate_tree
from fugacio.thermo.lle import flash_lle_with_info
from fugacio.thermo.package import GammaPhiPackage, _detached
from fugacio.thermo.vlle import flash_vlle_package_with_info, flash_vlle_with_info

ArrayLike = Array | float

_MORE_PHASES = (
    "Either the feed forms three liquids, or one of the two would boil at this pressure. "
    "For a boiling one, use three_phase_flash."
)
_BOILING = (
    "a decanter product is unstable at the feed pressure, so it would boil or split again. "
    "Cool the feed, raise its pressure, or use three_phase_flash."
)


class DecanterResult(NamedTuple):
    """Outcome of a liquid-liquid split.

    Attributes:
        liquid_i: Liquid product that's richer in the first component.
        liquid_ii: The other liquid; empty if the feed is a single liquid.
        duty: Heat added to hold the decanter at its temperature (W).
        report: Report of the liquid-liquid solve.
    """

    liquid_i: Stream
    liquid_ii: Stream
    duty: Array
    report: SolveReport

    @property
    def outlets(self) -> tuple[Stream, Stream]:
        """``(liquid_i, liquid_ii)``, as a flowsheet output tuple."""
        return self.liquid_i, self.liquid_ii

    @property
    def heat(self) -> Array:
        """Heat into the fluid (W)."""
        return self.duty


class ThreePhaseFlashResult(NamedTuple):
    """Outcome of a vapor-liquid-liquid split.

    Attributes:
        vapor: Vapor product.
        liquid_i: Liquid product that's richer in the first component.
        liquid_ii: The other liquid product.
        duty: Heat added to hold the drum at its temperature (W).
        report: Report of the three-phase solve.
    """

    vapor: Stream
    liquid_i: Stream
    liquid_ii: Stream
    duty: Array
    report: SolveReport

    @property
    def outlets(self) -> tuple[Stream, Stream, Stream]:
        """``(vapor, liquid_i, liquid_ii)``, as a flowsheet output tuple."""
        return self.vapor, self.liquid_i, self.liquid_ii

    @property
    def heat(self) -> Array:
        """Heat into the fluid (W)."""
        return self.duty


@dataclass(frozen=True)
class _LiquidPhase:
    """The liquid of any property package, as an activity model at pressure ``p`` (Pa).

    A split only depends on ratios of activity coefficients, so the fugacity coefficients
    stand in for them.
    """

    pkg: Any
    p: Array

    def ln_gamma(self, x: Array, t: ArrayLike) -> Array:
        """Logarithms of the fugacity coefficients."""
        return self.pkg.ln_phi(t, self.p, x, phase="liquid")


jax.tree_util.register_dataclass(_LiquidPhase, data_fields=["pkg", "p"], meta_fields=[])


def _products(
    feed: Stream, flows: tuple[Array, ...], t: Array, p: Array, *, vapor: bool
) -> tuple[Stream, ...]:
    """Streams that add up to the feed, with the first liquid richer in component 0."""
    *gas, a, b = flows
    total_a, total_b = jnp.sum(a), jnp.sum(b)
    # Cross-multiplied, so that an empty liquid is never the first one.
    keep = (a[0] * total_b >= b[0] * total_a) & (total_a > 0.0) | (total_b <= 0.0)
    liquids = jnp.where(keep, a, b), jnp.where(keep, b, a)
    return tuple(
        Stream(n, t, p, feed.components, n if vapor and i == 0 else jnp.zeros_like(n))
        for i, n in enumerate((*gas, *liquids))
    )


def _duty(vapor: tuple[Stream, ...], liquids: tuple[Stream, ...], feed: Stream, pkg: Any) -> Array:
    heat = -enthalpy_flow(feed, model=pkg)
    for phase, products in (("vapor", vapor), ("liquid", liquids)):
        for product in products:
            heat = heat + _phase_enthalpy_flow(product, phase, pkg)
    return heat


def _final_report(feed: Stream, products: tuple[Stream, ...], report: SolveReport) -> SolveReport:
    """The solve's report with the validity of the streams; an empty feed needs no solve."""
    empty = feed.total <= 0.0
    report = jax.tree_util.tree_map(lambda a, b: jnp.where(empty, a, b), _converged(), report)
    return _state_report((feed, *products), report)


def _decanter_impl(
    feed: Stream, t: Array, pkg: Any, *, duty: bool, tol: float, max_iter: int
) -> DecanterResult:
    liquid = pkg.activity if isinstance(pkg, GammaPhiPackage) else _LiquidPhase(pkg, feed.p)
    solved = flash_lle_with_info(liquid, t, _composition(feed.n), tol=tol, max_iter=max_iter)
    split = solved.value
    # Of each component, the difference from the feed gives the larger flow, so neither
    # a trace nor the balance loses digits.
    first = split.x_i * (1.0 - split.psi) * feed.total
    second = split.x_ii * split.psi * feed.total
    less = first < second
    flows = (jnp.where(less, first, feed.n - second), jnp.where(less, feed.n - first, second))
    products = _products(feed, flows, t, feed.p, vapor=False)
    liquid_i, liquid_ii = products
    heat = _duty((), products, feed, pkg) if duty else jnp.asarray(0.0)
    report = _final_report(feed, products, solved.report)
    return gate_tree(
        DecanterResult(liquid_i, liquid_ii, heat, report), report.converged, (feed, t, pkg)
    )


def _boils_impl(liquid_i: Stream, liquid_ii: Stream, pkg: Any) -> Array:
    """Whether a product is really a vapor.

    A stability test starts from the most stable phase of a composition. It finds nothing
    wrong with a liquid that would boil away whole.
    """

    def boils(stream: Stream) -> Array:
        x = _composition(stream.n)
        liquid, vapor = (
            jnp.sum(x * pkg.ln_phi(stream.t, stream.p, x, phase=phase))
            for phase in ("liquid", "vapor")
        )
        return (stream.total > 0) & (liquid - vapor > _STABILITY_TOLERANCE)

    return boils(liquid_i) | boils(liquid_ii)


_boils_kernel = compile_kernel(_boils_impl)


def _three_phase_impl(
    feed: Stream, t: Array, p: Array, pkg: Any, *, duty: bool, tol: float, max_iter: int
) -> ThreePhaseFlashResult:
    # An empty feed splits into nothing, whether or not the flash has a derivative.
    def held(value: Any) -> Any:
        return jax.tree_util.tree_map(
            lambda v: jnp.where(feed.total > 0.0, v, jax.lax.stop_gradient(v)), value
        )

    at_t, at_p, z = held((t, p, _composition(feed.n)))
    if isinstance(pkg, GammaPhiPackage):
        solved = flash_vlle_with_info(
            pkg.activity,
            at_t,
            at_p,
            z,
            pkg.tc,
            pkg.pc,
            pkg.omega,
            eos=pkg.eos,
            kij=pkg.kij,
            vapor=pkg.vapor,
            poynting=pkg.poynting,
            phi_saturation=pkg.phi_saturation,
            vapor_pressure=pkg.vapor_pressure,
            tol=tol,
            max_iter=max_iter,
        )
    else:
        solved = flash_vlle_package_with_info(pkg, at_t, at_p, z, tol=tol, max_iter=max_iter)
    total, split = feed.total, held(solved.value)
    flows = (
        split.y * split.beta_v * total,
        split.x_i * split.beta_l1 * total,
        split.x_ii * split.beta_l2 * total,
    )
    products = _products(feed, flows, t, p, vapor=True)
    vapor, liquid_i, liquid_ii = products
    report = _checked(limits.pressure_not_raised(feed.p, p), solved.report)
    heat = _duty((vapor,), (liquid_i, liquid_ii), feed, pkg) if duty else jnp.asarray(0.0)
    report = _final_report(feed, products, report)
    return gate_tree(
        ThreePhaseFlashResult(vapor, liquid_i, liquid_ii, heat, report),
        report.converged,
        (feed, t, p, pkg),
    )


_decanter_kernel = compile_kernel(_decanter_impl, static_argnames=("duty", "tol", "max_iter"))
_three_phase_kernel = compile_kernel(_three_phase_impl, static_argnames=("duty", "tol", "max_iter"))


def _split_liquids(
    feed: Stream,
    model: Model,
    t: ArrayLike | None,
    tol: float,
    max_iter: int,
    *,
    duty: bool,
    check: bool,
) -> DecanterResult:
    if check:
        limits.require_state("decanter", feed.components, t=t)
    pkg = resolve_package(feed.components, model)
    temperature = feed.t if t is None else _f(t)
    result: DecanterResult = _run(
        _decanter_kernel,
        _decanter_impl,
        pkg,
        feed,
        temperature,
        duty=duty,
        tol=float(tol),
        max_iter=int(max_iter),
    )
    if check:
        status, hint = result.report.status, ""
        if not isinstance(status, jax.core.Tracer) and int(status) == int(SolveStatus.INFEASIBLE):
            hint = _MORE_PHASES
        require_converged(result.report, "decanter liquid-liquid split", hint=hint)
    if not isinstance(result.report.status, jax.core.Tracer) and bool(result.report.converged):
        # Detached, so that the check also has a concrete result while something differentiates.
        outlets, package = _detached((result.outlets, pkg))
        tpd, _ = _run(_outlet_stability_kernel, _outlet_stability_impl, package, *outlets)
        boils = _run(_boils_kernel, _boils_impl, package, *outlets)
        if float(tpd) < -_STABILITY_TOLERANCE or bool(boils):
            warn_caller(PhysicalAcceptanceWarning(_BOILING))
    if not check:
        return result
    return nan_unless_converged(result, result.report)._replace(report=result.report)


def decanter_with_info(
    feed: Stream,
    *,
    model: Model = None,
    t: ArrayLike | None = None,
    tol: float = 1e-10,
    max_iter: int = 400,
) -> DecanterResult:
    """Split a feed into two conjugate liquids, with the duty and the report.

    Solves the stability-first isoactivity flash
    (`fugacio.thermo.lle.flash_lle_with_info`) with the liquid of the package at the
    feed pressure. A feed outside any miscibility gap is one liquid:
    ``liquid_i`` carries it all and ``liquid_ii`` is empty.

    Args:
        feed: Inlet `Stream`.
        model: Property package, or a method name such as ``"nrtl"``. ``None`` is
            Peng-Robinson, which suits water with hydrocarbons better than it suits
            polar liquids.
        t: Decanter temperature (K); defaults to the feed's.
        tol: Convergence tolerance on the logarithms of the distribution ratios.
        max_iter: Iteration cap.

    Returns:
        The products, richest in the first component first, the duty, and the report.
        If the report says that the split failed, the rest is only the best attempt.

    Warns:
        PhysicalAcceptanceWarning: If an eager call's product would boil or split again
            at the feed pressure.
    """
    return _split_liquids(feed, model, t, tol, max_iter, duty=True, check=False)


def decanter(
    feed: Stream,
    *,
    model: Model = None,
    t: ArrayLike | None = None,
    tol: float = 1e-10,
    max_iter: int = 400,
) -> tuple[Stream, Stream]:
    """Liquid-liquid settler: split ``feed`` into two conjugate liquid products.

    See `decanter_with_info` for the arguments, the duty, and the report.

    Args:
        feed: Inlet stream.
        model: Property package or method name.
        t: Temperature (K). ``None`` keeps the feed's.
        tol: Largest residual in ``ln K``.
        max_iter: Largest number of iterations.

    Returns:
        ``(liquid_i, liquid_ii)``. The product richer in the first component comes
        first; the second is empty if the feed is a single liquid.

    Raises:
        ConvergenceError: If an eager split fails.
    """
    return _split_liquids(feed, model, t, tol, max_iter, duty=False, check=True).outlets


def _split_three_phases(
    feed: Stream,
    t: ArrayLike,
    p: ArrayLike,
    model: Model,
    tol: float,
    max_iter: int,
    *,
    duty: bool,
    check: bool,
) -> ThreePhaseFlashResult:
    pkg = resolve_package(feed.components, model)
    if check:
        limits.require_state("three-phase flash", feed.components, t=t, p=p)
    limits.require(
        limits.pressure_not_raised(feed.p, p), "three-phase flash: " + limits.NO_PRESSURE_RISE
    )
    result: ThreePhaseFlashResult = _run(
        _three_phase_kernel,
        _three_phase_impl,
        pkg,
        feed,
        _f(t),
        _f(p),
        duty=duty,
        tol=float(tol),
        max_iter=int(max_iter),
    )
    if not check:
        return result
    status = result.report.status
    if not isinstance(status, jax.core.Tracer) and int(status) == int(SolveStatus.INFEASIBLE):
        raise ConvergenceError(
            result.report,
            "three-phase flash: the feed isn't three-phase at these conditions; use "
            "flash_drum for a vapor-liquid split or decanter for a liquid-liquid split",
        )
    require_converged(result.report, "three-phase flash")
    return nan_unless_converged(result, result.report)._replace(report=result.report)


def three_phase_flash_with_info(
    feed: Stream,
    t: ArrayLike,
    p: ArrayLike,
    *,
    model: Model = None,
    tol: float = 1e-11,
    max_iter: int = 300,
) -> ThreePhaseFlashResult:
    """Split a feed into a vapor and two liquids, with the duty and the report.

    Use it where a vapor coexists with two liquids: water and organics, heteroazeotropic
    distillation, or natural gas with condensate and water. An activity-coefficient
    package runs `fugacio.thermo.vlle.flash_vlle_with_info`, and any other runs
    `fugacio.thermo.vlle.flash_vlle_package_with_info`, which takes light gases.

    Args:
        feed: Inlet `Stream`.
        t: Drum temperature (K).
        p: Drum pressure (Pa), at most the feed's.
        model: Property package, or a method name such as ``"nrtl"``. ``None`` is
            Peng-Robinson, which suits water with hydrocarbons better than it suits
            polar liquids.
        tol: Convergence tolerance on the logarithms of the K-values.
        max_iter: Iteration cap.

    Returns:
        The vapor, the two liquids (richest in the first component first), the duty, and
        the report. A feed that isn't three-phase at ``(t, p)`` is ``INFEASIBLE``. If
        the report says that the flash failed, the rest is only the best attempt.

    Raises:
        ValueError: If ``p`` exceeds the feed pressure.
    """
    return _split_three_phases(feed, t, p, model, tol, max_iter, duty=True, check=False)


def three_phase_flash(
    feed: Stream,
    t: ArrayLike,
    p: ArrayLike,
    *,
    model: Model = None,
    tol: float = 1e-11,
    max_iter: int = 300,
) -> tuple[Stream, Stream, Stream]:
    """Vapor-liquid-liquid (V-L-L) flash of ``feed`` at temperature ``t`` and pressure ``p``.

    See `three_phase_flash_with_info` for the arguments, the duty, and the report.

    Args:
        feed: Inlet stream.
        t: Temperature (K).
        p: Pressure (Pa).
        model: Property package or method name.
        tol: Largest residual in ``ln K``.
        max_iter: Largest number of iterations.

    Returns:
        ``(vapor, liquid_i, liquid_ii)``, with the liquid richer in the first component
        first.

    Raises:
        ValueError: If ``p`` exceeds the feed pressure.
        ConvergenceError: If an eager flash fails, or the feed isn't three-phase.
    """
    return _split_three_phases(feed, t, p, model, tol, max_iter, duty=False, check=True).outlets


__all__ = [
    "DecanterResult",
    "ThreePhaseFlashResult",
    "decanter",
    "decanter_with_info",
    "three_phase_flash",
    "three_phase_flash_with_info",
]
