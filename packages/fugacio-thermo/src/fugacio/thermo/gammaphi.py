"""Gamma-phi vapor-liquid equilibrium (activity-coefficient liquid model).

The cubic-EOS flash in `fugacio.thermo.equilibrium` describes both phases
with one equation of state (the *phi-phi* approach). For the low-pressure, polar,
strongly non-ideal mixtures that dominate real separations (ethanol/water and
other azeotropes, alcohol/ketone/water systems), a cubic EOS with zero binary
interaction parameters is simply the wrong tool. The standard answer is the
*gamma-phi* approach: model the liquid with an activity-coefficient model and the
vapor with an equation of state (or as an ideal gas at low pressure).

Equilibrium equates the component fugacities

    x_i gamma_i(x, T) f_i^{0,L}(T, P) = y_i phi_i^V(y, T, P) P

so the K-values are

    K_i = y_i / x_i = gamma_i f_i^{0,L} / (phi_i^V P).

With an ideal vapor (``phi^V = 1``) and the plain saturation reference
(``f^{0,L} = Psat``), this collapses to modified Raoult's law
``K_i = gamma_i Psat_i / P``, enough to reproduce azeotropes that the
zero-``kij`` cubic cannot. The richer reference (saturation fugacity coefficient +
Poynting, see `fugacio.thermo.reference`) and an EOS vapor are available via
keyword flags.

The saturation-based reference exists only below each component's critical
temperature. Every calculation here reports ``OUT_OF_DOMAIN`` when a component
present in the relevant phase is supercritical, instead of returning a number
built on an extrapolated vapor pressure; absent components are harmless.

Vapor pressures come from ``vapor_pressure`` (see
`fugacio.thermo.vapor_pressure.vapor_pressures_for`). Pass it: the parameters of an
activity model were fitted together with measured vapor pressures, and an estimate
that's 5% off moves an azeotrope by several mole percent.

Each routine has a checked ``_with_info`` form and a value-only form that
returns NaN on failure. Converged results are differentiable end-to-end with
respect to ``T``, ``P``, composition, *and* the activity-model parameters, which
turns parameter regression (`fugacio.thermo.regression`) into plain gradient
descent.
"""

from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp
from jax import Array, lax

from fugacio.thermo._kernel import compile_function
from fugacio.thermo._saturation import mole_fractions
from fugacio.thermo._shapes import checks_fractions
from fugacio.thermo.activity.models import ActivityModel
from fugacio.thermo.diagnostics import SolveReport, SolveStatus, nan_unless_converged, with_status
from fugacio.thermo.eos import PR, CubicEOS, ln_phi_mixture, vapor_limit_pressure
from fugacio.thermo.equilibrium import (
    FlashResult,
    FlashSolveResult,
    SaturationResult,
    SaturationSolveResult,
    input_report,
    solve_flash,
)
from fugacio.thermo.implicit import fixed_point_with_info, gate_tree, scanned_root_with_info
from fugacio.thermo.reference import ln_liquid_reference_fugacity
from fugacio.thermo.vapor_pressure import VaporPressure, given_or_estimated, settle_vapor_pressure

ArrayLike = Array | float

#: Arguments of the functions here that are part of a compiled program.
GAMMA_OPTIONS = (
    "eos",
    "vapor",
    "poynting",
    "phi_saturation",
    "tol",
    "max_iter",
    "inner_iter",
)


def vapor_pressure_limit(
    eos: CubicEOS,
    t: ArrayLike,
    p: ArrayLike,
    y: Array,
    tc: Array,
    pc: Array,
    omega: Array,
    kij: Array | None,
    condensable: Array,
) -> Array:
    """The pressure at which to evaluate a cubic vapor beside an activity model's liquid.

    It's ``p`` as long as the equation has a vapor. Above that pressure, its only root is a
    liquid, which the activity model describes already. Taken for a vapor, it would compete
    with that liquid, and win or lose by the error of the cubic equation. So the fugacity
    coefficients stay at their last values, and the vapor's fugacity keeps rising with
    pressure. A dense phase that's mostly dissolved gases, such as liquid carbon dioxide
    beside water, has no other description, and it keeps the equation's root.

    Args:
        eos: Cubic equation of state.
        t: Temperature (K).
        p: Pressure (Pa).
        y: Vapor mole fractions, shape ``(n,)``.
        tc: Critical temperatures (K).
        pc: Critical pressures (Pa).
        omega: Acentric factors.
        kij: Binary interaction matrix of the cubic equation.
        condensable: Which components the activity model describes as liquids.

    Returns:
        The pressure (Pa), which is never above ``p``.
    """
    p = jnp.asarray(p, dtype=float)
    limit = vapor_limit_pressure(eos, t, y, tc, pc, omega, kij=kij)
    liquid = jnp.sum(jnp.where(condensable, y, 0.0)) > 0.5 * jnp.sum(y)
    return jnp.where(liquid & (limit < p), limit, p)


def _vapor_phase(
    eos: CubicEOS,
    t: ArrayLike,
    p: ArrayLike,
    y: Array,
    tc: Array,
    pc: Array,
    omega: Array,
    kij: Array | None,
    vapor: str,
    condensable: Array,
) -> tuple[Array, Array]:
    """``(ln phi, Z)`` of the vapor: zeros and one for an ideal gas."""
    if vapor == "ideal":
        return jnp.zeros_like(jnp.asarray(y)), jnp.asarray(1.0)
    if vapor == "eos":
        limit = vapor_pressure_limit(eos, t, p, y, tc, pc, omega, kij, condensable)
        ln_phi, z = ln_phi_mixture(eos, t, limit, y, tc, pc, omega, phase="vapor", kij=kij)
        return ln_phi, z * limit / p
    raise ValueError(f"unknown vapor model {vapor!r}; use 'ideal' or 'eos'")


def reference_domain(t: ArrayLike, composition: Array, vapor_pressure: VaporPressure) -> Array:
    """Whether every component present in ``composition`` has a vapor pressure at ``t``.

    Args:
        t: Temperature (K).
        composition: Mole fractions, shape ``(n,)``.
        vapor_pressure: Vapor pressures of the components.

    Returns:
        Whether they do.
    """
    present = jnp.asarray(composition) > 0
    return lax.stop_gradient(jnp.all(jnp.where(present, vapor_pressure.exists(t), True)))


@checks_fractions
def gamma_phi_k_values(
    model: ActivityModel,
    t: ArrayLike,
    p: ArrayLike,
    x: Array,
    y: Array,
    tc: Array,
    pc: Array,
    omega: Array,
    *,
    eos: CubicEOS = PR,
    kij: Array | None = None,
    vapor: str = "ideal",
    poynting: bool = False,
    phi_saturation: bool = False,
    vapor_pressure: VaporPressure | None = None,
) -> Array:
    """Gamma-phi K-values ``K_i = gamma_i f_i^{0,L} / (phi_i^V P)``.

    Args:
        model: Liquid activity-coefficient model.
        t: Temperature (K).
        p: Pressure (Pa).
        x: Liquid mole fractions.
        y: Vapor mole fractions (only matters for an EOS vapor).
        tc: Component critical temperatures (K).
        pc: Component critical pressures (Pa).
        omega: Component acentric factors.
        eos: Cubic EOS for the saturation reference and (if selected) the vapor.
        kij: Optional binary interaction matrix for the vapor EOS.
        vapor: ``"ideal"`` (phi^V = 1) or ``"eos"``.
        poynting: Include the Poynting pressure correction in the reference.
        phi_saturation: Include the saturation fugacity coefficient in the reference.
        vapor_pressure: Vapor pressures of the components. ``None`` estimates them from the
            critical constants, with a warning.

    Returns:
        K-values aligned with ``x``. Supercritical components carry values built
        on an extrapolated vapor pressure; see `reference_domain`.
    """
    vapor_pressure = given_or_estimated(vapor_pressure, tc, pc, omega)
    ln_phi_l, ln_phi_v, _ = _phase_fugacities(
        model, t, p, x, y, tc, pc, omega, vapor_pressure, eos, kij, vapor, poynting, phi_saturation
    )
    return jnp.exp(ln_phi_l - ln_phi_v)


def _phase_fugacities(
    model: ActivityModel,
    t: ArrayLike,
    p: ArrayLike,
    x: Array,
    y: Array,
    tc: Array,
    pc: Array,
    omega: Array,
    vapor_pressure: VaporPressure,
    eos: CubicEOS,
    kij: Array | None,
    vapor: str,
    poynting: bool,
    phi_saturation: bool,
) -> tuple[Array, Array, Array]:
    """``ln phi`` of the liquid and of the vapor, and the vapor's compressibility factor.

    The liquid's fugacity coefficient is ``gamma_i f_i^{0,L} / P``.
    """
    ln_f_ref = ln_liquid_reference_fugacity(
        vapor_pressure, t, p, omega, eos=eos, poynting=poynting, phi_saturation=phi_saturation
    )
    ln_phi_v, z_v = _vapor_phase(
        eos, t, p, y, tc, pc, omega, kij, vapor, vapor_pressure.condensable
    )
    return model.ln_gamma(x, t) + ln_f_ref - jnp.log(p), ln_phi_v, z_v


def _domain_report(
    report: SolveReport, t: ArrayLike, composition: Array, vapor_pressure: VaporPressure
) -> SolveReport:
    """Mark a report out of domain when a present component lacks a reference."""
    valid = reference_domain(t, composition, vapor_pressure)
    return with_status(report, ~valid, SolveStatus.OUT_OF_DOMAIN)


@compile_function(
    "eos", "vapor", "poynting", "phi_saturation", "tol", "max_iter", prepare=settle_vapor_pressure
)
def bubble_pressure_gamma_with_info(
    model: ActivityModel,
    t: ArrayLike,
    x: Array,
    tc: Array,
    pc: Array,
    omega: Array,
    *,
    eos: CubicEOS = PR,
    kij: Array | None = None,
    vapor: str = "ideal",
    poynting: bool = False,
    phi_saturation: bool = False,
    vapor_pressure: VaporPressure | None = None,
    tol: float = 1e-12,
    max_iter: int = 200,
) -> SaturationSolveResult:
    """Bubble-point pressure and incipient vapor composition at fixed ``T``, ``x``.

    Solved as a coupled fixed point in ``(ln P, y)``: K-values give an unnormalized
    vapor ``y* = K x`` whose sum scales the pressure until it is one.

    Args:
        model: Liquid activity model.
        t: Temperature (K).
        x: Liquid mole fractions, shape ``(n,)``.
        tc: Critical temperatures (K).
        pc: Critical pressures (Pa).
        omega: Acentric factors.
        eos: Cubic equation of state for an EOS vapor and for the corrections.
        kij: Binary interaction matrix of the cubic equation, shape ``(n, n)``. ``None``
            means zeros.
        vapor: ``"ideal"`` for an ideal-gas vapor, or ``"eos"`` for one from ``eos``.
        poynting: Whether to correct the liquid for pressures above its vapor pressure.
        phi_saturation: Whether to correct the liquid for its vapor's nonideality at saturation.
        vapor_pressure: Vapor pressures of the components. ``None`` estimates them from the
            critical constants, with a warning.
        tol: Convergence tolerance.
        max_iter: Largest number of iterations.

    Returns:
        The pressure (Pa) and the incipient composition, with a report.
    """
    x, given = mole_fractions(jnp.asarray(x, dtype=float)), x
    source = given_or_estimated(vapor_pressure, tc, pc, omega)
    psat = source.pressure(t)
    gamma0 = jnp.exp(model.ln_gamma(x, t))
    p0 = jnp.sum(x * gamma0 * psat)
    y0 = x * gamma0 * psat / p0
    state0 = jnp.concatenate([jnp.log(p0)[None], y0])
    theta = (model, jnp.asarray(t, dtype=float), x, tc, pc, omega, source)

    def g(state: Array, theta: Any) -> Array:
        model_, t_, x_, tc_, pc_, omega_, source_ = theta
        p = jnp.exp(state[0])
        y = state[1:]
        k = gamma_phi_k_values(
            model_,
            t_,
            p,
            x_,
            y,
            tc_,
            pc_,
            omega_,
            eos=eos,
            kij=kij,
            vapor=vapor,
            poynting=poynting,
            phi_saturation=phi_saturation,
            vapor_pressure=source_,
        )
        y_unnorm = k * x_
        s = jnp.sum(y_unnorm)
        return jnp.concatenate([(state[0] + jnp.log(s))[None], y_unnorm / s])

    solved = fixed_point_with_info(g, theta, state0, tol, max_iter)
    report = _domain_report(solved.report, t, x, source)
    report = with_status(report, ~input_report(t, 1.0, given), SolveStatus.INVALID_INPUT)
    value = SaturationResult(jnp.exp(solved.value[0]), solved.value[1:])
    return SaturationSolveResult(gate_tree(value, report.converged, theta), report)


def bubble_pressure_gamma(
    model: ActivityModel, t: ArrayLike, x: Array, *args: Any, **kwargs: Any
) -> SaturationResult:
    """Bubble pressure and incipient vapor ``(P, y)``; NaN on failure.

    Args:
        model: Liquid activity model.
        t: Temperature (K).
        x: Liquid mole fractions, shape ``(n,)``.
        *args: Component constants ``tc``, ``pc``, and ``omega``, as in the ``_with_info`` form.
        **kwargs: Options of the ``_with_info`` form.

    Returns:
        The pressure (Pa) and the incipient composition.
    """
    solved = bubble_pressure_gamma_with_info(model, t, x, *args, **kwargs)
    return nan_unless_converged(solved.value, solved.report)


@compile_function(
    "eos", "vapor", "poynting", "phi_saturation", "tol", "max_iter", prepare=settle_vapor_pressure
)
def dew_pressure_gamma_with_info(
    model: ActivityModel,
    t: ArrayLike,
    y: Array,
    tc: Array,
    pc: Array,
    omega: Array,
    *,
    eos: CubicEOS = PR,
    kij: Array | None = None,
    vapor: str = "ideal",
    poynting: bool = False,
    phi_saturation: bool = False,
    vapor_pressure: VaporPressure | None = None,
    tol: float = 1e-12,
    max_iter: int = 200,
) -> SaturationSolveResult:
    """Dew-point pressure and incipient liquid composition at fixed ``T``, ``y``.

    Coupled fixed point in ``(ln P, x)``: with ``x_i = y_i / K_i`` (and the
    activity coefficients re-evaluated at the updated ``x``), the pressure is
    scaled until the liquid sums to one.

    Args:
        model: Liquid activity model.
        t: Temperature (K).
        y: Vapor mole fractions, shape ``(n,)``.
        tc: Critical temperatures (K).
        pc: Critical pressures (Pa).
        omega: Acentric factors.
        eos: Cubic equation of state for an EOS vapor and for the corrections.
        kij: Binary interaction matrix of the cubic equation, shape ``(n, n)``. ``None``
            means zeros.
        vapor: ``"ideal"`` for an ideal-gas vapor, or ``"eos"`` for one from ``eos``.
        poynting: Whether to correct the liquid for pressures above its vapor pressure.
        phi_saturation: Whether to correct the liquid for its vapor's nonideality at saturation.
        vapor_pressure: Vapor pressures of the components. ``None`` estimates them from the
            critical constants, with a warning.
        tol: Convergence tolerance.
        max_iter: Largest number of iterations.

    Returns:
        The pressure (Pa) and the incipient composition, with a report.
    """
    y, given = mole_fractions(jnp.asarray(y, dtype=float)), y
    source = given_or_estimated(vapor_pressure, tc, pc, omega)
    psat = source.pressure(t)
    p0 = 1.0 / jnp.sum(y / psat)
    x0 = y * p0 / psat
    x0 = x0 / jnp.sum(x0)
    state0 = jnp.concatenate([jnp.log(p0)[None], x0])
    theta = (model, jnp.asarray(t, dtype=float), y, tc, pc, omega, source)

    def g(state: Array, theta: Any) -> Array:
        model_, t_, y_, tc_, pc_, omega_, source_ = theta
        p = jnp.exp(state[0])
        x = state[1:]
        k = gamma_phi_k_values(
            model_,
            t_,
            p,
            x,
            y_,
            tc_,
            pc_,
            omega_,
            eos=eos,
            kij=kij,
            vapor=vapor,
            poynting=poynting,
            phi_saturation=phi_saturation,
            vapor_pressure=source_,
        )
        x_unnorm = y_ / k
        s = jnp.sum(x_unnorm)
        return jnp.concatenate([(state[0] - jnp.log(s))[None], x_unnorm / s])

    solved = fixed_point_with_info(g, theta, state0, tol, max_iter)
    report = _domain_report(solved.report, t, y, source)
    report = with_status(report, ~input_report(t, 1.0, given), SolveStatus.INVALID_INPUT)
    value = SaturationResult(jnp.exp(solved.value[0]), solved.value[1:])
    return SaturationSolveResult(gate_tree(value, report.converged, theta), report)


def dew_pressure_gamma(
    model: ActivityModel, t: ArrayLike, y: Array, *args: Any, **kwargs: Any
) -> SaturationResult:
    """Dew pressure and incipient liquid ``(P, x)``; NaN on failure.

    Args:
        model: Liquid activity model.
        t: Temperature (K).
        y: Vapor mole fractions, shape ``(n,)``.
        *args: Component constants ``tc``, ``pc``, and ``omega``, as in the ``_with_info`` form.
        **kwargs: Options of the ``_with_info`` form.

    Returns:
        The pressure (Pa) and the incipient composition.
    """
    solved = dew_pressure_gamma_with_info(model, t, y, *args, **kwargs)
    return nan_unless_converged(solved.value, solved.report)


def default_temperature_bracket(tc: Array, composition: Array) -> tuple[Array, Array]:
    """A saturation-temperature bracket from the present components' critical points.

    ``[0.2 min Tc, max Tc]`` over the components present in ``composition``: wide
    enough for cryogenic and heavy systems, and scanned for the first finite
    sign change rather than assumed valid.

    Args:
        tc: Critical temperatures (K).
        composition: Mole fractions, shape ``(n,)``.

    Returns:
        ``(lowest, highest)`` temperature (K).
    """
    present = jnp.asarray(composition) > 0
    tc = jnp.asarray(tc)
    lo = 0.2 * jnp.min(jnp.where(present, tc, jnp.inf))
    hi = jnp.max(jnp.where(present, tc, -jnp.inf))
    return jax.lax.stop_gradient(lo), jax.lax.stop_gradient(hi)


def reference_temperature_bracket(
    vapor_pressure: VaporPressure, composition: Array
) -> tuple[Array, Array]:
    """`default_temperature_bracket`, up to where a present component has no vapor pressure.

    Args:
        vapor_pressure: Vapor pressures of the components.
        composition: Mole fractions, shape ``(n,)``.

    Returns:
        ``(lowest, highest)`` temperature (K).
    """
    lo, hi = default_temperature_bracket(vapor_pressure.tc, composition)
    liquid = (jnp.asarray(composition) > 0) & vapor_pressure.condensable
    first = jnp.min(jnp.where(liquid, vapor_pressure.tc, jnp.inf))
    return lo, jnp.minimum(hi, (1.0 - 1e-9) * jax.lax.stop_gradient(first))


def _search_report(report: SolveReport, t_max: ArrayLike | None) -> SolveReport:
    """Say why a temperature search found no root: the end of the model, or of the bracket."""
    status = SolveStatus.OUT_OF_DOMAIN if t_max is None else SolveStatus.INFEASIBLE
    return with_status(report, report.status == SolveStatus.INVALID_INPUT, status)


def _incipient_vapor(
    model_: Any,
    t: Array,
    p_: Array,
    x_: Array,
    tc_: Array,
    pc_: Array,
    omega_: Array,
    source_: VaporPressure,
    options: dict[str, Any],
    inner_iter: int,
) -> Array:
    """Incipient vapor at ``(T, P, x)``, settled by ``inner_iter`` sweeps for an EOS vapor."""

    def step(_: int, y_cur: Array) -> Array:
        k = gamma_phi_k_values(
            model_, t, p_, x_, y_cur, tc_, pc_, omega_, vapor_pressure=source_, **options
        )
        yn = k * x_
        return yn / jnp.sum(yn)

    return jax.lax.fori_loop(0, inner_iter, step, step(0, x_))


@compile_function(
    "eos",
    "vapor",
    "poynting",
    "phi_saturation",
    "tol",
    "max_iter",
    "inner_iter",
    prepare=settle_vapor_pressure,
)
def bubble_temperature_gamma_with_info(
    model: ActivityModel,
    p: ArrayLike,
    x: Array,
    tc: Array,
    pc: Array,
    omega: Array,
    *,
    eos: CubicEOS = PR,
    kij: Array | None = None,
    vapor: str = "ideal",
    poynting: bool = False,
    phi_saturation: bool = False,
    vapor_pressure: VaporPressure | None = None,
    t_min: ArrayLike | None = None,
    t_max: ArrayLike | None = None,
    tol: float = 1e-9,
    max_iter: int = 200,
    inner_iter: int | None = None,
) -> SaturationSolveResult:
    """Bubble-point temperature and incipient vapor at fixed ``P``, ``x``.

    The bubble temperature is the root of ``sum_i K_i(T) x_i = 1`` (monotone in
    ``T``), located by `fugacio.thermo.implicit.scanned_root_with_info` on
    ``[t_min, t_max]`` (by default `reference_temperature_bracket`) and
    differentiated by the implicit function theorem. For an EOS vapor the
    incipient ``y`` is settled by ``inner_iter`` sweeps (default 30) at every
    trial temperature; an ideal vapor needs none.

    Args:
        model: Liquid activity model.
        p: Pressure (Pa).
        x: Liquid mole fractions, shape ``(n,)``.
        tc: Critical temperatures (K).
        pc: Critical pressures (Pa).
        omega: Acentric factors.
        eos: Cubic equation of state for an EOS vapor and for the corrections.
        kij: Binary interaction matrix of the cubic equation, shape ``(n, n)``. ``None``
            means zeros.
        vapor: ``"ideal"`` for an ideal-gas vapor, or ``"eos"`` for one from ``eos``.
        poynting: Whether to correct the liquid for pressures above its vapor pressure.
        phi_saturation: Whether to correct the liquid for its vapor's nonideality at saturation.
        vapor_pressure: Vapor pressures of the components. ``None`` estimates them from the
            critical constants, with a warning.
        t_min: Lower end of the search (K). Defaults to `reference_temperature_bracket`.
        t_max: Upper end of the search (K).
        tol: Convergence tolerance.
        max_iter: Largest number of iterations.
        inner_iter: Sweeps that settle an EOS vapor's composition at each trial temperature.

    Returns:
        The temperature (K) and the incipient composition, with a report.
    """
    x, given = mole_fractions(jnp.asarray(x, dtype=float)), x
    source = given_or_estimated(vapor_pressure, tc, pc, omega)
    options: dict[str, Any] = {
        "eos": eos,
        "kij": kij,
        "vapor": vapor,
        "poynting": poynting,
        "phi_saturation": phi_saturation,
    }
    sweeps = (0 if vapor == "ideal" else 30) if inner_iter is None else inner_iter
    lo, hi = reference_temperature_bracket(source, x)
    lo = lo if t_min is None else jnp.asarray(t_min, dtype=float)
    hi = hi if t_max is None else jnp.asarray(t_max, dtype=float)

    def residual(t: Array, params: Any) -> Array:
        model_, p_, x_, tc_, pc_, omega_, source_ = params
        y = _incipient_vapor(model_, t, p_, x_, tc_, pc_, omega_, source_, options, sweeps)
        k = gamma_phi_k_values(
            model_, t, p_, x_, y, tc_, pc_, omega_, vapor_pressure=source_, **options
        )
        # Undefined wherever a present component has no saturation reference.
        valid = reference_domain(t, x_, source_)
        return jnp.where(valid, jnp.log(jnp.sum(k * x_)), jnp.nan)

    params = (model, jnp.asarray(p, dtype=float), x, tc, pc, omega, source)
    solved = scanned_root_with_info(residual, params, lo, hi, tol, max_iter)
    t_star = solved.value
    y = _incipient_vapor(
        model, t_star, jnp.asarray(p, dtype=float), x, tc, pc, omega, source, options, sweeps
    )
    report = _domain_report(_search_report(solved.report, t_max), t_star, x, source)
    report = with_status(report, ~input_report(1.0, p, given), SolveStatus.INVALID_INPUT)
    value = SaturationResult(t_star, y)
    return SaturationSolveResult(gate_tree(value, report.converged, params), report)


def bubble_temperature_gamma(
    model: ActivityModel, p: ArrayLike, x: Array, *args: Any, **kwargs: Any
) -> SaturationResult:
    """Bubble temperature and incipient vapor ``(T, y)``; NaN on failure.

    Args:
        model: Liquid activity model.
        p: Pressure (Pa).
        x: Liquid mole fractions, shape ``(n,)``.
        *args: Component constants ``tc``, ``pc``, and ``omega``, as in the ``_with_info`` form.
        **kwargs: Options of the ``_with_info`` form.

    Returns:
        The temperature (K) and the incipient composition.
    """
    solved = bubble_temperature_gamma_with_info(model, p, x, *args, **kwargs)
    return nan_unless_converged(solved.value, solved.report)


@compile_function(
    "eos",
    "vapor",
    "poynting",
    "phi_saturation",
    "tol",
    "max_iter",
    "inner_iter",
    prepare=settle_vapor_pressure,
)
def dew_temperature_gamma_with_info(
    model: ActivityModel,
    p: ArrayLike,
    y: Array,
    tc: Array,
    pc: Array,
    omega: Array,
    *,
    eos: CubicEOS = PR,
    kij: Array | None = None,
    vapor: str = "ideal",
    poynting: bool = False,
    phi_saturation: bool = False,
    vapor_pressure: VaporPressure | None = None,
    t_min: ArrayLike | None = None,
    t_max: ArrayLike | None = None,
    tol: float = 1e-9,
    max_iter: int = 200,
    inner_iter: int = 30,
) -> SaturationSolveResult:
    """Dew-point temperature and incipient liquid at fixed ``P``, ``y``.

    Root of ``sum_i (y_i / K_i(T)) = 1`` in ``T`` with an inner sweep that settles
    the incipient liquid ``x`` (on which the activity coefficients depend) at each
    trial temperature, on a scanned bracket (see
    `bubble_temperature_gamma_with_info`).

    Args:
        model: Liquid activity model.
        p: Pressure (Pa).
        y: Vapor mole fractions, shape ``(n,)``.
        tc: Critical temperatures (K).
        pc: Critical pressures (Pa).
        omega: Acentric factors.
        eos: Cubic equation of state for an EOS vapor and for the corrections.
        kij: Binary interaction matrix of the cubic equation, shape ``(n, n)``. ``None``
            means zeros.
        vapor: ``"ideal"`` for an ideal-gas vapor, or ``"eos"`` for one from ``eos``.
        poynting: Whether to correct the liquid for pressures above its vapor pressure.
        phi_saturation: Whether to correct the liquid for its vapor's nonideality at saturation.
        vapor_pressure: Vapor pressures of the components. ``None`` estimates them from the
            critical constants, with a warning.
        t_min: Lower end of the search (K). Defaults to `reference_temperature_bracket`.
        t_max: Upper end of the search (K).
        tol: Convergence tolerance.
        max_iter: Largest number of iterations.
        inner_iter: Sweeps that settle an EOS vapor's composition at each trial temperature.

    Returns:
        The temperature (K) and the incipient composition, with a report.
    """
    y, given = mole_fractions(jnp.asarray(y, dtype=float)), y
    source = given_or_estimated(vapor_pressure, tc, pc, omega)
    options: dict[str, Any] = {
        "eos": eos,
        "kij": kij,
        "vapor": vapor,
        "poynting": poynting,
        "phi_saturation": phi_saturation,
    }
    lo, hi = reference_temperature_bracket(source, y)
    lo = lo if t_min is None else jnp.asarray(t_min, dtype=float)
    hi = hi if t_max is None else jnp.asarray(t_max, dtype=float)

    def liquid_at(t: Array, params: Any) -> Array:
        model_, p_, y_, tc_, pc_, omega_, source_ = params
        psat = source_.pressure(t)
        x = y_ * (1.0 / jnp.sum(y_ / psat)) / psat
        x = x / jnp.sum(x)

        def step(_: int, x_cur: Array) -> Array:
            k = gamma_phi_k_values(
                model_, t, p_, x_cur, y_, tc_, pc_, omega_, vapor_pressure=source_, **options
            )
            xn = y_ / k
            return xn / jnp.sum(xn)

        return jax.lax.fori_loop(0, inner_iter, step, x)

    def residual(t: Array, params: Any) -> Array:
        model_, p_, y_, tc_, pc_, omega_, source_ = params
        x = liquid_at(t, params)
        k = gamma_phi_k_values(
            model_, t, p_, x, y_, tc_, pc_, omega_, vapor_pressure=source_, **options
        )
        valid = reference_domain(t, y_, source_)
        # ln(sum y/K) decreases with T; negate it so the root is a rising crossing.
        return jnp.where(valid, -jnp.log(jnp.sum(y_ / k)), jnp.nan)

    params = (model, jnp.asarray(p, dtype=float), y, tc, pc, omega, source)
    solved = scanned_root_with_info(residual, params, lo, hi, tol, max_iter)
    t_star = solved.value
    x = liquid_at(t_star, params)
    report = _domain_report(_search_report(solved.report, t_max), t_star, y, source)
    report = with_status(report, ~input_report(1.0, p, given), SolveStatus.INVALID_INPUT)
    value = SaturationResult(t_star, x)
    return SaturationSolveResult(gate_tree(value, report.converged, params), report)


def dew_temperature_gamma(
    model: ActivityModel, p: ArrayLike, y: Array, *args: Any, **kwargs: Any
) -> SaturationResult:
    """Dew temperature and incipient liquid ``(T, x)``; NaN on failure.

    Args:
        model: Liquid activity model.
        p: Pressure (Pa).
        y: Vapor mole fractions, shape ``(n,)``.
        *args: Component constants ``tc``, ``pc``, and ``omega``, as in the ``_with_info`` form.
        **kwargs: Options of the ``_with_info`` form.

    Returns:
        The temperature (K) and the incipient composition.
    """
    solved = dew_temperature_gamma_with_info(model, p, y, *args, **kwargs)
    return nan_unless_converged(solved.value, solved.report)


def flash_pt_gamma(
    model: ActivityModel, t: ArrayLike, p: ArrayLike, z: Array, *args: Any, **kwargs: Any
) -> FlashResult:
    """Isothermal flash value; NaN when `flash_pt_gamma_with_info` reports failure.

    Args:
        model: Liquid activity model.
        t: Temperature (K).
        p: Pressure (Pa).
        z: Overall mole fractions, shape ``(n,)``.
        *args: Component constants ``tc``, ``pc``, and ``omega``, as in the ``_with_info`` form.
        **kwargs: Options of the ``_with_info`` form.

    Returns:
        The vapor fraction, the phase compositions, and the K-values.
    """
    solved = flash_pt_gamma_with_info(model, t, p, z, *args, **kwargs)
    return nan_unless_converged(solved.value, solved.report)


@compile_function(
    "eos", "vapor", "poynting", "phi_saturation", "tol", "max_iter", prepare=settle_vapor_pressure
)
def flash_pt_gamma_with_info(
    model: ActivityModel,
    t: ArrayLike,
    p: ArrayLike,
    z: Array,
    tc: Array,
    pc: Array,
    omega: Array,
    *,
    eos: CubicEOS = PR,
    kij: Array | None = None,
    vapor: str = "ideal",
    poynting: bool = False,
    phi_saturation: bool = False,
    vapor_pressure: VaporPressure | None = None,
    tol: float = 1e-12,
    max_iter: int = 300,
) -> FlashSolveResult:
    """Isothermal-isobaric gamma-phi flash by successive substitution.

    Iterates the gamma-phi K-values to a fixed point in ``ln K`` with the
    Rachford-Rice material balance closing the phase split at each step, from more than
    one starting liquid if necessary (`fugacio.thermo.equilibrium.solve_flash`). The
    converged ``beta``, ``x``, ``y`` are differentiable with respect to
    ``(T, P, z)`` and the activity-model parameters. A present supercritical
    component is ``OUT_OF_DOMAIN``.

    Args:
        model: Liquid activity model.
        t: Temperature (K).
        p: Pressure (Pa).
        z: Overall mole fractions, shape ``(n,)``.
        tc: Critical temperatures (K).
        pc: Critical pressures (Pa).
        omega: Acentric factors.
        eos: Cubic equation of state for an EOS vapor and for the corrections.
        kij: Binary interaction matrix of the cubic equation, shape ``(n, n)``. ``None``
            means zeros.
        vapor: ``"ideal"`` for an ideal-gas vapor, or ``"eos"`` for one from ``eos``.
        poynting: Whether to correct the liquid for pressures above its vapor pressure.
        phi_saturation: Whether to correct the liquid for its vapor's nonideality at saturation.
        vapor_pressure: Vapor pressures of the components. ``None`` estimates them from the
            critical constants, with a warning.
        tol: Convergence tolerance.
        max_iter: Largest number of iterations.

    Returns:
        The split and its report.
    """
    z = jnp.asarray(z)
    source = given_or_estimated(vapor_pressure, tc, pc, omega)
    psat = source.pressure(t)
    gamma0 = jnp.exp(model.ln_gamma(z, t))
    k0 = gamma0 * psat / jnp.asarray(p)
    theta = (
        model,
        jnp.asarray(t, dtype=float),
        jnp.asarray(p, dtype=float),
        tc,
        pc,
        omega,
        source,
        z,
    )

    def phases(theta: Any, x: Array, y: Array) -> tuple[Array, Array, Array]:
        model_, t_, p_, tc_, pc_, omega_, source_, _ = theta
        return _phase_fugacities(
            model_, t_, p_, x, y, tc_, pc_, omega_, source_, eos, kij, vapor, poynting,
            phi_saturation,
        )  # fmt: skip

    solved = solve_flash(phases, theta, z, k0, lambda beta, _: beta, tol=tol, max_iter=max_iter)
    report = _domain_report(solved.report, t, z, source)
    report = with_status(report, ~input_report(t, p, z), SolveStatus.INVALID_INPUT)
    return FlashSolveResult(gate_tree(solved.value, report.converged, theta), report)
