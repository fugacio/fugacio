"""Two-sided heat exchanger: energy closure, specifications, phase change, gradients.

The exchanger is checked for (1) an exact shared energy balance on both sides,
(2) the equivalence of its specifications (a duty found from ``UA`` reproduces
the ``UA`` a temperature spec required), (3) the minimum-approach spec landing
on the pinch, (4) a condensing steam side showing the saturation plateau in its
temperature curve, (5) the second-law cap on an infeasible request, a duty for
every size when both sides change phase, and (6) the
implicit gradient of the ``UA``-specified duty against a finite difference.
"""

import warnings
from dataclasses import dataclass, replace
from functools import partial
from importlib import import_module
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from fugacio.sim import Stream, heat_exchanger, heater, package_for
from fugacio.sim.heat_exchanger import _curves
from fugacio.sim.properties import enthalpy_flow, molar_enthalpy, vapor_fraction
from fugacio.thermo.acceptance import PhysicalAcceptanceWarning
from fugacio.thermo.diagnostics import ConvergenceError, SolveStatus

C = ("methane", "ethane", "propane")


@pytest.mark.parametrize("compiled", [False, True])
def test_energy_audit_never_differentiates_its_property_calls(monkeypatch, compiled):
    module = import_module("fugacio.sim.heat_exchanger")
    hot = Stream(jnp.array([1.0]), 320.0, 1e5, ("methane",))
    cold = Stream(jnp.array([1.0]), 300.0, 1e5, ("methane",))

    # A simple exact physical solution isolates the diagnostic property calls.
    # The audit must still evaluate their values, but must never request a JVP.
    def solve(pkg_h, pkg_c, hot, cold, q, dp_h, dp_c, **kwargs):
        return (
            q,
            (
                jnp.array([0.0, 1.0]),
                jnp.array([hot.t, hot.t - q]),
                jnp.array([cold.t + q, cold.t]),
                jnp.zeros(1),
                jnp.zeros(1),
            ),
            hot.p - dp_h,
            cold.p - dp_c,
            jnp.zeros(()),
            jnp.asarray(False),
        )

    def outlet(pkg, stream, temperature, pressure, vapor):
        return Stream(stream.n, temperature, pressure, stream.components, jnp.zeros_like(stream.n))

    @jax.custom_jvp
    def audit_enthalpy(stream):
        return stream.t

    @audit_enthalpy.defjvp
    def unsupported_derivative(primals, tangents):
        raise AssertionError("diagnostic enthalpy must not be linearized")

    monkeypatch.setattr(module, "_solve", solve)
    monkeypatch.setattr(module, "_outlet_stream", outlet)
    monkeypatch.setattr(module, "molar_enthalpy", lambda stream, **kwargs: audit_enthalpy(stream))

    def calculate(q):
        result = heat_exchanger(hot, cold, duty=q)
        return jnp.array(
            [result.duty, result.hot_out.t, result.cold_out.t, result.report.residual_norm]
        )

    function = jax.jit(calculate) if compiled else calculate
    value, tangent = jax.jvp(function, (jnp.array(10.0),), (jnp.array(1.0),))
    np.testing.assert_allclose(value, [10.0, 310.0, 310.0, 0.0])
    np.testing.assert_allclose(tangent, [1.0, -1.0, 1.0, 0.0])


@pytest.mark.parametrize("flow", ["counter", "parallel"])
def test_compatible_curve_models_share_a_flash_body_and_keep_both_parameter_derivatives(flow):
    calls = []

    class State(NamedTuple):
        t: jax.Array
        beta: float
        y: jax.Array

    @dataclass
    class Package:
        cp: jax.Array

        def flash_ph(self, pressure, enthalpy, composition, **kwargs):
            calls.append(True)
            t = enthalpy / self.cp + pressure * 0.01 + jnp.sum(composition**2)
            return State(t, 0.5, composition)

    jax.tree_util.register_dataclass(Package, data_fields=["cp"], meta_fields=[])
    hot = Stream(jnp.array([2.0, 8.0]), jnp.array(80.0), jnp.array(3.0), ("a", "b"))
    cold = Stream(jnp.array([7.0, 3.0]), jnp.array(20.0), jnp.array(6.0), ("a", "b"))
    point = jnp.array([2.0, 4.0, 120.0, 90.0, 12.0, 2.0, 5.0])

    def curves(x):
        h, c, *_ = _curves(
            x[4],
            jnp.linspace(0.0, 1.0, 4),
            flow,
            hot,
            cold,
            Package(x[0]),
            Package(x[1]),
            x[2],
            x[3],
            x[5],
            x[6],
        )
        return jnp.concatenate((h, c))

    def expected(x):
        fraction = jnp.linspace(0.0, 1.0, 4)
        cold_fraction = 1 - fraction if flow == "counter" else fraction
        h = (x[2] - fraction * x[4] / 10) / x[0]
        h += (3 + fraction * (x[5] - 3)) * 0.01 + 0.68
        c = (x[3] + cold_fraction * x[4] / 10) / x[1]
        c += (6 + cold_fraction * (x[6] - 6)) * 0.01 + 0.58
        return jnp.concatenate(
            (jnp.where(fraction == 0, 80.0, h), jnp.where(cold_fraction == 0, 20.0, c))
        )

    jax.make_jaxpr(curves)(point)
    assert calls == [True]
    for transform in (lambda f: f, jax.jacfwd, jax.jacrev):
        np.testing.assert_allclose(
            jax.jit(transform(curves))(point), transform(expected)(point), rtol=1e-11, atol=1e-11
        )
    np.testing.assert_allclose(
        jax.jit(jax.hessian(lambda x: jnp.sum(curves(x) ** 2)))(point),
        jax.hessian(lambda x: jnp.sum(expected(x) ** 2))(point),
        rtol=1e-10,
        atol=1e-10,
    )


def _hot() -> Stream:
    return Stream.from_fractions(C, jnp.array([0.2, 0.3, 0.5]), 50.0, 400.0, 30e5)


def _cold() -> Stream:
    return Stream.from_fractions(C, jnp.array([0.7, 0.2, 0.1]), 80.0, 250.0, 25e5)


def test_temperature_spec_closes_both_energy_balances() -> None:
    hot, cold = _hot(), _cold()
    res = heat_exchanger(hot, cold, t_hot_out=330.0)
    assert float(res.hot_out.t) == pytest.approx(330.0, abs=1e-6)
    q_hot = enthalpy_flow(hot) - enthalpy_flow(res.hot_out)
    q_cold = enthalpy_flow(res.cold_out) - enthalpy_flow(cold)
    assert float(q_hot) == pytest.approx(float(res.duty), rel=1e-8)
    assert float(q_cold) == pytest.approx(float(res.duty), rel=1e-8)
    assert jnp.allclose(res.hot_out.n, hot.n) and jnp.allclose(res.cold_out.n, cold.n)
    assert float(res.min_approach) > 0.0
    assert float(res.ua) > 0.0 and float(res.lmtd) == pytest.approx(float(res.duty / res.ua))


def test_pressure_drop_preserves_inlet_endpoints_and_energy() -> None:
    hot, cold = _hot(), _cold()
    res = heat_exchanger(hot, cold, duty=2e5, dp_hot=1e5, dp_cold=2e5, zones=2)
    res.check()
    assert res.hot_curve[0] == hot.t
    assert res.cold_curve[-1] == cold.t
    assert res.hot_out.p == hot.p - 1e5
    assert res.cold_out.p == cold.p - 2e5
    assert enthalpy_flow(hot) - enthalpy_flow(res.hot_out) == pytest.approx(2e5, abs=1e-3)
    assert enthalpy_flow(res.cold_out) - enthalpy_flow(cold) == pytest.approx(2e5, abs=1e-3)


def test_saturated_liquid_inlet_has_a_finite_heat_recovery_sensitivity() -> None:
    comps = ("propane", "n-butane", "n-pentane")
    pkg = package_for(comps)
    composition = jnp.array([0.014, 0.56, 0.426])
    ts, _ = pkg.bubble_temperature(16e5, composition)
    hot = Stream.from_fractions(comps, composition, 59.0, ts, 16e5, phase="liquid")
    cold = Stream.from_fractions(comps, jnp.array([0.4, 0.35, 0.25]), 100.0, 300.0, 16e5)

    def duty(approach):
        return heat_exchanger(hot, cold, min_approach=approach).duty

    derivative = jax.grad(duty)(jnp.asarray(15.0))
    finite_difference = (duty(15.01) - duty(14.99)) / 0.02
    assert float(derivative) == pytest.approx(float(finite_difference), rel=1e-4)


def test_ua_spec_reproduces_the_duty_of_a_temperature_spec() -> None:
    hot, cold = _hot(), _cold()
    ref = heat_exchanger(hot, cold, t_hot_out=330.0)
    rated = heat_exchanger(hot, cold, ua=ref.ua)
    assert float(rated.duty) == pytest.approx(float(ref.duty), rel=1e-6)
    assert float(rated.hot_out.t) == pytest.approx(330.0, abs=1e-4)
    # An area with a coefficient is the same specification.
    sized = heat_exchanger(hot, cold, area=float(ref.ua) / 500.0, u=500.0)
    assert float(sized.duty) == pytest.approx(float(ref.duty), rel=1e-6)
    assert float(sized.area) == pytest.approx(float(ref.ua) / 500.0, rel=1e-6)


def test_min_approach_spec_lands_on_the_pinch() -> None:
    res = heat_exchanger(_hot(), _cold(), min_approach=10.0)
    assert float(res.min_approach) == pytest.approx(10.0, abs=1e-6)
    # The pinch is inside the exchanger, where the hot stream starts to condense.
    assert min(float(res.approach_hot_end), float(res.approach_cold_end)) > 10.1
    finely = heat_exchanger(_hot(), _cold(), duty=res.duty, zones=50)
    assert float(finely.min_approach) == pytest.approx(10.0, abs=1e-3)


def _steam_generator(ua=None, zones=4, t_hot=600.0, p_cold=1e5, check=True):
    """Hot nitrogen that boils water, with the pinch where the boiling starts."""
    hot = Stream(jnp.array([100.0]), t_hot, 2e5, ("nitrogen",))
    cold = Stream(jnp.array([20.0]), 300.0, p_cold, ("water",))
    spec = {"min_approach": 10.0} if ua is None else {"ua": ua}
    return heat_exchanger(hot, cold, zones=zones, check=check, **spec)


def test_the_pinch_where_a_stream_starts_to_boil_is_a_zone_boundary() -> None:
    coarse, fine = _steam_generator(), _steam_generator(zones=40)
    assert float(coarse.min_approach) == pytest.approx(10.0, abs=1e-6)
    assert float(coarse.approach_cold_end) > 30.0 and float(coarse.approach_hot_end) > 30.0
    assert float(coarse.duty) == pytest.approx(float(fine.duty), rel=1e-6)
    assert float(coarse.ua) == pytest.approx(float(fine.ua), rel=5e-3)
    rated = _steam_generator(ua=coarse.ua)
    assert float(rated.duty) == pytest.approx(float(coarse.duty), rel=1e-6)
    at_end = float(coarse.duty_fraction[0]), float(coarse.duty_fraction[-1])
    assert at_end == (0.0, 1.0)


@pytest.mark.parametrize("name", ["t_hot", "p_cold"])
def test_the_derivative_follows_a_pinch_inside_the_exchanger(name: str) -> None:
    def duty(x):
        return _steam_generator(**{name: x}).duty

    x = {"t_hot": 600.0, "p_cold": 1e5}[name]
    step = 1e-4 * x  # The duty's own tolerance would show in a smaller step.
    slope = (duty(x + step) - duty(x - step)) / (2 * step)
    assert float(jax.grad(duty)(x)) == pytest.approx(float(slope), rel=1e-4)


def test_curves_that_cross_between_the_ends_give_a_warning() -> None:
    with pytest.warns(PhysicalAcceptanceWarning, match=r"falls 20\.\d K below .* raise zones"):
        _steam_generator(zones=1)


def test_infeasible_temperature_spec_raises_or_is_capped_by_the_second_law() -> None:
    # The cold stream cannot be heated above the hot inlet; the duty saturates.
    with pytest.raises(ConvergenceError, match="infeasible"):
        heat_exchanger(_hot(), _cold(), t_cold_out=450.0)
    res = heat_exchanger(_hot(), _cold(), t_cold_out=450.0, check=False)
    assert int(res.report.status) == SolveStatus.INFEASIBLE
    assert float(res.cold_out.t) <= 400.0 + 1e-6
    assert float(res.cold_out.t) > 390.0
    assert min(float(res.approach_hot_end), float(res.approach_cold_end)) >= -1e-6
    assert not jnp.isfinite(res.ua) or float(res.ua) > 0.0
    # Compiled code can't raise, so a failure gives NaN with a report.
    compiled = jax.jit(lambda t: heat_exchanger(_hot(), _cold(), t_cold_out=t))(450.0)
    assert int(compiled.report.status) == SolveStatus.INFEASIBLE
    assert jnp.isnan(compiled.duty) and jnp.isnan(compiled.cold_out.t)


def _condensing_pair() -> tuple[Stream, Stream]:
    """Pentane and hexane that condense against the same pair boiling."""
    comps = ("n-pentane", "n-hexane")
    hot = Stream.from_fractions(comps, jnp.array([0.5, 0.5]), 10.0, 420.0, 3e5)
    cold = Stream.from_fractions(comps, jnp.array([0.2, 0.8]), 10.0, 300.0, 3e5)
    return hot, cold


@pytest.mark.parametrize("flow", ["counter", "parallel"])
def test_every_size_has_a_duty_when_both_sides_change_phase(flow) -> None:
    # The curves cross inside the exchanger at the second-law duty, so the size
    # specification must find its root on the near side of an infinite area.
    hot, cold = _condensing_pair()
    results = [
        heat_exchanger(hot, cold, ua=ua, flow=flow, zones=10) for ua in (0.0, 10.0, 5e3, 1e5, 1e9)
    ]
    duties = [float(r.duty) for r in results]
    assert duties[0] == 0.0
    assert duties == sorted(duties)
    assert duties[1] == pytest.approx(10.0 * 120.0, rel=0.01)
    assert all(bool(r.converged) and float(r.min_approach) > -1e-6 for r in results)
    # The size that a duty needs is the size that gives the duty.
    sized = heat_exchanger(hot, cold, duty=duties[2], flow=flow, zones=10)
    assert float(sized.ua) == pytest.approx(5e3, rel=1e-6)
    # An oversized exchanger pinches: ten thousand times the area changes nothing.
    assert duties[4] == pytest.approx(duties[3], rel=1e-2)
    pinched = heat_exchanger(hot, cold, min_approach=0.0, flow=flow, zones=10)
    assert float(pinched.duty) == pytest.approx(duties[4], rel=1e-6)


def test_extreme_specifications_are_met_or_rejected() -> None:
    hot, cold = _hot(), _cold()
    huge = heat_exchanger(hot, cold, ua=1e12)
    cap = heat_exchanger(hot, cold, min_approach=0.0)
    assert float(huge.duty) == pytest.approx(float(cap.duty), rel=1e-6)
    assert float(huge.ua) == 1e12
    assert float(heat_exchanger(hot, cold, duty=0.0).ua) == 0.0
    for spec in ({"ua": -5.0}, {"min_approach": 200.0}, {"min_approach": -3.0}, {"duty": -10.0}):
        with pytest.raises(ConvergenceError, match="infeasible"):
            heat_exchanger(hot, cold, **spec)
    # Heat doesn't flow from the colder stream to the hotter one.
    with pytest.raises(ConvergenceError, match="infeasible"):
        heat_exchanger(cold, hot, ua=1e3)


def test_condensing_steam_side_shows_a_saturation_plateau() -> None:
    steam = Stream.from_fractions(("water",), jnp.array([1.0]), 5.0, 450.0, 5e5)
    process = Stream.from_fractions(C, jnp.array([0.2, 0.3, 0.5]), 50.0, 300.0, 30e5)
    res = heat_exchanger(
        steam, process, t_cold_out=312.0, model_hot=package_for(["water"], "iapws"), zones=6
    )
    t_sat = 424.98  # IAPWS saturation temperature at 5 bar
    plateau = jnp.abs(res.hot_curve - t_sat) < 0.05
    assert int(jnp.sum(plateau)) >= 2, res.hot_curve
    assert float(res.hot_out.t) < t_sat  # condensate is subcooled at the outlet
    assert float(res.cold_out.t) == pytest.approx(312.0, abs=1e-6)


def test_parallel_flow_has_a_smaller_lmtd_than_counter_flow() -> None:
    hot, cold = _hot(), _cold()
    counter = heat_exchanger(hot, cold, duty=2.0e5, flow="counter")
    parallel = heat_exchanger(hot, cold, duty=2.0e5, flow="parallel")
    assert float(parallel.ua) > float(counter.ua)


def test_duty_is_differentiable_in_ua() -> None:
    hot, cold = _hot(), _cold()
    ua0 = 4000.0
    grad = jax.grad(lambda ua: heat_exchanger(hot, cold, ua=ua).duty)(ua0)
    fd = (
        heat_exchanger(hot, cold, ua=ua0 * 1.001).duty
        - heat_exchanger(hot, cold, ua=ua0 * 0.999).duty
    ) / (0.002 * ua0)
    assert float(grad) == pytest.approx(float(fd), rel=1e-4)


def test_specification_validation() -> None:
    with pytest.raises(ValueError, match="exactly one"):
        heat_exchanger(_hot(), _cold())
    with pytest.raises(ValueError, match="exactly one"):
        heat_exchanger(_hot(), _cold(), duty=1.0, ua=1.0)
    with pytest.raises(ValueError, match="coefficient u"):
        heat_exchanger(_hot(), _cold(), area=10.0)
    with pytest.raises(ValueError, match="flow"):
        heat_exchanger(_hot(), _cold(), duty=1.0, flow="cross")


@pytest.mark.parametrize("spec", [{"min_approach": 15.0}, {"ua": 1e3}, {"duty": 0.0}])
def test_an_empty_side_exchanges_nothing(spec) -> None:
    # A recycle that hasn't started yet arrives with no flow, at any temperature.
    components = ("propane", "n-pentane")
    feed = Stream.from_fractions(components, jnp.array([0.5, 0.5]), 10.0, 300.0, 16e5)
    for temperature in (290.0, 300.0, 400.0):
        empty = Stream(jnp.zeros(2), jnp.asarray(temperature), jnp.asarray(16e5), components)
        result = heat_exchanger(empty, feed, **spec)
        assert result.converged and float(result.duty) == 0.0
        assert float(result.cold_out.t) == pytest.approx(300.0)
        assert not jnp.any(result.hot_out.n)
    with pytest.raises(ConvergenceError):
        heat_exchanger(empty, feed, t_cold_out=350.0)


@pytest.mark.parametrize(
    ("names", "method", "p"),
    [(("propane", "n-butane"), "pr", 8e5), (("ethanol", "water"), "nrtl", 101_325.0)],
)
@pytest.mark.parametrize("index", [0, 1])
@pytest.mark.parametrize("impurity", [0.0, 1e-8, 1e-4])
def test_a_nearly_pure_stream_condenses_partly(names, method, p, index, impurity):
    pkg = package_for(names, method)
    z = jnp.array([1.0 - impurity, impurity])
    z = z if index == 0 else z[::-1]
    vapor = Stream.from_fractions(names, z, 2.0, 400.0, p)
    cold = Stream.from_fractions(names, jnp.array([0.5, 0.5]), 20.0, 250.0, 2e6)
    boiling = pkg.bubble_temperature(p, jnp.clip(z, 1e-9, 1.0)).value
    phases = [pkg.enthalpy(boiling, p, z, phase=phase) for phase in ("liquid", "vapor")]
    duty = 2.0 * (molar_enthalpy(vapor, model=pkg) - (0.7 * phases[0] + 0.3 * phases[1]))

    exchanger = heat_exchanger(vapor, cold, duty=duty, zones=3, model=pkg)
    cooled = heater(vapor, duty=-duty, model=pkg)[0]
    for outlet in (exchanger.hot_out, cooled):
        assert float(vapor_fraction(outlet, model=pkg)) == pytest.approx(0.3, abs=1e-3)
        assert float(outlet.t) == pytest.approx(float(boiling), abs=0.1)
    heated = heater(cooled, duty=duty, model=pkg)[0]
    assert float(heated.t) == pytest.approx(400.0, abs=1e-5)

    def liquid(q):
        result = heat_exchanger(vapor, cold, duty=q, zones=3, model=pkg)
        return 2.0 - jnp.sum(result.hot_out.vapor_n)

    # A pure fluid condenses at the rate of the duty over its latent heat.
    latent = float(phases[1] - phases[0])
    assert float(jax.grad(liquid)(duty)) == pytest.approx(1.0 / latent, rel=20 * impurity + 1e-6)


def test_steam_hotter_than_the_critical_point_of_the_other_side() -> None:
    """The model of the cold side has no liquid at the steam's temperature, or need of one."""
    names = ("ethanol", "water")
    models = {"model_hot": package_for(("water",)), "model_cold": package_for(names, "nrtl")}
    steam = Stream.from_fractions(("water",), jnp.array([1.0]), 0.9, 600.0, 8e5)
    cold = Stream.from_fractions(names, jnp.array([0.9, 0.1]), 1.6, 330.0, 1e5)

    def rate(t: jax.Array, **spec: float) -> jax.Array:
        return heat_exchanger(replace(steam, t=t), cold, **models, **spec).duty

    base = heat_exchanger(steam, cold, duty=3e4, **models)
    for spec in ({"ua": base.ua}, {"t_cold_out": base.cold_out.t}):
        assert float(rate(steam.t, **spec)) == pytest.approx(3e4, rel=1e-6)
    pinched = heat_exchanger(steam, cold, min_approach=10.0, zones=6, **models)
    assert float(pinched.min_approach) == pytest.approx(10.0, abs=1e-5)
    ua = float(base.ua)
    slope = float(jax.grad(partial(rate, ua=ua))(steam.t))
    difference = float(rate(steam.t + 0.01, ua=ua) - rate(steam.t - 0.01, ua=ua)) / 0.02
    assert slope == pytest.approx(difference, rel=1e-5)

    # Past the critical point of ethanol, the model has no answer.
    for spec in ({"t_cold_out": 560.0}, {"duty": 1.2e5}, {"ua": 1e6, "zones": 1}):
        result = heat_exchanger(replace(steam, n=steam.n * 9), cold, check=False, **models, **spec)
        assert int(result.report.status) == int(SolveStatus.OUT_OF_DOMAIN)
        assert float(result.cold_out.t) == pytest.approx(513.9, abs=0.1)


@pytest.mark.parametrize("side", ["dp_hot", "dp_cold"])
def test_a_negative_pressure_drop_is_rejected(side) -> None:
    def exchange(dp, check=True):
        return heat_exchanger(_hot(), _cold(), duty=1e4, check=check, **{side: dp})

    with pytest.raises(ValueError, match="a pressure drop can't be negative"):
        exchange(-1e5)
    assert int(exchange(-1e5, check=False).report.status) == int(SolveStatus.INVALID_INPUT)
    assert jnp.isnan(jax.jit(lambda dp: exchange(dp).hot_out.p)(-1e5))


def test_streams_of_whole_numbers_exchange_heat() -> None:
    n = jnp.array([1, 2, 3])
    result = heat_exchanger(Stream(n, 350, 2000000, C), Stream(n, 300, 2000000, C), duty=5000)
    exact = heat_exchanger(
        Stream(1.0 * n, jnp.array(350.0), jnp.array(2e6), C),
        Stream(1.0 * n, jnp.array(300.0), jnp.array(2e6), C),
        duty=5e3,
    )
    assert float(result.ua) == pytest.approx(float(exact.ua))


def test_a_size_at_equal_inlet_temperatures_moves_no_heat():
    names = ("propane", "n-pentane")
    feed = Stream(jnp.array([5.0, 5.0]), jnp.asarray(330.0), jnp.asarray(8e5), names)
    result = heat_exchanger(feed, feed, ua=100.0)
    assert float(result.duty) == 0.0
    assert float(result.hot_out.t) == pytest.approx(330.0, abs=1e-6)


def test_roundoff_of_an_absent_phase_is_not_called_unstable() -> None:
    names = ("nitrogen", "methane", "ethane", "propane", "n-butane", "n-pentane")
    gas = Stream(jnp.array([1.0, 84.0, 8.0, 4.0, 2.0, 1.0]), 303.15, 60e5, names)
    lean = jnp.array([0.0113, 0.9126, 0.0631, 0.0120, 0.0009, 0.0001])
    cold = Stream.from_fractions(names, lean, 30.1, 212.0, 20e5, phase="vapor")
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        heat_exchanger(gas, cold, min_approach=5.0)
