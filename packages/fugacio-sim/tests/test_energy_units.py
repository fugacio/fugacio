"""Energy-balanced unit operations: heater, valve, pump, compressor, turbine, splits.

These exercise the rigorous material+energy balances and confirm the blocks stay
differentiable with respect to their operating conditions (AD vs finite
difference), which is the property the whole flowsheet engine is built on.
"""

from dataclasses import replace

import jax
import jax.numpy as jnp
import pytest

from fugacio.sim import (
    Stream,
    component_separator,
    compressor,
    enthalpy_flow,
    flash_drum,
    heater,
    mass_flow,
    molar_enthalpy,
    package_for,
    pump,
    splitter,
    turbine,
    valve,
)
from fugacio.thermo.diagnostics import ConvergenceError, SolveStatus

GAS = ("methane", "propane")
LIQ = ("propane", "n-pentane")


def _gas(flow: float = 100.0, t: float = 300.0, p: float = 5e5) -> Stream:
    return Stream.from_fractions(GAS, jnp.array([0.5, 0.5]), flow, t, p)


def _liquid(flow: float = 50.0, t: float = 300.0, p: float = 20e5) -> Stream:
    return Stream.from_fractions(LIQ, jnp.array([0.5, 0.5]), flow, t, p)


def test_heater_temperature_spec_sets_duty_sign() -> None:
    feed = _gas()
    hot = heater(feed, t_out=360.0)
    cold = heater(feed, t_out=260.0)
    assert float(hot.duty) > 0.0  # heating adds energy
    assert float(cold.duty) < 0.0  # cooling removes energy
    assert float(hot.outlet.t) == pytest.approx(360.0)


def test_heater_duty_spec_recovers_temperature() -> None:
    feed = _gas()
    spec = heater(feed, t_out=355.0)
    back = heater(feed, duty=spec.duty)
    assert float(back.outlet.t) == pytest.approx(355.0, abs=0.2)


def test_heater_duty_is_differentiable_in_outlet_temperature() -> None:
    feed = _gas()

    def duty(t_out: float) -> jax.Array:
        return heater(feed, t_out=t_out).duty

    g = float(jax.grad(duty)(340.0))
    fd = float((duty(341.0) - duty(339.0)) / 2.0)
    assert g == pytest.approx(fd, rel=1e-3)
    assert g > 0.0  # duty rises with target temperature (it is a heat capacity flow)


def test_heater_reaches_any_vapor_fraction() -> None:
    comps = ("propane", "n-butane", "n-pentane")
    feed = Stream.from_fractions(comps, jnp.array([0.3, 0.4, 0.3]), 10.0, 300.0, 10e5)
    temperatures = []
    for fraction in (0.0, 1e-4, 0.4, 1.0):
        res = heater(feed, vapor_fraction=fraction)
        temperatures.append(float(res.outlet.t))
        vapor, _ = flash_drum(res.outlet, res.outlet.t, res.outlet.p)
        assert float(vapor.total / feed.total) == pytest.approx(fraction, abs=1e-8)
        # A heater with the duty it reports returns to the same state.
        again = heater(feed, duty=res.duty)
        assert float(again.outlet.t) == pytest.approx(temperatures[-1], abs=1e-6)
    assert temperatures == sorted(temperatures)

    def duty(fraction: jax.Array) -> jax.Array:
        return heater(feed, vapor_fraction=fraction).duty

    slope = float(jax.grad(duty)(jnp.asarray(0.4)))
    assert slope == pytest.approx(float(duty(0.401) - duty(0.399)) / 2e-3, rel=1e-4)
    with pytest.raises(ValueError, match="between 0 and 1"):
        heater(feed, vapor_fraction=1.2)


def test_vapor_fraction_has_a_one_sided_derivative_at_both_ends() -> None:
    comps = ("propane", "n-butane", "n-pentane")
    feed = Stream.from_fractions(comps, jnp.array([0.3, 0.4, 0.3]), 10.0, 300.0, 10e5)

    def duty(fraction: jax.Array) -> jax.Array:
        return heater(feed, vapor_fraction=fraction).duty

    for end, inside in ((0.0, 1e-3), (1.0, 1.0 - 1e-3)):
        slope = float(jax.grad(duty)(jnp.asarray(end)))
        difference = float(duty(inside) - duty(end)) / (inside - end)
        assert slope == pytest.approx(difference, rel=1e-2)
        assert slope > 1e5
    # A traced fraction takes the same branch as a plain number.
    for fraction in (0.0, 0.4, 1.0):
        assert float(jax.jit(duty)(fraction)) == pytest.approx(float(duty(fraction)), rel=1e-9)


@pytest.mark.parametrize("method", ["nrtl", "uniquac"])
def test_vapor_fraction_on_an_activity_package(method: str) -> None:
    names = ("ethanol", "water")
    pkg = package_for(names, method)
    feed = Stream.from_fractions(names, jnp.array([0.4, 0.6]), 10.0, 300.0, 101325.0)
    outlet = heater(feed, vapor_fraction=0.3, model=pkg).outlet
    vapor, _ = flash_drum(outlet, outlet.t, outlet.p, model=pkg)
    assert float(vapor.total) == pytest.approx(3.0, abs=1e-6)


@pytest.mark.parametrize(
    "bad", [{"n": jnp.array([jnp.nan, 1.0])}, {"n": jnp.array([-1.0, 2.0])}, {"t": jnp.nan}]
)
def test_splitters_check_their_feed(bad: dict) -> None:
    good = Stream.from_fractions(("propane", "n-butane"), jnp.array([0.5, 0.5]), 2.0, 300.0, 1e5)
    feed = replace(good, **{k: jnp.asarray(v) for k, v in bad.items()})
    for unit in (splitter, component_separator):
        with pytest.raises(ConvergenceError, match="feed"):
            unit(feed, jnp.array([0.4, 0.6]))
        out = jax.jit(lambda s, unit=unit: unit(s, jnp.array([0.4, 0.6]))[0].n)(feed)
        assert bool(jnp.all(jnp.isnan(out)))


def test_valve_is_isenthalpic() -> None:
    feed = _gas(p=50e5)
    out = valve(feed, 5e5)
    assert float(out.p) == pytest.approx(5e5)
    assert float(molar_enthalpy(out)) == pytest.approx(float(molar_enthalpy(feed)), rel=1e-6)


def test_pump_raises_pressure_and_does_work() -> None:
    feed = _liquid(p=20e5)
    res = pump(feed, 60e5, efficiency=0.75)
    assert float(res.outlet.p) == pytest.approx(60e5)
    assert float(res.work) > 0.0  # work is put into the fluid
    assert float(res.outlet.t) >= float(feed.t) - 1e-6  # inefficiency warms the liquid


def test_compressor_work_and_heating() -> None:
    feed = _gas(p=5e5)
    res = compressor(feed, 20e5, efficiency=0.75)
    assert float(res.outlet.p) == pytest.approx(20e5)
    assert float(res.work) > 0.0
    assert float(res.work) > float(res.ideal_work) > 0.0  # actual exceeds reversible
    assert float(res.outlet.t) > float(feed.t)  # compression heats the gas


def test_compressor_work_is_differentiable_in_pressure() -> None:
    feed = _gas(p=5e5)

    def work(p_out: float) -> jax.Array:
        return compressor(feed, p_out, efficiency=0.75).work

    g = float(jax.grad(work)(18e5))
    fd = float((work(18e5 + 1e3) - work(18e5 - 1e3)) / 2e3)
    assert g == pytest.approx(fd, rel=1e-3)
    assert g > 0.0  # compressing to higher pressure costs more work


def test_turbine_produces_work() -> None:
    feed = _gas(t=400.0, p=30e5)
    res = turbine(feed, 5e5, efficiency=0.85)
    assert float(res.outlet.p) == pytest.approx(5e5)
    assert float(res.work) < 0.0  # the fluid delivers work to the shaft
    assert float(res.ideal_work) < float(res.work) < 0.0  # recovers only a fraction
    assert float(res.outlet.t) < float(feed.t)  # expansion cools the gas


@pytest.mark.parametrize("machine, p_out", [(compressor, 2e5), (turbine, 5e4)])
def test_a_liquid_without_pressure_in_its_energy_takes_no_free_work(machine, p_out) -> None:
    """The liquid of an activity model has the same energy at any pressure."""
    pair = ("ethanol", "water")
    liquid = Stream.from_fractions(pair, jnp.array([0.4, 0.6]), 10.0, 320.0, 1e5)
    vapor = Stream.from_fractions(pair, jnp.array([0.4, 0.6]), 10.0, 420.0, 1e5)
    with pytest.raises(ValueError, match="use a pump"):
        machine(liquid, p_out, model="nrtl")
    traced = jax.jit(lambda feed: machine(feed, p_out, model="nrtl"))(liquid)
    assert int(traced.report.status) == int(SolveStatus.INVALID_INPUT)
    assert jnp.isnan(traced.work)
    # The same liquid in a cubic equation of state, a vapor, or no pressure change is fine.
    assert abs(float(machine(liquid, p_out).work)) > 1.0
    assert abs(float(machine(vapor, p_out, model="nrtl").work)) > 1e3
    assert float(machine(liquid, 1e5, model="nrtl").work) == pytest.approx(0.0, abs=1e-6)


@pytest.mark.parametrize(
    "duty, status", [(5e5, SolveStatus.OUT_OF_DOMAIN), (-2e6, SolveStatus.INFEASIBLE)]
)
def test_an_impossible_duty_says_what_stops_it(duty: float, status: SolveStatus) -> None:
    """Too hot for a liquid reference, or colder than the search goes."""
    pair = ("ethanol", "water")
    feed = Stream.from_fractions(pair, jnp.array([0.4, 0.6]), 10.0, 420.0, 1e5)
    with pytest.raises(ConvergenceError) as error:
        heater(feed, duty=duty, model="nrtl")
    assert int(error.value.report.status) == int(status)


def test_splitter_conserves_flow() -> None:
    feed = _gas(flow=100.0)
    a, b = splitter(feed, jnp.array([0.3, 0.7]))
    assert float(a.total) == pytest.approx(30.0)
    assert float(b.total) == pytest.approx(70.0)
    assert float(jnp.max(jnp.abs(a.n + b.n - feed.n))) < 1e-9
    assert float(a.t) == pytest.approx(float(feed.t))


def test_component_separator_recovers_components() -> None:
    feed = _gas(flow=100.0)
    top, bottom = component_separator(feed, jnp.array([0.95, 0.05]))
    # methane mostly overhead, propane mostly bottoms
    assert float(top.n[0]) == pytest.approx(0.95 * float(feed.n[0]))
    assert float(bottom.n[1]) == pytest.approx(0.95 * float(feed.n[1]))
    assert float(jnp.max(jnp.abs(top.n + bottom.n - feed.n))) < 1e-9


def test_enthalpy_flow_scales_with_total() -> None:
    feed = _gas(flow=10.0)
    big = _gas(flow=20.0)
    assert float(enthalpy_flow(big)) == pytest.approx(2.0 * float(enthalpy_flow(feed)), rel=1e-9)


def test_mass_flow_is_positive_and_scales() -> None:
    feed = _gas(flow=10.0)
    m = float(mass_flow(feed))
    assert m > 0.0
    assert float(mass_flow(_gas(flow=30.0))) == pytest.approx(3.0 * m, rel=1e-9)
