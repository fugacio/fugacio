"""Dynamic plants over long times, at their limits, and against steady-state units."""

import jax
import jax.numpy as jnp
import pytest

from fugacio.sim import (
    Flowsheet,
    Stream,
    component_separator,
    cstr,
    flash_drum,
    mix,
    package_for,
    pi,
    settling_time,
)
from fugacio.sim.dynamics import (
    DynamicCSTR,
    DynamicFlash,
    DynamicFlowsheet,
    GasReceiver,
    LevelTank,
    MixingTank,
    StepSizeWarning,
    ThermalMass,
    odeint,
)
from fugacio.thermo.kinetics import PowerLaw
from fugacio.thermo.reactions import Reaction

LIQUID = ("water", "ethanol")
ATM = 101325.0


def _stream(names: tuple[str, ...], n: list[float], t: float = 298.15, p: float = ATM) -> Stream:
    flows = jnp.array(n)
    return Stream(flows, jnp.asarray(t), jnp.asarray(p), names, jnp.zeros_like(flows))


# --------------------------------------------------------------------------- #
# Conservation
# --------------------------------------------------------------------------- #
def test_a_closed_loop_of_tanks_conserves_material_for_weeks() -> None:
    fs = DynamicFlowsheet()
    start = {"A": jnp.array([4000.0, 100.0]), "B": jnp.array([500.0, 3000.0])}
    fs.add(LevelTank("A", LIQUID, flow_setpoint=2.0, n0=start["A"]), inputs=["B"])
    fs.add(LevelTank("B", LIQUID, outlet="valve", valve_cv=2e-4, n0=start["B"]), inputs=["A"])
    fs.manipulate("B", "opening", lambda t, theta: jnp.asarray(1.0))
    res = fs.simulate(ts=jnp.linspace(0.0, 2e6, 2001), substeps=10)
    held = res.states["A"] + res.states["B"]
    assert jnp.allclose(held, held[0], rtol=1e-11)
    # They mix completely, and the valve carries what the pump sends.
    ends = [res.states[name][-1] / jnp.sum(res.states[name][-1]) for name in ("A", "B")]
    assert jnp.allclose(ends[0], ends[1], atol=1e-9)
    assert float(res.measurement("B", "outlet_flow")[-1]) == pytest.approx(2.0, rel=1e-6)


def test_every_unit_accounts_for_what_flows_through_it() -> None:
    """Holdup gained equals the flow in minus the flow out, integrated with the state."""
    feed = _stream(("n-butane", "isobutane"), [3.0, 1.0], 300.0, 5e5)
    names = feed.components
    law = PowerLaw(a=jnp.asarray(2e-3), ea=jnp.asarray(0.0), orders=jnp.array([1.0, 0.0]))
    turn = Reaction.of(names, {"n-butane": 1}, {"isobutane": 1})
    units = [
        LevelTank("u", names, t=300.0, flow_setpoint=3.0, n0=jnp.array([50.0, 50.0])),
        GasReceiver("u", names, t=300.0, outlet="valve", valve_cv=0.02, p_down=1e5),
        DynamicFlash("u", names, t=300.0, p=3e5, vapor_draw=1.0, liquid_draw=2.0),
        DynamicCSTR("u", names, turn, law, volume=0.5, q=4e-4, t0=300.0),
    ]
    for unit in units:
        controls = {"opening": jnp.asarray(0.7)} if isinstance(unit, GasReceiver) else {}

        def rhs(t: jax.Array, y: tuple, theta: None, unit=unit, controls=controls) -> tuple:
            step = unit.evaluate(y[0], (feed,), controls)
            return step.dstate, feed.n - sum(s.n for s in step.outlets)

        state = unit.initial_state()
        path, passed = odeint(rhs, (state, jnp.zeros(2)), jnp.linspace(0.0, 500.0, 51), substeps=20)
        holdup = path.c * 0.5 if isinstance(unit, DynamicCSTR) else path
        gained = jnp.sum(holdup[-1] - holdup[0])  # the reaction keeps the number of moles
        assert float(gained) == pytest.approx(float(jnp.sum(passed[-1])), rel=1e-9), unit


# --------------------------------------------------------------------------- #
# Empty and full
# --------------------------------------------------------------------------- #
def test_a_full_tank_overflows_what_it_cannot_hold() -> None:
    feed = _stream(LIQUID, [60.0, 20.0])
    tank = LevelTank("T", LIQUID, area=2.0, height=1.5, flow_setpoint=50.0, n0=jnp.ones(2))
    spill = LevelTank("S", LIQUID, area=50.0, n0=jnp.zeros(2))
    fs = DynamicFlowsheet().feed("in", feed)
    fs.add(tank, inputs=["in"]).add(spill, inputs=["T.1"])
    ts = jnp.linspace(0.0, 8000.0, 1601)
    res = fs.simulate(ts=ts, substeps=5)
    level, over = res.measurement("T", "level"), res.measurement("T", "overflow")
    assert jnp.all(over[level < 1.5] == 0.0)
    assert float(over[-1]) == pytest.approx(30.0, rel=1e-6)
    # Francis' formula gives the head that carries it.
    volume = 30.0 * float(res.measurement("T", "volume")[-1] / res.measurement("T", "holdup")[-1])
    assert float(level[-1]) - 1.5 == pytest.approx((volume / 1.84) ** (2.0 / 3.0), rel=1e-6)
    held = res.states["T"][-1] + res.states["S"][-1]
    pumped = 50.0 * ts[-1]
    assert float(jnp.sum(held)) == pytest.approx(2.0 + float(80.0 * ts[-1] - pumped), rel=1e-6)


def test_a_starved_pump_delivers_what_arrives() -> None:
    fs = DynamicFlowsheet().feed("in", _stream(LIQUID, [1.0, 1.0]))
    fs.add(LevelTank("T", LIQUID, flow_setpoint=5.0, n0=jnp.array([30.0, 30.0])), inputs=["in"])
    fs.add(LevelTank("U", LIQUID, n0=jnp.zeros(2)), inputs=["T"])
    ts = jnp.linspace(0.0, 400.0, 401)
    res = fs.simulate(ts=ts)
    total = jnp.sum(res.states["T"] + res.states["U"], axis=1)
    assert jnp.allclose(total, 60.0 + 2.0 * ts, rtol=1e-10)
    assert float(jnp.max(jnp.abs(res.states["T"][100:]))) < 5.0
    late = (jnp.sum(res.states["U"][-1]) - jnp.sum(res.states["U"][200])) / 200.0
    assert float(late) == pytest.approx(2.0, rel=0.02)


def test_a_dry_tank_passes_on_the_composition_that_arrives() -> None:
    """The pump could empty the tank many times over, while the feed swings between pures."""

    def feed(t: jax.Array, theta: None) -> Stream:
        water = 0.5 + 0.5 * jnp.sin(t / 50.0)
        n = jnp.stack([water, 1.0 - water])
        return Stream(n, jnp.asarray(298.15), jnp.asarray(ATM), LIQUID, jnp.zeros(2))

    fs = DynamicFlowsheet().feed("in", feed)
    fs.add(LevelTank("T", LIQUID, flow_setpoint=5.0, n0=jnp.zeros(2)), inputs=["in"])
    fs.add(LevelTank("U", LIQUID, n0=jnp.zeros(2)), inputs=["T"])
    ts = jnp.linspace(0.0, 20000.0, 4001)
    res = fs.simulate(ts=ts, substeps=5)
    # No component is overdrawn by more than a step of the pump, however long it lasts.
    assert float(jnp.max(jnp.abs(res.states["T"]))) < 5.0
    assert float(jnp.min(res.states["U"])) > -1e-9
    assert jnp.allclose(jnp.sum(res.states["T"] + res.states["U"], axis=1), ts, atol=1e-6)


# --------------------------------------------------------------------------- #
# Stiffness
# --------------------------------------------------------------------------- #
def test_a_stiff_plant_reaches_its_steady_state() -> None:
    """A small mixer ahead of a large tank: time constants of 0.02 s and an hour."""
    names = ("water",)
    feed = _stream(names, [5.0], 290.0)
    fs = DynamicFlowsheet().feed("in", feed)
    fs.add(ThermalMass("small", names, holdup=0.1, duty_setpoint=2e3, t0=350.0), inputs=["in"])
    fs.add(ThermalMass("large", names, holdup=2e4, ua=50.0, t0=350.0), inputs=["small"])
    ts = jnp.linspace(0.0, 1e5, 401)
    res = fs.simulate(ts=ts, method="implicit_euler", substeps=2)
    temperature = res.measurement("large", "temperature")
    assert jnp.all(jnp.isfinite(temperature))
    assert jnp.all(jnp.diff(temperature) < 1e-6)
    state = {name: values[-1] for name, values in res.states.items()}
    rates = fs.rhs(ts[-1], state)
    assert all(abs(float(r)) < 1e-6 for r in rates.values())
    with pytest.warns(StepSizeWarning, match="a step of rk4 failed"):
        explicit = fs.simulate(ts=ts[:3], method="rk4", substeps=2)
    assert not jnp.all(jnp.isfinite(explicit.states["small"]))  # it really is stiff


# --------------------------------------------------------------------------- #
# The long-time state and the steady-state units
# --------------------------------------------------------------------------- #
def test_a_recycle_plant_settles_at_the_steady_flowsheet() -> None:
    fresh = _stream(LIQUID, [3.0, 1.0])
    split = [0.1, 0.8]
    steady = Flowsheet().feed("fresh", fresh)
    steady.unit(
        "mix", lambda a, b, th: mix([a, b], t=298.15), inputs=("fresh", "back"), outputs="m"
    )
    steady.unit(
        "part", lambda s, th: component_separator(s, split), inputs="m", outputs=("back", "out")
    )
    expected = steady.solve()

    hold = MixingTank("tank", LIQUID, holdup=100.0, x0=jnp.array([0.5, 0.5]))

    def rhs(t: jax.Array, y: dict, theta: None) -> dict:
        # The splitter passes the flow straight through, so a tank with a flow breaks the loop.
        flow = jnp.sum(expected["m"].n)
        sent = flow * y["x"]
        back = Stream(sent * jnp.array(split), fresh.t, fresh.p, LIQUID)
        return {"x": hold.evaluate(y["x"], (fresh, back)).dstate}

    path = odeint(rhs, {"x": hold.initial_state()}, jnp.linspace(0.0, 2000.0, 401))
    assert jnp.allclose(path["x"][-1], expected["m"].z, atol=1e-8)


def test_a_flash_drum_settles_at_the_steady_drum() -> None:
    names = ("propane", "n-butane")
    pkg = package_for(names)
    feed = Stream.from_fractions(names, jnp.array([0.4, 0.6]), 10.0, 320.0, 8e5)
    vapor, liquid = flash_drum(feed, 320.0, 7.5e5, model=pkg)
    drum = DynamicFlash("D", names, 320.0, 7.5e5, vapor_draw=vapor.total, liquid_draw=liquid.total)
    assert float(vapor.total) > 0.5 and float(liquid.total) > 0.5
    fs = DynamicFlowsheet().feed("in", feed).add(drum, inputs=["in"])
    start = {"D": jnp.array([30.0, 70.0])}
    res = fs.simulate(ts=jnp.linspace(0.0, 600.0, 121), y0=start)
    assert jnp.allclose(res.measurement("D", "x")[-1], liquid.z, atol=1e-6)
    assert jnp.allclose(res.measurement("D", "y")[-1], vapor.z, atol=1e-6)


def test_a_reactor_settles_at_the_steady_tank() -> None:
    names = ("n-butane", "isobutane")
    law = PowerLaw(a=jnp.asarray(3e-3), ea=jnp.asarray(0.0), orders=jnp.array([1.0, 0.0]))
    turn = Reaction.of(names, {"n-butane": 1}, {"isobutane": 1})
    pkg = package_for(names)
    feed = _stream(names, [4.0, 0.0], 300.0, 1e6)
    steady = cstr(feed, turn, 0.2, law, t_out=300.0, model=pkg, phase="liquid")
    volume = pkg.volume(300.0, 1e6, steady.outlet.z, phase="liquid")
    flow = 4.0 * volume  # m^3/s, constant in the dynamic reactor
    tank = DynamicCSTR("R", names, turn, law, volume=0.2, q=flow, rho_cp=1e15, t0=300.0)
    fs = DynamicFlowsheet().feed("in", feed).add(tank, inputs=["in"])
    res = fs.simulate(ts=jnp.linspace(0.0, 2e4, 201), substeps=10)
    conversion = 1.0 - res.measurement("R", "concentration")[-1, 0] * flow / 4.0
    assert 0.2 < float(conversion) < 0.9
    assert float(conversion) == pytest.approx(float(steady.extent[0]) / 4.0, rel=1e-6)


def test_a_pressure_loop_recovers_from_a_long_saturation() -> None:
    """The valve can't pass the feed for an hour, then can; the controller hasn't wound up."""
    names = ("nitrogen",)

    def feed(t: jax.Array, theta: None) -> Stream:
        flow = jnp.where(t < 3600.0, 4.0, 1.0)
        return Stream(flow[None], jnp.asarray(300.0), jnp.asarray(5e5), names, flow[None])

    drum = GasReceiver("V", names, volume=5.0, t=300.0, valve_cv=4e-3, p_down=1e5)
    fs = DynamicFlowsheet().feed("in", feed).add(drum, inputs=["in"])
    loop = pi(kc=2e-5, tau_i=60.0, u_min=0.0, u_max=1.0, direction="direct")
    fs.control(loop, measurement=("V", "pressure"), setpoint=3e5, actuator=("V", "opening"))
    ts = jnp.linspace(0.0, 14400.0, 2881)
    res = fs.simulate(ts=ts, substeps=4)
    pressure, opening = res.measurement("V", "pressure"), res.controls["V.opening"]
    saturated = (ts > 1800.0) & (ts < 3600.0)
    assert jnp.all(opening[saturated] == 1.0)
    # Open valve at steady flow: 4 = cv sqrt(p - p_down).
    assert float(pressure[700]) == pytest.approx(1e5 + (4.0 / 4e-3) ** 2, rel=0.03)
    after = pressure[ts >= 3600.0]
    settle = settling_time(ts[ts >= 3600.0] - 3600.0, after, 3e5)
    assert float(settle) < 3000.0
    assert float(jnp.min(after)) > 2.4e5


@pytest.mark.parametrize("method", ["tr_bdf2", "implicit_euler", "trapezoidal"])
def test_an_implicit_method_runs_a_tank_dry(method):
    feed = Stream(jnp.array([0.5, 0.5]), jnp.asarray(300.0), jnp.asarray(1e5), LIQUID)
    fs = DynamicFlowsheet()
    fs.feed("in", feed)
    fs.add(LevelTank("T", LIQUID, flow_setpoint=5.0, n0=jnp.array([50.0, 50.0])), inputs=["in"])
    fs.add(LevelTank("U", LIQUID, n0=jnp.zeros(2)), inputs=["T"])
    result = fs.simulate(jnp.linspace(0.0, 100.0, 51), method=method)
    left, right = result.states["T"][-1], result.states["U"][-1]
    assert jnp.all(left >= 0.0)
    assert float(jnp.sum(left)) == pytest.approx(0.0, abs=0.01)
    # The empty tank passes the feed on.
    assert float(result.measurement("T", "outlet_flow")[-1]) == pytest.approx(1.0, rel=0.02)
    assert float(jnp.sum(left + right)) == pytest.approx(200.0, rel=1e-9)


@pytest.mark.parametrize(
    ("build", "message"),
    [
        (lambda: MixingTank("M", LIQUID, holdup=-5.0), "holdup of unit 'M' must be positive"),
        (lambda: LevelTank("M", LIQUID, area=0.0), "area of unit 'M' must be positive"),
        (
            lambda: MixingTank("M", LIQUID, x0=jnp.array([50.0, 50.0])).initial_state(),
            "mole fractions that sum to one",
        ),
        (
            lambda: LevelTank("M", LIQUID, n0=jnp.array([-50.0, 50.0])).initial_state(),
            "can't be negative",
        ),
    ],
)
def test_impossible_tanks_are_refused(build, message):
    with pytest.raises(ValueError, match=message):
        build()
