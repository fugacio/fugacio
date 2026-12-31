"""Assembling dynamic units + controllers into one differentiable flowsheet ODE.

These check the three things :class:`DynamicFlowsheet` promises: that port-to-port
wiring routes outlets into downstream inlets, that a closed control loop drives its
measurement to the setpoint, and that the whole simulation is differentiable with
respect to parameters threaded through ``theta``.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import pytest

from fugacio.sim import Stream, pi
from fugacio.sim.control import PID
from fugacio.sim.dynamics import (
    DynamicFlowsheet,
    DynamicResult,
    LevelTank,
    MixingTank,
    ThermalMass,
)


def _water(n: list[float], t: float = 290.0) -> Stream:
    return Stream(
        n=jnp.asarray(n), t=jnp.asarray(t), p=jnp.asarray(101325.0), components=("water",)
    )


def test_closed_loop_temperature_control_reaches_setpoint() -> None:
    mass = ThermalMass(
        name="H", components=("water",), holdup=200.0, ua=20.0, t_ambient=290.0, t0=300.0
    )
    ctrl = pi(kc=300.0, tau_i=120.0, u_min=0.0, u_max=5.0e4)
    fs = DynamicFlowsheet()
    fs.feed("feed", _water([5.0], t=290.0))
    fs.add(mass, inputs=["feed"])
    fs.control(ctrl, measurement=("H", "temperature"), setpoint=330.0, actuator=("H", "duty"))

    res = fs.simulate(ts=jnp.linspace(0.0, 6000.0, 601))
    temperature = res.measurement("H", "temperature")
    assert isinstance(res, DynamicResult)
    assert float(temperature[0]) == pytest.approx(300.0, abs=1e-6)
    assert float(temperature[-1]) == pytest.approx(330.0, abs=0.5)
    assert "H.duty" in res.controls


def test_result_structure() -> None:
    comps = ("ethanol", "water")
    fs = DynamicFlowsheet()
    fs.feed(
        "feed",
        Stream(
            n=jnp.array([0.0, 2.0]), t=jnp.asarray(290.0), p=jnp.asarray(101325.0), components=comps
        ),
    )
    fs.add(
        MixingTank(name="M", components=comps, holdup=5.0, x0=jnp.array([1.0, 0.0])),
        inputs=["feed"],
    )
    ts = jnp.linspace(0.0, 50.0, 26)
    res = fs.simulate(ts)
    assert res.ts.shape == (26,)
    assert "M" in res.states
    assert "frac" in res.measurements["M"]


def test_units_in_series_propagate_through_ports() -> None:
    comps = ("ethanol", "water")
    feed = Stream(
        n=jnp.array([0.0, 2.0]), t=jnp.asarray(290.0), p=jnp.asarray(101325.0), components=comps
    )  # pure water feed
    fs = DynamicFlowsheet()
    fs.feed("feed", feed)
    fs.add(
        MixingTank(name="M1", components=comps, holdup=4.0, x0=jnp.array([1.0, 0.0])),
        inputs=["feed"],
    )
    fs.add(
        MixingTank(name="M2", components=comps, holdup=4.0, x0=jnp.array([1.0, 0.0])),
        inputs=["M1.0"],
    )  # second tank fed by the first tank's outlet port

    res = fs.simulate(ts=jnp.linspace(0.0, 120.0, 241))
    # Both tanks eventually flush to the pure-water inlet composition.
    assert jnp.allclose(res.measurement("M1", "frac")[-1], jnp.array([0.0, 1.0]), atol=1e-2)
    assert jnp.allclose(res.measurement("M2", "frac")[-1], jnp.array([0.0, 1.0]), atol=1e-2)
    # The downstream tank lags the upstream one (series of two first-order lags).
    half = res.ts.shape[0] // 2
    assert float(res.measurement("M2", "frac")[half, 1]) < float(
        res.measurement("M1", "frac")[half, 1]
    )


def test_open_loop_manipulation_schedule() -> None:
    fs = DynamicFlowsheet()
    fs.add(
        ThermalMass(
            name="H", components=("water",), holdup=100.0, ua=20.0, t_ambient=290.0, t0=290.0
        )
    )
    fs.manipulate("H", "duty", lambda t, theta: jnp.asarray(2000.0))
    res = fs.simulate(ts=jnp.linspace(0.0, 4000.0, 401))
    # Steady temperature = ambient + Q/UA.
    assert float(res.measurement("H", "temperature")[-1]) == pytest.approx(290.0 + 100.0, abs=0.5)


def test_flowsheet_simulation_is_differentiable_in_theta() -> None:
    fs = DynamicFlowsheet()
    fs.add(
        ThermalMass(
            name="H", components=("water",), holdup=100.0, ua=20.0, t_ambient=290.0, t0=290.0
        )
    )
    # Duty is the differentiable parameter; final temperature should rise with it.
    fs.manipulate("H", "duty", lambda t, theta: theta)
    ts = jnp.linspace(0.0, 3000.0, 301)

    def final_temperature(duty: jnp.ndarray) -> jnp.ndarray:
        return fs.simulate(ts, theta=duty).measurement("H", "temperature")[-1]

    grad = float(jax.grad(final_temperature)(jnp.asarray(1500.0)))
    assert jnp.isfinite(grad)
    assert grad > 0.0  # more duty -> hotter


# --------------------------------------------------------------------------- #
# Structure: recycles, order, and names
# --------------------------------------------------------------------------- #
def _mixture(flow: float) -> Stream:
    names = ("water", "ethanol")
    return Stream.from_fractions(names, jnp.array([0.5, 0.5]), flow, 300.0, 101325.0)


@pytest.mark.parametrize("tank_first", [False, True])
def test_recycle_through_a_level_tank(tank_first: bool) -> None:
    feed = _mixture(5.0)
    mixer = MixingTank(name="A", components=feed.components, holdup=100.0, x0=jnp.array([1.0, 0.0]))
    tank = LevelTank(
        name="B", components=feed.components, n0=jnp.array([10.0, 30.0]), flow_setpoint=2.0
    )
    parts = [(mixer, ["feed", "B.0"]), (tank, ["A.0"])]
    fs = DynamicFlowsheet().feed("feed", feed)
    for unit, inputs in reversed(parts) if tank_first else parts:
        fs.add(unit, inputs=inputs)
    res = fs.simulate(ts=jnp.linspace(0.0, 10.0, 11))
    # The tank gains the whole feed: 7 mol/s come in from the mixer, and 2 mol/s go back.
    assert float(res.measurement("B", "holdup")[-1]) == pytest.approx(40.0 + 5.0 * 10.0)
    # Each component's inventory grows by exactly its feed.
    water = 100.0 * res.states["A"][:, 0] + res.states["B"][:, 0]
    assert jnp.allclose(water, 110.0 + 2.5 * res.ts, atol=1e-6)


def test_a_plant_without_units_is_rejected() -> None:
    with pytest.raises(ValueError, match="has no units"):
        DynamicFlowsheet().simulate(ts=jnp.linspace(0.0, 1.0, 3))


def test_loop_without_an_independent_flow_is_rejected() -> None:
    feed = _mixture(5.0)
    fs = DynamicFlowsheet().feed("feed", feed)
    fs.add(MixingTank(name="A", components=feed.components), inputs=["feed", "B"])
    fs.add(MixingTank(name="B", components=feed.components), inputs=["A.0"])
    with pytest.raises(ValueError, match="loop A -> B -> A passes its inlets straight through"):
        fs.simulate(ts=jnp.linspace(0.0, 1.0, 3))


def test_wiring_mistakes_are_named() -> None:
    ts = jnp.linspace(0.0, 1.0, 3)
    pid = pi(kc=1.0, tau_i=1.0)

    def plant() -> DynamicFlowsheet:
        fs = DynamicFlowsheet().feed("feed", _water([5.0]))
        return fs.add(LevelTank(name="T", components=("water",)), inputs=["feed"])

    with pytest.raises(ValueError, match="duplicate feed name 'feed'"):
        plant().feed("feed", _water([1.0]))
    with pytest.raises(ValueError, match="duplicate feed name 'T'"):
        plant().feed("T", _water([1.0]))
    with pytest.raises(ValueError, match="duplicate unit name 'feed'"):
        plant().add(LevelTank(name="feed", components=("water",)))
    with pytest.raises(ValueError, match="must be a list"):
        plant().add(LevelTank(name="U", components=("water",)), inputs="feed")

    for source in ("fresh", "T.x"):
        fs = plant().add(LevelTank(name="U", components=("water",)), inputs=[source])
        with pytest.raises(ValueError, match="unknown source"):
            fs.simulate(ts)
    fs = plant().add(LevelTank(name="U", components=("water",)), inputs=["T.1"])
    with pytest.raises(ValueError, match="has 1 outlets"):
        fs.simulate(ts)

    level = ("T", "level")
    for actuator, message in ((("T", "flwo"), "valid names: 'flow'"), (("t", "flow"), "no unit")):
        fs = plant().control(pid, measurement=level, setpoint=1.0, actuator=actuator)
        with pytest.raises(ValueError, match=message):
            fs.simulate(ts)
    fs = plant().control(pid, measurement=("T", "levle"), setpoint=1.0, actuator=("T", "flow"))
    with pytest.raises(ValueError, match="no controller can read"):
        fs.simulate(ts)
    fs = plant().control(pid, measurement=level, setpoint=1.0, actuator=("T", "flow"))
    with pytest.raises(ValueError, match="driven more than once"):
        fs.manipulate("T", "flow", lambda t, theta: jnp.asarray(1.0)).simulate(ts)
    with pytest.raises(ValueError, match="y0 must have the keys"):
        plant().simulate(ts, y0={"U": jnp.ones(1)})


def test_a_tank_that_runs_dry_conserves_material() -> None:
    names = ("water", "ethanol")
    fs = DynamicFlowsheet()
    fs.add(LevelTank(name="T", components=names, n0=jnp.array([10.0, 5.0]), flow_setpoint=1.0))
    fs.add(LevelTank(name="U", components=names, n0=jnp.zeros(2)), inputs=["T"])
    res = fs.simulate(ts=jnp.linspace(0.0, 30.0, 31))
    assert jnp.allclose(res.states["T"] + res.states["U"], jnp.array([10.0, 5.0]))
    assert float(res.measurement("T", "level")[-1]) == 0.0
    assert float(res.measurement("U", "holdup")[-1]) == pytest.approx(15.0, abs=0.25)


def _controlled(measurement, setpoint=0.5, source="mix", flows=(1.0, 1.0)):
    names = ("n-hexane", "n-heptane")
    fs = DynamicFlowsheet()
    fs.feed("f", Stream(jnp.array(flows), jnp.asarray(300.0), jnp.asarray(1e5), names))
    fs.add(MixingTank(name="mix", components=names, holdup=10.0), inputs=["f"])
    fs.add(LevelTank(name="tank", components=names), inputs=[source])
    fs.control(
        PID(kc=5.0, u_bias=2.0, u_min=0.0, u_max=5.0),
        measurement=measurement,
        setpoint=setpoint,
        actuator=("tank", "flow"),
    )
    return fs.simulate(jnp.linspace(0.0, 10.0, 5))


def test_a_controller_reads_and_drives_single_numbers():
    with pytest.raises(ValueError, match="must be a single number, but it has shape"):
        _controlled(("mix", "frac"))
    with pytest.raises(ValueError, match="the setpoint of the controller"):
        _controlled(("mix", "frac", 0), setpoint=jnp.ones(2))
    # JAX would read the last entry for any index that's too large.
    with pytest.raises(ValueError, match="has 2 entries, so a controller can't read index 7"):
        _controlled(("mix", "frac", 7))
    last, second = _controlled(("mix", "frac", -1)), _controlled(("mix", "frac", 1))
    assert jnp.array_equal(last.states["tank"], second.states["tank"])


def test_a_stream_feeds_one_unit_and_never_backward():
    with pytest.raises(ValueError, match="'f' feeds 'mix' and 'tank'"):
        _controlled(("mix", "frac", 0), source="f")
    with pytest.raises(ValueError, match="feed 'f' has a negative flow at t = 0"):
        _controlled(("mix", "frac", 0), flows=(-1.0, 1.0))
