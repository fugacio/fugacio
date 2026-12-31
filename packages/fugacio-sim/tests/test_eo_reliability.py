"""Equation-oriented failure, phase-regime, and warm-start acceptance cases."""

from dataclasses import replace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from fugacio.sim import Stream, enthalpy_flow, package_for
from fugacio.sim.eo import Block, EOFlowsheet, Flash, Heater, HeatExchanger, Splitter
from fugacio.thermo.diagnostics import ConvergenceError, SolveStatus

NAMES = ("propane", "n-butane")


@pytest.mark.parametrize("temperature", [220.0, 320.0, 650.0])
def test_eo_flash_handles_present_and_absent_phases(temperature):
    feed = Stream.from_fractions(
        ("propane", "n-butane"), jnp.array([0.5, 0.5]), 10.0, temperature, 5e5
    )
    fs = (
        EOFlowsheet()
        .feed("feed", feed)
        .add(Flash(inlets=("feed",), outlets=("vapor", "liquid"), t="T", p=5e5))
    )
    result = fs.solve({"T": temperature})
    assert result.report.converged
    assert jnp.allclose(result["vapor"].n + result["liquid"].n, feed.n, atol=1e-8)
    assert result["vapor"].phase_known and result["liquid"].phase_known
    if temperature == 220.0:
        assert result["vapor"].total == pytest.approx(0.0, abs=1e-8)
    if temperature == 650.0:
        assert result["liquid"].total == pytest.approx(0.0, abs=1e-8)


def test_eo_reports_failed_iterations_and_reuses_converged_guesses():
    feed = Stream.from_fractions(("benzene", "toluene"), jnp.array([0.4, 0.6]), 10.0, 300.0, 1e5)
    fs = (
        EOFlowsheet()
        .feed("feed", feed)
        .add(Heater(inlets=("feed",), outlets=("heated",), t_out="T"))
    )
    bad = fs.solve({"T": 450.0}, sweeps=0, max_iter=0, check=False)
    assert not bad.converged
    with pytest.raises(ConvergenceError, match="heated"):
        fs.solve({"T": 450.0}, sweeps=0, max_iter=0)
    first = fs.solve({"T": 450.0})
    second = fs.solve({"T": 450.0})
    assert first.converged and second.converged
    assert second.report.iterations == 0
    diagnostic = fs.diagnose({"T": 450.0}, guess=second.streams)
    assert diagnostic["full_rank"]
    assert diagnostic["rank"] == diagnostic["n_unknowns"]


def test_eo_phase_inventory_preserves_wet_quality_through_splitter():
    pkg = package_for(["water"])
    z = jnp.ones(1)
    pressure = 1e5
    ts, _ = pkg.bubble_temperature(pressure, z, t_min=300.0, t_max=450.0)
    hl = pkg.enthalpy(ts, pressure, z, phase="liquid")
    hv = pkg.enthalpy(ts, pressure, z, phase="vapor")
    feed = Stream.from_ph(("water",), z, 2.0, pressure, 0.75 * hl + 0.25 * hv, model=pkg)
    fs = EOFlowsheet(model=pkg).feed("feed", feed)
    fs.add(Heater(inlets=("feed",), outlets=("heated",), duty="Q"))
    fs.add(Splitter(inlets=("heated",), outlets=("a", "b"), fractions=jnp.array([0.3, 0.7])))
    duty = 0.5 * (hv - hl)
    result = fs.solve({"Q": duty})
    assert result.converged
    energy_out = enthalpy_flow(result["a"], model=pkg) + enthalpy_flow(result["b"], model=pkg)
    assert energy_out == pytest.approx(float(enthalpy_flow(feed, model=pkg) + duty), abs=1e-3)
    derivative = jax.jacfwd(lambda q: enthalpy_flow(fs.solve({"Q": q})["a"], model=pkg))(duty)
    assert derivative == pytest.approx(0.3, abs=1e-5)


def test_eo_model_values_remain_dynamic_in_cached_plan():
    feed = Stream.from_fractions(("benzene", "toluene"), jnp.array([0.4, 0.6]), 10.0, 300.0, 1e5)
    pkg = package_for(feed.components)
    fs = (
        EOFlowsheet(model=pkg)
        .feed("feed", feed)
        .add(Heater(inlets=("feed",), outlets=("hot",), duty=1e5))
    )
    first = fs.solve()
    fs.model = replace(pkg, cp=tuple(1.5 * a for a in pkg.cp))
    second = fs.solve()
    reference = (
        EOFlowsheet(model=fs.model)
        .feed("feed", feed)
        .add(Heater(inlets=("feed",), outlets=("hot",), duty=1e5))
        .solve()
    )
    assert abs(float(first["hot"].t - second["hot"].t)) > 0.1
    assert second["hot"].t == pytest.approx(float(reference["hot"].t), abs=1e-6)


def test_infeasible_diagnostic_state_has_no_gradient_or_warm_start():
    class LimitedHeater(Block):
        def forward(self, streams, params, ctx):
            return {"out": replace(streams["feed"], t=params["temperature"])}

        def feasible(self, streams, aux, params, ctx):
            return streams["out"].t <= 350.0

    feed = Stream(jnp.ones(1), 300.0, 1e5, ("methane",))
    flow = EOFlowsheet().feed("feed", feed).add(LimitedHeater(("feed",), ("out",)))
    good = flow.solve({"temperature": 320.0})
    failed = flow.solve({"temperature": 360.0}, check=False)
    assert good.converged and not failed.converged
    assert failed.report.status == SolveStatus.INFEASIBLE
    assert failed["out"].t == pytest.approx(360.0)
    assert not jnp.isfinite(
        jax.grad(lambda t: flow.solve({"temperature": t}, check=False)["out"].t)(360.0)
    )
    assert jnp.isnan(jax.jit(lambda t: flow.solve({"temperature": t})["out"].t)(360.0))
    # The failed state cannot replace the last accepted seed.
    assert flow.solve({"temperature": 320.0}).report.iterations == 0


@pytest.mark.parametrize(
    "specification,accepted_target,impossible_target",
    [("t_cold_out", 350.0, 450.0), ("duty", 1e4, 1e9), ("min_approach", 20.0, 120.0)],
)
def test_exchanger_rejects_unmet_specifications_and_recovers(
    specification, accepted_target, impossible_target
):
    # The unit-contract suite separately exercises the original mixture failure.
    components = ("methane",)
    fractions = jnp.ones(1)
    hot = Stream.from_fractions(components, fractions, 10.0, 400.0, 5e5)
    cold = Stream.from_fractions(components, fractions, 10.0, 300.0, 5e5)
    flow = EOFlowsheet().feed("hot", hot).feed("cold", cold)
    flow.add(
        HeatExchanger(
            inlets=("hot", "cold"),
            outlets=("hot_out", "cold_out"),
            **{specification: "target"},
        )
    )
    accepted = flow.solve({"target": accepted_target})
    failed = flow.solve({"target": impossible_target}, check=False)
    assert accepted.converged
    # The connection equations match the kernel's capped best state exactly,
    # but that state doesn't meet the requested unit specification.
    assert failed.residual_norm < 1e-10
    assert failed.report.status == SolveStatus.INFEASIBLE
    assert jnp.isfinite(failed["cold_out"].t)
    with pytest.raises(ConvergenceError):
        flow.solve({"target": impossible_target})

    # A rejected best iterate must not replace the last accepted warm start.
    recovered = flow.solve({"target": accepted_target})
    assert recovered.converged and recovered.report.iterations == 0
    assert recovered["cold_out"].t == pytest.approx(float(accepted["cold_out"].t))


def _heated_flash(t, p=10e5):
    feed = Stream.from_fractions(NAMES, [0.5, 0.5], flow=10.0, t=320.0, p=10e5)
    fs = EOFlowsheet().feed("feed", feed)
    fs.add(Heater(("feed",), ("hot",), t_out=t)).add(Flash(("hot",), ("v", "l"), t=t, p=p))
    return fs


def test_literal_specifications_carry_derivatives_and_share_a_plan():
    def vapor(t):
        return jnp.sum(_heated_flash(t).solve()["v"].n)

    fd = (float(vapor(330.01)) - float(vapor(329.99))) / 0.02
    assert float(jax.grad(vapor)(330.0)) == pytest.approx(fd, rel=1e-4)

    fs = _heated_flash(330.0)
    first = fs.solve()
    fs.blocks[1] = Flash(("hot",), ("v", "l"), t=331.0, p=10e5)
    second = fs.solve()
    assert float(second["v"].total) > float(first["v"].total)
    assert len(fs._plans) == 1


def test_a_specification_that_starts_where_nothing_changes_asks_for_a_closer_start():
    fs = _heated_flash("t")
    fs.spec("t", lambda s: s["v"].total, 5.0, init=200.0)
    with pytest.raises(ConvergenceError, match=r"starting value \(t = 200\); give a closer init"):
        fs.solve()


def test_design_target_is_a_parameter_with_a_derivative():
    def solved(target, params):
        fs = _heated_flash("t")
        fs.spec("t", lambda s: s["v"].total, target, init=330.0)
        return fs.solve(params).specs["t"]

    named = float(solved("goal", {"goal": 5.0}))
    assert float(solved(5.0, {})) == pytest.approx(named, rel=1e-10)
    slope = float(jax.grad(lambda goal: solved("goal", {"goal": goal}))(5.0))
    assert float(jax.grad(lambda goal: solved(goal, {}))(5.0)) == pytest.approx(slope, rel=1e-8)
    fd = (float(solved(5.01, {})) - float(solved(4.99, {}))) / 0.02
    assert slope == pytest.approx(fd, rel=1e-4)


def test_mistakes_in_a_flowsheet_are_named():
    fs = _heated_flash("t")
    with pytest.raises(
        ValueError, match=r"no value for parameter 't'; the solve was given \['T'\]"
    ):
        fs.solve({"T": 330.0})
    with pytest.raises(ValueError, match="duplicate feed name 'feed'"):
        fs.feed("feed", fs.feeds["feed"])


def test_a_failed_warm_start_falls_back_to_a_fresh_one():
    fs = _heated_flash(330.0)
    fresh = fs.solve()
    (plan,) = fs._plans.values()
    plan.seed[:] = [jnp.full_like(plan.seed[0], jnp.nan)]
    again = fs.solve()
    np.testing.assert_allclose(again["v"].n, fresh["v"].n, rtol=1e-8)
