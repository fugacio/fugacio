"""Rigorous MESH column: balances, specifications, condenser types, absorbers, gradients.

Every converged column must close its component material balances and its
overall energy balance exactly; the specifications must be met; a total
condenser must return a saturated liquid distillate of the reflux composition;
the ideal-ish benzene/toluene split must be sharper than a shortcut estimate
would allow at the same stages and reflux; the absorber must recover the heavy
gas almost completely; and the distillate purity must be differentiable in the
reflux ratio with the implicit gradient matching a finite difference.
"""

import warnings
from dataclasses import replace
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from fugacio.sim import (
    ColumnFeed,
    ColumnSpec,
    RigorousColumnResult,
    SideDraw,
    Stream,
    absorber,
    boilup_ratio,
    bottoms_rate,
    component_flow,
    condenser_duty,
    distillate_rate,
    enthalpy_flow,
    fenske_min_stages,
    package_for,
    purity,
    reboiler_duty,
    recovery,
    reflux_ratio,
    relative_volatility,
    rigorous_column,
    stage_temperature,
    stripper,
)
from fugacio.sim.properties import default_package
from fugacio.thermo.acceptance import PhysicalAcceptanceWarning
from fugacio.thermo.diagnostics import ConvergenceError
from fugacio.thermo.eos import PR

BT = ("benzene", "toluene")
ATM = 1.01325e5


@pytest.mark.parametrize("method", ["pr", "srk"])
def test_bubble_closure_reduction_preserves_first_and_second_derivatives(method):
    from fugacio.sim.distillation import _bubble_sum, _incipient_vapor_k

    pkg = package_for(("propane", "n-butane", "n-pentane"), method)

    def closure(v, reduced=False):
        t, p = 330.0 + v[0], (16.0 + v[1]) * 1e5
        x = jax.nn.softmax(jnp.array([2.0, 0.0, -1.0]) + v[2:])
        if reduced:
            return _bubble_sum(pkg, t, p, x)
        return jnp.sum(_incipient_vapor_k(pkg, t, p, x) * x)

    v = jnp.zeros(5)
    full = jax.jit(jax.grad(closure))(v)
    reduced = jax.jit(jax.grad(lambda a: closure(a, True)))(v)
    finite_difference = jnp.asarray(
        [(closure(v.at[i].set(0.001)) - closure(v.at[i].set(-0.001))) / 0.002 for i in range(5)]
    )
    assert jnp.allclose(reduced, full, rtol=1e-8, atol=1e-10)
    assert jnp.allclose(reduced, finite_difference, rtol=2e-5, atol=1e-8)
    full_second = jax.jit(jax.grad(jax.grad(lambda a: closure(v.at[0].set(a)))))(0.0)
    reduced_second = jax.jit(jax.grad(jax.grad(lambda a: closure(v.at[0].set(a), True))))(0.0)
    assert float(reduced_second) == pytest.approx(float(full_second), rel=1e-8, abs=1e-10)


def _bt_feed() -> Stream:
    return Stream.from_fractions(BT, jnp.array([0.5, 0.5]), 100.0, 365.0, 1.013e5)


def _check_balances(res, feeds: list[Stream], model=None) -> None:
    n_in = sum(f.n for f in feeds)
    n_out = (
        res.distillate.n + res.bottoms.n + sum((d.n for d in res.side_draws), jnp.zeros_like(n_in))
    )
    assert jnp.allclose(n_in, n_out, atol=1e-6), (n_in, n_out)
    # The energy balance must be evaluated on the column's own property package.
    h_in = sum(enthalpy_flow(f, model=model) for f in feeds)
    h_out = enthalpy_flow(res.distillate, model=model) + enthalpy_flow(res.bottoms, model=model)
    assert float(h_in + res.condenser_duty + res.reboiler_duty - h_out) == pytest.approx(
        0.0, abs=1e-3 * abs(float(h_in)) + 1.0
    )


def test_benzene_toluene_total_condenser_column() -> None:
    feed = _bt_feed()
    res = rigorous_column(
        [ColumnFeed(feed, 6)], 12, p=1.013e5, specs=[reflux_ratio(2.5), distillate_rate(50.0)]
    )
    assert float(res.residual_norm) < 1e-8
    _check_balances(res, [feed])
    assert float(res.reflux_ratio) == pytest.approx(2.5, rel=1e-8)
    assert float(res.distillate.total) == pytest.approx(50.0, rel=1e-8)
    # A sharp split: benzene concentrates at the top, toluene at the bottom.
    assert float(res.distillate.z[0]) > 0.94
    assert float(res.bottoms.z[1]) > 0.94
    # Temperatures rise monotonically down the column and bracket the pure boiling points.
    assert bool(jnp.all(jnp.diff(res.t) > 0.0))
    assert 352.0 < float(res.t[0]) < 356.0 and 380.0 < float(res.t[-1]) < 384.5
    # Condenser removes heat, reboiler adds it.
    assert float(res.condenser_duty) < 0.0 < float(res.reboiler_duty)

    warm = rigorous_column(
        [ColumnFeed(feed, 6)],
        12,
        p=1.013e5,
        specs=[reflux_ratio(2.5), distillate_rate(50.0)],
        guess=res.warm_start(),
    )
    assert warm.report.converged and warm.report.iterations == 0
    assert jnp.allclose(warm.distillate.n, res.distillate.n, atol=1e-8)
    bad_guess = {**res.warm_start(), "t": res.t + 30.0}
    failed = rigorous_column(
        [ColumnFeed(feed, 6)],
        12,
        p=1.013e5,
        specs=[reflux_ratio(2.5), distillate_rate(50.0)],
        guess=bad_guess,
        max_iter=0,
        check=False,
    )
    assert not failed.report.converged


def test_partial_condenser_with_purity_spec() -> None:
    feed = _bt_feed()
    res = rigorous_column(
        [ColumnFeed(feed, 6)],
        12,
        p=1.013e5,
        condenser="partial",
        specs=[purity(0, "distillate", 0.95), bottoms_rate(50.0)],
    )
    assert float(res.residual_norm) < 1e-8
    _check_balances(res, [feed])
    assert float(res.distillate.z[0]) == pytest.approx(0.95, abs=1e-8)
    assert float(res.bottoms.total) == pytest.approx(50.0, rel=1e-8)
    # A vapour distillate leaves at the top-stage dew point, i.e. in equilibrium with the reflux.
    assert jnp.allclose(res.distillate.z, res.y[0], atol=1e-10)


def test_rigorous_column_needs_more_stages_than_the_fenske_minimum() -> None:
    feed = _bt_feed()
    res = rigorous_column(
        [ColumnFeed(feed, 6)], 12, p=1.013e5, specs=[reflux_ratio(2.5), distillate_rate(50.0)]
    )
    alpha = relative_volatility(package_for(BT, "pr"), res.t[5], 1.013e5, feed.z, ref=1)
    n_min = fenske_min_stages(res.distillate.n, res.bottoms.n, lk=0, hk=1, alpha=alpha)
    # A finite reflux needs more stages than total reflux does.
    assert 0.0 < float(n_min) < 12.0


def test_distillate_purity_gradient_matches_finite_difference() -> None:
    feed = _bt_feed()

    def x_d(r: float) -> jnp.ndarray:
        res = rigorous_column(
            [ColumnFeed(feed, 5)], 8, p=1.013e5, specs=[reflux_ratio(r), distillate_rate(50.0)]
        )
        return res.distillate.z[0]

    g = jax.grad(x_d)(2.0)
    fd = (x_d(2.02) - x_d(1.98)) / 0.04
    assert float(g) > 0.0  # more reflux, purer distillate
    assert float(g) == pytest.approx(float(fd), rel=2e-3)
    # Newton's method in an optimization needs the second derivative too.
    slope = jax.grad(x_d)
    change = (slope(2.001) - slope(1.999)) / 0.002
    assert float(jax.grad(slope)(2.0)) == pytest.approx(float(change), rel=1e-5)


def test_nrtl_ethanol_water_column_is_limited_by_the_azeotrope() -> None:
    e_w = ("ethanol", "water")
    pkg = package_for(e_w, "nrtl")
    feed = Stream.from_fractions(e_w, jnp.array([0.10, 0.90]), 100.0, 360.0, 1.013e5)
    res = rigorous_column(
        [ColumnFeed(feed, 10)],
        20,
        p=1.013e5,
        specs=[reflux_ratio(4.0), distillate_rate(11.0)],
        model=pkg,
    )
    assert float(res.residual_norm) < 1e-8
    _check_balances(res, [feed], model=pkg)
    # Nearly all the ethanol goes up, but the distillate stays below the azeotrope (~0.89).
    assert float(res.distillate.z[0]) > 0.8
    assert float(res.distillate.z[0]) < 0.9
    assert float(res.bottoms.z[0]) < 0.02


def test_absorber_recovers_the_heavy_gas() -> None:
    comps = ("methane", "propane", "n-decane")
    gas = Stream.from_fractions(comps, jnp.array([0.85, 0.15, 0.0]), 100.0, 300.0, 20e5)
    oil = Stream.from_fractions(comps, jnp.array([0.0, 0.0, 1.0]), 150.0, 300.0, 20e5)
    res = absorber(gas=gas, liquid=oil, n_stages=6, p=20e5)
    assert float(res.residual_norm) < 1e-8
    _check_balances(res, [oil, gas])
    propane_recovery = 1.0 - float(res.distillate.n[1] / gas.n[1])
    assert propane_recovery > 0.99
    # Most of the methane passes through; the solvent stays in the bottoms.
    assert float(res.distillate.n[0] / gas.n[0]) > 0.6
    assert float(res.bottoms.n[2] / oil.n[2]) > 0.999
    # Absorption is exothermic: the rich oil leaves warmer than the feeds.
    assert float(res.t[-1]) > 300.0


def test_column_validation() -> None:
    feed = _bt_feed()
    with pytest.raises(ValueError, match="degree"):
        rigorous_column([ColumnFeed(feed, 3)], 6, p=1e5, specs=[reflux_ratio(2.0)])
    with pytest.raises(ValueError, match="stage"):
        rigorous_column(
            [ColumnFeed(feed, 9)], 6, p=1e5, specs=[reflux_ratio(2.0), distillate_rate(50.0)]
        )
    with pytest.raises(ValueError, match="condenser"):
        rigorous_column([ColumnFeed(feed, 3)], 6, p=1e5, condenser="magic", specs=[])


def test_sharp_splits_converge_from_a_cold_start() -> None:
    # Purities are flat functions of the traffic until the column is close, so a direct
    # Newton solve of these specifications diverges.
    def column(z: float, top: float, bottom: float):
        feed = Stream.from_fractions(BT, jnp.array([z, 1.0 - z]), 100.0, 360.0, ATM)
        specs = [purity("benzene", "distillate", top), purity("toluene", "bottoms", bottom)]
        return feed, rigorous_column([ColumnFeed(feed, 20)], 40, p=ATM, specs=specs)

    for z, top, bottom in ((0.5, 0.99, 0.99), (0.5, 0.9999, 0.9999), (0.05, 0.99, 0.999)):
        feed, res = column(z, top, bottom)
        assert float(res.distillate.z[0]) == pytest.approx(top, abs=1e-9)
        assert float(res.bottoms.z[1]) == pytest.approx(bottom, abs=1e-9)
        assert int(res.report.iterations) < 60
        _check_balances(res, [feed])


def test_a_tall_column_separates_an_equimolar_feed_completely() -> None:
    # Traces decide where the separation takes place among the 64 stages, so the balances
    # must close to many digits before the column settles.
    feed = _bt_feed()
    column = rigorous_column(
        [ColumnFeed(feed, 32)], 64, p=ATM, specs=[reflux_ratio(2.5), distillate_rate(50.0)]
    )
    assert float(column.distillate.z[0]) > 1 - 1e-6
    assert float(column.bottoms.z[1]) > 1 - 1e-6
    assert int(column.report.iterations) < 20


def test_a_light_gas_column_with_a_partial_condenser_starts_from_wilson_k_values() -> None:
    # At 27 bar, the equation of state has one root for most trial compositions.
    names = ("methane", "ethane", "propane", "n-butane")
    feed = Stream.from_fractions(names, jnp.array([0.05, 0.35, 0.35, 0.25]), 100.0, 300.0, 28e5)
    specs = [recovery("ethane", "distillate", 0.98), recovery("propane", "bottoms", 0.98)]
    res = rigorous_column([ColumnFeed(feed, 8)], 25, p=27e5, condenser="partial", specs=specs)
    assert float(res.distillate.n[1]) == pytest.approx(0.98 * 35.0, abs=1e-6)
    assert float(res.bottoms.n[2]) == pytest.approx(0.98 * 35.0, abs=1e-6)
    _check_balances(res, [feed])


def test_a_nonideal_column_relaxes_to_its_steady_state() -> None:
    names = ("methanol", "water")
    model = package_for(names, "nrtl")
    feed = Stream.from_fractions(names, jnp.array([0.4, 0.6]), 100.0, 330.0, ATM)
    specs = [purity("methanol", "distillate", 0.995), purity("water", "bottoms", 0.995)]
    res = rigorous_column([ColumnFeed(feed, 14)], 25, p=ATM, specs=specs, model=model)
    assert float(res.distillate.z[0]) == pytest.approx(0.995, abs=1e-9)
    assert float(res.bottoms.z[1]) == pytest.approx(0.995, abs=1e-9)
    _check_balances(res, [feed], model)


@pytest.mark.parametrize(
    ("components", "z", "p", "t", "rate", "ratio"),
    [
        # Below this rate, the temperature hardly depends on it.
        (
            ("benzene", "toluene", "ethylbenzene"),
            (0.561, 0.263, 0.176),
            2.61e5,
            424.6,
            56.51,
            6.847,
        ),
        # The temperature falls first as the rate grows, and then it rises.
        (
            ("propane", "isobutane", "n-butane", "n-pentane"),
            (0.809, 0.033, 0.058, 0.100),
            1.35e6,
            332.8,
            81.93,
            9.84,
        ),
    ],
)
@pytest.mark.parametrize("sought", ["purity", "temperature"])
def test_a_column_finds_a_target_past_a_plateau(
    components, z, p, t, rate, ratio, sought: str
) -> None:
    feed = [ColumnFeed(Stream.from_fractions(components, jnp.array(z), 100.0, t, p), 7)]
    solve = partial(rigorous_column, feed, 14, p=p)
    known = solve(specs=[reflux_ratio(ratio), distillate_rate(rate)])
    if sought == "purity":
        target = purity(components[0], "distillate", known.x[0, 0])
        # Two rates give this purity, one on each side of the best one.
        found = solve(specs=[target, reflux_ratio(ratio)])
        assert found.x[0, 0] == pytest.approx(float(known.x[0, 0]), abs=1e-7)
    else:
        found = solve(specs=[stage_temperature(4, known.t[3]), reflux_ratio(ratio)])
        assert found.t[3] == pytest.approx(float(known.t[3]), abs=1e-5)
        assert found.distillate.total == pytest.approx(rate, rel=1e-4)


def test_an_unreachable_specification_reports_the_closest_column() -> None:
    # Four stages can't make 99.9% benzene at any reflux.
    feed = _bt_feed()
    specs = [purity("benzene", "distillate", 0.999), recovery("benzene", "distillate", 0.99)]
    with pytest.raises(ConvergenceError, match=r"closest column makes mole_fraction 0\.\d+ inst"):
        rigorous_column([ColumnFeed(feed, 2)], 4, p=ATM, specs=specs)
    best = rigorous_column([ColumnFeed(feed, 2)], 4, p=ATM, specs=specs, check=False)
    assert not bool(best.converged)
    _check_balances(best, [feed])


def test_two_duties_that_miss_the_energy_balance_say_what_to_set_instead() -> None:
    specs = [reboiler_duty(3e6), condenser_duty(-1e6)]
    with pytest.raises(ConvergenceError, match="set only one of them"):
        rigorous_column([ColumnFeed(_bt_feed(), 6)], 12, p=ATM, specs=specs)


def test_specifications_name_their_component() -> None:
    feed = _bt_feed()

    def column(component):
        specs = [distillate_rate(50.0), purity(component, "distillate", 0.95)]
        return rigorous_column([ColumnFeed(feed, 6)], 12, p=ATM, specs=specs)

    assert float(column("benzene").reboiler_duty) == float(column(0).reboiler_duty)
    with pytest.raises(ValueError, match="no component 'phenol' among benzene, toluene"):
        column("phenol")


def test_a_hot_wide_boiling_feed_keeps_vapor_on_every_stage() -> None:
    # The feed brings half of the vapor, and the reflux condenses most of it again.
    names = ("n-hexane", "n-decane", "n-hexadecane")
    feed = Stream.from_fractions(names, jnp.array([0.3, 0.4, 0.3]), 100.0, 450.0, 1e5)
    specs = [recovery("n-hexane", "distillate", 0.99), recovery("n-decane", "bottoms", 0.95)]
    res = rigorous_column([ColumnFeed(feed, 6)], 12, p=1e5, specs=specs)
    assert float(res.distillate.n[0]) == pytest.approx(29.7, abs=1e-6)
    assert float(jnp.min(res.vapor_flow)) > 1.0
    _check_balances(res, [feed])


def test_a_condenser_temperature_sets_what_leaves_with_a_noncondensable_gas() -> None:
    names = ("hydrogen", "methane", "benzene", "toluene")
    feed = Stream.from_fractions(names, jnp.array([0.02, 0.03, 0.35, 0.6]), 100.0, 320.0, 10e5)
    specs = [stage_temperature(1, 330.0), reflux_ratio(2.0)]
    res = rigorous_column([ColumnFeed(feed, 6)], 14, p=9e5, condenser="partial", specs=specs)
    assert float(res.t[0]) == pytest.approx(330.0, abs=1e-6)
    assert float(res.bottoms.z[1]) < 1e-5
    assert 0.02 < float(res.distillate.z[2]) < 0.1
    _check_balances(res, [feed])


@pytest.mark.parametrize(
    ("specs", "message"),
    [
        ([purity(0, "distillate", 1.2), reflux_ratio(2.0)], "mole fraction of benzene .* 1.2"),
        ([recovery(0, "distillate", 1.0), reflux_ratio(2.0)], "between 0 and 1"),
        ([distillate_rate(120.0), reflux_ratio(2.0)], "120 mol/s, must be below the 100"),
        ([distillate_rate(50.0), bottoms_rate(50.0)], "say the same thing"),
        ([reflux_ratio(2.0), reflux_ratio(3.0)], "the same quantity"),
        ([reflux_ratio(-1.0), distillate_rate(50.0)], "reflux ratio must be positive"),
    ],
)
def test_impossible_specifications_are_rejected_before_the_solve(specs, message) -> None:
    with pytest.raises(ValueError, match=message):
        rigorous_column([ColumnFeed(_bt_feed(), 6)], 12, p=ATM, specs=specs)


@pytest.mark.parametrize(
    ("t_feed", "reflux", "boilup", "draw", "distillate", "bottoms"),
    [
        (320.0, 3.0, 2.0, 0.5, 2.326122, 3.039946),
        (320.0, 3.0, 2.0, 1.5, 1.403075, 1.537280),
        # A superheated feed carries more vapor than the reflux of this column condenses.
        (355.0, 0.6, 3.6, 0.5, None, None),
    ],
)
def test_a_large_side_draw_leaves_a_column_to_start_from(
    t_feed, reflux, boilup, draw, distillate, bottoms
) -> None:
    # The expected flows come from an earlier solver, which had no interaction parameters and
    # rounded the constants of the equation of state.
    rounded = replace(PR, omega_a=0.45724, omega_b=0.07780)
    names = ("propane", "n-butane", "n-pentane")
    model = default_package(names, eos=rounded, use_database_kij=False)
    z = jnp.array([0.4, 0.35, 0.25])
    # That solver took a feed at 7 bar into the column at 8 bar. This one has its enthalpy.
    state = model.flash_ph(8e5, model.mixture_enthalpy(t_feed, 7e5, z), z)
    feed = Stream(10.0 * z, state.t, 8e5, names, 10.0 * state.beta * state.y)
    column = rigorous_column(
        [ColumnFeed(feed, 4)],
        8,
        p=8e5,
        specs=[reflux_ratio(reflux), boilup_ratio(boilup)],
        side_draws=[SideDraw(6, "liquid", ratio=draw)],
        model=model,
    )
    taken = column.side_draws[0].total
    total = column.distillate.total + column.bottoms.total + taken
    assert float(total) == pytest.approx(10.0, rel=1e-7)
    if distillate is not None:
        assert float(column.distillate.total) == pytest.approx(distillate, rel=1e-5)
        assert float(column.bottoms.total) == pytest.approx(bottoms, rel=1e-5)


@pytest.mark.parametrize(
    ("pressures", "message"),
    [
        ({"p_top": 1.2e5, "p_bottom": 1.0e5}, "p_bottom must be at least p_top"),
        ({"p": 1.0e5, "p_top": 1.2e5}, "give either p"),
        ({"p_top": 1.2e5}, "give either p"),
    ],
)
def test_a_column_rejects_a_pressure_that_makes_no_sense(pressures, message) -> None:
    feed = Stream.from_fractions(BT, jnp.array([0.5, 0.5]), 100.0, 360.0, 1.5e5)
    specs = [reflux_ratio(2.0), distillate_rate(50.0)]
    with pytest.raises(ValueError, match=message):
        rigorous_column([ColumnFeed(feed, 5)], 10, specs=specs, **pressures)


def test_an_absent_component_changes_nothing() -> None:
    def column(names: tuple[str, ...], flows: list[float], trace: float = 0.0):
        n = jnp.array(flows).at[-1].add(trace)
        feed = Stream(n, jnp.asarray(340.0), jnp.asarray(16e5), names)
        result = rigorous_column(
            [ColumnFeed(feed, 5)],
            10,
            p_top=14e5,
            p_bottom=14.2e5,
            efficiency=0.8,
            specs=[reflux_ratio(2.5), recovery("propane", "distillate", 0.95)],
            side_draws=[SideDraw(7, rate=3.0)],
        )
        return result.reboiler_duty, result.distillate.total

    names = ("propane", "n-butane", "n-pentane")
    expected = column(names[:2], [50.0, 50.0])
    # The absent component is the last one, whose condenser equation used to be left out.
    duty, distillate = column(names, [50.0, 50.0, 0.0])
    assert float(duty) == pytest.approx(float(expected[0]), rel=1e-9)
    assert float(distillate) == pytest.approx(float(expected[1]), rel=1e-9)

    slope = jax.grad(lambda trace: column(names, [50.0, 50.0, 0.0], trace)[0])(0.0)
    step = 1e-3
    one, two = (column(names, [50.0, 50.0, 0.0], k * step)[0] for k in (1, 2))
    assert float(slope) == pytest.approx(float(4 * one - 3 * duty - two) / (2 * step), rel=1e-4)


def test_a_total_condenser_names_the_gas_that_it_cannot_condense() -> None:
    names = ("hydrogen", "benzene", "toluene")
    feed = Stream.from_fractions(names, jnp.array([0.3, 0.4, 0.3]), 10.0, 320.0, 9e5)
    specs = [reflux_ratio(2.0), purity("benzene", "distillate", 0.5)]
    with pytest.raises(ConvergenceError, match="can't condense hydrogen; use condenser='partial'"):
        rigorous_column([ColumnFeed(feed, 5)], 10, p=8e5, specs=specs)


def test_a_side_draw_with_a_set_rate_matches_its_ratio() -> None:
    names = ("propane", "n-butane", "n-pentane")
    feed = Stream.from_fractions(names, jnp.array([0.4, 0.35, 0.25]), 10.0, 320.0, 8e5)

    def column(draw: SideDraw, bottoms: float):
        specs = [reflux_ratio(3.0), bottoms_rate(bottoms)]
        return rigorous_column([ColumnFeed(feed, 4)], 8, p=8e5, specs=specs, side_draws=[draw])

    by_rate = column(SideDraw(6, "liquid", rate=2.0), 4.0)
    assert float(by_rate.side_draws[0].total) == pytest.approx(2.0, rel=1e-9)
    assert float(by_rate.distillate.total) == pytest.approx(4.0, rel=1e-7)
    # The liquid that leaves the stage includes the draw.
    ratio = 2.0 / (float(by_rate.liquid_flow[5]) - 2.0)
    by_ratio = column(SideDraw(6, "liquid", ratio=ratio), 4.0)
    np.testing.assert_allclose(by_ratio.t, by_rate.t, rtol=1e-7)

    with pytest.raises(ValueError, match="either its rate"):
        SideDraw(6)
    with pytest.raises(ValueError, match="add up to less than the 10 mol/s fed"):
        column(SideDraw(6, "liquid", rate=7.0), 4.0)


def test_a_compiled_column_that_fails_has_no_gradient() -> None:
    def duty(ratio: jax.Array) -> jax.Array:
        specs = [reflux_ratio(ratio), purity("benzene", "distillate", 0.99)]
        # One linear solve isn't enough.
        return rigorous_column(
            [ColumnFeed(_bt_feed(), 3)], 6, p=ATM, specs=specs, max_iter=1
        ).reboiler_duty

    value, slope = jax.jit(jax.value_and_grad(duty))(2.0)
    assert jnp.isnan(value) and jnp.isnan(slope)
    assert jnp.isnan(jax.jit(jax.jacfwd(duty))(2.0))


def test_components_missing_from_the_feed_change_nothing() -> None:
    def column(names: tuple[str, ...], fractions: list[float], ratio: float) -> jax.Array:
        feed = Stream.from_fractions(names, jnp.array(fractions), 100.0, 350.0, 1.5e5)
        return rigorous_column(
            [ColumnFeed(feed, 6)],
            12,
            p=1.5e5,
            specs=[reflux_ratio(ratio), recovery("benzene", "distillate", 0.99)],
        ).reboiler_duty

    duty = jax.value_and_grad(partial(column, ("benzene", "toluene"), [0.75, 0.25]))(2.5)
    names = ("hydrogen", "methane", "benzene", "toluene")
    padded = jax.value_and_grad(partial(column, names, [0.0, 0.0, 0.75, 0.25]))(2.5)
    np.testing.assert_allclose(padded, duty, rtol=1e-7)


HYDROCARBONS = ("methane", "propane", "n-decane")


def _stream(components: tuple[str, ...], n: list[float], t: float, p: float) -> Stream:
    return Stream(jnp.asarray(n), jnp.asarray(t), jnp.asarray(p), components)


@pytest.mark.parametrize(
    ("liquid_t", "gas_t"), [(330.0, 330.0), (330.0, 380.0), (330.0, 480.0), (380.0, 300.0)]
)
def test_a_stripper_takes_gas_of_any_temperature(liquid_t: float, gas_t: float) -> None:
    # The gas carries little heat, so the liquid's temperature hardly changes.
    liquid = _stream(HYDROCARBONS, [1.0, 9.0, 60.0], liquid_t, 5e5)
    gas = _stream(HYDROCARBONS, [20.0, 1.0, 0.5], gas_t, 5e5)
    column = stripper(liquid=liquid, gas=gas, n_stages=5, p=5e5)
    assert int(column.report.iterations) <= 10
    assert float(jnp.max(jnp.abs(column.t - liquid_t))) < 15.0
    fed = enthalpy_flow(liquid) + enthalpy_flow(gas)
    left = enthalpy_flow(column.distillate) + enthalpy_flow(column.bottoms)
    assert float(left - fed) == pytest.approx(0.0, abs=1e-3)


def test_an_absorber_takes_a_very_hot_gas() -> None:
    components = ("methane", "ethane", "propane", "n-butane", "n-octane")
    gas = _stream(components, [70.0, 15.0, 10.0, 5.0, 0.0], 500.0, 20e5)
    oil = _stream(components, [0.0, 0.0, 0.0, 0.0, 60.0], 290.0, 20e5)
    column = absorber(gas=gas, liquid=oil, n_stages=8, p=20e5)
    assert float(column.t[0]) < float(column.t[-1]) < 400.0


def test_a_reboiled_stripper_reaches_any_practical_boilup() -> None:
    feed = _stream(HYDROCARBONS, [8.0, 20.0, 60.0], 320.0, 10e5)

    def column(boilup: float) -> RigorousColumnResult:
        return rigorous_column(
            [ColumnFeed(feed, 1)],
            10,
            p=10e5,
            condenser=None,
            specs=[boilup_ratio(boilup)],
        )

    tops = [float(column(b).distillate.total) for b in (0.5, 1.0, 2.0, 5.0)]
    assert tops == sorted(tops)
    # The light components leave first, and then the heavy one has to follow.
    assert 20.0 < tops[0] < tops[2] < 28.0 < tops[3]


@pytest.mark.parametrize(
    ("temperature", "boilup"), [(320.0, 0.03), (320.0, 0.3), (420.0, 0.2), (250.0, 2.0)]
)
def test_a_reboiled_stripper_of_a_wide_boiling_feed_reaches_its_boilup(
    temperature: float, boilup: float
) -> None:
    feed = _stream(HYDROCARBONS, [8.0, 20.0, 60.0], temperature, 10e5)
    column = rigorous_column(
        [ColumnFeed(feed, 1)], 10, p=10e5, condenser=None, specs=[boilup_ratio(boilup)]
    )
    assert float(column.boilup_ratio) == pytest.approx(boilup, rel=1e-7)
    # The same column follows from its duty.
    again = rigorous_column(
        [ColumnFeed(feed, 1)],
        10,
        p=10e5,
        condenser=None,
        specs=[reboiler_duty(column.reboiler_duty)],
    )
    assert float(again.distillate.total) == pytest.approx(float(column.distillate.total), rel=1e-6)


def test_a_reboiled_stripper_takes_a_feed_that_is_mostly_vapor() -> None:
    feed = _stream(("ethanol", "water"), [30.0, 70.0], 360.0, 1.013e5)
    package = package_for(("ethanol", "water"), "nrtl")
    fed = float(package.flash_pt(feed.t, feed.p, feed.z).beta) * 100.0

    def column(boilup: float) -> RigorousColumnResult:
        specs = [boilup_ratio(boilup)]
        return rigorous_column(
            [ColumnFeed(feed, 1)], 20, p=1.013e5, condenser=None, specs=specs, model=package
        )

    tops = [float(column(b).distillate.total) for b in (0.05, 0.5, 5.0)]
    assert 50.0 < fed < tops[0] < tops[1] < tops[2]


def test_a_boilup_that_the_cold_feed_condenses_is_refused() -> None:
    feed = _stream(("ethanol", "water"), [10.0, 90.0], 340.0, 1.013e5)
    with pytest.raises(ConvergenceError, match=r"boilup_ratio 0\.035\d* instead of 0\.01"):
        rigorous_column(
            [ColumnFeed(feed, 1)],
            10,
            p=1.013e5,
            condenser=None,
            specs=[boilup_ratio(0.01)],
            model="nrtl",
        )


def test_a_rectifier_starts_from_the_reflux_that_its_feed_leaves() -> None:
    components = ("ethanol", "water")
    feed = _stream(components, [30.0, 70.0], 375.0, 1.013e5)
    column = rigorous_column(
        [ColumnFeed(feed, 15)],
        15,
        p=1.013e5,
        reboiler=None,
        specs=[distillate_rate(25.0)],
        model=package_for(components, "nrtl"),
    )
    assert float(column.x[0, 0]) == pytest.approx(0.836, abs=0.002)
    assert int(column.report.iterations) < 40


@pytest.mark.parametrize("method", ["henry", "pr"])
def test_water_scrubs_a_gas_at_any_pressure(method: str) -> None:
    components = ("methane", "carbon dioxide", "water")
    absorbed = []
    for p in (10e5, 50e5, 80e5):
        column = absorber(
            gas=_stream(components, [6.0, 4.0, 0.0], 293.0, p),
            liquid=_stream(components, [0.0, 0.0, 400.0], 288.0, p),
            n_stages=8,
            p=p,
            model=package_for(components, method),
        )
        assert int(column.report.iterations) <= 10
        # So much water hardly warms up, and little of it leaves with the gas.
        assert 287.0 < float(jnp.min(column.t)) <= float(jnp.max(column.t)) < 293.0
        assert float(column.distillate.n[2]) < 0.05
        absorbed.append(float(column.bottoms.n[1]) / 4.0)
    assert absorbed == sorted(absorbed)
    if method == "henry":  # Peng-Robinson hardly dissolves any gas in water.
        assert absorbed[0] == pytest.approx(0.29, abs=0.02)
        assert absorbed[-1] > 0.99


def test_nitrogen_strips_propane_from_an_oil() -> None:
    components = ("nitrogen", "propane", "n-decane")
    column = stripper(
        liquid=_stream(components, [0.1, 10.0, 60.0], 320.0, 3e5),
        gas=_stream(components, [30.0, 0.0, 0.0], 420.0, 3e5),
        n_stages=10,
        p=3e5,
    )
    assert int(column.report.iterations) <= 10
    assert float(column.distillate.n[1]) > 9.9


@pytest.mark.parametrize(
    ("gas_flow", "oil_flow", "p", "message"),
    [(10.0, 1000.0, 10e5, "all of the gas can dissolve"), (1e5, 1.0, 1e5, "liquid can evaporate")],
)
def test_absorber_that_has_no_second_phase_says_so(gas_flow, oil_flow, p, message):
    names = ("methane", "n-butane", "n-decane")
    gas = Stream.from_fractions(names, jnp.array([0.9, 0.1, 0.0]), flow=gas_flow, t=310.0, p=p)
    oil = Stream.from_fractions(names, jnp.array([0.0, 0.0, 1.0]), flow=oil_flow, t=295.0, p=p)
    with pytest.raises(ConvergenceError, match=message):
        absorber(gas=gas, liquid=oil, n_stages=6, p=p)


def _short_column(**changes):
    """Four stages for half a mole each of benzene and toluene."""
    feed = Stream(jnp.array([0.5, 0.5]), 365.0, ATM, BT)
    settings = {"p": ATM, "specs": [reflux_ratio(4.0), distillate_rate(0.3)], **changes}
    n_stages = settings.pop("n_stages", 4)
    others = settings.pop("others", [])
    return rigorous_column([ColumnFeed(feed, min(2, n_stages)), *others], n_stages, **settings)


def test_two_draws_from_one_stage_each_get_their_own_share() -> None:
    """Both used to be reported with the flow of the two together, which made mass."""
    draws = [SideDraw(2, rate=0.1), SideDraw(2, ratio=0.05)]
    column = _short_column(side_draws=draws)
    first, second = column.side_draws
    assert float(first.total) == pytest.approx(0.1, rel=1e-8)
    onward = float(jnp.sum(column.stage_liquid[1]))
    assert float(second.total) == pytest.approx(0.05 * onward, rel=1e-8)
    made = sum(s.n for s in column.outlets)
    assert jnp.allclose(made, 0.5, rtol=1e-8)
    # A specification of one draw doesn't see the other.
    flow = float(first.n[0])
    specs = [reflux_ratio(4.0), component_flow("benzene", "draw:0", 0.95 * flow)]
    other = _short_column(side_draws=draws, specs=specs)
    assert float(other.side_draws[0].n[0]) == pytest.approx(0.95 * flow, rel=1e-7)


def test_an_idle_feed_changes_nothing() -> None:
    """Its composition of 0/0 used to fail the whole column."""

    def purity_at_the_top(idle):
        extra = Stream(idle, 330.0, ATM, BT)
        return _short_column(others=[ColumnFeed(extra, 3)]).x[0, 0]

    none = jnp.zeros(2)
    assert float(purity_at_the_top(none)) == pytest.approx(float(_short_column().x[0, 0]))
    slope = jax.grad(purity_at_the_top)(none)
    # At zero flow, the slope depends on what starts to flow. Autodiff takes an even mixture.
    step = purity_at_the_top(jnp.full(2, 1e-5)) - purity_at_the_top(none)
    assert float(jnp.sum(slope)) == pytest.approx(float(step) / 1e-5, rel=1e-3)


def test_a_reflux_above_its_bubble_point_fails() -> None:
    """It gave a condenser at 380 K and a "liquid" that was all vapor."""
    with pytest.raises(ConvergenceError, match=r"380 K, is above the bubble point.* 35\d"):
        _short_column(reflux_temperature=380.0)
    assert jnp.isnan(jax.jit(lambda t: _short_column(reflux_temperature=t).t[0])(380.0))
    assert float(_short_column(reflux_temperature=340.0).t[0]) == pytest.approx(340.0)


def test_a_column_with_two_liquids_gives_a_warning() -> None:
    names = ("water", "1-butanol")
    feed = Stream(jnp.array([0.7, 0.3]), 365.0, ATM, names)
    specs = [reflux_ratio(2.0), distillate_rate(0.6)]
    with pytest.warns(PhysicalAcceptanceWarning, match="stages 1, 2, 3, 4, 5, 6 is unstable"):
        rigorous_column([ColumnFeed(feed, 3)], 6, p=ATM, specs=specs, model="unifac")
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        _short_column()


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"n_stages": 1}, "at least 2 for a condenser and a reboiler"),
        ({"side_draws": [SideDraw(1, "vapor", rate=0.1)]}, "no vapor to draw"),
        ({"specs": [reflux_ratio(4.0), purity(0, "draw:0", 0.9)]}, "no product 'draw:0'"),
        ({"specs": [reflux_ratio(4.0), ColumnSpec("mole_fraction", 0.9)]}, "its component"),
        ({"specs": [reflux_ratio(4.0), ColumnSpec("stage_temperature", 360.0)]}, "its stage"),
        ({"specs": [reflux_ratio(4.0), ColumnSpec("purity", 0.9)]}, "unknown column spec kind"),
    ],
)
def test_a_column_says_what_a_request_lacks(changes, message) -> None:
    with pytest.raises(ValueError, match=message):
        _short_column(**changes)


def test_a_feed_below_the_pressure_of_its_stage_is_rejected() -> None:
    names = ("propane", "n-butane", "n-pentane")
    specs = [reflux_ratio(2.0), distillate_rate(30.0)]

    def duty(p_feed):
        feed = Stream.from_fractions(names, jnp.array([0.3, 0.4, 0.3]), 100.0, 310.0, p_feed)
        column = rigorous_column([ColumnFeed(feed, 8)], 16, p=16e5, specs=specs)
        return column.reboiler_duty

    with pytest.raises(ValueError, match=r"the feed on stage 8: .* pump or compress it"):
        duty(5e5)
    compiled = jax.jit(duty)
    assert bool(jnp.isnan(compiled(5e5)))
    # A rounded pressure is close enough.
    assert float(compiled(15.99e5)) == pytest.approx(float(duty(16e5)), rel=1e-3)


def test_two_specifications_of_a_product_beyond_a_plateau() -> None:
    # The first column's reflux is so high that the purity doesn't respond to it.
    names = ("1,2-dichloroethane", "vinyl chloride", "hydrogen chloride")
    feed = Stream(jnp.array([45.0, 55.0, 0.055]), jnp.asarray(300.0), jnp.asarray(4.8e5), names)

    def column(*specs):
        return rigorous_column([ColumnFeed(feed, 8)], 16, p=4.8e5, specs=list(specs))

    key = "vinyl chloride"
    found = column(recovery(key, "distillate", 0.999), purity(key, "distillate", 0.998))
    assert 0.1 < float(found.reflux_ratio) < 0.2
    again = column(recovery(key, "distillate", 0.999), reflux_ratio(float(found.reflux_ratio)))
    assert float(again.distillate.z[1]) == pytest.approx(0.998, abs=1e-6)
    with pytest.raises(ConvergenceError, match="nearly fix each other"):
        column(recovery(key, "distillate", 0.999), purity(key, "distillate", 0.95))
