"""Heat integration & pinch analysis: targets, curves, area/cost, and networks.

The problem table is checked against the textbook four-stream problem (whose
minimum utilities and pinch are widely published), the composite curves against
the pinch geometry (their closest approach is exactly ``dt_min``), the grand
composite against the cascade it is built from, and the area target against the
analytic ``Q/(U*LMTD)`` of a single counter-current match. The network
synthesiser is required to hit the MER utility targets while keeping ``dt_min``
on every exchanger, and the whole target stack is differentiated, the point of
a gradient-based heat-integration model.
"""

from __future__ import annotations

import dataclasses
import itertools

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from fugacio.sim import Stream, heater, package_for
from fugacio.sim.economics import UTILITIES, Utility, utility_cost
from fugacio.sim.integration import (
    Exchanger,
    HeatExchangerNetwork,
    HeatStream,
    area_target,
    capital_cost_target,
    composite_curves,
    grand_composite_curve,
    heat_stream,
    make_heat_stream,
    minimum_utilities,
    optimal_dt_min,
    pinch_analysis,
    supertarget,
    synthesize_network,
    total_annual_cost_target,
    units_target,
    utility_temperatures,
    verify_network,
)
from fugacio.sim.integration.area import _tac_kernel

# The classic four-stream problem (Smith, *Chemical Process Design*; Kemp, *Pinch
# Analysis*). CP in kW/K, temperatures in degrees: the energy targets are
# scale-free, so the bare numbers stand in for SI throughout.
FOUR_STREAM = [
    make_heat_stream(20.0, 135.0, 2.0, h=1.0, name="C1"),
    make_heat_stream(170.0, 60.0, 3.0, h=1.0, name="H1"),
    make_heat_stream(80.0, 140.0, 4.0, h=1.0, name="C2"),
    make_heat_stream(150.0, 30.0, 1.5, h=1.0, name="H2"),
]


# --------------------------------------------------------------------------- #
# Energy targets (problem table algorithm)
# --------------------------------------------------------------------------- #
def test_four_stream_energy_targets() -> None:
    res = pinch_analysis(FOUR_STREAM, 10.0)
    assert float(res.hot_utility) == pytest.approx(20.0, abs=1e-6)
    assert float(res.cold_utility) == pytest.approx(60.0, abs=1e-6)
    # Pinch at interval (shifted) temperature 85 -> 90 C hot / 80 C cold.
    assert float(res.hot_pinch_temperature) == pytest.approx(90.0, abs=1e-6)
    assert float(res.cold_pinch_temperature) == pytest.approx(80.0, abs=1e-6)
    assert bool(res.has_pinch)


def test_first_law_energy_balance() -> None:
    # Q_hot,min + (heat released by hot streams) = Q_cold,min + (heat absorbed by cold).
    q_h, q_c = minimum_utilities(FOUR_STREAM, 10.0)
    hot_duty = sum(float(s.duty) for s in FOUR_STREAM if float(s.t_supply) > float(s.t_target))
    cold_duty = sum(float(s.duty) for s in FOUR_STREAM if float(s.t_supply) < float(s.t_target))
    assert float(q_h) + hot_duty == pytest.approx(float(q_c) + cold_duty, rel=1e-9)


def test_larger_dt_min_costs_more_utility() -> None:
    q_h_small, q_c_small = minimum_utilities(FOUR_STREAM, 10.0)
    q_h_big, q_c_big = minimum_utilities(FOUR_STREAM, 20.0)
    assert float(q_h_big) > float(q_h_small)
    assert float(q_c_big) > float(q_c_small)


def test_threshold_problem_has_no_pinch() -> None:
    # Large hot stream against a small cold load: only cold utility is needed.
    streams = [
        make_heat_stream(200.0, 50.0, 10.0, name="H"),
        make_heat_stream(40.0, 120.0, 2.0, name="C"),
    ]
    res = pinch_analysis(streams, 10.0)
    assert not bool(res.has_pinch)
    assert jnp.isnan(res.pinch_temperature)
    assert min(float(res.hot_utility), float(res.cold_utility)) == pytest.approx(0.0, abs=1e-6)


# --------------------------------------------------------------------------- #
# Composite and grand composite curves
# --------------------------------------------------------------------------- #
def test_composite_curves_touch_at_dt_min() -> None:
    cc = composite_curves(FOUR_STREAM, 10.0)
    assert float(cc.min_approach) == pytest.approx(10.0, abs=1e-6)
    # Hot composite spans the total hot duty; cold composite is offset by Q_c,min.
    assert float(cc.hot_h[0]) == pytest.approx(0.0, abs=1e-9)
    assert float(cc.cold_h[0]) == pytest.approx(60.0, abs=1e-6)


def test_grand_composite_matches_cascade() -> None:
    gcc = grand_composite_curve(FOUR_STREAM, 10.0)
    q_h, q_c = minimum_utilities(FOUR_STREAM, 10.0)
    # Top of the GCC is the hot utility, bottom the cold utility, and it touches
    # zero at the pinch.
    assert float(gcc.net_heat_flow[0]) == pytest.approx(float(q_h), abs=1e-6)
    assert float(gcc.net_heat_flow[-1]) == pytest.approx(float(q_c), abs=1e-6)
    assert float(jnp.min(gcc.net_heat_flow)) == pytest.approx(0.0, abs=1e-6)


# --------------------------------------------------------------------------- #
# Area, units, and capital targets
# --------------------------------------------------------------------------- #
def test_area_target_matches_single_match_analytic() -> None:
    # One hot + one cold, equal CP, equal film coefficients: a threshold problem
    # whose area target is exactly Q/(U*LMTD) with 1/U = 1/h_hot + 1/h_cold.
    hot = make_heat_stream(200.0, 100.0, 2.0, h=1000.0, name="H")
    cold = make_heat_stream(80.0, 180.0, 2.0, h=1000.0, name="C")
    area = area_target([hot, cold], 20.0)
    u = 1.0 / (1.0 / 1000.0 + 1.0 / 1000.0)
    expected = 200.0 / (u * 20.0)  # Q = 200, LMTD = 20 (constant 20 K approach)
    assert float(area) == pytest.approx(expected, rel=1e-6)


def test_area_target_decreases_with_dt_min() -> None:
    a_tight = area_target(FOUR_STREAM, 5.0)
    a_loose = area_target(FOUR_STREAM, 20.0)
    assert float(a_tight) > float(a_loose) > 0.0


def test_units_target_four_stream() -> None:
    ut = units_target(FOUR_STREAM, 10.0)
    # 5 streams above the pinch (incl. hot utility), 4 below (incl. cold utility).
    assert int(ut.above_pinch) == 5
    assert int(ut.below_pinch) == 4
    assert int(ut.units) == 7


def test_capital_and_total_annual_cost_breakdown() -> None:
    target = total_annual_cost_target(FOUR_STREAM, 10.0, area_cost=(1.0e4, 800.0, 0.8))
    assert float(target.capital) > 0.0
    assert float(target.utility_cost) > 0.0
    # TAC is annualised capital plus utilities.
    assert float(target.total_annual_cost) == pytest.approx(
        float(target.annualized_capital) + float(target.utility_cost), rel=1e-9
    )
    cap = capital_cost_target(FOUR_STREAM, 10.0, area_cost=(1.0e4, 800.0, 0.8))
    assert float(cap) == pytest.approx(float(target.capital), rel=1e-9)


def test_supertarget_grid_and_optimum() -> None:
    grid = jnp.array([5.0, 10.0, 20.0, 30.0])
    st = supertarget(FOUR_STREAM, grid, area_cost=(1.0e4, 800.0, 0.8))
    assert st.total_annual_cost.shape == (4,)
    # Utilities grow monotonically with dt_min along the grid.
    assert bool(jnp.all(jnp.diff(st.hot_utility) >= -1e-6))

    opt = optimal_dt_min(FOUR_STREAM, area_cost=(1.0e4, 800.0, 0.8), bounds=(1.0, 40.0))
    # The optimum is no worse than any grid point.
    assert float(opt.total_annual_cost) <= float(jnp.min(st.total_annual_cost)) + 1e-6


def test_the_optimum_of_a_flat_cost_is_the_threshold_approach() -> None:
    # Up to an approach of 4.5 K, these streams need no hot utility, and the area is free.
    streams = [
        make_heat_stream(453.0, 333.0, cp=30e3, name="H1"),
        make_heat_stream(423.0, 303.0, cp=20e3, name="H2"),
        make_heat_stream(293.0, 408.0, cp=25e3, name="C1"),
        make_heat_stream(353.0, 433.0, cp=35e3, name="C2"),
    ]
    free = (0.0, 0.0, 1.0)
    threshold = optimal_dt_min(streams, area_cost=free).dt_min
    below, above = (
        float(pinch_analysis(streams, float(threshold) + step).hot_utility)
        for step in (-0.01, 0.01)
    )
    assert below == pytest.approx(0.0, abs=1e-3)
    assert above > 100.0


# --------------------------------------------------------------------------- #
# Stream extraction from process streams
# --------------------------------------------------------------------------- #
def test_heat_stream_from_process_stream() -> None:
    feed = Stream.from_fractions(("nitrogen",), jnp.array([1.0]), 10.0, 400.0, 1.0e5)
    hs = heat_stream(feed, 300.0, name="N2")
    # Cooling 400 -> 300 K: hot stream, positive CP, duty = CP * 100.
    assert bool(hs.is_hot)
    assert float(hs.cp) > 0.0
    assert float(hs.duty) == pytest.approx(float(hs.cp) * 100.0, rel=1e-9)


# --------------------------------------------------------------------------- #
# Differentiability (the whole point)
# --------------------------------------------------------------------------- #
def test_energy_target_is_differentiable() -> None:
    g = jax.grad(lambda dt: pinch_analysis(FOUR_STREAM, dt).hot_utility)(10.0)
    # More approach temperature -> more hot utility.
    assert float(g) == pytest.approx(4.5)


@pytest.mark.parametrize("seed", range(8))
def test_target_derivatives_where_temperatures_coincide(seed: int) -> None:
    # The temperatures are round numbers, so many shifted ones are the same.
    streams = random_streams(seed)

    def targets(dt: jnp.ndarray) -> jnp.ndarray:
        return jnp.stack([*minimum_utilities(streams, dt), area_target(streams, dt)])

    step = 1e-4
    for dt in (10.0, 20.0):
        slope = (targets(jnp.asarray(dt + step)) - targets(jnp.asarray(dt))) / step
        exact = jax.jacfwd(targets)(jnp.asarray(dt))
        assert exact.tolist() == pytest.approx(slope.tolist(), rel=2e-3, abs=1e-3)


def test_targets_differentiable_in_stream_cp() -> None:
    def hot_utility(cp_h1: jnp.ndarray) -> jnp.ndarray:
        streams = [
            make_heat_stream(20.0, 135.0, 2.0, name="C1"),
            make_heat_stream(170.0, 60.0, cp_h1, name="H1"),
            make_heat_stream(80.0, 140.0, 4.0, name="C2"),
            make_heat_stream(150.0, 30.0, 1.5, name="H2"),
        ]
        return pinch_analysis(streams, 10.0).hot_utility

    g = jax.grad(hot_utility)(jnp.asarray(3.0))
    assert jnp.isfinite(g)


def test_area_and_tac_differentiable() -> None:
    g_area = jax.grad(lambda dt: area_target(FOUR_STREAM, dt))(12.0)
    g_tac = jax.grad(
        lambda dt: total_annual_cost_target(FOUR_STREAM, dt, area_cost=(1e4, 800.0, 0.8)).area
    )(12.0)
    assert jnp.isfinite(g_area) and float(g_area) < 0.0  # area falls as dt_min grows
    assert jnp.isfinite(g_tac)


# --------------------------------------------------------------------------- #
# Network synthesis
# --------------------------------------------------------------------------- #
def test_network_synthesis_four_stream_is_feasible_mer() -> None:
    net = synthesize_network(FOUR_STREAM, 10.0)
    assert net.feasible
    assert net.achieves_mer
    assert float(net.hot_utility) == pytest.approx(20.0, abs=1e-6)
    assert float(net.cold_utility) == pytest.approx(60.0, abs=1e-6)
    assert net.min_approach >= 10.0 - 1e-6
    # Every stream's energy balance closes (checked inside verify_network).
    assert net.total_area > 0.0


def test_network_threshold_problem() -> None:
    streams = [
        make_heat_stream(200.0, 50.0, 10.0, name="H"),
        make_heat_stream(40.0, 120.0, 2.0, name="C"),
    ]
    net = synthesize_network(streams, 10.0)
    assert net.feasible
    assert net.achieves_mer
    # No hot utility for this threshold problem.
    assert float(net.hot_utility) == pytest.approx(0.0, abs=1e-6)


@pytest.mark.parametrize("dt_min", [1.0, 10.0, 13.3])
def test_network_of_a_threshold_problem_that_is_tight_inside(dt_min: float) -> None:
    # It needs 50 kW of heating and no cooling, up to an approach of 13.33 K.
    streams = [
        make_heat_stream(180.0, 80.0, 30e3, name="H1"),
        make_heat_stream(150.0, 40.0, 15e3, name="H2"),
        make_heat_stream(20.0, 135.0, 20e3, name="C1"),
        make_heat_stream(80.0, 140.0, 40e3, name="C2"),
    ]
    assert not bool(pinch_analysis(streams, dt_min).has_pinch)
    net = synthesize_network(streams, dt_min)
    assert_network_is_physical(net, streams)
    assert net.feasible and net.achieves_mer
    assert net.hot_utility == pytest.approx(50e3, rel=1e-6)
    assert net.cold_utility == 0


def test_network_area_at_least_target() -> None:
    # A real (non-vertical) network can only need at least the area target.
    net = synthesize_network(FOUR_STREAM, 10.0)
    target = float(area_target(FOUR_STREAM, 10.0))
    assert net.total_area >= target - 1e-6


# --------------------------------------------------------------------------- #
# Networks on arbitrary problems
# --------------------------------------------------------------------------- #
#: Hot stream H1 and cold stream C2 lie entirely below the pinch.
ONE_SIDED = [
    make_heat_stream(340.0, 310.0, 2000.0, name="H1"),
    make_heat_stream(460.0, 390.0, 2000.0, name="H2"),
    make_heat_stream(440.0, 520.0, 1000.0, name="C1"),
    make_heat_stream(340.0, 370.0, 1000.0, name="C2"),
]


def random_streams(seed: int) -> list[HeatStream]:
    """Three hot and three cold streams, on a grid so that temperatures can coincide."""
    rng = np.random.default_rng(seed)
    streams = []
    for i in range(6):
        low = 290.0 + 10.0 * int(rng.integers(0, 20))
        high = low + 10.0 * int(rng.integers(1, 12))
        ends = (high, low) if i < 3 else (low, high)
        streams.append(make_heat_stream(*ends, 1000.0 * float(rng.integers(1, 9)), name=f"N{i}"))
    return streams


def assert_network_is_physical(net: HeatExchangerNetwork, streams: list[HeatStream]) -> None:
    """Walk every stream through the network without using `verify_network`."""
    for s in streams:
        hot = bool(s.is_hot)
        units = [e for e in net.exchangers if s.name in (e.hot, e.cold)]
        path = sorted(
            (
                (e.t_hot_in, e.t_hot_out, e.hot_fraction)
                if hot
                else (e.t_cold_in, e.t_cold_out, e.cold_fraction)
                for e in units
            ),
            reverse=hot,
        )
        at = float(s.t_supply)
        for t_in, branches in itertools.groupby(path, key=lambda visit: round(visit[0], 5)):
            assert t_in == pytest.approx(at, abs=1e-5)
            outlets, shares = zip(*((t_out, share) for _, t_out, share in branches), strict=True)
            assert sum(shares) == pytest.approx(1.0, abs=1e-9)
            at = sum(t_out * share for t_out, share in zip(outlets, shares, strict=True))
        assert at == pytest.approx(float(s.t_target), abs=1e-6)
        assert sum(e.duty for e in units) == pytest.approx(float(s.duty), rel=1e-9)
    for e in net.exchangers:
        assert e.duty > 0.0
        assert min(e.t_hot_in - e.t_cold_out, e.t_hot_out - e.t_cold_in) >= net.dt_min - 1e-6


@pytest.mark.parametrize("seed", range(25))
def test_random_problems_agree_across_table_curves_and_network(seed: int) -> None:
    streams = random_streams(seed)
    targets = pinch_analysis(streams, 10.0)
    hot_duty = sum(float(s.duty) for s in streams if bool(s.is_hot))
    cold_duty = sum(float(s.duty) for s in streams if not bool(s.is_hot))
    q_h, q_c = float(targets.hot_utility), float(targets.cold_utility)
    assert hot_duty + q_h == pytest.approx(cold_duty + q_c, rel=1e-12)
    # A larger approach never needs less utility.
    assert q_h <= float(minimum_utilities(streams, 20.0)[0]) + 1e-6
    # The curves never come closer than dt_min, and touch it if the target responds to it.
    curves = composite_curves(streams, 10.0)
    assert float(curves.min_approach) >= 10.0 - 1e-6
    if float(minimum_utilities(streams, 9.99)[0]) < q_h - 1e-3:
        assert float(curves.min_approach) == pytest.approx(10.0, abs=1e-6)

    net = synthesize_network(streams, 10.0)
    assert net.feasible, net.problems
    assert_network_is_physical(net, streams)
    assert net.achieves_mer
    assert net.hot_utility == pytest.approx(q_h, abs=1e-3)
    assert net.cold_utility == pytest.approx(q_c, abs=1e-3)

    whole = synthesize_network(streams, 10.0, split=False)
    assert whole.feasible, whole.problems
    assert_network_is_physical(whole, streams)
    assert all(e.hot_fraction == e.cold_fraction == 1.0 for e in whole.exchangers)
    assert whole.hot_utility >= q_h - 1e-3
    assert whole.achieves_mer == (whole.hot_utility <= q_h + 1e-3)


def test_network_respects_streams_on_one_side_of_the_pinch() -> None:
    net = synthesize_network(ONE_SIDED, 10.0)
    assert_network_is_physical(net, ONE_SIDED)
    assert net.feasible and net.achieves_mer
    assert net.hot_utility == pytest.approx(70e3)


def test_smith_four_stream_problem() -> None:
    # Smith, Chemical Process Design and Integration: 7.5 MW hot and 10 MW cold utility,
    # with the pinch at 150 and 140 degrees C.
    streams = [
        make_heat_stream(20.0, 180.0, 0.2e6, name="C1"),
        make_heat_stream(250.0, 40.0, 0.15e6, name="H1"),
        make_heat_stream(140.0, 230.0, 0.3e6, name="C2"),
        make_heat_stream(200.0, 80.0, 0.25e6, name="H2"),
    ]
    targets = pinch_analysis(streams, 10.0)
    assert float(targets.hot_utility) == pytest.approx(7.5e6)
    assert float(targets.cold_utility) == pytest.approx(10.0e6)
    assert float(targets.hot_pinch_temperature) == pytest.approx(150.0)
    net = synthesize_network(streams, 10.0)
    assert net.feasible and net.achieves_mer


#: Above the pinch, one hot stream faces two cold streams with smaller CPs.
NEEDS_A_SPLIT = [
    make_heat_stream(400.0, 300.0, 10.0, name="H"),
    make_heat_stream(290.0, 420.0, 6.0, name="C1"),
    make_heat_stream(290.0, 420.0, 6.0, name="C2"),
]


def test_a_stream_splits_when_the_target_needs_it() -> None:
    whole = synthesize_network(NEEDS_A_SPLIT, 10.0, split=False)
    assert_network_is_physical(whole, NEEDS_A_SPLIT)
    assert whole.feasible and not whole.achieves_mer

    net = synthesize_network(NEEDS_A_SPLIT, 10.0)
    assert_network_is_physical(net, NEEDS_A_SPLIT)
    assert net.achieves_mer
    # All of the hot stream's 1000 W goes to the cold streams, which need 1560 W.
    assert net.hot_utility == pytest.approx(560.0)
    process = [e for e in net.exchangers if e.kind == "process"]
    assert [(e.hot, e.cold) for e in process] == [("H", "C1"), ("H", "C2")]
    assert sum(e.hot_fraction for e in process) == pytest.approx(1.0)
    assert net.n_units == 4


def test_a_large_problem_reaches_the_target() -> None:
    rng = np.random.default_rng(1)
    streams = [
        make_heat_stream(a, a - drop, cp, name=f"H{i}")
        for i, (a, drop, cp) in enumerate(rng.uniform((340, 20, 100), (600, 250, 1e4), (7, 3)))
    ] + [
        make_heat_stream(a, a + rise, cp, name=f"C{i}")
        for i, (a, rise, cp) in enumerate(rng.uniform((290, 20, 100), (500, 250, 1e4), (7, 3)))
    ]
    net = synthesize_network(streams, 10.0)
    assert_network_is_physical(net, streams)
    assert net.achieves_mer


def test_verification_follows_the_branches_of_a_split_stream() -> None:
    net = synthesize_network(NEEDS_A_SPLIT, 10.0)
    first, second, *heaters = net.exchangers

    def problems(*exchangers: Exchanger) -> str:
        checked = verify_network(HeatExchangerNetwork([*exchangers], 10.0), NEEDS_A_SPLIT)
        return "; ".join(checked.problems)

    assert problems(first, second, *heaters) == ""
    # The rest of the hot stream bypasses the one branch that's left.
    assert "H ends at 360 instead of its target of 300" in problems(first, *heaters)
    assert "times its flow" in problems(first, second, second, *heaters)
    wrong = dataclasses.replace(first, hot_fraction=0.5)
    assert "but the duty is" in problems(wrong, second, *heaters)
    assert "takes 0 times" in problems(
        dataclasses.replace(first, hot_fraction=0.0), second, *heaters
    )


def test_verification_finds_a_repeated_exchanger() -> None:
    net = synthesize_network(FOUR_STREAM, 10.0)
    twice = verify_network(
        HeatExchangerNetwork([*net.exchangers, net.exchangers[0]], 10.0), FOUR_STREAM
    )
    assert not twice.feasible


def test_unnamed_streams_get_a_name_by_position() -> None:
    unnamed = [dataclasses.replace(s, name="") for s in FOUR_STREAM]
    net = synthesize_network(unnamed, 10.0)
    named = synthesize_network(FOUR_STREAM, 10.0)
    assert net.feasible and net.achieves_mer
    assert [e.duty for e in net.exchangers] == [e.duty for e in named.exchangers]
    assert {e.hot for e in net.exchangers} == {"S2", "S4", "HU"}


def test_repeated_names_are_rejected() -> None:
    streams = [
        make_heat_stream(400.0, 300.0, 1.0, name="A"),
        make_heat_stream(300.0, 350.0, 1.0, name="A"),
    ]
    with pytest.raises(ValueError, match="repeated: A"):
        synthesize_network(streams, 10.0)
    with pytest.raises(ValueError, match="repeated: A"):
        verify_network(HeatExchangerNetwork([], 10.0), streams)


def test_verify_accepts_a_network_from_elsewhere() -> None:
    streams = [
        make_heat_stream(400.0, 300.0, 10.0, name="H"),
        make_heat_stream(290.0, 340.0, 10.0, name="C"),
    ]
    units = [
        Exchanger("process", "H", "C", 500.0, 400.0, 350.0, 290.0, 340.0, 1.0),
        Exchanger("cooler", "H", "CU", 500.0, 350.0, 300.0, 280.0, 290.0, 1.0),
    ]
    net = verify_network(HeatExchangerNetwork(units, 10.0), streams)
    assert net.problems == []
    assert net.feasible and net.achieves_mer
    assert (net.hot_utility, net.cold_utility, net.n_units) == (0.0, 500.0, 2)


@pytest.mark.parametrize(
    ("index", "change", "message"),
    [
        (0, {"t_hot_in": 460.0, "t_hot_out": 410.0}, "H is at 400 but enters"),
        (0, {"duty": 400.0}, "exchanges 500 W"),
        (0, {"cold": "X"}, "'X' isn't a cold stream"),
        (0, {"hot": "C", "cold": "H"}, "'C' isn't a hot stream"),
        (1, {"t_cold_in": 295.0}, "below 10 K"),
        (1, {"duty": -500.0}, "a duty of -500 W"),
        (1, {"kind": "chiller"}, "unknown kind"),
        (1, {"t_hot_out": 310.0, "duty": 400.0}, "ends at 310 instead of its target of 300"),
        (1, {"t_hot_in": float("nan")}, "exchanges nan W"),
    ],
)
def test_verify_rejects_a_flawed_network(
    index: int, change: dict[str, object], message: str
) -> None:
    streams = [
        make_heat_stream(400.0, 300.0, 10.0, name="H"),
        make_heat_stream(290.0, 340.0, 10.0, name="C"),
    ]
    units = [
        Exchanger("process", "H", "C", 500.0, 400.0, 350.0, 290.0, 340.0, 1.0),
        Exchanger("cooler", "H", "CU", 500.0, 350.0, 300.0, 280.0, 290.0, 1.0),
    ]
    units[index] = dataclasses.replace(units[index], **change)
    net = verify_network(HeatExchangerNetwork(units, 10.0), streams)
    assert not net.feasible and not net.achieves_mer
    assert any(message in problem for problem in net.problems), net.problems


def test_utility_that_is_too_cold_makes_the_network_infeasible() -> None:
    net = synthesize_network(FOUR_STREAM, 10.0, hot_utility_t=100.0)
    assert not net.feasible
    assert any("HU" in problem for problem in net.problems)
    assert net.total_area == float("inf")


# --------------------------------------------------------------------------- #
# Edges of the targets
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize(
    "arguments",
    [
        {"t_supply": 400.0, "t_target": 300.0, "cp": -1.0},
        {"t_supply": 400.0, "t_target": float("nan"), "cp": 1.0},
        {"t_supply": 400.0, "t_target": 300.0, "cp": 1.0, "h": 0.0},
    ],
)
def test_make_stream_rejects_impossible_data(arguments: dict[str, float]) -> None:
    with pytest.raises(ValueError, match="stream"):
        make_heat_stream(**arguments)


def test_negative_approach_and_bad_bounds_are_rejected() -> None:
    with pytest.raises(ValueError, match="negative"):
        pinch_analysis(FOUR_STREAM, -5.0)
    with pytest.raises(ValueError, match="bounds"):
        optimal_dt_min(FOUR_STREAM, bounds=(40.0, 1.0))
    with pytest.raises(ValueError, match="finite cost"):
        optimal_dt_min(FOUR_STREAM, bounds=(20.0, 40.0), area_kwargs={"hot_utility_t": 50.0})


def test_area_of_the_published_four_stream_problem() -> None:
    """Smith's four streams, in MW and degrees C, with an area of 7410 m^2."""
    streams = [
        make_heat_stream(20.0, 180.0, 0.20, h=0.0006, name="1"),
        make_heat_stream(250.0, 40.0, 0.15, h=0.0010, name="2"),
        make_heat_stream(140.0, 230.0, 0.30, h=0.0008, name="3"),
        make_heat_stream(200.0, 80.0, 0.25, h=0.0008, name="4"),
    ]
    utilities = {
        "hot_utility_t": (240.0, 239.0),
        "cold_utility_t": (20.0, 30.0),
        "hot_utility_h": 0.0030,
        "cold_utility_h": 0.0010,
    }
    assert float(area_target(streams, 10.0, **utilities)) == pytest.approx(7410.0, abs=1.0)
    # The same utilities as ordinary streams give a problem that needs no utility.
    closed = [
        *streams,
        make_heat_stream(240.0, 239.0, 7.5, h=0.0030, name="steam"),
        make_heat_stream(20.0, 30.0, 1.0, h=0.0010, name="water"),
    ]
    assert float(area_target(closed, 10.0)) == pytest.approx(7410.0, abs=1.0)
    # A pair of equal temperatures and a single one mean the same.
    single = area_target(streams, 10.0, hot_utility_t=260.0, cold_utility_t=10.0)
    pair = area_target(streams, 10.0, hot_utility_t=(260.0, 260.0), cold_utility_t=[10.0, 10.0])
    assert float(pair) == pytest.approx(float(single), rel=1e-6)
    net = synthesize_network(
        streams, 10.0, hot_utility_t=(260.0, 255.0), cold_utility_t=(20.0, 30.0)
    )
    assert net.feasible
    assert {(e.t_cold_in, e.t_cold_out) for e in net.exchangers if e.kind == "cooler"} == {
        (20.0, 30.0)
    }
    for call in (area_target, synthesize_network, total_annual_cost_target):
        wrong = {"cold_utility_t": (30.0, 20.0)}
        wrong = {"area_kwargs": wrong} if call is total_annual_cost_target else wrong
        with pytest.raises(ValueError, match="leave warmer"):
            call(streams, 10.0, **wrong)


def test_cost_targets_compile_once_and_follow_a_custom_price() -> None:
    base = total_annual_cost_target(FOUR_STREAM, 10.0)
    size = _tac_kernel._cache_size()
    dear = Utility("steam", 2.0 * UTILITIES["hp_steam"].price_per_gj)
    double = total_annual_cost_target(FOUR_STREAM, 10.0, hot_utility=dear, years=10)
    assert _tac_kernel._cache_size() == size
    steam = utility_cost(base.hot_utility, "hp_steam")
    assert float(double.utility_cost - base.utility_cost) == pytest.approx(float(steam))
    curve = supertarget(FOUR_STREAM, [5.0, 10.0])
    assert float(curve.total_annual_cost[1]) == pytest.approx(float(base.total_annual_cost))


def test_area_is_nan_when_a_utility_cannot_deliver_its_heat() -> None:
    assert jnp.isnan(area_target(FOUR_STREAM, 10.0, hot_utility_t=100.0))
    assert jnp.isfinite(area_target(FOUR_STREAM, 10.0, hot_utility_t=200.0))


def test_problem_with_only_hot_streams() -> None:
    streams = [make_heat_stream(400.0, 300.0, 10.0, name="H")]
    curves = composite_curves(streams, 10.0)
    assert float(curves.min_approach) == float("inf")
    assert float(units_target(streams, 10.0).units) == 1.0
    net = synthesize_network(streams, 10.0)
    assert net.achieves_mer and [e.kind for e in net.exchangers] == ["cooler"]


def test_cost_targets_differentiate_with_respect_to_temperatures() -> None:
    def cost(t: jax.Array) -> jax.Array:
        streams = [FOUR_STREAM[0], make_heat_stream(t, 60.0, 3.0, name="H1"), *FOUR_STREAM[2:]]
        return total_annual_cost_target(streams, 10.0).total_annual_cost

    step = 1e-3
    difference = (cost(jnp.asarray(168.0 + step)) - cost(jnp.asarray(168.0 - step))) / (2 * step)
    assert float(jax.grad(cost)(168.0)) == pytest.approx(float(difference), rel=1e-5)


def test_heat_stream_uses_the_given_package() -> None:
    feed = Stream.from_fractions(("ethanol", "water"), jnp.array([0.4, 0.6]), 10.0, 370.0, 1.0e5)
    model = package_for(("ethanol", "water"), "nrtl")
    duty = float(heater(feed, t_out=320.0, model=model).duty)
    assert float(heat_stream(feed, 320.0, model=model).duty) == pytest.approx(-duty, rel=1e-6)
    assert float(heat_stream(feed, 320.0).duty) != pytest.approx(-duty, rel=1e-3)


@pytest.mark.parametrize("seed", range(6))
def test_utility_temperatures_are_just_enough(seed: int) -> None:
    """A utility stream at the limit covers the whole duty, and a milder one doesn't."""
    rng = np.random.default_rng(seed)
    streams = [
        make_heat_stream(*rng.uniform(300.0, 600.0, 2), rng.uniform(1.0, 5.0)) for _ in range(6)
    ]
    targets, limits = pinch_analysis(streams, 10.0), utility_temperatures(streams, 10.0)
    for name, sign in (("hot", 1.0), ("cold", -1.0)):
        duty, limit = float(getattr(targets, f"{name}_utility")), float(getattr(limits, name))
        if duty == 0.0:
            assert np.isnan(limit)
            continue
        for margin, enough in ((0.01, True), (-0.5, False)):
            start = limit + sign * margin
            utility = make_heat_stream(start, start - sign * 1e-4, duty / 1e-4)
            left = getattr(pinch_analysis([*streams, utility], 10.0), f"{name}_utility")
            assert (float(left) < 1e-3 * duty) == enough


def test_a_utility_that_cools_cannot_heat() -> None:
    with pytest.raises(ValueError, match="cooling water can't be the hot utility"):
        total_annual_cost_target(FOUR_STREAM, 10.0, hot_utility="cooling_water")
