"""Exact derivatives at ordinary points and at the round numbers where kinks hide.

Each case compares forward mode and reverse mode with differences taken on each side of
the point. Where the two sides agree, the derivative has to be theirs. At a kink, it has
to belong to one side, or to be NaN: never an average of both, and never zero because a
branch dropped it.
"""

from __future__ import annotations

import itertools
from collections.abc import Callable
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.flatten_util import ravel_pytree

from fugacio.sim import (
    Stream,
    argmin,
    bare_module_cost,
    capital_recovery_factor,
    component_separator,
    compressor,
    discounted_payback,
    heat_exchanger,
    heat_exchanger_area,
    lmtd,
    mix,
    package_for,
    residue_curve,
    shortcut_column,
    splitter,
    txy_diagram,
)
from fugacio.sim.control import dead_band, overshoot, rise_time, saturate, settling_time
from fugacio.sim.dynamics import DynamicCSTR, LevelTank
from fugacio.sim.dynamics.units import CSTRState
from fugacio.sim.integration import (
    area_target,
    composite_curves,
    make_heat_stream,
    minimum_utilities,
    pinch_analysis,
)
from fugacio.sim.mpc import care, dare
from fugacio.sim.numerics import clamp, smallest
from fugacio.sim.reactors import batch_reactor, cstr, pfr, stoichiometric_reactor
from fugacio.sim.utilities import steam_heating
from fugacio.thermo import PowerLaw, Reaction, reference_fluid

# Look up the fluid once outside of a trace.
reference_fluid("water")

STEPS = (1e-3, 1e-4, 1e-5, 1e-6)


def _side(f: Callable[[np.ndarray], np.ndarray], x: np.ndarray, i: int, sign: float) -> np.ndarray:
    """The slope along input ``i`` on one side, from the pair of steps that agrees best."""
    at = f(x)
    slopes = []
    for step in STEPS:
        h = sign * step * (abs(x[i]) or 1.0)
        near, far = x.copy(), x.copy()
        near[i] += h
        far[i] += 2.0 * h
        slopes.append((4.0 * f(near) - f(far) - 3.0 * at) / (2.0 * (near[i] - x[i])))
    found = np.array(slopes)
    apart = np.nan_to_num(np.abs(np.diff(found, axis=0)), nan=np.inf)
    return found[np.argmin(apart, axis=0) + 1, np.arange(at.size)]


def assert_sound(
    f: Callable[[Any], Any], *points: Any, rtol: float = 1e-4, atol: float = 1e-7
) -> list[np.ndarray]:
    """Check every derivative of ``f`` at each of the points, and return the Jacobians.

    The points share their programs, so they have to be of one shape.
    """
    points = tuple(jax.tree_util.tree_map(lambda v: jnp.asarray(v, dtype=float), x) for x in points)
    restore = ravel_pytree(points[0])[1]

    def g(v: jax.Array) -> jax.Array:
        return ravel_pytree(f(restore(v)))[0]

    value, jacfwd, jacrev = jax.jit(g), jax.jit(jax.jacfwd(g)), jax.jit(jax.jacrev(g))
    jacobians = []
    for x in points:
        point = np.array(ravel_pytree(x)[0])
        forward, reverse = np.asarray(jacfwd(point)), np.asarray(jacrev(point))
        np.testing.assert_allclose(forward, reverse, rtol=1e-6, atol=atol, err_msg=f"at {point}")
        for i in range(point.size):
            right, left = (
                _side(lambda v: np.asarray(value(v)), point, i, sign) for sign in (1.0, -1.0)
            )
            for j, found in enumerate(forward[:, i]):
                close = [
                    np.isfinite(side) and abs(found - side) <= atol + rtol * abs(side)
                    for side in (left[j], right[j])
                ]
                assert np.isnan(found) or any(close), (
                    f"output {j}, input {i} at {point}: {found:.8g} is neither {left[j]:.8g} "
                    f"(left) nor {right[j]:.8g} (right)"
                )
        jacobians.append(forward)
    return jacobians


def _nan_gradient(f: Callable[..., jax.Array], *x: float) -> bool:
    """Whether every reverse-mode derivative of a failed result is NaN."""
    return all(bool(jnp.isnan(g)) for g in jax.grad(f, argnums=tuple(range(len(x))))(*x))


# --------------------------------------------------------------------------- #
# Limits and ties
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("x", [-1.0, 0.0, 0.5, 1.0, 2.0])
def test_a_limit_passes_the_whole_slope_or_none(x: float) -> None:
    slope = jax.grad(lambda v: clamp(v, 0.0, 1.0))(x)
    assert float(slope) == (1.0 if 0.0 <= x <= 1.0 else 0.0)
    assert float(saturate(x, 0.0, 1.0)) == float(jnp.clip(x, 0.0, 1.0))


def test_equal_limits_hold_the_value() -> None:
    assert float(clamp(3.0, 1.0, 1.0)) == 1.0
    assert float(jax.grad(lambda v: clamp(v, 1.0, 1.0))(1.0)) == 0.0
    assert jnp.isnan(clamp(jnp.nan, 0.0, 1.0))


def test_the_smallest_of_equal_values_is_one_of_them() -> None:
    np.testing.assert_array_equal(jax.grad(smallest)(jnp.array([2.0, 1.0, 1.0])), [0.0, 1.0, 0.0])
    assert jnp.isnan(smallest(jnp.array([1.0, jnp.nan])))


# --------------------------------------------------------------------------- #
# Economics
# --------------------------------------------------------------------------- #
def test_costs_at_the_ends_of_their_range() -> None:
    assert_sound(
        lambda x: bare_module_cost("heat_exchanger", x[0], pressure_barg=x[1]).bare_module,
        *itertools.product((10.0, 57.0, 1000.0, 2000.0), (0.0, 5.0, 20.0)),
    )


def test_economics_at_round_numbers() -> None:
    assert_sound(lambda x: lmtd(*x), (20.0, 20.0), (20.0, 20.01), (30.0, 10.0))
    assert_sound(lambda x: heat_exchanger_area(*x), (0.0, 500.0, 20.0, 20.0))
    rates = (0.0, 1e-6, 0.1)
    assert_sound(lambda x: capital_recovery_factor(*x), *((rate, 10.0) for rate in rates))
    assert_sound(
        lambda x: discounted_payback(x[0], x[1], discount_rate=x[2]),
        *((1e6, 3e5, rate) for rate in rates),
    )


def test_results_that_do_not_exist_have_no_gradient() -> None:
    assert _nan_gradient(lmtd, 0.0, 10.0)
    assert _nan_gradient(lmtd, -1.0, 10.0)
    assert _nan_gradient(lambda c, a, r: discounted_payback(c, a, discount_rate=r), 1e6, 5e4, 0.1)
    assert _nan_gradient(
        lambda s, p: bare_module_cost("vessel", s, pressure_barg=p).bare_module, 0.0, 5.0
    )
    t = jnp.linspace(0.0, 5.0, 11)
    short = 0.5 * (1.0 - jnp.exp(-t))
    for metric in (rise_time, settling_time):
        assert jnp.isnan(metric(t, short, 1.0))
        assert jnp.all(jnp.isnan(jax.grad(lambda y, m=metric: m(t, y, 1.0))(short)))


# --------------------------------------------------------------------------- #
# Heat integration
# --------------------------------------------------------------------------- #
PROBLEMS = [
    ([20.0, 180.0, 80.0], [180.0, 40.0, 140.0], [2.0, 3.0, 4.0]),  # a common temperature
    ([20.0, 170.0, 80.0], [135.0, 60.0, 80.0], [2.0, 3.0, 4.0]),  # a stream with no range
    ([20.0, 170.0, 80.0], [135.0, 60.0, 140.0], [2.0, 3.0, 0.0]),  # a stream with no CP
]


def _streams(x: Any) -> list[Any]:
    rows = zip(*x[:3], [500.0, 300.0, 800.0], strict=True)
    return [make_heat_stream(a, b, cp=c, h=h, name=str(i)) for i, (a, b, c, h) in enumerate(rows)]


def test_targets_at_coinciding_temperatures() -> None:
    points = [(*(jnp.array(v) for v in problem), 10.0) for problem in PROBLEMS]
    assert_sound(lambda x: minimum_utilities(_streams(x), x[3]), *points, atol=1e-6)
    assert_sound(lambda x: pinch_analysis(_streams(x), x[3]).heat_recovery, *points, atol=1e-6)
    assert_sound(lambda x: area_target(_streams(x), x[3]), *points, rtol=1e-3)


def test_identical_streams_have_the_derivatives_of_one_side() -> None:
    supply, target = jnp.array([50.0, 150.0, 50.0]), jnp.array([150.0, 50.0, 150.0])
    # The side that the targets choose: a larger approach, then higher temperatures.
    up = 1e-6 * jnp.arange(3) / 3
    hot = supply > target
    moved = (
        supply + up + jnp.where(hot, 1e-6, 0.0),
        target + up + jnp.where(hot, 0.0, 1e-6),
        jnp.array([2.0, 2.0, 1.0]),
        10.0 + 1e-4,
    )
    for f in (area_target, lambda s, dt: composite_curves(s, dt).min_approach):
        slope = jax.jacfwd(lambda x, f=f: f(_streams(x), x[3]))
        here = ravel_pytree(slope((supply, target, moved[2], jnp.asarray(10.0))))[0]
        beside = ravel_pytree(slope(moved))[0]
        np.testing.assert_allclose(here, beside, rtol=1e-3, atol=1e-6)


# --------------------------------------------------------------------------- #
# Units
# --------------------------------------------------------------------------- #
PAIR = ("n-butane", "isobutane")


def _stream(n: Any, t: Any, p: Any, components: tuple[str, ...] = PAIR) -> Stream:
    return Stream(n=jnp.asarray(n), t=jnp.asarray(t), p=jnp.asarray(p), components=components)


def test_mixing_at_one_pressure_and_splitting_all_of_it() -> None:
    def mixed(x: Any) -> Any:
        out = mix([_stream(x[0], 400.0, x[1] * 1e5), _stream(x[2], 380.0, x[3] * 1e5)], t=390.0)
        return out.n, out.p / 1e5

    n = jnp.array([3.0, 0.0])
    (jacobian,) = assert_sound(mixed, (n, 5.0, n[::-1], 5.0))
    # Raising both pressures together raises the outlet's by as much.
    assert jacobian[2, 2] + jacobian[2, 5] == pytest.approx(1.0)

    def parts(x: Any) -> Any:
        feed = _stream(x[0], 400.0, 5e5)
        a, b = splitter(feed, jnp.stack([x[1], 1.0 - x[1]]))
        c, d = component_separator(feed, x[2])
        return a.n, b.n, c.n, d.n

    assert_sound(parts, (n, 1.0, jnp.array([1.0, 0.0])))


def test_a_reactant_can_run_out() -> None:
    components = ("methane", "oxygen", "carbon dioxide", "water")
    burn = Reaction.parse("methane + 2 oxygen = carbon dioxide + 2 water", components)

    def outlet(x: Any) -> jax.Array:
        feed = _stream(x[0], 500.0, 1e5, components)
        return stoichiometric_reactor(
            feed, burn, conversion=x[1], key="methane", t_out=600.0, check=False
        ).outlet.n

    n = jnp.array([1.0, 2.0, 0.0, 0.0])
    for jacobian in assert_sound(outlet, (n, 0.0), (n, 0.6), (n, 1.0)):
        np.testing.assert_allclose(jacobian[:, 4], [-1.0, -2.0, 1.0, 2.0], atol=1e-12)


@pytest.mark.parametrize("kind", ["cstr", "pfr", "batch"])
def test_adding_a_reactant_that_the_feed_lacks(kind: str) -> None:
    reaction = Reaction.parse("n-butane = isobutane", PAIR)
    law = PowerLaw(a=jnp.asarray(5.0), ea=jnp.asarray(2e4), orders=jnp.array([1.0, 0.0]))
    model = package_for(PAIR, "ideal")

    def left(n: jax.Array) -> jax.Array:
        feed = _stream(jnp.stack([n, jnp.asarray(5.0)]), 360.0, 5e5)
        if kind == "batch":
            return batch_reactor(feed, reaction, 20.0, law, t_out=370.0, model=model).contents.n[0]
        reactor = cstr if kind == "cstr" else pfr
        return reactor(feed, reaction, 2.0, law, t_out=370.0, model=model).outlet.n[0]

    # One program gives the values and the slopes.
    run = jax.jit(jax.value_and_grad(left))
    slope = float(run(jnp.asarray(0.0))[1])
    assert 0.3 < slope < 0.9  # some of it reacts, and some of it leaves
    assert slope == pytest.approx(float(run(jnp.asarray(1e-6))[0]) / 1e-6, rel=1e-4)


def test_a_branch_without_flow_leaves_other_gradients_alone() -> None:
    model = package_for(PAIR, "ideal")

    def purge(x: Any) -> jax.Array:
        used, idle = splitter(_stream(x[0], 360.0, 5e5), jnp.stack([1.0 - x[1], x[1]]))
        return used.n[0] + compressor(idle, 1e6, model=model).work / 1e4

    run = jax.jit(jax.value_and_grad(purge))
    at, (feed, share) = run((jnp.array([3.0, 2.0]), 0.0))
    np.testing.assert_allclose(feed, [1.0, 0.0], atol=1e-12)
    ahead = (run((jnp.array([3.0, 2.0]), 1e-4))[0] - at) / 1e-4
    assert float(share) == pytest.approx(float(ahead), rel=1e-3)


def test_an_exchanger_that_is_about_to_work() -> None:
    def size(duty: jax.Array) -> jax.Array:
        hot, cold = _stream([3.0, 2.0], 390.0, 5e5), _stream([1.0, 4.0], 350.0, 5e5)
        return heat_exchanger(hot, cold, duty=duty, check=False).ua

    assert float(jax.jit(jax.jacfwd(size))(jnp.asarray(0.0))) == pytest.approx(1 / 40, rel=1e-6)


def test_shortcut_with_components_that_boil_alike() -> None:
    def design(x: Any) -> Any:
        z, d, alpha = x
        r = shortcut_column(z, d, 100.0 * z - d, alpha, 1.0, 1, 2)
        return r.r_min, r.n_stages

    z = jnp.array([0.1, 0.4, 0.3, 0.2])
    d = jnp.array([10.0, 39.0, 1.0, 0.0])
    assert_sound(design, (z, d, jnp.array([2.5, 2.5, 1.0, 1.0])))


# --------------------------------------------------------------------------- #
# Steam
# --------------------------------------------------------------------------- #
def test_steam_at_saturation() -> None:
    def flow(x: Any) -> jax.Array:
        return steam_heating(1e6, p=11e5, superheat=x[0], condensate_subcooling=x[1]).mass_flow

    # One program gives the values and the slopes.
    run = jax.jit(jax.jacfwd(lambda x: (flow(x), flow(x)), has_aux=True))
    slopes, at = run((0.0, 0.0))
    for slope, step in zip(slopes, ((0.01, 0.0), (0.0, 0.01)), strict=True):
        assert float(slope) == pytest.approx(float(run(step)[1] - at) / 0.01, rel=1e-3)


# --------------------------------------------------------------------------- #
# Diagrams
# --------------------------------------------------------------------------- #
def test_diagrams_have_gradients_in_the_model_and_the_start() -> None:
    model = package_for(("ethanol", "water"), "nrtl")

    def boil(model: Any, p: Any) -> jax.Array:
        return txy_diagram(model, p, n=3).t[1]

    slopes, slope = jax.grad(boil, argnums=(0, 1))(model, 1e5)
    assert 0.0 < slope < 1e-3
    assert any(bool(jnp.any(leaf != 0.0)) for leaf in jax.tree_util.tree_leaves(slopes))

    def end(x0: jax.Array) -> jax.Array:
        return residue_curve(model, x0, 1e5, steps=4).x[-1][0]

    start = jnp.array([0.4, 0.6])
    push = jnp.array([1.0, -1.0])
    run = jax.jit(jax.value_and_grad(end))
    expected = (run(start + 1e-4 * push)[0] - run(start - 1e-4 * push)[0]) / 2e-4
    assert float(run(start)[1] @ push) == pytest.approx(float(expected), rel=1e-5)


# --------------------------------------------------------------------------- #
# Dynamics and control
# --------------------------------------------------------------------------- #
def test_a_tank_with_an_absent_component_and_a_valve_at_its_stops() -> None:
    pair = ("ethanol", "water")
    tank = LevelTank("T", pair, outlet="valve", valve_cv=2e-3)

    def step(x: Any) -> Any:
        out = tank.evaluate(x[0], (_stream(x[1], 300.0, 1e5, pair),), {"opening": x[2]})
        return out.dstate, out.measurements["level"]

    points = [
        (jnp.array(holdup), jnp.array([1.0, 0.0]), opening)
        for holdup in ([300.0, 500.0], [0.0, 500.0], [0.0, 0.0])
        for opening in (0.0, 1.0)
    ]
    assert_sound(step, *points, atol=1e-6)


def test_a_dynamic_reactor_starts_without_its_reactant() -> None:
    law = PowerLaw(a=jnp.asarray(5.0), ea=jnp.asarray(0.0), orders=jnp.array([1.0, 0.0]))
    tank = DynamicCSTR("R", PAIR, Reaction.parse("n-butane = isobutane", PAIR), law)

    def rate(c: jax.Array) -> jax.Array:
        state = CSTRState(c=jnp.stack([c, jnp.asarray(0.0)]), t=jnp.asarray(300.0))
        return tank.evaluate(state, (_stream([0.0, 1.0], 300.0, 1e5),)).dstate.c[0]

    assert float(jax.grad(rate)(0.0)) == pytest.approx(-6.0)  # washout, and the reaction


def test_control_functions_at_their_corners() -> None:
    assert_sound(lambda x: dead_band(*x), (1.0, 1.0))
    assert float(jax.grad(dead_band)(0.0, 0.0)) == 1.0
    assert float(jax.grad(saturate)(1.0, -1.0, 1.0)) == 1.0
    flat = jnp.array([0.0, 1.2, 1.2, 1.0])
    np.testing.assert_allclose(
        jnp.sum(jax.grad(lambda y: overshoot(y, 1.0))(flat)[1:3]), 1.0, rtol=1e-12
    )


def test_riccati_solutions_for_identical_states() -> None:
    eye = jnp.eye(2)
    for solve, a in ((care, -eye), (dare, 0.5 * eye)):
        assert_sound(lambda x, solve=solve: solve(x[0], x[1], eye, eye), (a, eye), atol=1e-6)


# --------------------------------------------------------------------------- #
# Second derivatives
# --------------------------------------------------------------------------- #
def test_second_derivatives() -> None:
    ends = ((20.0, 20.0), (20.0, 20.05), (30.0, 10.0))
    assert_sound(jax.grad(lambda x: lmtd(*x)), *ends, rtol=1e-3)
    assert_sound(jax.grad(lambda x: jnp.sum(care(x, jnp.eye(2), 1.0, 1.0))), -jnp.eye(2), rtol=1e-3)

    def best(x: Any) -> jax.Array:
        return argmin(
            lambda v, th: (v[0] - th[0]) ** 2 + jnp.exp(v[0] * th[1]),
            jnp.array([0.5]),
            x,
            tol=1e-12,
        )[0]

    assert_sound(jax.grad(best), jnp.array([1.0, 0.3]), rtol=1e-3, atol=1e-5)


def test_a_stream_that_starts_to_flow_brings_its_enthalpy() -> None:
    names = ("n-hexane", "n-heptane")
    package = package_for(names)
    feed = Stream(jnp.array([3.0, 3.0]), jnp.asarray(300.0), jnp.asarray(5e5), names)

    def mixed(share: Any) -> Any:
        side, rest = splitter(feed, jnp.stack([share, 1.0 - share]))
        cooled = Stream(side.n, jnp.asarray(280.0), side.p, names)
        return mix([cooled, rest], model=package).t

    slope = float(mixed(1e-5) - mixed(0.0)) / 1e-5
    assert slope < 0.0
    assert float(jax.grad(mixed)(0.0)) == pytest.approx(slope, rel=1e-3)
    assert float(jax.jacfwd(mixed)(0.0)) == pytest.approx(slope, rel=1e-3)
