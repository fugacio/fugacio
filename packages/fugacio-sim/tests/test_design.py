"""Design specifications and set-point controllers.

Covers (1) a single spec solved on an analytic model with a known answer and its
gradient checked against closed form, (2) a real EOS flash-drum spec (find the
drum temperature that gives a target vapour fraction) with the manipulated
variable's gradient checked against a finite difference, and (3) two coupled
specs solved simultaneously.
"""

import dataclasses

import jax
import jax.numpy as jnp
import pytest
from jax import monitoring

from fugacio.sim import Stream, flash_drum
from fugacio.sim.design import DesignSpec, SpecResult, meet_spec, solve_design
from fugacio.thermo.diagnostics import ConvergenceError

COMPONENTS = ("propane", "n-butane", "n-pentane")


def test_meet_spec_scalar_closed_form() -> None:
    # measure(u, theta) = theta * u^2 ; target 12, theta 3  => u = 2.
    u = meet_spec(
        lambda u, th: th * u**2, target=12.0, u0=1.0, theta=jnp.asarray(3.0), lo=0.0, hi=10.0
    )
    assert float(u) == pytest.approx(2.0, abs=1e-5)


def test_meet_spec_gradient() -> None:
    # u*(theta) solves theta * u = 6  => u = 6/theta, du/dtheta = -6/theta^2.
    def solve(theta: jax.Array) -> jax.Array:
        return meet_spec(lambda u, th: th * u, target=6.0, u0=1.0, theta=theta)

    theta = jnp.asarray(3.0)
    assert float(solve(theta)) == pytest.approx(2.0, abs=1e-6)
    assert float(jax.grad(solve)(theta)) == pytest.approx(-6.0 / 9.0, abs=1e-5)


def _feed(flow: float = 100.0) -> Stream:
    return Stream.from_fractions(COMPONENTS, jnp.array([0.4, 0.35, 0.25]), flow, 330.0, 8e5)


@pytest.mark.parametrize(
    ("measure", "target", "hi", "root"),
    [
        (lambda x, _: x * (4.0 - x), 3.0, 4.0, 1.0),  # crossed twice, so the ends agree in sign
        (lambda x, _: jnp.tanh(1e4 * (x - 3.3)), 0.5, 10.0, 3.3 + jnp.arctanh(0.5) / 1e4),
        (lambda x, _: jnp.where(x < 5.0, x**2, jnp.nan), 9.0, 10.0, 3.0),  # fails at a bound
    ],
)
def test_meet_spec_searches_between_its_bounds(measure, target, hi, root) -> None:  # type: ignore[no-untyped-def]
    solve = lambda goal: meet_spec(measure, goal, 0.5, lo=0.0, hi=hi)  # noqa: E731
    assert float(solve(target)) == pytest.approx(float(root), rel=1e-8)
    assert float(jax.jit(solve)(target)) == pytest.approx(float(root), rel=1e-8)


def test_meet_spec_respects_a_single_bound_and_rejects_crossed_ones() -> None:
    square = lambda x, _: x**2  # noqa: E731
    assert float(meet_spec(square, 9.0, 1.0, lo=0.0)) == pytest.approx(3.0)
    assert float(meet_spec(square, 9.0, -1.0, hi=0.0)) == pytest.approx(-3.0)
    assert jnp.isnan(meet_spec(square, 9.0, 1.0, lo=0.0, hi=2.0))
    with pytest.raises(ValueError, match="needs lo <= hi"):
        meet_spec(square, 9.0, 1.0, lo=2.0, hi=0.0)


def test_meet_spec_passes_a_bound_where_the_unit_cannot_run() -> None:
    vapor = lambda p, _: flash_drum(_feed(), 330.0, p)[0].total / 100.0  # noqa: E731
    p = meet_spec(vapor, 0.5, 5e5, lo=1e5, hi=2e6)  # The feed is at 8 bar.
    assert float(vapor(p, None)) == pytest.approx(0.5, rel=1e-7)


def test_flash_drum_temperature_spec() -> None:
    # Find the drum temperature giving a 40 % vapour fraction at 8 bar.
    def vapor_fraction(t: jax.Array, _: object) -> jax.Array:
        vap, _liq = flash_drum(_feed(), t, 8e5)
        return vap.total / _feed().total

    t_star = meet_spec(vapor_fraction, target=0.4, u0=320.0, theta=None, lo=300.0, hi=360.0)
    vap, _ = flash_drum(_feed(), t_star, 8e5)
    assert float(vap.total / _feed().total) == pytest.approx(0.4, abs=1e-4)


def test_solve_design_single_spec_on_flowsheet() -> None:
    # A trivial "flowsheet": flash the feed at theta["T"], 8 bar.
    def simulate(theta: dict) -> dict:
        vap, liq = flash_drum(_feed(), theta["T"], 8e5)
        return {"vapor": vap, "liquid": liq}

    spec = DesignSpec(
        manipulated="T",
        measure=lambda s: s["vapor"].total / 100.0,
        target=0.5,
        lo=300.0,
        hi=360.0,
    )
    result = solve_design(simulate, {"T": jnp.asarray(325.0)}, [spec])
    assert bool(result.converged)
    assert float(result.streams["vapor"].total / 100.0) == pytest.approx(0.5, abs=1e-4)


def test_solve_design_two_coupled_specs() -> None:
    # Two manipulated scalars, two targets, coupled through a 2x2 linear map.
    #   m0 = a + b ;  m1 = a - b  ;  targets (3, 1) => a=2, b=1.
    def simulate(theta: dict) -> dict:
        a, b = theta["a"], theta["b"]
        s = Stream(jnp.array([a + b, a - b]), jnp.asarray(300.0), jnp.asarray(1e5), ("x", "y"))
        return {"out": s}

    specs = [
        DesignSpec("a", lambda s: s["out"].n[0], 3.0, -10.0, 10.0),
        DesignSpec("b", lambda s: s["out"].n[1], 1.0, -10.0, 10.0),
    ]
    result = solve_design(simulate, {"a": jnp.asarray(0.0), "b": jnp.asarray(0.0)}, specs)
    assert bool(result.converged)
    assert jnp.allclose(result.manipulated, jnp.array([2.0, 1.0]), atol=1e-6)


@pytest.mark.parametrize("bracket", [{}, {"lo": 0.0, "hi": 10.0}])
def test_meet_spec_differentiates_target_and_captures(bracket: dict) -> None:
    # u^2 = target, and scale * u = target with a captured scale.
    def by_target(target: jax.Array) -> jax.Array:
        return meet_spec(lambda u, _: u**2, target, 1.0, **bracket)

    def by_capture(scale: jax.Array) -> jax.Array:
        return meet_spec(lambda u, _: scale * u, 6.0, 1.0, **bracket)

    for transform in (jax.grad, jax.jacfwd, lambda f: jax.jit(jax.grad(f))):
        assert float(transform(by_target)(4.0)) == pytest.approx(0.25, abs=1e-8)
        assert float(transform(by_capture)(3.0)) == pytest.approx(-6.0 / 9.0, abs=1e-8)


def _linear_plant(theta: dict) -> dict:
    n = jnp.array([theta["a"] + theta["gain"] * theta["b"], theta["a"] - theta["b"]])
    return {"out": Stream(n, jnp.asarray(300.0), jnp.asarray(1e5), ("x", "y"))}


def test_solve_design_differentiates_targets_captures_and_whole_theta() -> None:
    base = {"a": 0.0, "b": 0.0, "gain": 1.0}

    def specs(top: float) -> list[DesignSpec]:
        return [
            DesignSpec("a", lambda s: s["out"].n[0], top, -10.0, 10.0),
            DesignSpec("b", lambda s: s["out"].n[1], 1.0, -10.0, 10.0),
        ]

    # a + b = top and a - b = 1, so da/dtop = db/dtop = 1/2.
    solved = lambda top: solve_design(_linear_plant, base, specs(top)).manipulated  # noqa: E731
    assert jnp.allclose(jax.jacobian(solved)(3.0), 0.5)
    assert jnp.allclose(jax.jit(solved)(3.0), jnp.array([2.0, 1.0]))

    # Differentiating a whole mapping gives its seeds a zero derivative.
    slopes = jax.grad(lambda th: solve_design(_linear_plant, th, specs(3.0)).manipulated[0])(base)
    assert float(slopes["a"]) == 0.0
    # b = (3 - 1) / (1 + gain) and a = 1 + b, so da/dgain = -2 / (1 + gain)^2.
    assert float(slopes["gain"]) == pytest.approx(-0.5, abs=1e-8)

    def captured(gain: jax.Array) -> jax.Array:
        simulate = lambda th: _linear_plant({**th, "gain": gain})  # noqa: E731
        return solve_design(simulate, {"a": 0.0, "b": 0.0}, specs(3.0)).manipulated[0]

    assert float(jax.grad(captured)(1.0)) == pytest.approx(-0.5, abs=1e-8)


def test_solve_design_follows_the_failure_contract() -> None:
    base = {"a": 0.0, "b": 0.0, "gain": 1.0}

    def out_of_reach(gain: jax.Array | float, check: bool = True) -> SpecResult:
        # a - b = 0 and a + gain * b = 30 meet at a = 15, above the bound.
        specs = [
            DesignSpec("a", lambda s: s["out"].n[0], 30.0, -10.0, 10.0),
            DesignSpec("b", lambda s: s["out"].n[1], 0.0, -10.0, 10.0),
        ]
        return solve_design(_linear_plant, {**base, "gain": gain}, specs, check=check)

    with pytest.raises(ConvergenceError, match=r"stopped at a bound: a at 10"):
        out_of_reach(1.0)
    attempt = out_of_reach(1.0, check=False)
    assert not attempt.converged and bool(jnp.all(jnp.isfinite(attempt.manipulated)))

    compiled = jax.jit(out_of_reach)(1.0)
    assert not compiled.converged
    for value in (compiled.theta["a"], compiled.manipulated, compiled.streams["out"].n):
        assert bool(jnp.all(jnp.isnan(value)))
    assert jnp.isnan(jax.grad(jax.jit(lambda g: out_of_reach(g).manipulated[0]))(1.0))


def _drum_from_above(theta: dict) -> dict:
    feed = dataclasses.replace(_feed(), p=jnp.asarray(7e6))
    vap, liq = flash_drum(feed, theta["T"], theta["P"])
    return {"vapor": vap, "liquid": liq}


def _drum(theta: dict) -> dict:
    vap, liq = flash_drum(_feed(), theta["T"], theta["P"])
    return {"vapor": vap, "liquid": liq}


def _vapor_fraction(streams: dict) -> jax.Array:
    return streams["vapor"].total / 100.0


@pytest.mark.parametrize("start", [300.0, 400.0])
def test_solve_design_leaves_a_flat_start(start: float) -> None:
    # The drum is all liquid at 300 K and all vapor at 400 K, so the vapor doesn't respond.
    spec = DesignSpec("T", _vapor_fraction, 0.4, 290.0, 420.0)
    solved = lambda goal: solve_design(  # noqa: E731
        _drum, {"T": start, "P": 8e5}, [dataclasses.replace(spec, target=goal)]
    ).theta["T"]
    t, slope = jax.value_and_grad(solved)(0.4)
    assert float(t) == pytest.approx(329.57, abs=0.01)
    step = 1e-4
    vapor = [float(_vapor_fraction(_drum({"T": t + d, "P": 8e5}))) for d in (-step, step)]
    assert float(slope) == pytest.approx(2.0 * step / (vapor[1] - vapor[0]), rel=1e-5)


def test_a_design_search_passes_over_a_jump() -> None:
    # The nearest sign change is a jump at 4, and the solution is at 7.
    def simulate(theta: dict) -> dict:
        a = theta["a"]
        n = jnp.array([jnp.where(a < 4.0, 2.0, 0.0) + jnp.clip(a - 6.0, 0.0, 1.5), 1.0])
        return {"out": Stream(n, jnp.asarray(300.0), jnp.asarray(1e5), ("x", "y"))}

    spec = DesignSpec("a", lambda s: s["out"].n[0], 1.0, 0.0, 10.0)
    for solve in (solve_design, jax.jit(solve_design, static_argnums=(0, 2))):
        result = solve(simulate, {"a": 1.0}, (spec,))
        assert float(result.theta["a"]) == pytest.approx(7.0, rel=1e-8)


def test_design_solves_reuse_the_compiled_units() -> None:
    def solved(start: float) -> float:
        spec = DesignSpec("T", lambda s: s["vapor"].total / 100.0, 0.4, 290.0, 420.0)
        return float(solve_design(_drum, {"T": start, "P": 8e5}, [spec]).theta["T"])

    solved(300.0)
    compiled = []
    monitoring.register_event_duration_secs_listener(
        lambda event, *_, **__: compiled.append(event) if "backend_compile" in event else None
    )
    assert solved(301.0) == pytest.approx(solved(400.0), rel=1e-9)
    assert not compiled


def test_a_unit_that_raises_at_every_point_says_so() -> None:
    def simulate(theta: dict) -> dict:
        return _drum({**theta, "P": 9e6})  # above the feed

    spec = DesignSpec("T", _vapor_fraction, 0.4, 290.0, 420.0)
    with pytest.raises(ValueError, match="can't raise pressure"):
        solve_design(simulate, {"T": 330.0}, [spec])


def test_a_compiled_design_search_matches_an_ordinary_one() -> None:
    spec = DesignSpec("T", _vapor_fraction, 0.4, 290.0, 420.0)

    def solved(start: jax.Array | float) -> SpecResult:
        return solve_design(_drum, {"T": start, "P": 8e5}, [spec])

    eager, compiled = solved(300.0), jax.jit(solved)(300.0)
    assert compiled.converged and eager.converged
    assert float(compiled.theta["T"]) == pytest.approx(float(eager.theta["T"]), rel=1e-10)
    assert int(compiled.report.iterations) == int(eager.report.iterations)


def test_a_design_search_starts_from_the_trial_that_almost_hit() -> None:
    # A step from 0 to 1 within 3.0 to 3.4, and flat elsewhere. The trial at 9 * 11 / 31 misses
    # by less than 1%, so the search stops there, and the middle of its bracket is flat.
    def simulate(theta: dict) -> dict:
        n = jnp.array([jnp.clip((theta["a"] - 3.0) / 0.4, 0.0, 1.0), 1.0])
        return {"out": Stream(n, jnp.asarray(300.0), jnp.asarray(1e5), ("x", "y"))}

    hit = 9.0 * 11 / 31
    goal = (hit - 3.0) / 0.4 + 0.001
    spec = DesignSpec("a", lambda s: s["out"].n[0], goal, 0.0, 9.0)
    result = solve_design(simulate, {"a": 1.0}, [spec])
    assert float(result.theta["a"]) == pytest.approx(3.0 + 0.4 * goal, rel=1e-8)


def test_solve_design_finds_two_coupled_targets_from_a_flat_start() -> None:
    truth = _drum_from_above({"T": 340.0, "P": 9e5})
    propane = lambda s: s["vapor"].n[0] / jnp.maximum(s["vapor"].total, 1e-9)  # noqa: E731
    specs = [
        DesignSpec("T", _vapor_fraction, float(_vapor_fraction(truth)), 290.0, 420.0),
        DesignSpec("P", propane, float(propane(truth)), 1e5, 7e6),
    ]
    result = solve_design(_drum_from_above, {"T": 300.0, "P": 2e6}, specs)
    assert jnp.allclose(result.manipulated, jnp.array([340.0, 9e5]), rtol=1e-5)


def test_solve_design_says_which_targets_are_out_of_reach() -> None:
    spec = DesignSpec("T", _vapor_fraction, 1.4, 290.0, 420.0, name="vapor fraction")
    with pytest.raises(ConvergenceError, match=r"vapor fraction ran from 0 to 1, which doesn't"):
        solve_design(_drum, {"T": 330.0, "P": 8e5}, [spec])


@pytest.mark.parametrize("size", [1e-6, 1.0, 1e7])
def test_solve_design_measures_a_miss_relative_to_its_target(size: float) -> None:
    def simulate(theta: dict) -> dict:
        n = size * jnp.array([theta["a"] ** 3, 1.0])
        return {"out": Stream(n, jnp.asarray(300.0), jnp.asarray(1e5), ("x", "y"))}

    spec = DesignSpec("a", lambda s: s["out"].n[0], 2.0 * size, 0.1, 9.0)
    result = solve_design(simulate, {"a": 1.0}, [spec])
    assert float(result.theta["a"]) == pytest.approx(2.0 ** (1 / 3), rel=1e-8)


def test_solve_design_rejects_ambiguous_specs() -> None:
    base = {"a": 0.0, "b": 0.0, "gain": 1.0}
    spec = DesignSpec("a", lambda s: s["out"].n[0], 3.0, -10.0, 10.0)
    with pytest.raises(ValueError, match="own manipulated"):
        solve_design(_linear_plant, base, [spec, spec])
    with pytest.raises(ValueError, match="theta only has"):
        solve_design(_linear_plant, {"b": 0.0, "gain": 1.0}, [spec])
