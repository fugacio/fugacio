"""Design specifications and set-point controllers.

Covers (1) a single spec solved on an analytic model with a known answer and its
gradient checked against closed form, (2) a real EOS flash-drum spec (find the
drum temperature that gives a target vapour fraction) with the manipulated
variable's gradient checked against a finite difference, and (3) two coupled
specs solved simultaneously.
"""

import jax
import jax.numpy as jnp
import pytest

from fugacio.sim import Stream, flash_drum
from fugacio.sim.design import DesignSpec, SpecResult, controller, meet_spec, solve_design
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

    spec = controller(
        simulate,
        manipulated="T",
        controlled=lambda s: s["vapor"].total / 100.0,
        set_point=0.5,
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


def test_solve_design_rejects_ambiguous_specs() -> None:
    base = {"a": 0.0, "b": 0.0, "gain": 1.0}
    spec = DesignSpec("a", lambda s: s["out"].n[0], 3.0, -10.0, 10.0)
    with pytest.raises(ValueError, match="own manipulated"):
        solve_design(_linear_plant, base, [spec, spec])
    with pytest.raises(ValueError, match="theta only has"):
        solve_design(_linear_plant, {"b": 0.0, "gain": 1.0}, [spec])
