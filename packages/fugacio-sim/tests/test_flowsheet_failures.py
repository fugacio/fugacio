"""A flowsheet reports a unit's failure by name, and never raises for it."""

from collections.abc import Callable
from typing import Any

import jax
import jax.numpy as jnp
import pytest

from fugacio.sim import (
    Flowsheet,
    Stream,
    component_separator,
    compressor,
    flash_drum,
    heat_exchanger,
    heater,
    mix,
    package_for,
    pump,
    splitter,
    turbine,
    valve,
)
from fugacio.sim.acceptance import _audit_kernel
from fugacio.thermo.diagnostics import ConvergenceError, SolveStatus, residual_report

COMPONENTS = ("methane", "propane")
FEED = Stream(jnp.array([5.0, 5.0]), jnp.asarray(300.0), jnp.asarray(20e5), COMPONENTS)
GOOD, BAD = {"T": 250.0}, {"T": -5.0}


def _plant(model: Any = None) -> Flowsheet:
    fs = Flowsheet(model=model)
    fs.feed("fresh", FEED)
    fs.unit("mixer", lambda a, b, th: mix([a, b]), inputs=("fresh", "recycle"), outputs="mixed")
    fs.unit(
        "drum", lambda s, th: flash_drum(s, th["T"], 10e5), inputs="mixed", outputs=("gas", "liq")
    )
    fs.unit("split", lambda s, th: splitter(s, [0.5, 0.5]), inputs="liq", outputs=("back", "purge"))
    fs.unit("booster", lambda s, th: pump(s, 20e5), inputs="back", outputs="recycle")
    return fs


PLANT = _plant()


@pytest.mark.parametrize("strategy", ["sequential", "simultaneous"])
@pytest.mark.parametrize("retain", [False, True])
def test_a_failed_unit_in_a_recycle_is_reported_by_name(strategy: str, retain: bool) -> None:
    result = PLANT.solve_with_info(BAD, strategy=strategy, retain_results=retain)
    failed = [name for name, r in result.reports.items() if not bool(r.converged)]
    assert failed[0] == "unit:drum"
    assert int(result.reports["unit:drum"].status) == int(SolveStatus.INVALID_INPUT)
    assert bool(result.reports["unit:mixer"].converged)
    assert not bool(result.converged)
    assert jnp.all(jnp.isnan(result["gas"].n))
    with pytest.raises(ConvergenceError, match="unit drum: flash drum failed"):
        result.check()
    # The flowsheet keeps nothing of the failure.
    assert bool(PLANT.solve_with_info(GOOD, strategy=strategy).converged)


def test_a_failed_unit_stops_only_the_units_downstream() -> None:
    fs = Flowsheet()
    fs.feed("fresh", FEED)
    fs.unit("halves", lambda s, th: splitter(s, [0.5, 0.5]), inputs="fresh", outputs=("a", "b"))
    fs.unit("bad", lambda s, th: flash_drum(s, th["T"], 10e5), inputs="a", outputs=("g", "l"))
    fs.unit("after", lambda s, th: pump(s, 20e5), inputs="l", outputs="out")
    fs.unit("good", lambda s, th: flash_drum(s, 250.0, 10e5), inputs="b", outputs=("g2", "l2"))
    result = fs.solve_with_info(BAD)
    states = {name: bool(r.converged) for name, r in result.reports.items() if "unit" in name}
    assert states == {
        "unit:halves": True,
        "unit:bad": False,
        "unit:after": False,
        "unit:good": True,
    }
    assert float(result["g2"].total) > 0.0
    assert "isn't finite" in result.units["after"].failure


def test_a_failure_has_no_derivative_and_a_compiled_solve_agrees() -> None:
    def gas(t: jax.Array) -> jax.Array:
        return PLANT.solve_with_info({"T": t}).streams["gas"].total

    assert jnp.isfinite(jax.grad(gas)(250.0))
    assert jnp.isnan(jax.grad(gas)(-5.0))
    compiled = jax.jit(PLANT.solve_with_info)(BAD)
    assert not bool(compiled.converged)
    assert not bool(compiled.reports["unit:drum"].converged)


def test_a_recycle_backs_away_from_a_point_where_a_unit_fails() -> None:
    """The unit fails above 2 mol/s, which a full step of the recycle passes."""

    def fussy(s: Stream, th: Any) -> Stream:
        flow = s.total
        if not isinstance(flow, jax.core.Tracer) and float(flow) > 2.0:
            report = residual_report(jnp.ones(1))
            raise ConvergenceError(report, "fussy unit")
        n = jnp.where(flow > 2.0, jnp.nan, FEED.n * 0.1 * (1.0 + 0.9 * jnp.sin(3.0 * flow)))
        return Stream(n, s.t, s.p, COMPONENTS)

    fs = Flowsheet().feed("fresh", FEED)
    fs.unit("fussy", lambda f, s, th: fussy(s, th), inputs=("fresh", "x"), outputs="y")
    fs.unit("back", lambda s, th: s, inputs="y", outputs="x")
    result = fs.solve_with_info(guess={"x": Stream(FEED.n * 0.1, FEED.t, FEED.p, COMPONENTS)})
    assert bool(result.converged)
    flow = float(result["x"].total)
    assert flow == pytest.approx(1.0 + 0.9 * float(jnp.sin(3.0 * flow)), abs=1e-8)


def test_a_mistake_in_the_specification_still_raises() -> None:
    fs = Flowsheet().feed("fresh", FEED)
    raise_pressure: Callable[..., Any] = lambda s, th: flash_drum(s, 250.0, 30e5)  # noqa: E731
    fs.unit("drum", raise_pressure, inputs="fresh", outputs=("gas", "liq"))
    with pytest.raises(ValueError, match="can't raise pressure"):
        fs.solve_with_info()


def test_an_audited_solve_differentiates_and_compiles_its_audit_once() -> None:
    fs = _plant(package_for(COMPONENTS))
    assert bool(fs.solve_with_info(GOOD).accepted)
    size = _audit_kernel._cache_size()
    slope = float(jax.grad(lambda t: fs.solve({"T": t})["gas"].total)(250.0))
    ends = [float(fs.solve({"T": t})["gas"].total) for t in (249.9, 250.1)]
    assert slope == pytest.approx((ends[1] - ends[0]) / 0.2, rel=1e-4)
    assert _audit_kernel._cache_size() == size


@pytest.mark.parametrize("value", [-5.0, 0.0, float("nan"), float("inf")])
def test_a_unit_refuses_an_impossible_temperature_or_pressure(value: float) -> None:
    vapor = Stream(FEED.n, jnp.asarray(400.0), jnp.asarray(20e5), COMPONENTS)
    for call in (
        lambda: flash_drum(FEED, value, 10e5),
        lambda: heater(FEED, t_out=value),
        lambda: heat_exchanger(vapor, FEED, t_hot_out=value),
    ):
        with pytest.raises(
            ConvergenceError, match="temperature must be a positive number of kelvins"
        ):
            call()
    for call in (
        lambda: flash_drum(FEED, 250.0, value),
        lambda: valve(FEED, value),
        lambda: pump(FEED, value),
        lambda: compressor(vapor, value),
        lambda: turbine(vapor, value),
        lambda: mix([FEED, FEED], p=value),
    ):
        with pytest.raises(ConvergenceError, match="pressure must be a positive number of pascals"):
            call()


@pytest.mark.parametrize("method", ["anderson", "wegstein", "newton"])
def test_a_recycle_without_a_steady_state_fails(method: str) -> None:
    """The flow of what can't leave grows until the feed is lost in its roundoff."""
    fs = Flowsheet()
    fs.feed("fresh", FEED)
    fs.unit("mixer", lambda a, b, th: mix([a, b]), inputs=("fresh", "recycle"), outputs="mixed")
    fs.unit(
        "drum",
        lambda s, th: component_separator(s, [1.0, 0.0]),
        inputs="mixed",
        outputs=("gas", "recycle"),
    )
    result = fs.solve_with_info(method=method)
    assert not bool(result.converged)
    with pytest.raises(ConvergenceError) as caught:
        result.check()
    if method == "anderson":
        assert "The recycle grows without limit. Something that enters may be unable to leave" in (
            str(caught.value)
        )


def test_a_stream_is_valid_whatever_its_flow() -> None:
    n = jnp.array([1.0, 2.0, 3.0]) / 3.0 * 1e7
    components = ("methane", "propane", "n-butane")
    stream = Stream(n, jnp.asarray(300.0), jnp.asarray(1e5), components, n * (1.0 + 4e-16))
    assert bool(stream.report.converged)
    short = Stream(n, jnp.asarray(300.0), jnp.asarray(1e5), components, n * (1.0 + 1e-6))
    assert not bool(short.report.converged)


def test_a_simultaneous_solve_that_stalls_points_to_the_other_strategy() -> None:
    """Nothing leaves as a gas at the starting point, so the equations are singular there."""
    fs = Flowsheet()
    fs.feed("fresh", FEED)
    fs.unit("mixer", lambda a, b, th: mix([a, b]), inputs=("fresh", "recycle"), outputs="mixed")
    fs.unit(
        "split", lambda s, th: splitter(s, [1.0, 0.0]), inputs="mixed", outputs=("recycle", "out")
    )
    result = fs.solve_with_info(strategy="simultaneous")
    with pytest.raises(ConvergenceError, match='strategy="sequential" converges from farther'):
        result.check()


@pytest.mark.parametrize("strategy", ["sequential", "simultaneous"])
def test_a_guess_from_another_pressure_starts_a_recycle(strategy: str) -> None:
    fs = Flowsheet()
    fs.feed("fresh", Stream(FEED.n, FEED.t, jnp.asarray(50e5), COMPONENTS))
    fs.unit("mixer", lambda a, b, th: mix([a, b]), inputs=("fresh", "recycle"), outputs="mixed")
    fs.unit(
        "drum",
        lambda s, th: flash_drum(s, 250.0, th["drum"]),
        inputs="mixed",
        outputs=("gas", "liq"),
    )
    fs.unit("split", lambda s, th: splitter(s, [0.7, 0.3]), inputs="gas", outputs=("back", "purge"))
    fs.unit(
        "booster", lambda s, th: compressor(s, th["loop"]).outlet, inputs="back", outputs="recycle"
    )
    low = {"loop": 12e5, "drum": 10e5}
    high = {"loop": 30e5, "drum": 28e5}
    guess = fs.solve(low)
    cold = fs.solve_with_info(high, strategy=strategy)
    # The guess would have the drum raise the pressure of the recycle from 12 to 28 bar.
    warm = fs.solve_with_info(high, guess=guess, strategy=strategy)
    warm.check()
    assert jnp.allclose(warm["purge"].n, cold["purge"].n, rtol=1e-6)
    # So would a first guess that's set by hand.
    fs.tear("recycle", guess["recycle"])
    by_hand = fs.solve_with_info(high, strategy=strategy)
    assert jnp.allclose(by_hand["purge"].n, cold["purge"].n, rtol=1e-6)
