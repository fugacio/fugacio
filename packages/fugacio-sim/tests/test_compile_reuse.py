"""Compile once: new operating points, re-solves, and new case runners reuse kernels.

A listener on JAX's backend-compile event counts compilations. After one
warm-up call, evaluating a unit, a package calculation, or a flowsheet at a new
operating point must not compile anything, and neither must a second case
runner built from an identical case.
"""

import jax
import jax.numpy as jnp
import pytest

from fugacio.sim import (
    Flowsheet,
    Stream,
    adiabatic_flash,
    care,
    compressor,
    dare,
    fit_fopdt,
    flash_drum,
    fopdt_step,
    heat_exchanger,
    heater,
    mix,
    package_for,
    pump,
    solve_qp,
    splitter,
    turbine,
    valve,
)
from fugacio.sim.cases.examples import example_case
from fugacio.sim.cases.runtime import CaseRunner
from fugacio.sim.cases.schema import ProcessCase
from fugacio.sim.properties import resolve_package
from fugacio.thermo import (
    PR,
    Reaction,
    bubble_temperature_gamma,
    dew_pressure_gamma,
    flash_lle,
    flash_pt,
    flash_pt_gamma,
    flash_pt_saft,
    flash_vlle,
    liquid_stability,
    psat_eos,
    rachford_rice,
    saturation_pressures,
)
from fugacio.thermo._iteration import primal_call
from fugacio.thermo.reaction_equilibrium import equilibrium
from fugacio.thermo.sensitivity import linearize

_COMPILES = [0]


def _count(event: str, duration: float, **kwargs: object) -> None:
    if event.endswith("backend_compile_duration"):
        _COMPILES[0] += 1


jax.monitoring.register_event_duration_secs_listener(_count)


def _compiles_during(call, *args) -> int:
    before = _COMPILES[0]
    jax.block_until_ready(jax.tree_util.tree_leaves(call(*args)))
    return _COMPILES[0] - before


LIGHT = ("methane", "propane", "n-pentane")
Z = jnp.array([0.5, 0.3, 0.2])
PKG = package_for(LIGHT)
FEED = Stream.from_fractions(LIGHT, Z, 10.0, 320.0, 20e5)
GAS = Stream.from_fractions(("methane",), jnp.ones(1), 1.0, 300.0, 5e5)
LIQUID = Stream.from_fractions(("n-pentane",), jnp.ones(1), 1.0, 300.0, 2e5)

CALLS = {
    "flash_drum": (lambda t: flash_drum(FEED, t, 20e5), 320.0, 325.0),
    "adiabatic_flash": (lambda p: adiabatic_flash(FEED, p).outlets, 10e5, 12e5),
    "heater_t_out": (lambda t: heater(FEED, t_out=t).outlet, 350.0, 360.0),
    "heater_duty": (lambda q: heater(FEED, duty=q).outlet, 1e4, 2e4),
    "valve": (lambda p: valve(FEED, p), 10e5, 12e5),
    "pump": (lambda p: pump(LIQUID, p).outlet, 10e5, 12e5),
    "compressor": (lambda p: compressor(GAS, p).outlet, 10e5, 12e5),
    "turbine": (lambda p: turbine(GAS, p).outlet, 2e5, 3e5),
    "mix": (
        lambda t: mix([FEED, Stream.from_fractions(LIGHT, Z, 5.0, t, 20e5)]),
        330.0,
        340.0,
    ),
    "package_flash_pt": (lambda t: PKG.flash_pt(t, 20e5, Z), 320.0, 330.0),
    "package_flash_ph": (
        lambda h: PKG.flash_ph(20e5, h, Z),
        float(PKG.mixture_enthalpy(320.0, 20e5, Z)),
        float(PKG.mixture_enthalpy(330.0, 20e5, Z)),
    ),
    "package_bubble_pressure": (lambda t: PKG.bubble_pressure(t, Z), 250.0, 260.0),
    "heat_exchanger_approach": (
        lambda approach: heat_exchanger(
            Stream.from_fractions(LIGHT, Z, 10.0, 450.0, 20e5), FEED, min_approach=approach
        ),
        15.0,
        16.0,
    ),
}


@pytest.mark.parametrize("name", list(CALLS))
def test_a_new_operating_point_reuses_the_compiled_kernel(name) -> None:
    call, first, second = CALLS[name]
    _compiles_during(call, first)
    assert _compiles_during(call, second) == 0


PAIR = package_for(("water", "n-hexane"), "unifac")
HALF = jnp.array([0.5, 0.5])
PAIR_CONSTANTS = (PAIR.tc, PAIR.pc, PAIR.omega)
LIGHT_CONSTANTS = (PKG.tc, PKG.pc, PKG.omega)
SAFT = package_for(LIGHT, "pcsaft").params
SHIFT = Reaction.parse("n-butane = isobutane", ("n-butane", "isobutane"))
CURVES = {"vapor_pressure": PAIR.vapor_pressure}
WEIGHTS = (jnp.array([[0.0], [0.1]]), jnp.eye(2), jnp.eye(1))

#: Functions of an operating point ``k`` near 1 that don't go through a package or a unit.
FUNCTIONS = {
    "flash_pt": lambda k: flash_pt(PR, 320.0 * k, 20e5, Z, *LIGHT_CONSTANTS),
    "psat_eos": lambda k: psat_eos(PR, 300.0 * k, 370.0, 42e5, 0.15),
    "saturation_pressures": lambda k: saturation_pressures(PR, 300.0 * k, *LIGHT_CONSTANTS),
    "rachford_rice": lambda k: rachford_rice(HALF, jnp.array([2.0 * k, 0.4])),
    "flash_lle": lambda k: flash_lle(PAIR.activity, 300.0 * k, HALF),
    "liquid_stability": lambda k: liquid_stability(PAIR.activity, 300.0 * k, HALF),
    "flash_gamma": lambda k: flash_pt_gamma(
        PAIR.activity, 330.0 * k, 1e5, HALF, *PAIR_CONSTANTS, **CURVES
    ),
    "bubble_temperature_gamma": lambda k: bubble_temperature_gamma(
        PAIR.activity, 1e5 * k, HALF, *PAIR_CONSTANTS, **CURVES
    ),
    "dew_pressure_gamma": lambda k: dew_pressure_gamma(
        PAIR.activity, 330.0 * k, HALF, *PAIR_CONSTANTS, **CURVES
    ),
    "flash_vlle": lambda k: flash_vlle(
        PAIR.activity, 330.0 * k, 1e5, HALF, *PAIR_CONSTANTS, **CURVES
    ),
    "flash_saft": lambda k: flash_pt_saft(SAFT, 320.0 * k, 20e5, Z, *LIGHT_CONSTANTS),
    "equilibrium": lambda k: equilibrium(SHIFT, jnp.array([1.0, 0.0]), 400.0 * k, 1e5),
    "solve_qp": lambda k: solve_qp(jnp.eye(2), k * HALF, lb=-1.0, ub=1.0),
    "dare": lambda k: dare(k * jnp.array([[0.9, 0.1], [0.0, 0.8]]), *WEIGHTS),
    "care": lambda k: care(-k * jnp.array([[0.9, 0.1], [0.0, 0.8]]), *WEIGHTS),
    "fit_fopdt": lambda k: fit_fopdt(
        jnp.linspace(0.0, 10.0, 20), fopdt_step(jnp.linspace(0.0, 10.0, 20), 2.0 * k, 3.0, 1.0)
    ),
}


@pytest.mark.parametrize("name", list(FUNCTIONS))
def test_a_function_called_directly_compiles_once(name) -> None:
    call = FUNCTIONS[name]
    _compiles_during(call, 1.0)
    assert _compiles_during(call, 1.001) == 0


def _recycle() -> Flowsheet:
    fs = Flowsheet()
    fs.feed("fresh", FEED)
    fs.unit(
        "mixer",
        lambda fresh, recycle, th: mix([fresh, recycle]),
        inputs=("fresh", "recycle"),
        outputs=("mixed",),
    )
    fs.unit(
        "drum",
        lambda mixed, th: flash_drum(mixed, th["T"], 20e5),
        inputs=("mixed",),
        outputs=("vapor", "liquid"),
    )
    fs.unit(
        "split",
        lambda liquid, th: splitter(liquid, jnp.array([th["r"], 1.0 - th["r"]])),
        inputs=("liquid",),
        outputs=("recycle", "purge"),
    )
    return fs


def test_a_flowsheet_resolve_reuses_its_recycle_map() -> None:
    fs = _recycle()

    def solve(t, r):
        result = fs.solve_with_info({"T": jnp.asarray(t), "r": jnp.asarray(r)})
        assert bool(result.converged)
        return result.streams

    _compiles_during(solve, 320.0, 0.5)
    assert _compiles_during(solve, 325.0, 0.6) == 0


def test_a_new_case_runner_reuses_unit_templates() -> None:
    case = example_case("heater")
    CaseRunner(case).evaluate()
    assert _compiles_during(lambda: CaseRunner(case).evaluate().metrics) == 0


def test_detached_primal_keeps_the_same_executable_inside_autodiff() -> None:
    @jax.jit
    def kernel(x):
        return jnp.sin(x) + jnp.cos(x)

    def forward(x):
        return primal_call(kernel, (x,))

    point = jnp.asarray(0.3)
    forward(point).block_until_ready()
    assert _compiles_during(lambda: jax.linearize(forward, point)[0]) == 0
    assert jax.grad(forward)(point) == 0.0


def test_new_process_points_reuse_the_compiled_unit_tangents() -> None:
    runner = CaseRunner(example_case("recycle"))

    def vector(point):
        return jnp.atleast_1d(runner.evaluate({"temperature": point[0]}).metrics["duty"])

    def derivative(temperature):
        return linearize(vector, jnp.array([temperature])).jacobian()

    # Initialize the primal and derivative contexts, including the callbacks
    # for the first changed operating point. Later points reuse their kernels.
    derivative(350.0).block_until_ready()
    derivative(351.0).block_until_ready()
    assert _compiles_during(derivative, 352.0) == 0
    assert _compiles_during(derivative, 353.0) == 0


def test_templates_that_differ_in_a_literal_setting_never_share_a_kernel() -> None:
    def literal(t_out: float) -> ProcessCase:
        document = example_case("heater").to_dict()
        document["units"][0]["settings"]["t_out"] = {"value": t_out, "unit": "K"}
        return ProcessCase.from_dict(document)

    for t_out in (350.0, 360.0):
        evaluation = CaseRunner(literal(t_out)).evaluate()
        assert float(evaluation.streams["product"].t) == pytest.approx(t_out)


def test_case_column_cold_and_profile_starts_share_the_compiled_solver() -> None:
    document = example_case("heater").to_dict()
    document.update(
        components=["benzene", "toluene"],
        parameters={"reflux": {"value": 2.5, "unit": "1", "lower": 1.1, "upper": 5}},
        feeds={
            "feed": {
                "flow": {"value": 100, "unit": "mol/s"},
                "z": [0.5, 0.5],
                "temperature": {"value": 365, "unit": "K"},
                "pressure": {"value": 1.013, "unit": "bar"},
            }
        },
        units=[
            {
                "name": "column",
                "kind": "column",
                "inlets": ["feed"],
                "outlets": ["distillate", "bottoms"],
                "settings": {
                    "n_stages": 4,
                    "feed_stages": [2],
                    "p": {"value": 1.013, "unit": "bar"},
                    "specs": [
                        {"kind": "reflux_ratio", "value": {"parameter": "reflux"}},
                        {"kind": "distillate_rate", "value": {"value": 50, "unit": "mol/s"}},
                    ],
                },
            }
        ],
        metrics={
            "duty": {"expression": {"unit": "column", "property": "reboiler_duty"}, "unit": "W"}
        },
    )
    runner = CaseRunner(ProcessCase.from_dict(document))
    kernel = runner._unit_kernels["column"]
    inputs = (runner._flow.feeds["feed"],)
    cold = kernel(inputs, runner.defaults, runner.package, None)
    assert cold.report.converged
    seed = {
        "liquid": cold.profiles["stage_liquid"],
        "vapor": cold.profiles["stage_vapor"],
        "t": cold.profiles["t"],
        "condenser_duty": cold.quantities["condenser_duty"],
        "reboiler_duty": cold.quantities["reboiler_duty"],
    }

    def warm():
        return kernel(inputs, runner.defaults, runner.package, seed)

    assert _compiles_during(warm) == 0
    result = warm()
    assert result.report.converged and result.report.iterations == 0
    changed = {"reflux": jnp.asarray(2.6)}
    assert _compiles_during(lambda: kernel(inputs, changed, runner.package, seed)) == 0
    assert kernel(inputs, changed, runner.package, seed).report.converged


def test_a_method_name_makes_the_same_package_once():
    pair = ("ethanol", "water")
    feed = Stream.from_fractions(pair, jnp.array([0.1, 0.9]), 10.0, 300.0, 1.5e5)
    package = package_for(pair, "nrtl")
    expected = float(heater(feed, t_out=350.0, model=package).duty)
    # A package that's first built inside a trace must not hold on to its tracers.
    resolve_package.__globals__["_named_package"].cache_clear()
    slope = jax.grad(lambda t: heater(feed, t_out=t, model="nrtl").duty)(350.0)
    assert float(slope) > 0.0
    assert resolve_package(pair, "nrtl") is resolve_package(pair, "nrtl")
    assert float(heater(feed, t_out=350.0, model="nrtl").duty) == expected
    assert _compiles_during(lambda t: heater(feed, t_out=t, model="nrtl").duty, 345.0) == 0
    fs = Flowsheet(model="nrtl")
    fs.feed("feed", feed)
    fs.unit("h", lambda s, th: heater(s, t_out=th, model="nrtl"), inputs="feed", outputs="out")
    assert fs.solve_with_info(350.0).accepted


def test_an_unknown_method_name_lists_the_known_ones():
    with pytest.raises(ValueError, match=r"unknown thermodynamic method 'nrlt'.*nrtl"):
        heater(FEED, t_out=330.0, model="nrlt")
    with pytest.raises(KeyError, match="no curated NRTL parameters"):
        heater(FEED, t_out=330.0, model="nrtl")
    with pytest.raises(TypeError, match="pass a method name"):
        heater(FEED, t_out=330.0, model=3)
