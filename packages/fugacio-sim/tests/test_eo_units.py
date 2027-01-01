"""Every equation-oriented block agrees with its sequential unit: names, defaults, and results."""

import inspect
from collections.abc import Callable
from dataclasses import MISSING, fields
from typing import Any

import jax
import jax.numpy as jnp
import pytest

from fugacio import sim
from fugacio.sim import Flowsheet, Stream, eo, package_for
from fugacio.sim.eo import EOFlowsheet
from fugacio.thermo.diagnostics import ConvergenceError
from fugacio.thermo.kinetics import PowerLaw
from fugacio.thermo.reaction_system import ReactionSet
from fugacio.thermo.reactions import Reaction

# --------------------------------------------------------------------------- #
# The cases: a block, its sequential unit, the feeds, and the settings
# --------------------------------------------------------------------------- #
LIGHT = ("methane", "propane", "n-pentane")
AMMONIA = ("nitrogen", "hydrogen", "ammonia")
OILY = ("water", "benzene", "ethanol")
ESTER = ("acetic acid", "ethanol", "ethyl acetate", "water")

SYNTHESIS = Reaction.of(AMMONIA, {"nitrogen": 1, "hydrogen": 3}, {"ammonia": 2})
ESTERIFICATION = Reaction.of(
    ESTER, {"acetic acid": 1, "ethanol": 1}, {"ethyl acetate": 1, "water": 1}
)
LAW = PowerLaw(a=jnp.asarray(5.0), ea=jnp.asarray(40e3), orders=jnp.array([1.0, 1.0, 0.0]))


def _stream(components: tuple[str, ...], n: list[float], t: float, p: float) -> Stream:
    return Stream(jnp.array(n), jnp.asarray(t), jnp.asarray(p), components)


WARM = _stream(LIGHT, [5.0, 3.0, 2.0], 320.0, 20e5)
COLD = _stream(LIGHT, [1.0, 2.0, 7.0], 280.0, 20e5)
GAS = _stream(LIGHT, [9.0, 1.0, 0.0], 330.0, 20e5)
LIQUID = _stream(LIGHT, [0.0, 1.0, 9.0], 290.0, 10e5)
SYNGAS = _stream(AMMONIA, [2.0, 6.0, 1.0], 650.0, 50e5)
WET = _stream(OILY, [5.0, 5.0, 0.2], 310.0, 1.2e5)
ACID = _stream(ESTER, [1.0, 1.0, 0.0, 0.0], 340.0, 1.013e5)

Case = tuple[Any, Callable[..., Any], list[Stream], dict[str, Any]]
CASES: dict[str, Case] = {
    "mixer": (eo.Mixer, sim.mix, [WARM, COLD], {}),
    "splitter": (eo.Splitter, sim.splitter, [WARM], {"fractions": [0.2, 0.8]}),
    "heater": (eo.Heater, sim.heater, [WARM], {"t_out": 350.0}),
    "heater-duty": (eo.Heater, sim.heater, [WARM], {"duty": 5e4, "dp": 1e5}),
    "heater-quality": (eo.Heater, sim.heater, [WARM], {"vapor_fraction": 0.3}),
    "valve": (eo.Valve, sim.valve, [WARM], {"p_out": 5e5}),
    "pump": (eo.Pump, sim.pump, [LIQUID], {"p_out": 30e5}),
    "compressor": (eo.Compressor, sim.compressor, [GAS], {"p_out": 40e5}),
    "turbine": (eo.Turbine, sim.turbine, [GAS], {"p_out": 10e5}),
    "flash": (eo.Flash, sim.flash_drum, [WARM], {"t": 300.0, "p": 10e5}),
    "adiabatic-flash": (eo.AdiabaticFlash, sim.adiabatic_flash, [WARM], {"p": 5e5}),
    "decanter": (eo.Decanter, sim.decanter, [WET], {"t": 300.0}),
    "component-separator": (
        eo.ComponentSeparator,
        sim.component_separator,
        [WARM],
        {"split_to_top": [1.0, 0.5, 0.0], "top_p": 5e5},
    ),
    "heat-exchanger": (eo.HeatExchanger, sim.heat_exchanger, [WARM, COLD], {"duty": 1e4}),
    "stoichiometric-reactor": (
        eo.StoichiometricReactor,
        sim.stoichiometric_reactor,
        [SYNGAS],
        {"reactions": SYNTHESIS, "conversion": 0.2, "key": "hydrogen", "duty": 0.0},
    ),
    "equilibrium-reactor": (
        eo.EquilibriumReactor,
        sim.equilibrium_reactor,
        [SYNGAS],
        {"reactions": SYNTHESIS},
    ),
    "equilibrium-reactor-adiabatic": (
        eo.EquilibriumReactor,
        sim.equilibrium_reactor,
        [SYNGAS],
        {"reactions": SYNTHESIS, "duty": 0.0},
    ),
    "cstr": (
        eo.CSTR,
        sim.cstr,
        [SYNGAS],
        {"reactions": SYNTHESIS, "volume": 0.1, "rate_laws": LAW},
    ),
    "pfr": (
        eo.PFR,
        sim.pfr,
        [SYNGAS],
        {"reactions": SYNTHESIS, "volume": 0.1, "rate_laws": LAW, "duty": 0.0, "dp": 1e5},
    ),
    "reactive-flash": (
        eo.ReactiveFlash,
        sim.reactive_flash,
        [ACID],
        {"reactions": ESTERIFICATION, "t": 340.0, "p": 1.0e5},
    ),
}
PACKAGES = {OILY: package_for(OILY, "unifac"), ESTER: package_for(ESTER, "unifac")}


def _outlets(result: Any) -> tuple[Stream, ...]:
    if isinstance(result, Stream):
        return (result,)
    return tuple(result.outlets) if hasattr(result, "outlets") else tuple(result)


@pytest.mark.parametrize("name", CASES)
def test_a_block_and_its_unit_give_the_same_streams(name: str) -> None:
    block, unit, feeds, settings = CASES[name]
    components = feeds[0].components
    model = PACKAGES.get(components, package_for(components))
    options = {} if unit in (sim.splitter, sim.component_separator) else {"model": model}
    positional = [feeds] if unit is sim.mix else feeds
    expected = _outlets(unit(*positional, **settings, **options))

    fs = EOFlowsheet(model=model)
    for i, feed in enumerate(feeds):
        fs.feed(f"in{i}", feed)
    outs = tuple(f"out{i}" for i in range(len(expected)))
    fs.add(block(inlets=tuple(f"in{i}" for i in range(len(feeds))), outlets=outs, **settings))
    solution = fs.solve()
    assert bool(solution.converged)
    for out, stream in zip(outs, expected, strict=True):
        assert jnp.allclose(solution[out].n, stream.n, rtol=1e-7, atol=1e-8)
        assert float(solution[out].t) == pytest.approx(float(stream.t), rel=1e-8)
        assert float(solution[out].p) == pytest.approx(float(stream.p), rel=1e-8)
        if bool(stream.phase_known):
            assert jnp.allclose(solution[out].vapor_n, stream.vapor_n, rtol=1e-7, atol=1e-7)


def test_blocks_and_units_agree_on_names_and_defaults() -> None:
    checked = set()
    pairs = [(block, unit) for block, unit, _, _ in CASES.values()]
    for block, unit in [*pairs, (eo.ThreePhaseFlash, sim.three_phase_flash)]:
        parameters = inspect.signature(unit).parameters
        for setting in fields(block):
            if setting.name in ("inlets", "outlets"):
                continue
            assert setting.name in parameters, f"{block.__name__}.{setting.name}"
            default = parameters[setting.name].default
            if default is inspect.Parameter.empty:
                assert setting.default is MISSING, f"{block.__name__}.{setting.name}"
            else:
                assert setting.default == default, f"{block.__name__}.{setting.name}"
        checked.add(block.__name__)
    others = {"Block", "Column", "Context", "Decision", "Objective", "Scales", "DOFReport"}
    others |= {"EOFlowsheet", "EOOptResult", "EOSolution", "optimize_flowsheet_eo"}
    assert checked == set(eo.__all__) - others


def test_three_phase_flash_block_matches_the_unit() -> None:
    model = PACKAGES[OILY]
    split = sim.decanter(WET, model=model, t=340.0)
    p, y = model.bubble_pressure(340.0, split[0].z)
    feed = Stream(split[0].n + split[1].n + 3.0 * y, jnp.asarray(340.0), p, OILY)
    expected = sim.three_phase_flash(feed, 340.0, p, model=model)
    fs = EOFlowsheet(model=model).feed("feed", feed)
    fs.add(eo.ThreePhaseFlash("feed", ("gas", "aqueous", "organic"), t=340.0, p=p))
    solution = fs.solve()
    for name, stream in zip(("gas", "aqueous", "organic"), expected, strict=True):
        assert jnp.allclose(solution[name].n, stream.n, rtol=1e-7)


# --------------------------------------------------------------------------- #
# Reactors in a flowsheet
# --------------------------------------------------------------------------- #
def test_rate_constants_reach_an_eo_solution_through_a_parameter() -> None:
    fs = EOFlowsheet().feed("feed", SYNGAS)
    fs.add(eo.CSTR("feed", "out", reactions="kinetics", volume="V"))

    def ammonia(a: jax.Array) -> jax.Array:
        law = PowerLaw(a=a, ea=LAW.ea, orders=LAW.orders)
        system = ReactionSet.from_reactions(SYNTHESIS, law)
        return fs.solve({"kinetics": system, "V": 0.1})["out"].n[2]

    ends = [float(ammonia(jnp.asarray(5.0 + step))) for step in (-0.01, 0.01)]
    slope = (ends[1] - ends[0]) / 0.02
    assert slope > 0.0
    assert float(jax.grad(ammonia)(jnp.asarray(5.0))) == pytest.approx(slope, rel=1e-4)
    with pytest.raises(ValueError, match="'kinetics' must hold a ReactionSet"):
        fs.solve({"kinetics": 1.0, "V": 0.1})


def test_an_ammonia_loop_agrees_both_ways() -> None:
    fresh = _stream(AMMONIA, [1.0, 3.0, 0.0], 650.0, 50e5)
    units = Flowsheet().feed("fresh", fresh)
    units.unit("mix", lambda a, b, th: sim.mix([a, b]), inputs=("fresh", "back"), outputs="in")
    units.unit(
        "reactor", lambda s, th: sim.equilibrium_reactor(s, SYNTHESIS), inputs="in", outputs="out"
    )
    units.unit(
        "separator",
        lambda s, th: sim.component_separator(s, [0.95, 0.95, 0.02]),
        inputs="out",
        outputs=("back", "product"),
    )
    blocks = EOFlowsheet().feed("fresh", fresh)
    blocks.add(eo.Mixer(("fresh", "back"), "in"))
    blocks.add(eo.EquilibriumReactor("in", "out", reactions=SYNTHESIS))
    blocks.add(eo.ComponentSeparator("out", ("back", "product"), split_to_top=[0.95, 0.95, 0.02]))
    one, other = units.solve(), blocks.solve()
    for name in ("back", "product"):
        assert jnp.allclose(one[name].n, other[name].n, rtol=1e-6)


# --------------------------------------------------------------------------- #
# Mistakes and failures
# --------------------------------------------------------------------------- #
def test_a_block_checks_its_ports_and_settings() -> None:
    assert eo.Valve("a", "b", p_out=1e5).inlets == ("a",)
    with pytest.raises(ValueError, match=r"Flash outlets must be \(vapor, liquid\)"):
        eo.Flash("a", "b", t=300.0, p=1e5)
    with pytest.raises(ValueError, match="not both"):
        eo.CSTR("a", "b", reactions=SYNTHESIS, volume=1.0, rate_laws=LAW, t_out=500.0, duty=0.0)
    with pytest.raises(ValueError, match="exactly one of extent or conversion"):
        eo.StoichiometricReactor("a", "b", reactions=SYNTHESIS)
    for settings, message in [
        ({"conversion": 0.5, "key": "ammonia"}, "isn't a reactant"),
        ({"conversion": 0.5, "key": "argon"}, "argon"),
        ({"extent": [0.1], "key": "nitrogen"}, "not to extent"),
    ]:
        fs = EOFlowsheet().feed("feed", SYNGAS)
        fs.add(eo.StoichiometricReactor("feed", "out", reactions=SYNTHESIS, **settings))
        with pytest.raises(ValueError, match=message):
            fs.solve()


def test_a_failed_block_is_named_and_never_raises_unchecked() -> None:
    fs = EOFlowsheet().feed("feed", WARM)
    fs.add(eo.Flash("feed", ("gas", "liquid"), t="T", p=10e5))
    fs.add(eo.Valve("liquid", "product", p_out=5e5))
    failed = fs.solve({"T": -5.0}, check=False)
    assert not bool(failed.converged)
    with pytest.raises(ConvergenceError, match="block 'gas': flash drum failed"):
        fs.solve({"T": -5.0})
    assert bool(fs.solve({"T": 300.0}).converged)


def test_a_guessed_inlet_pressure_does_not_reject_a_block() -> None:
    """The drum is declared before the pump that raises its feed's pressure."""
    fs = EOFlowsheet().feed("feed", LIQUID)
    fs.add(eo.Flash("high", ("gas", "liquid"), t=400.0, p=20e5))
    fs.add(eo.Pump("feed", "high", p_out=30e5))
    solution = fs.solve()
    assert float(solution["liquid"].p) == pytest.approx(20e5)
