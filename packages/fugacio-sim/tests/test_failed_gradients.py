"""A failed solve has a NaN gradient, never a zero that an optimizer could act on."""

from collections.abc import Callable

import jax
import jax.numpy as jnp
import pytest

from fugacio.sim import (
    Flowsheet,
    ReactionSet,
    Stream,
    azeotrope_pressure,
    batch_reactor,
    cstr,
    decanter_with_info,
    equilibrium_reactor,
    flash_drum,
    package_for,
    pfr,
    reactive_flash,
    stoichiometric_reactor,
    tear_solve,
    three_phase_flash_with_info,
    txy_diagram,
    underwood_min_reflux,
)
from fugacio.sim.eo import EOFlowsheet, Flash
from fugacio.sim.mpc import care, dare
from fugacio.thermo.kinetics import PowerLaw
from fugacio.thermo.reactions import Reaction

NAMES = ("methane", "oxygen", "carbon dioxide", "water")
BURN = Reaction.of(NAMES, {"methane": 1, "oxygen": 2}, {"carbon dioxide": 1, "water": 2})
LAW = PowerLaw(a=jnp.asarray(1e6), ea=jnp.asarray(1e4), orders=jnp.array([1.0, 1.0, 0.0, 0.0]))
KINETIC = ReactionSet.from_reactions(BURN, LAW)
OILY = ("water", "benzene")
UNIFAC = package_for(OILY, "unifac")


def _gas(t: jax.Array) -> Stream:
    return Stream(jnp.array([1.0, 2.0, 0.0, 0.0]), t, jnp.asarray(1e5), NAMES)


def _liquid(t: jax.Array) -> Stream:
    return Stream(jnp.array([5.0, 5.0]), t, jnp.asarray(5e5), OILY)


def _flash(t: jax.Array) -> jax.Array:
    drum = EOFlowsheet().feed("feed", _gas(jnp.asarray(400.0)))
    drum.add(Flash("feed", ("gas", "liquid"), t="t", p=1e5))
    return drum.solve({"t": t}, check=False)["gas"].total


# Undiluted flames that pass the temperature limit, impossible separations, and bad inputs.
FAILURES: dict[str, tuple[Callable[[jax.Array], jax.Array], float]] = {
    "equilibrium": (
        lambda t: equilibrium_reactor(_gas(t), BURN, duty=0.0, check=False).outlet.t,
        600.0,
    ),
    "stoichiometric": (
        lambda t: (
            stoichiometric_reactor(_gas(t), BURN, conversion=1.0, duty=0.0, check=False).outlet.t
        ),
        600.0,
    ),
    "cstr": (lambda t: cstr(_gas(t), KINETIC, 1.0, duty=0.0, check=False).outlet.n[0], 600.0),
    "pfr": (lambda t: pfr(_gas(t), KINETIC, 1.0, duty=0.0, check=False).outlet.n[0], 600.0),
    "batch": (
        lambda t: batch_reactor(_gas(t), KINETIC, 1.0, duty=0.0, check=False).contents.n[0],
        600.0,
    ),
    "reactive-flash": (
        lambda t: reactive_flash(_gas(jnp.asarray(400.0)), BURN, t, 1e5, check=False).vapor.total,
        -5.0,
    ),
    "decanter": (
        lambda t: decanter_with_info(_liquid(t), model=UNIFAC).liquid_i.n[0],
        -5.0,
    ),
    "three-phase": (
        lambda t: (
            three_phase_flash_with_info(
                _liquid(jnp.asarray(300.0)), t, 5e5, model=UNIFAC
            ).vapor.total
        ),
        300.0,
    ),
    "eo-flowsheet": (_flash, -5.0),
    "underwood": (
        lambda q: underwood_min_reflux(
            jnp.array([1.0, 0.0]), jnp.array([1.0, 0.0]), jnp.array([2.0, 1.0]), q, 0, 1
        )[0],
        1.0,
    ),
    "dare": (lambda a: dare(a * jnp.eye(1), jnp.zeros((1, 1)), 1.0, 1.0)[0, 0], 1.5),
    "care": (lambda a: care(a * jnp.eye(1), jnp.zeros((1, 1)), 1.0, 1.0)[0, 0], 1.5),
}


@pytest.mark.parametrize("name", FAILURES)
def test_a_failed_solve_has_a_nan_gradient(name: str) -> None:
    function, at = FAILURES[name]
    x = jnp.asarray(at)
    assert jnp.isnan(jax.grad(function)(x))
    assert jnp.isnan(jax.jvp(function, (x,), (jnp.asarray(1.0),))[1])


def _plant(t: jax.Array) -> jax.Array:
    plant = Flowsheet().feed("feed", _gas(jnp.asarray(400.0)))
    plant.unit(
        "drum", lambda s, th: flash_drum(s, th, 1e5), inputs="feed", outputs=("gas", "liquid")
    )
    return plant.solve(t)["gas"].total


def _eo_plant(t: jax.Array) -> jax.Array:
    drum = EOFlowsheet().feed("feed", _gas(jnp.asarray(400.0)))
    drum.add(Flash("feed", ("gas", "liquid"), t="t", p=1e5))
    return drum.solve({"t": t})["gas"].total


#: Calls that mask a failure themselves, because a compiled call can't raise an error.
COMPILED: dict[str, tuple[Callable[[jax.Array], jax.Array], float]] = {
    "flowsheet": (_plant, -5.0),
    "eo-flowsheet": (_eo_plant, -5.0),
    "recycle": (lambda a: tear_solve(lambda x, th: x + th, jnp.asarray(1.0), a, max_iter=3), 1.0),
    "azeotrope": (lambda t: azeotrope_pressure(package_for(("methane", "propane")), t).x1, 200.0),
    "bubble": (lambda p: txy_diagram(UNIFAC, p, n=3).t[1], -1.0),
}


@pytest.mark.parametrize("name", COMPILED)
def test_a_failed_compiled_call_has_a_nan_gradient(name: str) -> None:
    function, at = COMPILED[name]
    assert jnp.isnan(jax.jit(function)(at))
    assert jnp.isnan(jax.jit(jax.grad(function))(at))
    assert jnp.isnan(jax.jit(jax.jacfwd(function))(at))


def test_a_failed_scenario_spares_the_gradient_of_the_others() -> None:
    names, z = ("n-hexane", "n-heptane"), jnp.array([0.4, 0.6])
    package = package_for(names)

    def total(scale: jax.Array, kept: jax.Array) -> jax.Array:
        # The last one is far above the critical temperature.
        temperatures = scale * jnp.array([350.0, 360.0, 900.0])
        solved = jax.vmap(lambda t: package.bubble_pressure_with_info(t, z))(temperatures)
        return jnp.sum(jnp.where(kept, solved.value.value, 0.0))

    solved = jnp.array([True, True, False])
    slope = jax.grad(total)(1.0, solved)
    assert float(slope) == pytest.approx(float(jax.jacfwd(total)(1.0, solved)))
    alone = sum(
        t * jax.grad(lambda t: package.bubble_pressure(t, z).value)(t) for t in (350.0, 360.0)
    )
    assert float(slope) == pytest.approx(float(alone))
    # Nothing hides a failure that's used.
    assert bool(jnp.isnan(jax.grad(total)(1.0, jnp.ones(3, bool))))
