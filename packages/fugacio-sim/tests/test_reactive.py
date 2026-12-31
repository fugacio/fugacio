"""Reactive flash: simultaneous reaction and phase equilibrium.

The esterification ``acetic acid + ethanol <=> ethyl acetate + water`` is the
canonical reactive-distillation system and is equimolar (no net mole change).
`reactive_flash` must return a state where the liquid satisfies reaction
equilibrium (activity quotient equals ``K(T)``) and the V/L material balance
(total moles conserved for the equimolar reaction). Energy-balanced reactive
columns are covered in ``test_reactive_mesh.py``.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from fugacio.sim import ReactionSet, Stream, equilibrium_reactor, package_for, reactive_flash
from fugacio.thermo import component_arrays, get
from fugacio.thermo.acceptance import PhysicalAcceptanceWarning
from fugacio.thermo.activity.models import nrtl
from fugacio.thermo.constants import P_REF, R
from fugacio.thermo.ideal import ideal_gas_coeffs
from fugacio.thermo.package import GammaPhiPackage, gamma_phi_package
from fugacio.thermo.reactions import Reaction, delta_g_rxn, reaction_arrays
from fugacio.thermo.reference import ln_liquid_reference_fugacity
from fugacio.thermo.vapor_pressure import vapor_pressures_for

COMPS = ("acetic acid", "ethanol", "ethyl acetate", "water")
RX = Reaction.of(COMPS, {"acetic acid": 1, "ethanol": 1}, {"ethyl acetate": 1, "water": 1})
P = 101325.0


def _model() -> GammaPhiPackage:
    arr = component_arrays(list(COMPS))
    alpha = jnp.full((4, 4), 0.3) - jnp.eye(4) * 0.3
    activity = nrtl(a=jnp.zeros((4, 4)), b=jnp.zeros((4, 4)), alpha=alpha)
    cp = ideal_gas_coeffs([get(c) for c in COMPS])
    return gamma_phi_package(
        activity, arr["tc"], arr["pc"], arr["omega"], cp, vapor_pressure=vapor_pressures_for(COMPS)
    )


def _feed() -> Stream:
    return Stream(jnp.array([1.0, 1.0, 1e-4, 1e-4]), jnp.asarray(360.0), jnp.asarray(P), COMPS)


def _ln_k(t: float) -> float:
    hf, gf, cp = reaction_arrays(list(COMPS))
    return -float(delta_g_rxn(RX.nu, t, hf, gf, *cp)) / (R * t)


def _ln_quotient(model: object, t: float, x: jnp.ndarray) -> float:
    """Liquid-activity reaction quotient ``sum_i nu_i ln(x_i gamma_i f_i^0/P_ref)``."""
    ln_f_ref = ln_liquid_reference_fugacity(
        model.vapor_pressure,
        t,
        P,
        model.omega,
        eos=model.eos,
        poynting=model.poynting,
        phi_saturation=model.phi_saturation,
    )
    ln_a = jnp.log(x) + model.activity.ln_gamma(x, t) + ln_f_ref - jnp.log(P_REF)
    return float(RX.nu @ ln_a)


def _ln_quotient_vapor(t: float, y: jnp.ndarray) -> float:
    """Ideal-vapour reaction quotient ``sum_i nu_i ln(y_i P/P_ref)`` (equals the
    liquid quotient at VLE, but stays finite when the flash is all-vapour)."""
    ln_a = jnp.log(y) + jnp.log(P / P_REF)
    return float(RX.nu @ ln_a)


# --------------------------------------------------------------------------- #
# Reactive flash
# --------------------------------------------------------------------------- #
def test_reactive_flash_satisfies_reaction_and_phase_equilibrium() -> None:
    model = _model()
    feed = _feed()
    res = reactive_flash(feed, RX, 355.0, P, model=model)
    # Reaction equilibrium: liquid activity quotient equals K(T).
    assert _ln_quotient(model, 355.0, res.liquid.z) == pytest.approx(_ln_k(355.0), abs=1e-7)
    # The forward reaction proceeds (ester is produced from acid + alcohol).
    assert float(res.extent[0]) > 0.1
    # Equimolar reaction conserves total moles through the flash.
    total = float(jnp.sum(res.vapor.n) + jnp.sum(res.liquid.n))
    assert total == pytest.approx(float(feed.total), rel=1e-9)
    # Valid phase compositions.
    assert 0.0 <= float(res.beta) <= 1.0
    assert bool(jnp.all(res.liquid.n >= -1e-9))


def test_reactive_flash_vapor_fraction_increases_with_temperature() -> None:
    model = _model()
    feed = _feed()
    lo = reactive_flash(feed, RX, 350.0, P, model=model)
    hi = reactive_flash(feed, RX, 372.0, P, model=model)
    assert float(hi.beta) >= float(lo.beta)
    assert float(hi.beta) > 0.0  # warmer flash has vaporised
    # Reaction equilibrium holds at both temperatures (checked on the phase that
    # is present: liquid for the cool all-liquid flash, vapour for the warm one).
    assert _ln_quotient(model, 350.0, lo.liquid.z) == pytest.approx(_ln_k(350.0), abs=1e-7)
    assert _ln_quotient_vapor(372.0, hi.vapor.z) == pytest.approx(_ln_k(372.0), abs=1e-7)


def test_reactive_flash_rejects_mismatched_components() -> None:
    model = _model()
    feed = _feed()
    bad = Reaction.of(("water", "ethanol"), {"water": 1}, {"ethanol": 1})
    with pytest.raises(ValueError, match="same order"):
        reactive_flash(feed, bad, 355.0, P, model=model)


METHANOL = ("carbon monoxide", "hydrogen", "methanol", "carbon dioxide", "water")
SYNTHESIS = [
    Reaction.of(METHANOL, {"carbon monoxide": 1, "hydrogen": 2}, {"methanol": 1}),
    Reaction.of(METHANOL, {"carbon dioxide": 1, "hydrogen": 1}, {"carbon monoxide": 1, "water": 1}),
]


def test_reactive_flash_solves_two_reactions_from_any_feed() -> None:
    """Random feeds that lack species, in one phase or two, with the mole count changing."""
    system, pkg = ReactionSet.from_reactions(SYNTHESIS), package_for(METHANOL)
    rng, size = np.random.default_rng(3), 60
    n = rng.exponential(size=(size, 5)) * (rng.random((size, 5)) > 0.35)
    n[n.sum(axis=1) == 0.0] = 1.0
    t, p = rng.uniform(350.0, 600.0, size), 10.0 ** rng.uniform(6.0, 7.2, size)

    @jax.jit
    @jax.vmap
    def solve(n: jax.Array, t: jax.Array, p: jax.Array) -> tuple[jax.Array, ...]:
        feed = Stream(n, t, p, METHANOL)
        res = reactive_flash(feed, system, t, p, model=pkg, check=False)
        gaps = []
        for product, phase in ((res.vapor, "vapor"), (res.liquid, "liquid")):
            x = product.n / jnp.sum(product.n)
            ln_a = jnp.log(x) + pkg.ln_phi(t, p, x, phase=phase) + jnp.log(p / P_REF)
            gaps.append(system.nu @ ln_a - system.ln_equilibrium_constants(t))
        lost = system.atoms @ (res.vapor.n + res.liquid.n - n)
        return res.report.converged, res.beta, jnp.array(gaps), lost

    ok, beta, gaps, lost = (np.asarray(a) for a in solve(n, t, p))
    assert np.all(ok)
    assert np.any((beta > 0.0) & (beta < 1.0)) and np.any(beta == 0.0) and np.any(beta == 1.0)
    # Both phases of a pair are at the chemical equilibrium, not only the one solved for.
    assert np.max(np.abs(gaps[beta > 0.0, 0])) < 1e-6
    assert np.max(np.abs(gaps[beta < 1.0, 1])) < 1e-6
    assert np.max(np.abs(lost)) < 1e-9


def test_reactive_flash_of_a_gas_matches_the_equilibrium_reactor() -> None:
    feed = Stream(
        jnp.array([1.0, 2.0, 0.0, 0.0, 0.0]), jnp.asarray(600.0), jnp.asarray(1e6), METHANOL
    )
    drum = reactive_flash(feed, SYNTHESIS, 550.0, 1e6)
    tank = equilibrium_reactor(feed, SYNTHESIS, t_out=550.0)
    assert float(drum.beta) == 1.0
    assert jnp.allclose(drum.vapor.n, tank.outlet.n, rtol=1e-7, atol=1e-10)
    assert float(drum.duty) == pytest.approx(float(tank.duty), rel=1e-7)


def test_reactive_flash_does_not_raise_the_pressure() -> None:
    with pytest.raises(ValueError, match="pressure"):
        reactive_flash(_feed(), RX, 355.0, 2.0 * P, model=_model())


def test_reactive_flash_warns_about_a_liquid_that_splits() -> None:
    names = ("methanol", "dimethyl ether", "water")
    reaction = Reaction.parse("2 methanol = dimethyl ether + water", names)
    model = package_for(names, "pr")
    # Peng-Robinson without fitted interactions separates dimethyl ether from water. The
    # flash inside the reaction balance used to fail at one end of the extent's range.
    feed = Stream.from_fractions(names, jnp.array([0.22, 0.094, 0.686]), 1.0, 353.2, 21.97e5)
    with pytest.warns(PhysicalAcceptanceWarning, match="unstable"):
        result = reactive_flash(feed, reaction, 353.2, 21.97e5, model=model)
    assert bool(result.report.converged)


def test_reactive_flash_solves_every_state_where_a_liquid_may_split() -> None:
    # The log activities fall along part of the extent, so Newton's method loses its way.
    names = ("methanol", "dimethyl ether", "water")
    system = ReactionSet.from_reactions(
        [Reaction.parse("2 methanol = dimethyl ether + water", names)]
    )
    pkg = package_for(names, "pr")
    rng, size = np.random.default_rng(0), 100
    z, t = rng.dirichlet(np.ones(3), size), rng.uniform(300.0, 480.0, size)
    p = 10.0 ** rng.uniform(5.0, 6.8, size)

    @jax.jit
    @jax.vmap
    def solve(z: jax.Array, t: jax.Array, p: jax.Array) -> jax.Array:
        feed = Stream(z, t, p, names)
        return reactive_flash(feed, system, t, p, model=pkg, check=False).report.converged

    assert bool(jnp.all(solve(z, t, p)))


def test_reactive_flash_finds_the_lowest_gibbs_energy() -> None:
    # Peng-Robinson would split some of the liquids on the way, which leaves two extents
    # that balance the reaction: 0.117 mol/s and this one.
    names = ("propylene", "water", "2-propanol")
    reaction = Reaction.parse("propylene + water = 2-propanol", names)
    feed = Stream.from_fractions(names, jnp.array([0.5, 0.5, 0.0]), 1.0, 337.0, 2.78e5)
    result = reactive_flash(feed, reaction, 337.0, 2.78e5, model="pr")
    assert float(result.extent[0]) == pytest.approx(0.4587, abs=1e-3)


def test_reactions_and_packages_may_use_different_synonyms() -> None:
    names = ("propylene", "water", "isopropanol")
    reaction = Reaction.parse("propylene + water = 2-propanol", names)
    feed = Stream.from_fractions(names, jnp.array([0.5, 0.5, 0.0]), 1.0, 500.0, 1.0e5)
    model = package_for(("propylene", "water", "2-propanol"))
    assert 0.0 < float(reactive_flash(feed, reaction, 500.0, 1.0e5, model=model).extent[0]) < 0.5
