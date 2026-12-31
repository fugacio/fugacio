"""Chemical-reaction equilibrium: feasibility, Le Chatelier, and exact gradients.

The solved composition is checked three ways: the activity quotient must equal
``K(T)`` at the root, the extent must stay inside the physically feasible range,
and the qualitative pressure/temperature responses must follow Le Chatelier's
principle. Gradients of conversion (via implicit differentiation through the
solver) are checked against finite differences.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from fugacio.thermo.components import component_arrays
from fugacio.thermo.diagnostics import SolveStatus
from fugacio.thermo.reaction_equilibrium import conversion, equilibrium
from fugacio.thermo.reactions import Reaction

NH3 = ["nitrogen", "hydrogen", "ammonia"]
NH3_RX = Reaction.parse("nitrogen + 3 hydrogen = 2 ammonia", NH3)
FEED = jnp.array([1.0, 3.0, 0.0])

SMR = ["methane", "water", "carbon monoxide", "hydrogen", "carbon dioxide"]


def _quotient_residual(rx: Reaction, y: jnp.ndarray, p: float) -> float:
    from fugacio.thermo.constants import P_REF
    from fugacio.thermo.reactions import reaction_properties

    ln_a = jnp.log(y) + jnp.log(jnp.asarray(p) / P_REF)
    ln_k = reaction_properties(rx, _T).ln_k
    return float(jnp.sum(rx.nu * ln_a) - ln_k)


_T = 700.0


def test_composition_normalised_and_feasible() -> None:
    r = equilibrium(NH3_RX, FEED, _T, 100e5)
    assert float(jnp.sum(r.y)) == pytest.approx(1.0, abs=1e-9)
    assert all(float(v) >= 0.0 for v in r.moles)
    # Extent is bounded by complete conversion of the limiting reactant (1 mol N2).
    assert 0.0 < float(r.extent[0]) < 1.0


def test_quotient_equals_K_at_solution() -> None:
    p = 100e5
    r = equilibrium(NH3_RX, FEED, _T, p)
    assert _quotient_residual(NH3_RX, r.y, p) == pytest.approx(0.0, abs=1e-7)


def test_pressure_raises_conversion_for_mole_reducing_reaction() -> None:
    x_lo = float(conversion(equilibrium(NH3_RX, FEED, _T, 10e5), FEED, 0))
    x_hi = float(conversion(equilibrium(NH3_RX, FEED, _T, 300e5), FEED, 0))
    assert x_hi > x_lo  # Delta_n = -2: higher P favours products


def test_temperature_lowers_conversion_for_exothermic_reaction() -> None:
    x_cold = float(conversion(equilibrium(NH3_RX, FEED, 600.0, 100e5), FEED, 0))
    x_hot = float(conversion(equilibrium(NH3_RX, FEED, 800.0, 100e5), FEED, 0))
    assert x_cold > x_hot  # exothermic: heat shifts equilibrium back to reactants


def test_phi_basis_differs_from_ideal_at_high_pressure() -> None:
    arr = component_arrays(NH3)
    y_ideal = float(equilibrium(NH3_RX, FEED, _T, 300e5).y[2])
    y_phi = float(
        equilibrium(
            NH3_RX, FEED, _T, 300e5, basis="phi", tc=arr["tc"], pc=arr["pc"], omega=arr["omega"]
        ).y[2]
    )
    assert y_phi != pytest.approx(y_ideal, abs=1e-3)


def test_conversion_gradient_matches_finite_difference() -> None:
    def x_of_p(p: float) -> jax.Array:
        return conversion(equilibrium(NH3_RX, FEED, _T, p), FEED, 0)

    p0 = 100e5
    g = float(jax.grad(x_of_p)(p0))
    dp = 1e3
    fd = (float(x_of_p(p0 + dp)) - float(x_of_p(p0 - dp))) / (2 * dp)
    assert g == pytest.approx(fd, rel=1e-4)
    assert g > 0.0  # conversion rises with pressure


def test_multireaction_steam_reforming_plus_shift() -> None:
    smr = Reaction.of(SMR, {"methane": 1, "water": 1}, {"carbon monoxide": 1, "hydrogen": 3})
    wgs = Reaction.of(SMR, {"carbon monoxide": 1, "water": 1}, {"carbon dioxide": 1, "hydrogen": 1})
    feed = jnp.array([1.0, 3.0, 1e-6, 1e-6, 1e-6])
    r = equilibrium([smr, wgs], feed, 1100.0, 1e5, max_iter=100)
    assert float(jnp.sum(r.y)) == pytest.approx(1.0, abs=1e-9)
    assert all(float(v) > 0.0 for v in r.moles)

    # Both reaction quotients match their equilibrium constants at the solution.
    from fugacio.thermo.constants import P_REF

    ln_a = jnp.log(r.y) + jnp.log(jnp.asarray(1e5) / P_REF)
    res = jnp.stack([smr.nu @ ln_a, wgs.nu @ ln_a]) - jnp.log(r.k)
    assert float(jnp.max(jnp.abs(res))) < 1e-8


def test_mismatched_components_raises() -> None:
    a = Reaction.parse(
        "carbon monoxide + water = carbon dioxide + hydrogen",
        ["carbon monoxide", "water", "carbon dioxide", "hydrogen"],
    )
    b = Reaction.parse("methane + water = carbon monoxide + 3 hydrogen", SMR)
    with pytest.raises(ValueError, match="same component ordering"):
        equilibrium([a, b], jnp.ones(5), 1000.0, 1e5)


GAS = ["methane", "water", "carbon monoxide", "hydrogen", "carbon dioxide", "oxygen", "nitrogen"]
REFORMING = Reaction.parse("methane + water = carbon monoxide + 3 hydrogen", GAS)
SHIFT = Reaction.parse("carbon monoxide + water = carbon dioxide + hydrogen", GAS)
COMBUSTION = Reaction.parse("methane + 2 oxygen = carbon dioxide + 2 water", GAS)


@pytest.mark.parametrize("t", [298.15, 900.0, 1500.0])
def test_combustion_runs_to_completion(t: float) -> None:
    """An irreversible reaction leaves a trace of fuel, not a failed solve."""
    feed = jnp.array([1.0, 0.0, 0.0, 0.0, 0.0, 3.0, 11.0])
    r = equilibrium(COMBUSTION, feed, t, 1e5)
    assert bool(r.report.converged)
    np.testing.assert_allclose(r.moles, [0.0, 2.0, 0.0, 0.0, 1.0, 1.0, 11.0], atol=1e-10)
    # The trace itself follows the equilibrium constant.
    y = r.y
    methane = y[4] * y[1] ** 2 / (y[5] ** 2 * r.k[0])
    assert float(y[0] / methane) == pytest.approx(1.0, rel=1e-8)


def test_a_stoichiometric_flame_uses_up_both_reactants() -> None:
    feed = jnp.array([1.0, 0.0, 0.0, 0.0, 0.0, 2.0, 7.52])
    r = equilibrium(COMBUSTION, feed, 1500.0, 1e5)
    assert float(r.extent[0]) == pytest.approx(1.0, abs=1e-6)
    grad = jax.grad(lambda n: equilibrium(COMBUSTION, n, 1500.0, 1e5).moles[1])(feed)
    assert bool(jnp.all(jnp.isfinite(grad)))


@pytest.mark.parametrize(
    ("feed", "expected"),
    [
        ([0.0, 3.0, 0.0], [0.0, 3.0, 0.0]),  # no nitrogen and no ammonia: nothing happens
        ([0.0, 0.0, 2.0], None),  # ammonia alone decomposes
    ],
)
def test_a_feed_may_lack_reactants_or_products(feed: list, expected: list | None) -> None:
    r = equilibrium(NH3_RX, jnp.array(feed), _T, 100e5)
    assert bool(r.report.converged)
    if expected is None:
        expected = equilibrium(NH3_RX, FEED, _T, 100e5).moles  # the same elements
    np.testing.assert_allclose(r.moles, expected, atol=1e-9)


@pytest.mark.parametrize("basis", ["ideal-gas", "phi"])
def test_random_feeds_and_states_always_converge(basis: str) -> None:
    """Partial oxidation couples an irreversible reaction with two reversible ones."""
    rng = np.random.default_rng(0)
    count = 200
    feed = 10.0 ** rng.uniform(-3.0, 0.7, (count, 7)) * (rng.random((count, 7)) < 0.7)
    feed[feed.sum(axis=1) == 0.0, 1] = 1.0
    t, p = rng.uniform(300.0, 2500.0, count), 10.0 ** rng.uniform(4.0, 7.5, count)
    reactions = [REFORMING, SHIFT, COMBUSTION]
    arrays = component_arrays(GAS)
    constants = {k: arrays[k] for k in ("tc", "pc", "omega")} if basis == "phi" else {}

    def solve(n: jax.Array, t: jax.Array, p: jax.Array):
        return equilibrium(reactions, n, t, p, basis=basis, **constants)

    r = jax.jit(jax.vmap(solve))(jnp.asarray(feed), t, p)
    assert bool(jnp.all(r.report.converged))
    assert bool(jnp.all(r.moles >= 0.0))
    nu = np.stack([np.asarray(x.nu) for x in reactions])
    np.testing.assert_allclose(r.moles, feed + np.asarray(r.extent) @ nu, atol=1e-9)
    slope = jax.jit(jax.vmap(jax.jacrev(lambda n, t, p: solve(n, t, p).moles, argnums=1)))
    h = 1e-3
    moles = jax.jit(jax.vmap(lambda n, t, p: solve(n, t, p).moles))
    fd = (moles(jnp.asarray(feed), t + h, p) - moles(jnp.asarray(feed), t - h, p)) / (2.0 * h)
    np.testing.assert_allclose(slope(jnp.asarray(feed), t, p), fd, atol=1e-7)


def test_an_unknown_basis_raises() -> None:
    with pytest.raises(ValueError, match="unknown basis"):
        equilibrium(NH3_RX, FEED, _T, 1e5, basis="fugacity")


def test_dependent_reactions_and_wrong_shapes_raise() -> None:
    with pytest.raises(ValueError, match="independent"):
        equilibrium([SHIFT, SHIFT], jnp.ones(7), 1000.0, 1e5)
    with pytest.raises(ValueError, match="one amount per component"):
        equilibrium(NH3_RX, jnp.ones(4), _T, 1e5)


@pytest.mark.parametrize(
    ("feed", "t", "p"),
    [(-FEED, _T, 1e5), (0.0 * FEED, _T, 1e5), (FEED, -1.0, 1e5), (FEED, _T, 0.0)],
)
def test_invalid_states_are_reported(feed: jax.Array, t: float, p: float) -> None:
    r = equilibrium(NH3_RX, feed, t, p)
    assert int(r.report.status) == SolveStatus.INVALID_INPUT
    assert bool(jnp.all(jnp.isnan(r.moles)))


def test_equilibrium_differentiates_through_a_compiled_objective() -> None:
    def ammonia(t: jax.Array) -> jax.Array:
        return equilibrium(NH3_RX, FEED, t, 1e7).y[2]

    slope = float(ammonia(700.5) - ammonia(699.5))
    assert float(jax.grad(jax.jit(ammonia))(700.0)) == pytest.approx(slope, rel=1e-5)
    curvature = float(ammonia(705.0) - 2 * ammonia(700.0) + ammonia(695.0)) / 25.0
    assert float(jax.hessian(ammonia)(700.0)) == pytest.approx(curvature, rel=1e-3)
