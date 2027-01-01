"""Reactor unit operations: material balances, energy balances, and gradients.

The reactors run on a property package (Peng-Robinson by default), so
equilibrium uses real-fluid fugacities and energy uses real-fluid enthalpies
plus ideal-gas formation enthalpies. They're checked against independent
references:

* the *equilibrium* reactor must satisfy each reaction's equilibrium constant
  with the package's fugacity coefficients, close the energy balance, and
  approach the ideal-gas solver where the gas is nearly ideal;
* the *stoichiometric* reactor must place the outlet exactly at the requested
  extent or conversion;
* the *kinetic* reactors (CSTR, PFR, batch) must satisfy their own balances
  exactly and match the closed-form first-order isomerization at low pressure,
  where the concentration is the ideal-gas one;
* conversions are differentiated through the solvers and compared with finite
  differences.
"""

import re

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy.optimize import brentq

from fugacio.sim import (
    ReferenceRate,
    Stream,
    batch_reactor,
    conversion,
    cstr,
    enthalpy_flow,
    equilibrium_reactor,
    package_for,
    pfr,
    stoichiometric_reactor,
)
from fugacio.sim.reaction_units import ReactionResult
from fugacio.sim.reactors import _stoichiometric_kernel
from fugacio.thermo.constants import P_REF, R
from fugacio.thermo.diagnostics import ConvergenceError, SolveStatus
from fugacio.thermo.kinetics import PowerLaw, arrhenius
from fugacio.thermo.reaction_equilibrium import equilibrium
from fugacio.thermo.reaction_system import ReactionSet
from fugacio.thermo.reactions import Reaction, delta_g_rxn, reaction_arrays

HABER = "nitrogen + 3 hydrogen = 2 ammonia"
METHANOL = "carbon monoxide + 2 hydrogen = methanol"
ISOM = ("n-butane", "isobutane")
ISOM_RX = Reaction.of(ISOM, {"n-butane": 1}, {"isobutane": 1})

SMR = ("methane", "water", "carbon monoxide", "hydrogen", "carbon dioxide")
SMR_RX = Reaction.of(SMR, {"methane": 1, "water": 1}, {"carbon monoxide": 1, "hydrogen": 3})
WGS_RX = Reaction.of(SMR, {"carbon monoxide": 1, "water": 1}, {"carbon dioxide": 1, "hydrogen": 1})


def _isom_feed(fa: float = 10.0, fb: float = 0.0, t: float = 350.0, p: float = 3e5) -> Stream:
    return Stream(jnp.array([fa, fb]), jnp.asarray(t), jnp.asarray(p), ISOM)


def _energy(stream: Stream) -> float:
    """Real-fluid enthalpy flow plus formation enthalpy (W)."""
    hf, _gf, _cp = reaction_arrays(list(stream.components))
    return float(enthalpy_flow(stream) + stream.n @ hf)


def _equilibrium_gap(stream: Stream, reactions: list[Reaction]) -> float:
    """Largest ``|ln K_j - sum_i nu_ji ln(y_i phi_i P / P_ref)|`` at the stream state."""
    hf, gf, coeffs = reaction_arrays(list(stream.components))
    y = stream.n / jnp.sum(stream.n)
    ln_phi = package_for(stream.components).ln_phi(stream.t, stream.p, y, phase="vapor")
    ln_a = jnp.log(y) + ln_phi + jnp.log(stream.p / P_REF)
    gaps = [
        -delta_g_rxn(rx.nu, stream.t, hf, gf, *coeffs) / (R * stream.t) - rx.nu @ ln_a
        for rx in reactions
    ]
    return float(jnp.max(jnp.abs(jnp.array(gaps))))


# --------------------------------------------------------------------------- #
# Equilibrium reactor
# --------------------------------------------------------------------------- #
def test_equilibrium_reactor_satisfies_real_fluid_equilibrium() -> None:
    feed = _isom_feed(t=330.0, p=5e5)
    res = equilibrium_reactor(feed, ISOM_RX)
    assert bool(res.converged)
    assert _equilibrium_gap(res.outlet, [ISOM_RX]) < 1e-8
    assert float(res.outlet.t) == pytest.approx(330.0)
    assert float(res.outlet.p) == pytest.approx(5e5)
    assert float(jnp.sum(res.outlet.n)) == pytest.approx(10.0, rel=1e-12)
    # n-butane -> isobutane is exothermic, so holding T requires heat removal.
    assert float(res.duty) < 0.0


def test_equilibrium_reactor_approaches_the_ideal_gas_solver_at_low_pressure() -> None:
    feed = _isom_feed(t=330.0, p=1e3)
    res = equilibrium_reactor(feed, ISOM_RX)
    ideal = equilibrium(ISOM_RX, feed.n, 330.0, 1e3)
    assert jnp.allclose(res.outlet.n, ideal.moles, rtol=1e-4)


def test_equilibrium_reactor_isothermal_duty_closes_the_energy_balance() -> None:
    feed = _isom_feed(t=360.0)
    res = equilibrium_reactor(feed, ISOM_RX)
    assert float(res.duty) == pytest.approx(_energy(res.outlet) - _energy(feed), rel=1e-8)


def test_adiabatic_equilibrium_reactor_balances_energy_and_equilibrium() -> None:
    feed = _isom_feed(fa=10.0, t=300.0, p=2e5)
    res = equilibrium_reactor(feed, ISOM_RX, duty=0.0)
    assert float(res.outlet.t) > 300.0  # exothermic temperature rise
    assert float(res.duty) == 0.0
    assert _energy(res.outlet) == pytest.approx(_energy(feed), rel=1e-8)
    assert _equilibrium_gap(res.outlet, [ISOM_RX]) < 1e-8


def test_equilibrium_reactor_multireaction_satisfies_both_equilibria() -> None:
    feed = Stream(
        jnp.array([1.0, 3.0, 1e-6, 1e-6, 1e-6]), jnp.asarray(1100.0), jnp.asarray(1e5), SMR
    )
    res = equilibrium_reactor(feed, [SMR_RX, WGS_RX], max_iter=100)
    assert _equilibrium_gap(res.outlet, [SMR_RX, WGS_RX]) < 1e-7
    # At 1 bar and 1100 K the gas is nearly ideal.
    ideal = equilibrium([SMR_RX, WGS_RX], feed.n, 1100.0, 1e5, max_iter=100)
    assert jnp.allclose(res.outlet.n, ideal.moles, rtol=1e-3, atol=1e-5)


COMBUSTION = ("methane", "oxygen", "carbon dioxide", "water", "nitrogen")
BURN = Reaction.of(COMBUSTION, {"methane": 1, "oxygen": 2}, {"carbon dioxide": 1, "water": 2})
CRACKING = ("ethane", "ethylene", "hydrogen", "nitrogen")
CRACK = Reaction.of(CRACKING, {"ethane": 1}, {"ethylene": 1, "hydrogen": 1})


@pytest.mark.parametrize("reactions", [[BURN], [CRACK], [SMR_RX, WGS_RX]])
@pytest.mark.parametrize("adiabatic", [False, True])
def test_equilibrium_reactor_solves_any_feed(reactions: list[Reaction], adiabatic: bool) -> None:
    """Random feeds: any flow, missing species, exothermic or endothermic, any extent."""
    components = reactions[0].components
    rng, size = np.random.default_rng(1), 200
    n = rng.exponential(size=(size, len(components))) * 10.0 ** rng.uniform(-2, 3, (size, 1))
    n *= rng.random(n.shape) > 0.35
    n[n.sum(axis=1) == 0.0] = 1.0
    t, p = rng.uniform(500.0, 1800.0, size), 10.0 ** rng.uniform(4.0, 5.3, size)
    system, pkg = ReactionSet.from_reactions(reactions), package_for(components)
    hf, _, _ = reaction_arrays(list(components))

    def react(n: jax.Array, t: jax.Array, p: jax.Array, duty: float | None) -> ReactionResult:
        feed = Stream(n, t, p, components)
        return equilibrium_reactor(feed, system, duty=duty, model=pkg, check=False)

    def audit(n: jax.Array, t: jax.Array, p: jax.Array) -> tuple[jax.Array, jax.Array]:
        """Enthalpy flow (W) of a gas, and how far each reaction is from equilibrium."""
        y = n / jnp.sum(n)
        ln_y = jnp.log(jnp.where(y > 0.0, y, 1.0))  # an absent inert has no activity
        ln_a = ln_y + pkg.ln_phi(t, p, y, phase="vapor") + jnp.log(p / P_REF)
        energy = jnp.sum(n) * pkg.enthalpy(t, p, y, phase="vapor") + n @ hf
        return energy, system.nu @ ln_a - system.ln_equilibrium_constants(t)

    solve = jax.jit(jax.vmap(lambda *a: react(*a, 0.0 if adiabatic else None)))
    check = jax.jit(jax.vmap(audit))
    res = solve(n, t, p)
    ok, out = np.asarray(res.report.converged), res.outlet
    gaps = np.asarray(check(out.n, out.t, p)[1])[ok]
    assert np.max(np.abs(gaps)) < 1e-6
    assert np.allclose(out.n[ok], (n + res.extent @ system.nu)[ok], rtol=1e-6, atol=1e-3)
    fed = np.asarray(check(n, t, p)[0])
    if adiabatic:
        scale = np.abs(fed[ok]) + n.sum(axis=1)[ok] * 1e5
        made = np.asarray(check(out.n, out.t, p)[0])[ok]
        assert np.max(np.abs(made - fed[ok]) / scale) < 1e-8
    # The only feeds without an answer burn hotter than the heat-capacity data reach.
    failed = ~ok
    assert np.all(np.asarray(res.report.status)[failed] == int(SolveStatus.OUT_OF_DOMAIN))
    assert adiabatic or not np.any(failed)
    if np.any(failed):
        limit = jax.jit(jax.vmap(lambda *a: react(*a, None)))(n, np.full(size, 3500.0), p)
        assert np.all(np.asarray(check(limit.outlet.n, limit.outlet.t, p)[0])[failed] < fed[failed])


def test_a_flame_in_air_is_solved_and_one_beyond_the_data_is_explained() -> None:
    air = jnp.array([1.0, 2.0, 0.0, 0.0, 7.52])
    feed = Stream(air, jnp.asarray(298.15), jnp.asarray(1e5), COMBUSTION)
    flame = equilibrium_reactor(feed, BURN, duty=0.0)
    # Textbooks give about 2330 K for complete combustion without dissociation.
    assert float(flame.outlet.t) == pytest.approx(2330.0, abs=10.0)
    oxygen = Stream(air.at[4].set(0.0), jnp.asarray(298.15), jnp.asarray(1e5), COMBUSTION)
    with pytest.raises(ConvergenceError, match="50 to 3500 K"):
        equilibrium_reactor(oxygen, BURN, duty=0.0)


# --------------------------------------------------------------------------- #
# Stoichiometric reactor
# --------------------------------------------------------------------------- #
def test_stoichiometric_conversion_sets_outlet() -> None:
    feed = _isom_feed(fa=10.0, t=350.0)
    res = stoichiometric_reactor(feed, ISOM_RX, conversion=0.4)
    assert jnp.allclose(res.outlet.n, jnp.array([6.0, 4.0]), atol=1e-9)
    assert float(res.extent[0]) == pytest.approx(4.0)
    assert float(res.duty) < 0.0


def test_stoichiometric_extent_and_adiabatic_temperature_rise() -> None:
    feed = _isom_feed(fa=10.0, t=300.0)
    res = stoichiometric_reactor(feed, ISOM_RX, extent=[3.0], duty=0.0)
    assert jnp.allclose(res.outlet.n, jnp.array([7.0, 3.0]), atol=1e-9)
    assert float(res.outlet.t) > 300.0
    assert _energy(res.outlet) == pytest.approx(_energy(feed), rel=1e-8)


def test_stoichiometric_requires_exactly_one_spec() -> None:
    feed = _isom_feed()
    with pytest.raises(ValueError, match="exactly one"):
        stoichiometric_reactor(feed, ISOM_RX)
    with pytest.raises(ValueError, match="exactly one"):
        stoichiometric_reactor(feed, ISOM_RX, extent=[1.0], conversion=0.5)


def test_stoichiometric_conversion_of_several_reactions_names_their_keys() -> None:
    feed = Stream(jnp.array([2.0, 5.0, 1.0, 1.0, 1.0]), jnp.asarray(1000.0), jnp.asarray(1e5), SMR)
    with pytest.raises(ValueError, match="name them with key"):
        stoichiometric_reactor(feed, [SMR_RX, WGS_RX], conversion=0.5)
    res = stoichiometric_reactor(
        feed, [SMR_RX, WGS_RX], conversion=[0.5, 0.1], key=["methane", "water"]
    )
    assert jnp.allclose(res.extent, jnp.array([0.5 * 2.0, 0.1 * 5.0]))
    with pytest.raises(ValueError, match="isn't a reactant of reaction 2"):
        stoichiometric_reactor(feed, [SMR_RX, WGS_RX], conversion=0.5, key=["methane", "hydrogen"])


def test_stoichiometric_reactor_compiles_once_for_its_numbers() -> None:
    feed = _isom_feed()
    stoichiometric_reactor(feed, ISOM_RX, conversion=0.4, duty=0.0)
    size = _stoichiometric_kernel._cache_size()
    for x in (0.1, 0.7):
        stoichiometric_reactor(_isom_feed(t=360.0 + x), ISOM_RX, conversion=x, duty=5.0, dp=10.0)
    assert _stoichiometric_kernel._cache_size() == size


def test_stoichiometric_reactor_rejects_impossible_requests() -> None:
    feed = _isom_feed()
    unbalanced = Reaction.of(SMR, {"methane": 1}, {"hydrogen": 1})
    for request, message in [
        ({"extent": [11.0]}, "more of a reactant"),
        ({"conversion": 1.5}, r"\[0, 1\]"),
        ({"extent": [1.0, 2.0]}, "one entry per reaction"),
        ({"conversion": 0.5, "dp": -1.0}, "pressure drop"),
    ]:
        with pytest.raises(ValueError, match=message):
            stoichiometric_reactor(feed, ISOM_RX, **request)
    with pytest.raises(ValueError, match="conserve every element"):
        smr = Stream(jnp.ones(5), jnp.asarray(900.0), jnp.asarray(1e5), SMR)
        stoichiometric_reactor(smr, unbalanced, conversion=0.5)
    assert float(stoichiometric_reactor(_isom_feed(fa=0.0), ISOM_RX, conversion=0.5).duty) == 0.0
    tried = stoichiometric_reactor(feed, ISOM_RX, extent=[11.0], check=False)
    assert int(tried.report.status) == int(SolveStatus.INVALID_INPUT)


def test_conversion_takes_a_name_or_an_index() -> None:
    feed = _isom_feed()
    out = stoichiometric_reactor(feed, ISOM_RX, conversion=0.4).outlet
    assert float(conversion(feed, out, "n-butane")) == pytest.approx(0.4)
    assert float(conversion(feed, out, 0)) == pytest.approx(0.4)
    assert jnp.isnan(conversion(feed, out, "isobutane"))  # the feed has none
    with pytest.raises(ValueError, match="methane"):
        conversion(feed, out, "methane")


# --------------------------------------------------------------------------- #
# Kinetic reactors and the first-order isomerization
# --------------------------------------------------------------------------- #
_T = 350.0
_P_LOW = 1e3  # near-ideal gas, so c = y P / (R T) to about 1e-4
_FA0 = 0.01
_LAW = PowerLaw(a=jnp.asarray(2.0e3), ea=jnp.asarray(30e3), orders=jnp.array([1.0, 0.0]))


def _alpha(p: float = _P_LOW) -> float:
    """First-order ``k c_total / F_total`` (1/m^3); the isomerization keeps F constant."""
    k = float(arrhenius(_T, 2.0e3, 30e3))
    return k * (p / (R * _T)) / _FA0


def _volume(target: float = 1.0) -> float:
    """Reactor volume with ``alpha V = target``."""
    return target / _alpha()


def test_cstr_satisfies_its_mole_balance_exactly() -> None:
    feed = _isom_feed(fa=_FA0, fb=0.0, t=_T, p=3e5)
    volume = 1e-3
    res = cstr(feed, ISOM_RX, volume, _LAW)
    assert bool(res.converged)
    y = res.outlet.n / jnp.sum(res.outlet.n)
    v = package_for(ISOM).volume(_T, 3e5, y, phase="vapor")
    rate = _LAW.rate(_T, y / v)
    balance = res.outlet.n - feed.n - volume * (rate * ISOM_RX.nu)
    assert float(jnp.max(jnp.abs(balance))) < 1e-12


def test_cstr_first_order_matches_analytic() -> None:
    feed = _isom_feed(fa=_FA0, fb=0.0, t=_T, p=_P_LOW)
    res = cstr(feed, ISOM_RX, _volume(), _LAW)
    x = float(conversion(feed, res.outlet, 0))
    assert x == pytest.approx(0.5, rel=1e-3)  # alpha V / (1 + alpha V)


def test_pfr_first_order_matches_analytic() -> None:
    feed = _isom_feed(fa=_FA0, fb=0.0, t=_T, p=_P_LOW)
    res = pfr(feed, ISOM_RX, _volume(), _LAW, steps=128)
    x = float(conversion(feed, res.outlet, 0))
    assert x == pytest.approx(1.0 - float(jnp.exp(-1.0)), rel=1e-3)


def test_pfr_outperforms_cstr_for_positive_order() -> None:
    feed = _isom_feed(fa=_FA0, t=_T, p=_P_LOW)
    x_pfr = float(conversion(feed, pfr(feed, ISOM_RX, _volume(), _LAW).outlet, 0))
    x_cstr = float(conversion(feed, cstr(feed, ISOM_RX, _volume(), _LAW).outlet, 0))
    assert x_pfr > x_cstr


def test_batch_first_order_matches_analytic() -> None:
    # Rigid batch isomerization: N_A = N_A0 exp(-k t), independent of V.
    n0, vol, time = 4.0, 0.01, 30.0
    feed = Stream(jnp.array([n0, 0.0]), jnp.asarray(_T), jnp.asarray(3e5), ISOM)
    res = batch_reactor(feed, ISOM_RX, time, _LAW, volume=vol)
    k = float(arrhenius(_T, 2.0e3, 30e3))
    x = float(conversion(feed, res.contents, 0))
    assert 0.2 < x < 0.95
    assert x == pytest.approx(float(1.0 - jnp.exp(-k * time)), rel=1e-6)


# A fast, irreversible synthesis that heats its own feed by 900 K.
AMMONIA = ("nitrogen", "hydrogen", "ammonia")
SYNTHESIS = Reaction.of(AMMONIA, {"nitrogen": 1, "hydrogen": 3}, {"ammonia": 2})
FAST = PowerLaw(a=jnp.asarray(5.0e3), ea=jnp.asarray(40e3), orders=jnp.array([1.0, 1.0, 0.0]))


def _synthesis_gas(t: float | jax.Array = 700.0) -> Stream:
    return Stream(jnp.array([25.0, 75.0, 0.0]), jnp.asarray(t), jnp.asarray(100e5), AMMONIA)


@pytest.mark.parametrize("volume", [1e-6, 1e-2, 10.0, 1e3])
def test_adiabatic_cstr_reaches_the_ignited_steady_state(volume: float) -> None:
    res = cstr(_synthesis_gas(), SYNTHESIS, volume, FAST, duty=0.0)
    out = res.outlet
    y = out.n / jnp.sum(out.n)
    v = package_for(AMMONIA).volume(out.t, out.p, y, phase="vapor")
    # The rate at the outlet makes exactly what leaves, and the heat stays inside.
    assert volume * float(FAST.rate(out.t, y / v)) == pytest.approx(float(res.extent[0]), rel=1e-8)
    assert _energy(out) == pytest.approx(_energy(_synthesis_gas()), rel=1e-9)
    assert float(out.t) > 900.0


def test_cstr_start_temperature_selects_the_steady_state() -> None:
    law = PowerLaw(a=jnp.asarray(1e6), ea=jnp.asarray(100e3), orders=jnp.array([1.0, 0.0, 0.0]))
    feed = _synthesis_gas()
    cold = cstr(feed, SYNTHESIS, 0.01, law, duty=0.0)
    hot = cstr(feed, SYNTHESIS, 0.01, law, duty=0.0, t_init=1200.0)
    assert float(cold.outlet.t) == pytest.approx(705.8, abs=0.1)
    assert float(hot.outlet.t) > 1500.0
    for res in (cold, hot):
        assert _energy(res.outlet) == pytest.approx(_energy(feed), rel=1e-9)
    with pytest.raises(ValueError, match="t_init"):
        cstr(feed, SYNTHESIS, 0.01, law, t_out=700.0, t_init=1200.0)


@pytest.mark.parametrize("volume", [1e-4, 10.0])
def test_pfr_follows_a_fast_reaction_to_completion(volume: float) -> None:
    feed = _synthesis_gas()
    res = pfr(feed, SYNTHESIS, volume, FAST, duty=0.0)
    # Complete conversion releases enough heat for this temperature, from a separate balance.
    complete = jnp.array([0.0, 0.0, 50.0])
    target = _energy(feed)
    hottest = brentq(
        lambda t: _energy(Stream(complete, jnp.asarray(t), feed.p, AMMONIA)) - target, 700.0, 1900.0
    )
    left = 1.0 - float(conversion(feed, res.outlet, "hydrogen"))
    assert left < 0.01
    assert float(res.outlet.t) == pytest.approx(hottest - left * (hottest - 700.0), abs=1.0)
    assert float(res.outlet.t) <= hottest + 1e-6
    assert jnp.all(res.component_profile >= 0.0)
    energies = [
        _energy(Stream(n, t, feed.p, AMMONIA))
        for n, t in zip(res.component_profile[::32], res.temperature_profile[::32], strict=True)
    ]
    assert energies == pytest.approx([_energy(feed)] * len(energies), rel=1e-8)


@pytest.mark.parametrize(
    "equation, z, t, p, k, ea, adiabatic",
    [
        # Equilibrium lies 0.2% to 7% away and is reached in a sliver of the tube.
        (
            "nitrogen + 3 hydrogen = 2 ammonia",
            [0.147, 0.831, 0.022],
            692,
            1.21e6,
            4.0,
            1.1e5,
            False,
        ),
        (HABER, [0.149, 0.0, 0.851], 697, 1.89e7, 1.6, 1.46e5, True),
        (
            "carbon monoxide + 2 hydrogen = methanol",
            [0.946, 0.054, 0.0],
            513,
            1.36e6,
            0.02,
            0.0,
            False,
        ),
    ],
)
def test_a_very_long_pfr_ends_at_equilibrium(equation, z, t, p, k, ea, adiabatic) -> None:
    names = tuple(re.split(r" [+=] (?:\d )?", equation))
    reaction = Reaction.parse(equation, names)
    nu = np.asarray(reaction.nu)
    rate = ReferenceRate(
        k_forward=jnp.asarray(k),
        ea_forward=jnp.asarray(ea),
        forward_orders=jnp.asarray(np.maximum(-nu, 0.0)),
        k_reverse=jnp.asarray(0.0),
        ea_reverse=jnp.asarray(0.0),
        reverse_orders=jnp.asarray(np.maximum(nu, 0.0)),
        reference_temperature=jnp.asarray(float(t)),
        detailed_balance=True,
    )
    kinetics = ReactionSet.from_reactions(reaction, [rate], phase="vapor", rate_basis="activity")
    feed = Stream.from_fractions(names, jnp.asarray(z), flow=1.0, t=float(t), p=p)
    spec = {"duty": 0.0} if adiabatic else {"t_out": float(t)}
    settled = equilibrium_reactor(feed, reaction, **spec).outlet
    tube = pfr(feed, kinetics, 1e4, **spec).outlet
    np.testing.assert_allclose(tube.n, settled.n, atol=1e-6)
    assert float(tube.t) == pytest.approx(float(settled.t), abs=1e-3)


def test_a_path_with_too_few_steps_says_how_many_to_try() -> None:
    law = PowerLaw(jnp.asarray(50.0), jnp.asarray(0.0), jnp.array([1.0, 0.0]))
    feed = _isom_feed()
    with pytest.raises(ConvergenceError, match="pass steps=2"):
        pfr(feed, ISOM_RX, 1.0, law, steps=1)
    with pytest.raises(ConvergenceError, match=r"batch reactor .*pass steps=2"):
        batch_reactor(feed, ISOM_RX, 1.0, law, steps=1)


def test_adiabatic_pfr_gradient_matches_fd() -> None:
    def outlet_t(t: jax.Array) -> jax.Array:
        return pfr(_synthesis_gas(t), SYNTHESIS, 1e-6, FAST, duty=0.0).outlet.t

    fd = (float(outlet_t(700.1)) - float(outlet_t(699.9))) / 0.2
    assert float(jax.grad(outlet_t)(700.0)) == pytest.approx(fd, rel=1e-4)


def test_constant_pressure_batch_matches_a_plug_in_a_tube() -> None:
    # A plug spends dV / (volumetric flow) in each slice, so the batch time is that integral.
    feed = _synthesis_gas()
    tube = pfr(feed, SYNTHESIS, 1e-5, FAST, duty=0.0)
    pkg = package_for(AMMONIA)

    def flow(n: jax.Array, t: jax.Array) -> jax.Array:
        return jnp.sum(n) * pkg.volume(t, feed.p, n / jnp.sum(n), phase="vapor")

    slowness = 1.0 / jax.vmap(flow)(tube.component_profile, tube.temperature_profile)
    time = float(jnp.trapezoid(slowness, tube.coordinate))
    batch = batch_reactor(feed, SYNTHESIS, time, FAST, duty=0.0)
    assert float(batch.contents.t) == pytest.approx(float(tube.outlet.t), abs=0.3)
    assert float(batch.contents.p) == pytest.approx(100e5)


def test_batch_reports_heat_and_rejects_bad_requests() -> None:
    feed = _isom_feed(fa=10.0, t=_T, p=3e5)
    held = batch_reactor(feed, ISOM_RX, 30.0, _LAW, t_out=_T + 20.0)
    assert float(held.heat) == pytest.approx(_energy(held.contents) - _energy(feed), rel=1e-9)
    heated = batch_reactor(feed, ISOM_RX, 30.0, _LAW, duty=1e4)
    assert float(heated.heat) == pytest.approx(3e5)
    assert _energy(heated.contents) - _energy(feed) == pytest.approx(3e5, rel=1e-6)
    with pytest.raises(ValueError, match="not both"):
        batch_reactor(feed, ISOM_RX, 30.0, _LAW, t_out=_T, duty=0.0)
    with pytest.raises(ValueError, match="rate laws"):
        batch_reactor(feed, ISOM_RX, 30.0)
    with pytest.raises(ValueError, match="rigid vessel"):
        batch_reactor(feed, ISOM_RX, 30.0, _LAW, volume=1.0, phase="liquid")


def test_adiabatic_pfr_temperature_rises() -> None:
    feed = _isom_feed(fa=_FA0, t=_T, p=_P_LOW)
    res = pfr(feed, ISOM_RX, _volume(), _LAW, duty=0.0)
    assert float(res.outlet.t) > _T  # exothermic
    assert float(conversion(feed, res.outlet, 0)) > 0.0
    assert float(res.duty) == 0.0
    assert _energy(res.outlet) == pytest.approx(_energy(feed), rel=1e-6)


# --------------------------------------------------------------------------- #
# Differentiability
# --------------------------------------------------------------------------- #
def test_cstr_conversion_gradient_wrt_volume_matches_fd() -> None:
    feed = _isom_feed(fa=_FA0, t=_T, p=_P_LOW)

    def x_of_v(v: jax.Array) -> jax.Array:
        return conversion(feed, cstr(feed, ISOM_RX, v, _LAW).outlet, 0)

    v0 = jnp.asarray(_volume())
    g = float(jax.grad(x_of_v)(v0))
    dv = 1e-4 * float(v0)
    fd = (float(x_of_v(v0 + dv)) - float(x_of_v(v0 - dv))) / (2 * dv)
    assert g == pytest.approx(fd, rel=1e-4)
    assert g > 0.0  # more volume, more conversion


def test_pfr_conversion_differentiable_wrt_rate_constant() -> None:
    feed = _isom_feed(fa=_FA0, t=_T, p=_P_LOW)

    def x_of_a(a: jax.Array) -> jax.Array:
        law = PowerLaw(a=a, ea=jnp.asarray(30e3), orders=jnp.array([1.0, 0.0]))
        return conversion(feed, pfr(feed, ISOM_RX, _volume(), law).outlet, 0)

    g = float(jax.grad(x_of_a)(jnp.asarray(2.0e3)))
    assert g > 0.0  # a faster reaction converts more
