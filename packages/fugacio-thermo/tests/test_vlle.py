"""Three-phase VLLE: the 2x2 Rachford-Rice core, a real 3-phase flash, and the
heterogeneous azeotrope."""

import jax
import jax.numpy as jnp
import pytest

from fugacio.thermo import components as comp
from fugacio.thermo.activity.models import margules, nrtl
from fugacio.thermo.data import kij_from_database, nrtl_from_database
from fugacio.thermo.diagnostics import SolveStatus
from fugacio.thermo.ideal import ideal_gas_coeffs
from fugacio.thermo.package import CubicPackage, cubic_package
from fugacio.thermo.vapor_pressure import vapor_pressures_for
from fugacio.thermo.vlle import (
    _two_phase_rr,
    flash_vlle,
    flash_vlle_package_with_info,
    heterogeneous_azeotrope,
)

BW = comp.component_arrays(["benzene", "water"])
TERN = comp.component_arrays(["water", "benzene", "ethanol"])

# A synthetic but realistic ternary: water/benzene strongly immiscible, ethanol
# the partially-distributing entrainer, a genuine V-L-L former near 341 K, 1 atm.
_TERN_B = jnp.array([[0.0, 1500.0, 350.0], [1500.0, 0.0, 500.0], [200.0, 130.0, 0.0]])
_TERN_ALPHA = jnp.array([[0.0, 0.2, 0.3], [0.2, 0.0, 0.3], [0.3, 0.3, 0.0]])


def _ternary() -> object:
    return nrtl(a=jnp.zeros((3, 3)), b=_TERN_B, alpha=_TERN_ALPHA)


def test_two_phase_rr_recovers_known_interior_split() -> None:
    # A non-degenerate ternary with a unique interior root beta=(0.3, 0.3):
    #   x_i=[0.6,0.3,0.1], x_ii=[0.1,0.3,0.6], y=[0.4,0.4,0.2].
    x_i = jnp.array([0.6, 0.3, 0.1])
    x_ii = jnp.array([0.1, 0.3, 0.6])
    y = jnp.array([0.4, 0.4, 0.2])
    kv = y / x_i
    kl = x_ii / x_i
    z = jnp.array([0.39, 0.33, 0.28])
    beta = _two_phase_rr(z, kv, kl)
    d = 1.0 + beta[0] * (kv - 1.0) + beta[1] * (kl - 1.0)
    assert abs(float(jnp.sum(z * (kv - 1.0) / d))) < 1e-9
    assert abs(float(jnp.sum(z * (kl - 1.0) / d))) < 1e-9
    assert bool(jnp.all(d > 0.0))
    assert float(beta[0]) == pytest.approx(0.3, abs=1e-4)
    assert float(beta[1]) == pytest.approx(0.3, abs=1e-4)


def test_flash_vlle_three_phase_split_and_balance() -> None:
    z = jnp.array([0.47, 0.47, 0.06])
    res = flash_vlle(
        _ternary(),
        340.3,
        101325.0,
        z,
        TERN["tc"],
        TERN["pc"],
        TERN["omega"],
        vapor_pressure=vapor_pressures_for(["water", "benzene", "ethanol"]),
    )
    assert bool(res.three_phase)
    # Two genuinely distinct liquids (water-rich vs benzene-rich).
    assert float(jnp.max(jnp.abs(res.x_i - res.x_ii))) > 0.5
    # All three phase fractions strictly positive and summing to one.
    for beta in (res.beta_v, res.beta_l1, res.beta_l2):
        assert 0.0 < float(beta) < 1.0
    assert float(res.beta_v + res.beta_l1 + res.beta_l2) == pytest.approx(1.0, abs=1e-9)
    # Exact overall mass balance.
    total = res.beta_v * res.y + res.beta_l1 * res.x_i + res.beta_l2 * res.x_ii
    assert float(jnp.max(jnp.abs(total - z))) < 1e-9


def test_heterogeneous_azeotrope_satisfies_defining_condition() -> None:
    model = margules(2.6, 2.6)
    p = 101325.0
    measured = vapor_pressures_for(["benzene", "water"])
    az = heterogeneous_azeotrope(model, p, BW["tc"], BW["pc"], BW["omega"], vapor_pressure=measured)
    assert float(jnp.max(jnp.abs(az.x_i - az.x_ii))) > 0.1
    assert float(jnp.sum(az.y)) == pytest.approx(1.0, abs=1e-6)
    # Defining condition: sum_i a_i Psat_i = P at the azeotrope temperature.
    a = az.x_i * jnp.exp(model.ln_gamma(az.x_i, az.t))
    assert float(jnp.sum(a * measured.pressure(az.t))) == pytest.approx(p, rel=1e-4)


def test_heterogeneous_azeotrope_differentiates_in_the_model_parameters() -> None:
    def boiling(a: jnp.ndarray) -> jnp.ndarray:
        return heterogeneous_azeotrope(
            margules(a, a),
            101325.0,
            BW["tc"],
            BW["pc"],
            BW["omega"],
            vapor_pressure=vapor_pressures_for(["benzene", "water"]),
        ).t

    a, h = jnp.asarray(2.6), 1e-4
    fd = (float(boiling(a + h)) - float(boiling(a - h))) / (2.0 * h)
    assert float(jax.grad(boiling)(a)) == pytest.approx(fd, rel=1e-4)
    assert abs(fd) > 0.1


def test_butanol_and_water_boil_at_their_measured_heterogeneous_azeotrope() -> None:
    names = ["1-butanol", "water"]
    c = comp.component_arrays(names)
    az = heterogeneous_azeotrope(
        nrtl_from_database(names),
        101325.0,
        c["tc"],
        c["pc"],
        c["omega"],
        vapor_pressure=vapor_pressures_for(names),
    )
    assert float(az.t) == pytest.approx(365.9, abs=0.5)
    assert float(az.y[0]) == pytest.approx(0.245, abs=0.015)


@pytest.mark.parametrize(
    ("t", "p", "z", "fractions"),
    [
        # The two-phase flash returns the feed as one unstable liquid.
        (
            304.8956097,
            3.0399907e6,
            [0.07617074, 0.01611618, 0.3759023, 0.53181078],
            (0.01393, 0.46288, 0.52319),
        ),
        # The equation has one root for the gas, so its branch doesn't tell that it's a gas.
        (
            310.3477275,
            4.9995058e6,
            [0.08974842, 0.04368136, 0.06497491, 0.80159531],
            (0.06466, 0.13664, 0.79871),
        ),
    ],
)
def test_wet_oil_and_gas_form_three_phases(t, p, z, fractions) -> None:
    names = ["methane", "n-butane", "n-decane", "water"]
    c = comp.component_arrays(names)
    pkg = cubic_package(
        c["tc"],
        c["pc"],
        c["omega"],
        ideal_gas_coeffs([comp.get(n) for n in names]),
        kij=kij_from_database(names),
    )
    z = jnp.array(z)
    z = z / jnp.sum(z)
    for solve in (flash_vlle_package_with_info, jax.jit(flash_vlle_package_with_info)):
        solved = solve(pkg, t, p, z)
        assert bool(solved.report.converged)
        value = solved.value
        found = [float(b) for b in (value.beta_v, value.beta_l1, value.beta_l2)]
        assert [found[0], *sorted(found[1:])] == pytest.approx(
            [fractions[0], *sorted(fractions[1:])], abs=2e-5
        )
    for phase in (value.y, value.x_i, value.x_ii):
        assert float(pkg.stability(t, p, phase).tpd) > -1e-8


@pytest.mark.parametrize(
    ("converged", "status"),
    [(True, SolveStatus.INFEASIBLE), (False, SolveStatus.MAX_ITERATIONS)],
)
def test_only_a_converged_search_rules_out_a_third_phase(
    monkeypatch: pytest.MonkeyPatch, converged: bool, status: SolveStatus
) -> None:
    """A search that stalled without finding another phase proves nothing."""
    names = ["methane", "propane"]
    a = comp.component_arrays(names)
    search = CubicPackage.stability

    def stability(self, t, p, z):
        found = search(self, t, p, z)
        return found._replace(converged=found.converged & converged)

    monkeypatch.setattr(CubicPackage, "stability", stability)
    pkg = cubic_package(a["tc"], a["pc"], a["omega"], None)
    # The compiled function would remember the other version of the method.
    flash = flash_vlle_package_with_info.__wrapped__  # type: ignore[attr-defined]
    solved = flash(pkg, 250.0, 2e6, jnp.array([0.5, 0.5]))
    assert int(solved.report.status) == status


def test_an_azeotrope_near_the_end_of_the_gap_is_found() -> None:
    """The gap closes at about 451 K, inside a cell of the first grid of temperatures."""
    names = ["water", "2-butanone"]
    a = comp.component_arrays(names)
    model, curves = nrtl_from_database(names), vapor_pressures_for(names)

    @jax.vmap
    def at(p: jax.Array) -> tuple[jax.Array, jax.Array, jax.Array]:
        found = heterogeneous_azeotrope(
            model, p, a["tc"], a["pc"], a["omega"], vapor_pressure=curves
        )
        activities = [x * jnp.exp(model.ln_gamma(x, found.t)) for x in (found.x_i, found.x_ii)]
        excess = jnp.sum(activities[0] * curves.pressure(found.t)) / p - 1.0
        return (
            found.t,
            found.x_ii[0] - found.x_i[0],
            jnp.maximum(jnp.max(jnp.abs(activities[0] - activities[1])), jnp.abs(excess)),
        )

    t, gap, residual = at(jnp.linspace(9e5, 1.5e6, 13))
    assert bool(jnp.all(jnp.diff(t) > 0.0))
    # The liquids keep their order, and grow alike.
    assert bool(jnp.all(gap > 0.0)) and bool(jnp.all(jnp.diff(gap) < 0.0))
    assert float(jnp.max(residual)) < 1e-8


def test_the_vapor_is_the_light_phase() -> None:
    # The iteration carries the phases past each other here.
    names = ["methane", "n-hexane", "water"]
    arrays = comp.component_arrays(names)
    pkg = cubic_package(
        arrays["tc"],
        arrays["pc"],
        arrays["omega"],
        ideal_gas_coeffs([comp.get(name) for name in names]),
        kij=kij_from_database(names),
    )
    z = jnp.array([0.17979139677277595, 0.10477359886427437, 0.7154350043629497])
    solved = flash_vlle_package_with_info(pkg, 300.0, 2.0e6, z)
    assert bool(solved.report.converged)
    result = solved.value
    assert float(result.y[0]) > 0.95
    assert float(result.beta_v) == pytest.approx(0.1723, abs=1e-3)
    total = result.beta_v * result.y + result.beta_l1 * result.x_i + result.beta_l2 * result.x_ii
    assert jnp.allclose(total, z, atol=1e-9)
