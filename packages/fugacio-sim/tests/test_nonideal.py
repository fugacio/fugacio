"""Non-ideal sim layer: package bridge, gamma-phi flash, decanter, VLLE, diagrams."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from fugacio.sim import (
    Stream,
    absorber,
    azeotrope_pressure,
    decanter,
    flash_drum,
    package_for,
    pxy_diagram,
    residue_curve,
    residue_curve_map,
    three_phase_flash,
    txy_diagram,
)
from fugacio.thermo import component_arrays, get, vapor_pressures_for
from fugacio.thermo.activity.models import nrtl
from fugacio.thermo.ideal import ideal_gas_coeffs
from fugacio.thermo.package import CubicPackage, GammaPhiPackage, gamma_phi_package

EW = ("ethanol", "water")
ALKANES = ("n-pentane", "n-hexane", "n-heptane")  # light -> heavy


def _activity_package(names: list[str], activity) -> GammaPhiPackage:
    arr = component_arrays(names)
    cp = ideal_gas_coeffs([get(n) for n in names])
    return gamma_phi_package(
        activity, arr["tc"], arr["pc"], arr["omega"], cp, vapor_pressure=vapor_pressures_for(names)
    )


def _ternary_vlle_model() -> GammaPhiPackage:
    b = jnp.array([[0.0, 1500.0, 350.0], [1500.0, 0.0, 500.0], [200.0, 130.0, 0.0]])
    alpha = jnp.array([[0.0, 0.2, 0.3], [0.2, 0.0, 0.3], [0.3, 0.3, 0.0]])
    activity = nrtl(a=jnp.zeros((3, 3)), b=b, alpha=alpha)
    return _activity_package(["water", "benzene", "ethanol"], activity)


def test_package_bridge_constructs_expected_types() -> None:
    assert isinstance(package_for(EW, "nrtl"), GammaPhiPackage)
    assert isinstance(package_for(EW, "uniquac"), GammaPhiPackage)
    assert isinstance(package_for(EW, "dortmund"), GammaPhiPackage)
    assert isinstance(package_for(["propane", "n-butane"]), CubicPackage)


def test_ideal_package_is_raoults_law() -> None:
    components = ("acetone", "acetonitrile", "nitromethane")
    package = package_for(components, "ideal")
    x = jnp.array([0.45, 0.35, 0.2])
    pressures = vapor_pressures_for(components).pressure(353.15)
    bubble = package.bubble_pressure(353.15, x)
    assert float(bubble.value) == pytest.approx(float(x @ pressures), rel=1e-9)
    np.testing.assert_allclose(bubble.composition, x * pressures / bubble.value, rtol=1e-9)
    assert {pair.kind for pair in package.evidence.pairs} == {"assumed_zero"}

    # With zero interactions, UNIQUAC still has its combinatorial term.
    uniquac = package_for(components, "uniquac", parameter_policy="allow_ideal")
    assert float(uniquac.bubble_pressure(353.15, x).value) != pytest.approx(float(bubble.value))


@pytest.mark.parametrize(
    ("components", "method", "message"),
    [
        (("acetone", "n-hexane"), "nrtl", r"\('acetone', 'n-hexane'\).*'unifac'.*allow_ideal"),
        (("acetone", "n-hexane"), "uniquac", r"no curated UNIQUAC .*allow_ideal"),
        (("water", "hydrogen"), "dortmund", "no group assignment for hydrogen"),
        (("propane", "carbon dioxide"), "unifac", "no group assignment for carbon dioxide"),
        (("1,1,1-trichloroethane", "1-butyne"), "unifac", "no interaction parameters .*1-butyne"),
    ],
)
def test_missing_parameters_are_named(components, method: str, message: str) -> None:
    with pytest.raises(KeyError, match=message):
        package_for(components, method)


def test_henry_package_dissolves_the_gases_in_water() -> None:
    names = ("CO2", "methane", "water")
    package = package_for(names, "henry")
    assert package.vapor == "eos" and package.poynting and package.phi_saturation
    flash = package.flash_pt(298.15, 50e5, jnp.array([0.3, 0.3, 0.4]))
    # Water takes up some 20 times as much carbon dioxide as methane.
    solubility = flash.x[:2] / flash.y[:2]
    assert float(solubility[0] / solubility[1]) == pytest.approx(20.0, rel=0.15)
    assert 0.007 < float(flash.x[0]) < 0.012
    evidence = package.evidence
    assert evidence.method == "henry" and evidence.components == package.component_names
    assert [pair.kind for pair in evidence.pairs] == ["assumed_zero", "curated", "curated"]
    assert (
        "273.21 to 553.18 K" in package_for(("helium", "water"), "henry").evidence.pairs[0].source
    )
    plain = package_for(names, "ideal", henry=["CO2", "methane"], vapor="ideal", poynting=False)
    assert plain.vapor == "ideal" and not plain.poynting and plain.phi_saturation


def test_henry_leaves_the_activity_model_to_the_solvents() -> None:
    names = ("ethanol", "nitrogen", "water")
    package = package_for(names, "nrtl", henry="N2", poynting=False, phi_saturation=False)
    solvents = package_for(EW, "nrtl")
    x = jnp.array([0.2, 0.0, 0.8])
    for prop in ("enthalpy", "entropy", "volume"):
        ours = getattr(package, prop)(320.0, 1e5, x, phase="liquid")
        theirs = getattr(solvents, prop)(320.0, 1e5, x[jnp.array([0, 2])], phase="liquid")
        assert float(ours) == pytest.approx(float(theirs), rel=1e-12)
    assert any("also beside ethanol" in line for line in package.evidence.assumptions)


@pytest.mark.parametrize(
    ("names", "method", "options", "error", "message"),
    [
        (("propane", "water"), "henry", {}, ValueError, "no Henry's constant for any of propane"),
        (("methane", "ethanol"), "henry", {}, ValueError, "water must be a component"),
        (("propane", "water"), "ideal", {"henry": ["propane"]}, KeyError, "for 'propane'"),
        (("methane", "water"), "ideal", {"henry": ["CO2"]}, ValueError, "carbon dioxide"),
        (("methane", "water"), "pr", {"henry": ["methane"]}, TypeError, "henry"),
        (("methane", "water"), "nrtl", {}, KeyError, "choose 'henry'"),
    ],
)
def test_henry_errors_say_what_is_wrong(names, method, options, error, message: str) -> None:
    with pytest.raises(error, match=message):
        package_for(names, method, **options)


def test_water_scrubber_with_dissolved_gases() -> None:
    names = ("methane", "carbon dioxide", "water")
    biogas = Stream.from_fractions(names, jnp.array([0.6, 0.4, 0.0]), flow=10.0, t=293.0, p=10e5)
    water = Stream.from_fractions(names, jnp.array([0.0, 0.0, 1.0]), flow=1500.0, t=288.0, p=10e5)
    column = absorber(
        gas=biogas, liquid=water, n_stages=8, p=10e5, model=package_for(names, "henry")
    )
    product = column.distillate.n
    assert float(product[1] / (product[0] + product[1])) < 0.02
    # The water carries off a few percent of the methane, as it does in real scrubbers.
    assert 0.02 < 1.0 - float(product[0]) / 6.0 < 0.08


def test_reference_package_holds_any_pure_fluid_with_a_reference_equation() -> None:
    propane = package_for("C3H8", "reference")
    assert propane.component_names == ("propane",)
    # The normal boiling point of propane is 231.04 K.
    p = propane.bubble_pressure(231.04, jnp.ones(1))[0]
    assert float(p) == pytest.approx(101325.0, rel=1e-3)
    steam, water = package_for("steam", "iapws"), package_for("water", "reference")
    assert steam.component_names == ("water",)
    assert float(steam.bubble_pressure(373.0, jnp.ones(1))[0]) == pytest.approx(
        float(water.bubble_pressure(373.0, jnp.ones(1))[0]), rel=1e-12
    )
    with pytest.raises(ValueError, match="use 'reference' for propane"):
        package_for("propane", "iapws")
    with pytest.raises(ValueError, match="exactly one pure component"):
        package_for(("propane", "n-butane"), "reference")
    with pytest.raises(KeyError, match="no reference Helmholtz EOS"):
        package_for("acetic acid", "reference")


def test_gamma_phi_flash_drum_two_phase_balance() -> None:
    model = package_for(EW, "nrtl")
    z = jnp.array([0.5, 0.5])
    # A drum can't raise pressure, so the feed arrives above the drum pressure.
    feed = Stream.from_fractions(EW, z, 100.0, 363.15, 3e5)
    p_bub, _ = model.bubble_pressure(363.15, z)
    p_dew, _ = model.dew_pressure(363.15, z)
    p = 0.5 * (float(p_bub) + float(p_dew))
    vapor, liquid = flash_drum(feed, 363.15, p, model=model)
    beta = float(vapor.total / feed.total)
    assert 0.0 < beta < 1.0
    assert float(jnp.max(jnp.abs((vapor.n + liquid.n) - feed.n))) < 1e-6
    # Vapor is ethanol-enriched relative to the liquid.
    assert float(vapor.z[0]) > float(liquid.z[0])


def test_flash_drum_default_package_is_peng_robinson() -> None:
    comps = ("methane", "propane", "n-pentane")
    z = jnp.array([0.5, 0.3, 0.2])
    feed = Stream.from_fractions(comps, z, 100.0, 320.0, 20e5)
    vapor, liquid = flash_drum(feed, 320.0, 20e5, model=package_for(comps, "pr"))
    assert float(jnp.max(jnp.abs((vapor.n + liquid.n) - feed.n))) < 1e-6
    assert 0.0 < float(vapor.total / feed.total) < 1.0
    default_vapor, _ = flash_drum(feed, 320.0, 20e5)
    assert float(vapor.total) == pytest.approx(float(default_vapor.total), rel=1e-12)


def test_decanter_splits_immiscible_binary() -> None:
    gp = _strong_water_benzene()
    z = jnp.array([0.5, 0.5])
    feed = Stream.from_fractions(("water", "benzene"), z, 100.0, 330.0, 101325.0)
    liq_i, liq_ii = decanter(feed, model=gp, t=330.0)
    # Conjugate liquids are nearly pure and mirror-symmetric for the symmetric model.
    assert float(liq_i.z[0]) > 0.9
    assert float(liq_ii.z[1]) > 0.9
    assert float(jnp.max(jnp.abs((liq_i.n + liq_ii.n) - feed.n))) < 1e-9


def _strong_water_benzene() -> GammaPhiPackage:
    activity = nrtl(
        a=jnp.zeros((2, 2)),
        b=jnp.array([[0.0, 1500.0], [1500.0, 0.0]]),
        alpha=jnp.array([[0.0, 0.2], [0.2, 0.0]]),
    )
    return _activity_package(["water", "benzene"], activity)


def test_three_phase_flash_balance_and_positive_flows() -> None:
    gp = _ternary_vlle_model()
    z = jnp.array([0.47, 0.47, 0.06])
    feed = Stream.from_fractions(("water", "benzene", "ethanol"), z, 100.0, 341.0, 101325.0)
    vapor, liq_i, liq_ii = three_phase_flash(feed, 340.3, 101325.0, model=gp)
    for stream in (vapor, liq_i, liq_ii):
        assert float(stream.total) > 0.0
    total = vapor.n + liq_i.n + liq_ii.n
    assert float(jnp.max(jnp.abs(total - feed.n))) < 1e-6
    # The two liquids are a water-rich and a benzene-rich phase.
    assert float(liq_i.z[0]) > 0.8 or float(liq_ii.z[0]) > 0.8


def test_pxy_diagram_shapes_and_vapor_enrichment() -> None:
    model = package_for(EW, "nrtl")
    pxy = pxy_diagram(model, 351.0, n=11)
    assert pxy.x1.shape == (11,)
    assert pxy.y1.shape == (11,)
    assert pxy.p.shape == (11,)
    # On the ethanol-dilute side the vapour is ethanol-enriched.
    assert float(pxy.y1[1]) > float(pxy.x1[1])
    assert float(pxy.y1[0]) == float(pxy.x1[0]) == 0.0


def test_txy_diagram_brackets_pure_boiling_points() -> None:
    model = package_for(EW, "nrtl")
    txy = txy_diagram(model, 101325.0, n=9, t_min=300.0, t_max=420.0)
    assert txy.t.shape == (9,)
    # Bubble temperatures lie between the two pure normal boiling points (~351-373 K).
    assert float(txy.t.min()) > 345.0
    assert float(txy.t.max()) < 380.0


def test_azeotrope_pressure_found_for_ethanol_water() -> None:
    model = package_for(EW, "nrtl")
    az = azeotrope_pressure(model, 351.0)
    assert bool(az.exists)
    assert 0.0 < float(az.x1) < 1.0
    # y1 == x1 at the azeotrope (verify via the bubble relation).
    _, y = model.bubble_pressure(351.0, jnp.array([az.x1, 1.0 - az.x1]))
    assert float(y[0]) == pytest.approx(float(az.x1), abs=1e-4)


def test_database_kij_shifts_eos_bubble_pressure() -> None:
    comps = ["carbon dioxide", "benzene"]
    x = jnp.array([0.3, 0.7])
    p_ideal, _ = package_for(comps, use_database_kij=False).bubble_pressure(313.15, x)
    p_kij, _ = package_for(comps).bubble_pressure(313.15, x)
    # The curated positive k_ij weakens cross-attraction, raising the bubble pressure.
    assert float(p_kij) > 1.1 * float(p_ideal)


def test_residue_curve_marches_to_heavy_and_light_nodes() -> None:
    model = package_for(ALKANES)
    x0 = jnp.array([1 / 3, 1 / 3, 1 / 3])
    fwd = residue_curve(model, x0, 101325.0, steps=80, direction=1.0, t_min=250.0, t_max=460.0)
    bwd = residue_curve(model, x0, 101325.0, steps=80, direction=-1.0, t_min=250.0, t_max=460.0)
    # Forward enriches in the heaviest (n-heptane); backward in the lightest (n-pentane).
    assert float(fwd.x[-1, 2]) > 0.95
    assert float(bwd.x[-1, 0]) > 0.95
    # Boiling temperature rises monotonically toward the heavy node.
    assert bool(jnp.all(jnp.diff(fwd.t) >= -1e-6))
    assert float(fwd.t[-1]) > float(fwd.t[0])


def test_residue_curve_stays_on_simplex() -> None:
    model = package_for(ALKANES)
    curve = residue_curve(
        model, jnp.array([0.5, 0.3, 0.2]), 101325.0, steps=40, t_min=250.0, t_max=460.0
    )
    assert curve.x.shape == (41, 3)
    assert float(jnp.min(curve.x)) >= 0.0
    assert float(jnp.max(jnp.abs(jnp.sum(curve.x, axis=1) - 1.0))) < 1e-9


def test_residue_curve_map_returns_full_curves() -> None:
    model = package_for(ALKANES)
    starts = jnp.array([[0.6, 0.3, 0.1], [0.2, 0.6, 0.2]])
    curves = residue_curve_map(model, starts, 101325.0, steps=30, t_min=250.0, t_max=460.0)
    assert len(curves) == 2
    for curve in curves:
        assert curve.x.shape == (61, 3)  # 2 * steps + 1
        assert float(jnp.max(jnp.abs(jnp.sum(curve.x, axis=1) - 1.0))) < 1e-9


def test_decanter_split_is_differentiable_in_parameters() -> None:
    z = jnp.array([0.5, 0.5])
    feed = Stream.from_fractions(("water", "benzene"), z, 100.0, 330.0, 101325.0)

    def water_purity(b12: float) -> jax.Array:
        activity = nrtl(
            a=jnp.zeros((2, 2)),
            b=jnp.array([[0.0, b12], [b12, 0.0]]),
            alpha=jnp.array([[0.0, 0.2], [0.2, 0.0]]),
        )
        pkg = _activity_package(["water", "benzene"], activity)
        liq_i, _ = decanter(feed, model=pkg, t=330.0)
        return liq_i.z[0]

    grad = float(jax.grad(water_purity)(1500.0))
    assert jnp.isfinite(grad)


def test_package_for_takes_one_name_and_checks_the_shape_of_kij() -> None:
    assert package_for("water").n_components == 1
    with pytest.raises(ValueError, match=r"\(2, 2\)"):
        package_for(("methane", "propane"), kij=jnp.zeros((3, 3)))
