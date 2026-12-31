"""Phase diagrams, azeotropes, and residue curves, up to the limits where they end."""

from dataclasses import replace

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy.optimize import brentq

from fugacio.sim import (
    ResidueCurve,
    azeotrope_pressure,
    azeotrope_temperature,
    package_for,
    pxy_diagram,
    residue_curve,
    residue_curve_map,
    txy_diagram,
)
from fugacio.thermo.activity.models import margules
from fugacio.thermo.lle import flash_lle
from fugacio.thermo.package import GammaPhiPackage
from fugacio.thermo.vlle import HeterogeneousAzeotrope, heterogeneous_azeotrope

ATM = 101325.0
WATER_BUTANOL = package_for(("water", "1-butanol"), "unifac")
LIGHT_HEAVY = package_for(("methane", "n-butane"))


def _two_liquid_boiling_point() -> HeterogeneousAzeotrope:
    pkg = WATER_BUTANOL
    return heterogeneous_azeotrope(
        pkg.activity,
        ATM,
        pkg.tc,
        pkg.pc,
        pkg.omega,
        vapor_pressure=pkg.vapor_pressure,
        feed=0.75,
    )


# --------------------------------------------------------------------------- #
# Diagrams
# --------------------------------------------------------------------------- #
def test_a_diagram_is_flat_across_a_miscibility_gap() -> None:
    known = _two_liquid_boiling_point()
    gap = sorted([float(known.x_i[0]), float(known.x_ii[0])])
    txy = txy_diagram(WATER_BUTANOL, ATM, n=41)
    pxy = pxy_diagram(WATER_BUTANOL, known.t, n=41)
    x, inside = np.asarray(txy.x1), (txy.x1 > gap[0]) & (txy.x1 < gap[1])
    assert np.sum(inside) > 10
    assert np.allclose(txy.t[inside], known.t, atol=1e-6)
    assert np.allclose(txy.y1[inside], known.y[0], atol=1e-8)
    assert np.allclose(pxy.p[inside], ATM, rtol=1e-8)
    # Outside the gap, the single liquid's own bubble points, up to the pure components.
    for i in (0, 3, 40):
        t, y = WATER_BUTANOL.bubble_temperature(ATM, jnp.array([x[i], 1.0 - x[i]]))
        assert float(txy.t[i]) == pytest.approx(float(t), abs=1e-6)
        assert float(txy.y1[i]) == pytest.approx(float(y[0]), abs=1e-8)
    assert bool(jnp.all(txy.t[~inside] > known.t - 1e-9))


def test_an_unstable_liquid_of_an_equation_of_state_is_not_drawn() -> None:
    cubic = package_for(("water", "1-butanol"))
    txy = txy_diagram(cubic, ATM, n=11)
    assert jnp.isfinite(txy.t[0]) and jnp.isfinite(txy.t[-1])
    assert jnp.isnan(txy.t[5])
    assert float(cubic.stability(360.0, ATM, jnp.array([0.5, 0.5])).tpd) < -1e-3


def test_a_diagram_ends_at_the_critical_point() -> None:
    """Methane is supercritical, so the envelope closes before the pure component."""
    pxy = pxy_diagram(LIGHT_HEAVY, 330.0, n=101)
    drawn = np.isfinite(np.asarray(pxy.p))
    last = int(np.sum(drawn)) - 1
    assert np.all(drawn[: last + 1]) and 60 < last < 90
    assert float(pxy.y1[last] - pxy.x1[last]) < 0.35 * float(jnp.max((pxy.y1 - pxy.x1)[: last + 1]))
    # The default range of temperatures reaches the light component's boiling point.
    txy = txy_diagram(LIGHT_HEAVY, 20e5, n=11)
    assert jnp.all(jnp.isfinite(txy.t))
    assert float(txy.t[-1]) == pytest.approx(165.6, abs=1.0)


def test_diagrams_differentiate_along_the_whole_liquid_line() -> None:
    def boiling(p: jax.Array) -> jax.Array:
        return txy_diagram(WATER_BUTANOL, p, n=5).t

    slope = jax.jacfwd(boiling)(ATM)
    finite = (boiling(jnp.asarray(ATM + 10.0)) - boiling(jnp.asarray(ATM - 10.0))) / 20.0
    assert jnp.allclose(slope, finite, rtol=1e-5)


# --------------------------------------------------------------------------- #
# Azeotropes
# --------------------------------------------------------------------------- #
def test_a_heterogeneous_azeotrope_is_found_and_marked() -> None:
    known = _two_liquid_boiling_point()
    found = azeotrope_temperature(WATER_BUTANOL, ATM)
    assert bool(found.exists) and bool(found.heterogeneous)
    assert float(found.t) == pytest.approx(float(known.t), abs=1e-6)
    assert float(found.x1) == pytest.approx(float(known.y[0]), abs=1e-7)
    back = azeotrope_pressure(WATER_BUTANOL, found.t)
    assert bool(back.heterogeneous)
    assert float(back.p) == pytest.approx(ATM, rel=1e-7)
    # Its composition is that of two liquids together, not of either one.
    liquids = flash_lle(WATER_BUTANOL.activity, found.t, jnp.array([found.x1, 1.0 - found.x1]))
    ends = sorted([float(liquids.x_i[0]), float(liquids.x_ii[0])])
    assert ends[0] < float(found.x1) < ends[1]


def _margules_pair(a12: float, a21: float, t: float) -> tuple[GammaPhiPackage, float]:
    """A benzene/cyclohexane package with Margules activities, and its ln(P1/P2)."""
    base = package_for(("benzene", "cyclohexane"), "unifac")
    assert isinstance(base, GammaPhiPackage)
    p1, p2 = (float(base.bubble_pressure(t, jnp.array(x))[0]) for x in ([1.0, 0.0], [0.0, 1.0]))
    return replace(base, activity=margules(a12, a21)), float(np.log(p1 / p2))


@pytest.mark.parametrize("x1", [0.3, 0.7, 1e-4, 1.0 - 1e-4, 1.2])
def test_an_azeotrope_matches_its_closed_form(x1: float) -> None:
    """With symmetric Margules activities, x1 = 1/2 + ln(P1/P2) / (2 A)."""
    _, ratio = _margules_pair(0.0, 0.0, 350.0)
    a = ratio / (2.0 * x1 - 1.0)
    model, _ = _margules_pair(a, a, 350.0)
    found = azeotrope_pressure(model, 350.0)
    if x1 > 1.0:
        assert not bool(found.exists) and jnp.isnan(found.x1) and jnp.isnan(found.p)
        return
    assert bool(found.exists) and not bool(found.heterogeneous)
    assert float(found.x1) == pytest.approx(x1, abs=1e-8)


def test_both_azeotropes_of_a_pair_can_be_found() -> None:
    a12, a21 = 0.3, -0.3
    model, ratio = _margules_pair(a12, a21, 350.0)

    def volatility(x1: float) -> float:
        x2 = 1.0 - x1
        ln_1 = x2**2 * (a12 + 2.0 * (a21 - a12) * x1)
        return ln_1 - x1**2 * (a21 + 2.0 * (a12 - a21) * x2) + ratio

    first, second = brentq(volatility, 1e-6, 0.5), brentq(volatility, 0.5, 1.0 - 1e-6)
    assert float(azeotrope_pressure(model, 350.0).x1) == pytest.approx(first, abs=1e-8)
    other = azeotrope_pressure(model, 350.0, x_lo=0.5)
    assert float(other.x1) == pytest.approx(second, abs=1e-8)


def test_an_azeotrope_differentiates_in_the_specification() -> None:
    ethanol = package_for(("ethanol", "water"), "nrtl")

    def both(p: jax.Array) -> jax.Array:
        found = azeotrope_temperature(ethanol, p)
        return jnp.stack([found.x1, found.t])

    slope = jax.jacrev(both)(jnp.asarray(ATM))
    finite = (both(jnp.asarray(ATM + 50.0)) - both(jnp.asarray(ATM - 50.0))) / 100.0
    assert jnp.allclose(slope, finite, rtol=1e-4)


def test_no_azeotrope_is_invented_at_a_critical_point() -> None:
    found = azeotrope_pressure(LIGHT_HEAVY, 330.0)
    assert not bool(found.exists)
    assert jnp.isnan(found.x1) and jnp.isnan(found.p) and float(found.t) == 330.0


# --------------------------------------------------------------------------- #
# Residue curves
# --------------------------------------------------------------------------- #
ALKANES = package_for(("n-pentane", "n-hexane", "n-heptane"))


def _slope_error(curve: ResidueCurve) -> float:
    """Largest component of the path's direction across ``x - y``, midway between points."""
    a, b = curve.x[60:-1:40], curve.x[61::40]
    middle, step = 0.5 * (a + b), b - a
    y = jax.vmap(lambda x: ALKANES.bubble_temperature(ATM, x)[1])(middle)
    away = middle - y
    along = jnp.sum(step * away, 1) / jnp.sum(away * away, 1)
    across = step - along[:, None] * away
    return float(jnp.max(jnp.linalg.norm(across, axis=1) / jnp.linalg.norm(step, axis=1)))


def test_a_residue_curve_follows_its_equation_and_converges() -> None:
    start = jnp.array([1 / 3, 1 / 3, 1 / 3])
    coarse = residue_curve(ALKANES, start, ATM, steps=100, ds=0.1)
    fine = residue_curve(ALKANES, start, ATM, steps=400, ds=0.025)
    assert float(jnp.max(jnp.abs(coarse.x - fine.x[::4]))) < 1e-6
    assert _slope_error(fine) < 1e-3
    assert bool(jnp.all(jnp.diff(fine.t) > -1e-9))


def test_a_residue_curve_keeps_an_absent_component_absent() -> None:
    curve = residue_curve(ALKANES, jnp.array([0.5, 0.0, 0.5]), ATM, steps=300, ds=0.1)
    assert jnp.all(curve.x[:, 1] == 0.0)
    assert float(curve.x[-1, 2]) == pytest.approx(1.0)
    binary = package_for(("n-pentane", "n-heptane"))
    t, _ = binary.bubble_temperature(ATM, curve.x[40, ::2])
    assert float(curve.t[40]) == pytest.approx(float(t), abs=1e-6)


def test_a_residue_curve_map_joins_both_directions() -> None:
    starts = jnp.array([[0.6, 0.3, 0.1], [2.0, 6.0, 2.0]])
    curves = residue_curve_map(ALKANES, starts, ATM, steps=30)
    for start, curve in zip(starts, curves, strict=True):
        assert jnp.allclose(curve.x[30], start / jnp.sum(start))
        assert bool(jnp.all(jnp.diff(curve.t) > 0.0))
        forward = residue_curve(ALKANES, start, ATM, steps=30)
        backward = residue_curve(ALKANES, start, ATM, steps=30, direction=-1.0)
        assert jnp.allclose(curve.x[30:], forward.x, atol=1e-12)
        assert jnp.allclose(curve.x[:31], backward.x[::-1], atol=1e-12)


def test_a_residue_curve_crosses_a_two_liquid_region() -> None:
    model = package_for(("water", "benzene", "ethanol"), "unifac")
    curve = residue_curve(model, jnp.array([0.4, 0.4, 0.2]), ATM, steps=100)
    assert jnp.all(jnp.isfinite(curve.t))
    assert float(curve.x[-1, 0]) == pytest.approx(1.0, abs=1e-3)  # water, the high boiler here
    # At the start the liquid splits, and either liquid boils at the curve's temperature.
    split = flash_lle(model.activity, curve.t[0], curve.x[0])
    for liquid in (split.x_i, split.x_ii):
        root = brentq(
            lambda t, x=liquid: float(model.bubble_pressure(t, x)[0]) - ATM, 320.0, 360.0, xtol=1e-6
        )
        assert root == pytest.approx(float(curve.t[0]), abs=1e-3)


# --------------------------------------------------------------------------- #
# Mistakes
# --------------------------------------------------------------------------- #
def test_diagrams_reject_what_they_cannot_draw() -> None:
    for call in (pxy_diagram, txy_diagram, azeotrope_pressure, azeotrope_temperature):
        with pytest.raises(ValueError, match="two components"):
            call(ALKANES, 300.0)
        with pytest.raises(TypeError, match="property package"):
            call("nrtl", 300.0)
        with pytest.raises(ValueError, match="dilute gas"):
            call(package_for(("carbon dioxide", "water"), "henry"), 300.0)
    with pytest.raises(ValueError, match="two points"):
        pxy_diagram(LIGHT_HEAVY, 300.0, n=1)
    with pytest.raises(ValueError, match=r"\(0, 1\)"):
        azeotrope_pressure(LIGHT_HEAVY, 300.0, x_lo=0.9, x_hi=0.1)
    with pytest.raises(ValueError, match="negative"):
        residue_curve(ALKANES, jnp.array([1.2, -0.1, -0.1]), ATM)
    with pytest.raises(ValueError, match="3 mole fractions"):
        residue_curve(ALKANES, jnp.array([0.5, 0.5]), ATM)
    with pytest.raises(ValueError, match="at least one step"):
        residue_curve(ALKANES, jnp.array([0.5, 0.2, 0.3]), ATM, steps=0)


def test_a_point_without_a_stable_liquid_has_no_derivative() -> None:
    package = package_for(("water", "n-hexane"))

    def pressures(t: jax.Array) -> jax.Array:
        return pxy_diagram(package, t, n=5).p

    split = jnp.isnan(pressures(400.0))
    assert bool(split[2]) and not bool(split[0])
    assert jnp.array_equal(jnp.isnan(jax.jacfwd(pressures)(400.0)), split)
    assert jnp.array_equal(jnp.isnan(jax.jacrev(pressures)(400.0)), split)
