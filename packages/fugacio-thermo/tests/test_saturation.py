"""Bubble and dew points over the whole two-phase envelope of asymmetric mixtures.

The expected values come from the Peng-Robinson code of the ``thermo`` package.
"""

import jax
import jax.numpy as jnp
import pytest

from fugacio.thermo import (
    component_arrays,
    cubic_package,
    get,
    ideal_gas_coeffs,
    saft_package,
    saft_parameters_for,
)
from fugacio.thermo.data import kij_from_database
from fugacio.thermo.diagnostics import SolveStatus


def _package(names, build=cubic_package, *params, **options):
    a = component_arrays(list(names))
    cp = ideal_gas_coeffs([get(c) for c in names])
    return build(*params, a["tc"], a["pc"], a["omega"], cp, **options)


def _interacting(names):
    return _package(names, kij=kij_from_database(list(names)))


METHANE_BUTANE = _package(("methane", "n-butane"))


def _imbalance(pkg, t, p, liquid, vapor):
    """Largest log-fugacity difference between two phases."""
    present = liquid > 0
    difference = (
        jnp.log(jnp.where(present, liquid, 1.0))
        + pkg.ln_phi(t, p, liquid, phase="liquid")
        - jnp.log(jnp.where(present, vapor, 1.0))
        - pkg.ln_phi(t, p, vapor, phase="vapor")
    )
    return float(jnp.max(jnp.abs(jnp.where(present, difference, 0.0))))


@pytest.mark.parametrize(
    ("x1", "expected"),
    # The first is an easy one. The solve used to collapse onto one phase for the rest.
    [(0.30, 66.40781), (0.33, 72.68885), (0.50, 106.80247), (0.60, 122.65070), (0.68, 128.86942)],
)
def test_bubble_pressures_up_to_the_critical_region(x1, expected):
    x = jnp.array([x1, 1.0 - x1])
    solved = METHANE_BUTANE.bubble_pressure_with_info(330.0, x)
    assert bool(solved.report.converged)
    p, y = solved.value
    assert float(p) / 1e5 == pytest.approx(expected, abs=1e-5)
    assert _imbalance(METHANE_BUTANE, 330.0, p, x, y) < 1e-9
    # A flash finds the same edge: two phases just below it, and one above it.
    below = METHANE_BUTANE.flash_pt(330.0, 0.995 * p, x)
    above = METHANE_BUTANE.flash_pt(330.0, 1.005 * p, x)
    assert 0.0 < float(below.beta) < 0.5
    assert float(above.beta) in (0.0, 1.0)


def test_dew_pressures_up_to_the_cricondentherm():
    for y1, expected in ((0.3, 8.89838), (0.7, 25.61908), (0.8, 52.96657)):
        y = jnp.array([y1, 1.0 - y1])
        solved = METHANE_BUTANE.dew_pressure_with_info(330.0, y)
        assert bool(solved.report.converged)
        assert float(solved.value.value) / 1e5 == pytest.approx(expected, abs=1e-5)
        assert _imbalance(METHANE_BUTANE, 330.0, *solved.value, y) < 1e-9


@pytest.mark.parametrize("p", [1e5, 20e5, 50e5, 100e5, 120e5])
def test_bubble_temperatures_invert_the_pressure(p):
    x = jnp.array([0.6, 0.4])
    solved = METHANE_BUTANE.bubble_temperature_with_info(p, x)
    assert bool(solved.report.converged)
    t, y = solved.value
    back = METHANE_BUTANE.bubble_pressure(t, x)
    assert float(back.value) == pytest.approx(p, rel=1e-8)
    assert float(jnp.max(jnp.abs(back.composition - y))) < 1e-7


@pytest.mark.parametrize(
    ("names", "t", "x"),
    [
        # Peng-Robinson without interaction parameters also splits the cold liquid.
        (("ethanol", "water"), 511.7, [0.83, 0.17]),
        (("ethanol", "water"), 521.0, [0.59, 0.41]),
        (("carbon dioxide", "n-butane", "n-decane"), 418.0, [0.38, 0.54, 0.08]),
        # Hydrogen dissolves better as the liquid is heated, until it no longer boils.
        (("hydrogen", "n-hexane"), 406.0, [0.78, 0.22]),
    ],
)
def test_a_bubble_temperature_beyond_another_edge_is_found(names, t, x):
    pkg = _package(names)
    x = jnp.array(x)
    p, y = pkg.bubble_pressure(t, x)
    solved = pkg.bubble_temperature_with_info(p, x)
    assert bool(solved.report.converged)
    assert float(solved.value.value) == pytest.approx(t, rel=1e-8)
    assert float(jnp.max(jnp.abs(solved.value.composition - y))) < 1e-7


def test_rounded_fractions_do_not_move_a_saturation_point():
    pkg = _package(("methane", "ethane", "propane", "n-butane"))
    x = jnp.array([0.2343, 0.2097, 0.1963, 0.3598])  # adds up to 1.0001
    exact = x / jnp.sum(x)
    for solve, given in (
        (pkg.bubble_pressure, 355.0),
        (pkg.dew_pressure, 355.0),
        (pkg.bubble_temperature, 5e6),
        (pkg.dew_temperature, 5e6),
    ):
        assert float(solve(given, x).value) == pytest.approx(
            float(solve(given, exact).value), rel=1e-10
        )


@pytest.mark.parametrize(
    ("p", "expected"), [(1e5, 249.94421), (50e5, 364.19068), (100e5, 366.00713)]
)
def test_dew_temperatures_through_the_retrograde_region(p, expected):
    y = jnp.array([0.6, 0.4])
    solved = METHANE_BUTANE.dew_temperature_with_info(p, y)
    assert bool(solved.report.converged)
    assert float(solved.value.value) == pytest.approx(expected, abs=1e-5)
    assert _imbalance(METHANE_BUTANE, solved.value.value, p, solved.value.composition, y) < 1e-9


def test_a_point_that_does_not_exist_is_reported():
    hot = METHANE_BUTANE.bubble_pressure_with_info(430.0, jnp.array([0.6, 0.4]))
    assert int(hot.report.status) == SolveStatus.TRIVIAL
    # Past the critical composition, both edges of the envelope are dew points.
    gas = jnp.array([0.8, 0.2])
    upper = METHANE_BUTANE.bubble_pressure_with_info(330.0, gas)
    assert int(upper.report.status) == SolveStatus.INFEASIBLE
    assert bool(METHANE_BUTANE.dew_pressure_with_info(330.0, gas).report.converged)


@pytest.mark.parametrize(
    ("names", "t", "x"),
    [
        (("methane", "n-decane"), 605.0, [0.1486, 0.8514]),  # just below critical
        (("methane", "hydrogen sulfide"), 223.0, [0.7973, 0.2027]),
        (("propane", "propylene"), 360.0, [0.5, 0.5]),  # close-boiling and hot
        (("ethane", "propane"), 300.0, [1e-8, 1.0 - 1e-8]),
        (("ethane", "propane", "n-butane"), 300.0, [0.0, 0.4, 0.6]),
    ],
)
def test_difficult_mixtures_converge_on_both_sides(names, t, x):
    pkg = _package(names)
    x = jnp.array(x)
    bubble, dew = pkg.bubble_pressure_with_info(t, x), pkg.dew_pressure_with_info(t, x)
    assert bool(bubble.report.converged) and bool(dew.report.converged)
    assert _imbalance(pkg, t, bubble.value.value, x, bubble.value.composition) < 1e-8
    assert _imbalance(pkg, t, dew.value.value, dew.value.composition, x) < 1e-8
    assert float(dew.value.value) < float(bubble.value.value)


def test_a_dew_pressure_far_below_the_estimate():
    # About 7e-5 Pa, where the liquid root of the cubic is 1e-9 and used to be lost.
    pkg = _package(("methane", "n-decane"))
    y = jnp.array([0.89, 0.11])
    solved = pkg.dew_pressure_with_info(189.0, y)
    assert bool(solved.report.converged)
    assert float(solved.value.value) < 1e-2
    assert _imbalance(pkg, 189.0, *solved.value, y) < 1e-8


def test_a_temperature_bracket_without_a_solution_fails():
    x = jnp.array([0.5, 0.5])
    pkg = _package(("propane", "n-butane"))
    t = float(pkg.bubble_temperature(5e5, x).value)
    inside = pkg.bubble_temperature(5e5, x, t_min=t - 5.0, t_max=t + 5.0)
    assert float(inside.value) == pytest.approx(t, abs=1e-8)
    outside = pkg.bubble_temperature_with_info(5e5, x, t_min=t + 5.0, t_max=t + 50.0)
    assert not bool(outside.report.converged)


def test_a_point_found_by_the_search_is_differentiable():
    x = jnp.array([0.5, 0.5])

    def pressure(t):
        return METHANE_BUTANE.bubble_pressure(t, x).value

    def temperature(p):
        return METHANE_BUTANE.bubble_temperature(p, x).value

    slope = float(jax.grad(pressure)(330.0))
    central = float(pressure(330.01) - pressure(329.99)) / 0.02
    assert slope == pytest.approx(central, rel=1e-6)
    assert float(jax.jacfwd(pressure)(330.0)) == pytest.approx(slope, rel=1e-10)
    assert float(jax.grad(temperature)(pressure(330.0))) == pytest.approx(1.0 / slope, rel=1e-6)


def test_pcsaft_bubble_point_of_an_asymmetric_mixture():
    names = ("methane", "n-butane")
    pkg = _package(names, saft_package, saft_parameters_for(list(names)))
    x = jnp.array([0.5, 0.5])
    solved = pkg.bubble_pressure_with_info(330.0, x)
    assert bool(solved.report.converged)
    assert _imbalance(pkg, 330.0, solved.value.value, x, solved.value.composition) < 1e-8
    assert float(solved.value.value) == pytest.approx(107e5, rel=0.1)


@pytest.mark.parametrize(
    ("names", "solve", "given", "y", "expected"),
    # Each of these also has a dew point where the hydrocarbons condense, after the water.
    [
        (
            ("methane", "ethane", "propane", "n-butane", "water"),
            "dew_temperature",
            69e5,
            [0.85, 0.07, 0.05, 0.025, 0.005],
            332.14,
        ),
        (("water", "n-hexane"), "dew_pressure", 340.0, [0.45, 0.55], 55000.3),
    ],
)
def test_a_dew_point_is_where_the_first_liquid_condenses(names, solve, given, y, expected):
    pkg, y = _interacting(names), jnp.array(y)
    solved = getattr(pkg, f"{solve}_with_info")(given, y)
    assert bool(solved.report.converged)
    point, x = solved.value
    assert float(point) == pytest.approx(expected, rel=1e-5)
    assert float(x[names.index("water")]) > 0.999
    t, p = (point, given) if solve == "dew_temperature" else (given, point)
    assert float(pkg.stability(t, p, y).tpd) > -1e-8


@pytest.mark.parametrize(
    ("names", "solve", "given", "x"),
    [
        (("carbon dioxide", "n-decane"), "bubble_pressure", 323.0, [0.94, 0.06]),
        (("nitrogen", "methane"), "bubble_temperature", 6e6, [0.3, 0.7]),
    ],
)
def test_the_boundary_between_two_liquids_is_not_a_bubble_point(names, solve, given, x):
    """The liquid is stable below the first of these pressures, and above the temperature."""
    solved = getattr(_interacting(names), f"{solve}_with_info")(given, jnp.array(x))
    assert int(solved.report.status) == SolveStatus.INFEASIBLE


def test_a_bubble_temperature_beyond_a_liquid_split_is_found():
    pkg, x = _interacting(("methane", "propane", "n-hexane")), jnp.array([0.63, 0.35, 0.02])
    solved = pkg.bubble_temperature_with_info(9.5e6, x)
    assert bool(solved.report.converged)
    t = float(solved.value.value)
    assert t == pytest.approx(265.935, abs=1e-3)  # It gave 45.6 K.
    assert float(pkg.stability(t - 0.5, 9.5e6, x).tpd) > -1e-8
    assert float(pkg.stability(t + 0.5, 9.5e6, x).tpd) < 0.0


@pytest.mark.parametrize(
    ("solve", "at", "step"),
    [("dew_pressure", 280.0, 1e-3), ("bubble_temperature", 15e5, 10.0)],
)
def test_the_slope_of_a_saturation_curve_has_a_derivative(
    solve: str, at: float, step: float
) -> None:
    z = jnp.array([0.4, 0.6])
    slope = jax.grad(lambda x: getattr(METHANE_BUTANE, solve)(x, z).value)
    expected = (slope(at + step) - slope(at - step)) / (2 * step)
    assert float(jax.grad(slope)(at)) == pytest.approx(float(expected), rel=1e-4)
