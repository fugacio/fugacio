"""Equipment sizing, Turton costing, utilities, and financial metrics.

Checks the correlations against known values and limits, that costs behave
sensibly (monotone in size, installed > purchased, pressure factor >= 1), and
that the money objectives are differentiable, the whole point of a cost model
in a gradient-based design tool.
"""

import jax
import jax.numpy as jnp
import pytest

from fugacio.sim import economics as ec


def test_lmtd_known_and_equal_limit() -> None:
    # Classic example: approaches 100 and 50 -> LMTD ~ 72.13.
    assert float(ec.lmtd(100.0, 50.0)) == pytest.approx(72.134752, abs=1e-3)
    # Equal approaches -> the common value, with a finite gradient.
    assert float(ec.lmtd(30.0, 30.0)) == pytest.approx(30.0, abs=1e-6)
    assert float(jax.grad(lambda d: ec.lmtd(d, 30.0))(30.0)) == pytest.approx(0.5)
    # Curvature -1/(6 dT) at equal approaches, and no seam where the series takes over.
    curvature = jax.jit(jax.hessian(lambda d: ec.lmtd(d, 30.0)))
    assert float(curvature(30.0)) == pytest.approx(-1.0 / 180.0)
    assert float(curvature(30.0599)) == pytest.approx(float(curvature(30.0601)), rel=1e-5)
    # A zero approach at either end leaves no driving force.
    assert float(ec.lmtd(40.0, 0.0)) == float(ec.lmtd(0.0, 40.0)) == float(ec.lmtd(0.0, 0.0)) == 0.0
    assert float(ec.lmtd(1e3, 1e-9)) == pytest.approx(1e3 / float(jnp.log(1e12)))


def test_heat_exchanger_area() -> None:
    # Q = U A LMTD  =>  A = Q/(U LMTD).
    area = ec.heat_exchanger_area(1.0e6, 500.0, 60.0, 40.0)
    expected = 1.0e6 / (500.0 * float(ec.lmtd(60.0, 40.0)))
    assert float(area) == pytest.approx(expected, rel=1e-6)


def test_purchased_cost_monotone_and_positive() -> None:
    small = float(ec.purchased_cost("heat_exchanger", 20.0))
    large = float(ec.purchased_cost("heat_exchanger", 200.0))
    assert 0.0 < small < large


def test_bare_module_exceeds_purchased_and_pressure_factor() -> None:
    item = ec.bare_module_cost("heat_exchanger", 100.0, pressure_barg=50.0, material="SS")
    assert float(item.bare_module) > float(item.purchased) > 0.0
    assert float(ec.pressure_factor("heat_exchanger", 50.0)) >= 1.0
    # Stainless costs more than carbon steel.
    cs = ec.bare_module_cost("heat_exchanger", 100.0, material="CS")
    ss = ec.bare_module_cost("heat_exchanger", 100.0, material="SS")
    assert float(ss.bare_module) > float(cs.bare_module)


def test_unknown_kinds_raise() -> None:
    with pytest.raises(KeyError):
        ec.purchased_cost("warp_drive", 10.0)
    with pytest.raises(KeyError):
        ec.utility_cost(1e6, "antimatter")


def test_utility_cost_formula() -> None:
    # 1 MW of cooling water for 8000 h: energy = 1e6 W * 8000 * 3600 s = 2.88e13 J = 2.88e4 GJ.
    cost = ec.utility_cost(1.0e6, "cooling_water")
    expected = 1.0e6 * 8000.0 * 3600.0 / 1e9 * ec.UTILITIES["cooling_water"].price_per_gj
    assert float(cost) == pytest.approx(expected, rel=1e-9)
    own = ec.Utility("river water", 0.1)
    assert float(ec.utility_cost(1.0e6, own)) == pytest.approx(2880.0)
    # Steam (heating) is far pricier than cooling water for the same duty.
    assert float(ec.utility_cost(1e6, "hp_steam")) > float(ec.utility_cost(1e6, "cooling_water"))


def test_capital_recovery_and_tac() -> None:
    # CRF(10%, 10 yr) ~ 0.16275.
    crf = float(ec.capital_recovery_factor(0.1, 10.0))
    assert crf == pytest.approx(0.162745, abs=1e-5)
    tac = ec.total_annual_cost(1.0e6, 2.0e5, interest_rate=0.1, years=10.0)
    assert float(tac) == pytest.approx(crf * 1.0e6 + 2.0e5, rel=1e-6)


def test_npv_and_payback_consistency() -> None:
    # Uniform 250k/yr for 10 yr against 1M up-front, 10% discount.
    cash = jnp.concatenate([jnp.array([-1.0e6]), jnp.full((10,), 2.5e5)])
    value = ec.npv(cash, discount_rate=0.1)
    assert float(value) > 0.0  # the project clears the hurdle rate
    payback = ec.discounted_payback(1.0e6, 2.5e5, discount_rate=0.1)
    assert 4.0 < float(payback) < 6.0


def test_sizing_helpers_sane() -> None:
    d = ec.column_diameter(50.0, 5.0, 600.0, molar_mass=60.0)
    assert float(d) > 0.0
    assert jnp.isnan(ec.column_diameter(50.0, 5.0, 600.0, molar_mass=0.06))  # kg/mol
    assert float(ec.column_height(20.0)) == pytest.approx(20.0 * 0.6 + 4.0, abs=1e-6)
    assert float(ec.vessel_volume(0.01, residence_time=300.0, fill=0.5)) == pytest.approx(
        6.0, rel=1e-6
    )


def test_tac_is_differentiable_in_size() -> None:
    def tac_of_area(area: jax.Array) -> jax.Array:
        capex = ec.bare_module_cost("heat_exchanger", area, material="CS").bare_module
        opex = ec.utility_cost(5.0e5, "cooling_water")
        return ec.total_annual_cost(capex, opex)

    g = float(jax.grad(tac_of_area)(80.0))
    assert g > 0.0  # a bigger exchanger costs more
    assert jnp.isfinite(g)


def test_installed_capital_sums_items() -> None:
    items = [
        ec.bare_module_cost("pump", 20.0),
        ec.bare_module_cost("heat_exchanger", 100.0),
    ]
    total = ec.installed_capital(items)
    assert float(total) == pytest.approx(
        float(items[0].bare_module) + float(items[1].bare_module), rel=1e-9
    )


@pytest.mark.parametrize(
    ("kind", "size", "purchased", "factor"),
    [
        # Purchased cost worked by hand from the published K1, K2, and K3.
        ("compressor", 1000.0, 10 ** (2.2897 + 3 * 1.3604 - 9 * 0.1027), 2.7),
        ("tray", 1.0, 10**2.9949, 1.0),
        ("fired_heater", 1e4, 10 ** (7.3488 - 4 * 1.1666 + 16 * 0.2028), 2.13),
        ("heat_exchanger", 100.0, 10 ** (4.8306 - 2 * 0.8509 + 4 * 0.3187), 1.63 + 1.66),
        ("pump", 10.0, 10 ** (3.3892 + 0.0536 + 0.1538), 1.89 + 1.35 * 1.55),
        ("vessel", 10.0, 10 ** (3.4974 + 0.4485 + 0.1074), 2.25 + 1.82),
    ],
)
def test_carbon_steel_costs_at_low_pressure(
    kind: str, size: float, purchased: float, factor: float
) -> None:
    item = ec.bare_module_cost(kind, size, cepci=397.0)
    assert float(item.purchased) == pytest.approx(purchased)
    assert float(item.bare_module / item.purchased) == pytest.approx(factor)
    assert bool(item.in_range)


@pytest.mark.parametrize("kind", ["heat_exchanger", "pump", "compressor", "tray", "fired_heater"])
def test_pressure_never_makes_equipment_cheaper(kind: str) -> None:
    factors = ec.pressure_factor(kind, jnp.linspace(0.0, 100.0, 401))
    assert float(factors[0]) == 1.0
    assert bool(jnp.all(jnp.diff(factors) >= -1e-9))
    assert float(jnp.max(jnp.diff(factors))) < 0.05  # no jump where the correlation starts


def test_vessel_pressure_factor() -> None:
    # At 20 barg and 2 m: (21 * 2 / (2 * (850 - 0.6 * 21)) + 0.00315) / 0.0063.
    factor = float(ec.pressure_factor("vessel", 20.0, diameter=2.0))
    assert factor == pytest.approx(4.480, abs=1e-3)
    assert float(ec.pressure_factor("vessel", 0.0, diameter=1.0)) == 1.0
    assert float(ec.pressure_factor("vessel", -0.9, diameter=1.0)) == 1.25
    low, high = (ec.bare_module_cost("vessel", 20.0, pressure_barg=p) for p in (0.0, 20.0))
    assert float(high.bare_module) > 1.5 * float(low.bare_module)
    with pytest.raises(ValueError, match="diameter"):
        ec.pressure_factor("vessel", 20.0)
    # Beyond the strength of the steel, no wall is thick enough.
    assert not bool(ec.bare_module_cost("vessel", 10.0, pressure_barg=850.0).in_range)
    assert jnp.isnan(ec.bare_module_cost("vessel", 10.0, pressure_barg=1500.0).bare_module)


def test_tray_quantity_factor() -> None:
    assert float(ec.tray_quantity_factor(1)) == pytest.approx(3.0, abs=1e-3)
    assert float(ec.tray_quantity_factor(20)) == pytest.approx(1.0, abs=1e-3)
    assert float(ec.tray_quantity_factor(60)) == pytest.approx(1.0, abs=1e-3)


@pytest.mark.parametrize(
    ("kind", "material", "known"),
    [
        ("heat_exchanger", "ss", "'CS', 'Ni', 'SS', 'Ti'"),
        ("heat_exchanger", "unobtainium", "'CS', 'Ni', 'SS', 'Ti'"),
        ("fired_heater", "Ti", "'CS', 'SS'"),
    ],
)
def test_unknown_material_raises_and_lists_the_known_ones(
    kind: str, material: str, known: str
) -> None:
    with pytest.raises(KeyError, match=known):
        ec.bare_module_cost(kind, 1000.0, material=material)


def test_sizes_outside_the_correlation() -> None:
    assert not bool(ec.bare_module_cost("compressor", 5e4).in_range)
    assert not bool(ec.bare_module_cost("pump", 10.0, pressure_barg=500.0).in_range)
    assert jnp.isnan(ec.bare_module_cost("pump", -10.0).bare_module)
    assert jnp.isnan(ec.purchased_cost("heat_exchanger", 0.0))


def test_interest_formulas_at_and_near_zero() -> None:
    assert float(ec.capital_recovery_factor(0.0, 10.0)) == pytest.approx(0.1)
    assert float(ec.discounted_payback(1000.0, 250.0, discount_rate=0.0)) == pytest.approx(4.0)
    for function in (
        lambda i: ec.capital_recovery_factor(i, 10.0),
        lambda i: ec.discounted_payback(1000.0, 250.0, discount_rate=i),
    ):
        below, above = float(function(0.9e-7)), float(function(1.1e-7))
        assert below == pytest.approx(above, rel=1e-6)
        slopes = [float(jax.grad(function)(i)) for i in (0.0, 1e-5)]
        assert slopes[0] == pytest.approx(slopes[1], rel=1e-3)
    assert jnp.isnan(ec.discounted_payback(1000.0, 90.0, discount_rate=0.1))


def test_impossible_sizes_are_nan_with_nan_derivatives() -> None:
    for function, bad in (
        (lambda dt: ec.lmtd(dt, 40.0), -60.0),
        (lambda dt: ec.heat_exchanger_area(1e6, 500.0, dt, -40.0), -60.0),
        (lambda rho: ec.column_diameter(10.0, rho, 700.0, molar_mass=50.0), 800.0),
        (lambda flooding: ec.column_diameter(10, 5, 700, molar_mass=50, flooding=flooding), 80.0),
        (lambda u: ec.heat_exchanger_area(1e6, u, 40.0, 20.0), -500.0),
        (lambda fill: ec.vessel_volume(0.01, fill=fill), 1.5),
        (lambda years: ec.capital_recovery_factor(0.1, years), -5.0),
        (lambda size: ec.purchased_cost("pump", size), -1.0),
        (lambda cash: ec.discounted_payback(1000.0, cash), 90.0),
    ):
        value, slope = jax.value_and_grad(function)(bad)
        assert jnp.isnan(value) and jnp.isnan(slope)
    assert float(ec.lmtd(0.0, 40.0)) == 0.0


def test_an_interest_rate_in_percent_is_refused() -> None:
    for call in (
        lambda: ec.capital_recovery_factor(10.0, 20.0),
        lambda: ec.annualized_capital(1e6, interest_rate=10.0),
        lambda: ec.total_annual_cost(1e6, 2e5, interest_rate=10.0),
    ):
        with pytest.raises(ValueError, match=r"0\.1 for 10%"):
            call()
