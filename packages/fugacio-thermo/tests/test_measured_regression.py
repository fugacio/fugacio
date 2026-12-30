import json
import math
import warnings

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from fugacio.thermo import (
    bubble_pressure_gamma,
    excess_enthalpy,
    fit_nrtl_binary,
    fit_uniquac_binary,
    vapor_pressures_for,
)
from fugacio.thermo.activity.models import NRTL
from fugacio.thermo.components import component_arrays
from fugacio.thermo.experimental import load_corpus, tabulated_observations
from fugacio.thermo.measured_regression import (
    FitWeights,
    MeasuredFit,
    ValidationLimits,
    fit_measured_nrtl,
    validate_fit,
)
from fugacio.thermo.qualification import (
    qualify_ethanol_water,
    qualify_ethanol_water_interpolation,
)


@pytest.fixture(scope="module")
def qualified():
    return qualify_ethanol_water()


def test_independent_publication_holdout_and_parameter_covariance(qualified):
    fit, report = qualified
    assert fit.diagnostics.converged
    assert fit.diagnostics.jacobian_rank == 4
    assert fit.diagnostics.covariance is not None
    assert fit.diagnostics.standard_errors is not None
    # The fit covers 28 K and misses the pressure limit, and only that one, when it's
    # extrapolated by up to 89 K. The curated parameters pass the same test.
    assert report["limits"]["pressure_relative_rmse"] == 0.05
    assert report["limits"]["vapor_fraction_rmse"] == 0.05
    assert not report["accepted"]
    assert report["metrics"]["pressure_relative_rmse"] == pytest.approx(0.051, abs=0.0005)
    assert report["metrics"]["vapor_fraction_rmse"] < 0.05
    assert report["curated_nrtl"]["accepted"]
    assert report["curated_nrtl"]["metrics"]["pressure_relative_rmse"] < 0.025
    assert report["counts"]["pressure_relative_rmse"] == 72
    assert set(fit.training_ids).isdisjoint(report["holdout_ids"])
    assert fit.sources[0][0] == "10.1016/j.fluid.2011.06.009"


def test_interpolation_holdout_lies_inside_the_fitted_range():
    fit, report = qualify_ethanol_water_interpolation()
    low, high = fit.temperature_range
    assert low < report["temperature_range_k"][0] < report["temperature_range_k"][1] < high
    assert set(fit.training_ids).isdisjoint(report["holdout_ids"])
    assert report["accepted"]
    assert report["metrics"]["pressure_relative_rmse"] < 0.02


def test_fit_round_trip_and_component_orientation(tmp_path, qualified):
    fit, _ = qualified
    path = tmp_path / "fit.json"
    fit.save(path)
    loaded = MeasuredFit.load(path)
    assert loaded == fit
    x = jnp.array([0.3, 0.7])
    expected = fit.model().ln_gamma(x, 330.0)
    reverse = fit.model(fit.components[::-1]).ln_gamma(x[::-1], 330.0)
    assert reverse[::-1] == pytest.approx(expected)
    assert json.loads(path.read_text())["evidence"] == "measured_fit"


def test_validation_cannot_reuse_training_rows(qualified):
    fit, _ = qualified
    train = tuple(o for o in load_corpus() if o.id in fit.training_ids)
    with pytest.raises(ValueError, match="leakage"):
        validate_fit(fit, train)


def test_multi_property_fit_uses_gibbs_helmholtz_consistently():
    observations = tuple(o for o in load_corpus() if set(o.components) == {"methanol", "nmp"})
    fit = fit_measured_nrtl(observations)
    assert {o.kind for o in observations} == {"vle", "excess_enthalpy"}
    assert fit.diagnostics.jacobian_rank == 4
    assert fit.diagnostics.converged
    assert fit.diagnostics.weighted_rmse < 5


def test_single_temperature_cannot_identify_four_vle_parameters():
    observations = tuple(
        o
        for o in load_corpus()
        if set(o.components) == {"benzene", "toluene"} and o.temperature == 333.15
    )
    fit = fit_measured_nrtl(observations)
    assert not fit.diagnostics.converged
    assert fit.diagnostics.reason == "unidentifiable_parameters"
    assert fit.diagnostics.covariance is None


def test_cloud_points_and_invalid_weights_fail_explicitly():
    cloud = tuple(o for o in load_corpus() if o.kind == "cloud_point")[:1]
    with pytest.raises(ValueError, match="cloud points"):
        fit_measured_nrtl(cloud)
    with pytest.raises(ValueError):
        FitWeights(pressure_relative=0)
    with pytest.raises(ValueError):
        ValidationLimits(vapor_fraction_rmse=float("nan"))


PAIR = ("ethanol", "water")
X1 = np.array([0.05, 0.1, 0.2, 0.35, 0.5, 0.65, 0.8, 0.9])
TRUE = NRTL(
    a=jnp.array([[0.0, 0.4], [-0.6, 0.0]]),
    b=jnp.array([[0.0, 500.0], [480.0, 0.0]]),
    alpha=jnp.array([[0.0, 0.3], [0.3, 0.0]]),
    e=jnp.zeros((2, 2)),
)


def bubble_points(model, t):
    """Pressures (Pa) and vapor mole fractions of ethanol over the liquids ``X1``."""
    c = component_arrays(list(PAIR))
    curves = vapor_pressures_for(PAIR)
    solved = jax.vmap(
        lambda x: bubble_pressure_gamma(
            model, t, jnp.array([x, 1.0 - x]), c["tc"], c["pc"], c["omega"], vapor_pressure=curves
        )
    )(jnp.asarray(X1))
    return np.asarray(solved.value), np.asarray(solved.composition[:, 0])


def test_your_own_table_recovers_its_model_within_the_standard_errors():
    rng = np.random.default_rng(3)
    observations = ()
    for t in (320.0, 340.0, 360.0):
        p, y = bubble_points(TRUE, t)
        observations += tabulated_observations(
            PAIR,
            t,
            X1,
            pressure=p * (1.0 + 0.002 * rng.standard_normal(X1.size)),
            y=y + 0.002 * rng.standard_normal(X1.size),
            pressure_uncertainty=0.002 * p,
            y_uncertainty=0.002,
            source="lab notebook 7",
        )
    fit = fit_measured_nrtl(observations)
    assert fit.diagnostics.converged
    assert fit.diagnostics.weighted_rmse == pytest.approx(1.0, abs=0.25)
    assert fit.sources[0][0] == "lab notebook 7"
    true = {"a12": 0.4, "a21": -0.6, "b12": 500.0, "b21": 480.0}
    for name, (value, error) in fit.coefficients().items():
        assert abs(value - true[name]) < 3.0 * error


def test_heats_of_mixing_from_a_table_join_the_fit():
    p, _ = bubble_points(TRUE, 340.0)
    heats = jax.vmap(lambda x: excess_enthalpy(TRUE, jnp.array([x, 1.0 - x]), 340.0))(
        jnp.asarray(X1)
    )
    fit = fit_measured_nrtl(
        tabulated_observations(PAIR, 340.0, X1, pressure=p)
        + tabulated_observations(PAIR, 340.0, X1, excess_enthalpy=heats, enthalpy_uncertainty=5.0)
    )
    # One temperature is enough with them, because they measure the slope of tau.
    assert fit.diagnostics.converged
    assert fit.coefficients()["b12"][0] == pytest.approx(500.0, rel=1e-3)


def test_one_temperature_determines_two_coefficients():
    model = NRTL(a=jnp.zeros((2, 2)), b=TRUE.b, alpha=TRUE.alpha, e=TRUE.e)
    observations = tabulated_observations(PAIR, 350.0, X1, pressure=bubble_points(model, 350.0)[0])
    assert fit_measured_nrtl(observations).diagnostics.reason == "unidentifiable_parameters"
    fit = fit_measured_nrtl(observations, constant_term=False)
    assert fit.diagnostics.converged and fit.diagnostics.degrees_of_freedom == X1.size - 2
    assert fit.coefficients()["a12"] == (0.0, 0.0)
    assert fit.coefficients()["b12"][0] == pytest.approx(500.0, rel=1e-4)
    assert fit.model().b[1, 0] == pytest.approx(480.0, rel=1e-4)


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"pressure": None}, "either pressure or excess_enthalpy"),
        ({"pressure": [1e5, 1e5]}, "every column needs one value per row, but x has 8"),
        ({"x": [*X1[:-1], 1.2]}, "x in row 8 must be from 0 to 1, not 1.2"),
        ({"temperature": -5.0}, "temperature in row 1 must be above 0 K"),
        ({"pressure": math.nan}, "pressure in row 1 must be above 0 Pa"),
        ({"components": ("water", "water")}, "two different components"),
    ],
)
def test_a_table_that_makes_no_sense_is_refused(change, message):
    given = {"components": PAIR, "temperature": 350.0, "x": X1, "pressure": 1e5, **change}
    with pytest.raises(ValueError, match=message):
        tabulated_observations(**given)


def test_binary_fits_use_measured_vapor_pressures_and_warn_of_estimates():
    p, _ = bubble_points(TRUE, 350.0)
    t, x = jnp.full(X1.size, 350.0), jnp.stack([X1, 1.0 - X1], axis=1)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        nrtl, cost = fit_nrtl_binary(PAIR, t, x, p)
        _, other = fit_uniquac_binary(PAIR, t, x, p)
    # At one temperature, b/T stands in for a + b/T.
    assert nrtl.b[0, 1] == pytest.approx(500.0 + 0.4 * 350.0, rel=1e-4)
    assert float(cost) < 1e-12 and float(other) < 1e-2
    with pytest.warns(UserWarning, match=r"water is extrapolated to 265 K"):
        fit_nrtl_binary(PAIR, jnp.full(X1.size, 265.0), x, p / 60.0)
    with pytest.warns(UserWarning, match=r"1,4-butanediol is an estimate"):
        fit_nrtl_binary(("water", "1,4-butanediol"), t, x, p / 10.0)
    with pytest.raises(ValueError, match="two component names"):
        fit_nrtl_binary(("water",), t, x, p)
