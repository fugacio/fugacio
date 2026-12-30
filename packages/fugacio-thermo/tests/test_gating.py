"""Derivatives of failed and rejected results, in both differentiation modes."""

import jax
import jax.numpy as jnp
import pytest

from fugacio.thermo import (
    component_arrays,
    cubic_package,
    gamma_phi_package,
    get,
    ideal_gas_coeffs,
    nrtl_from_database,
    saturation_pressures,
)
from fugacio.thermo.acceptance import flash_pt_checked
from fugacio.thermo.diagnostics import SolveStatus, nan_unless_converged, residual_report
from fugacio.thermo.eos import PR
from fugacio.thermo.implicit import gate_derivative, newton_system_with_info
from fugacio.thermo.vapor_pressure import vapor_pressures_for

X = jnp.array([0.5, 0.5])


def _arrays(names):
    a = component_arrays(list(names))
    return a["tc"], a["pc"], a["omega"], ideal_gas_coeffs([get(c) for c in names])


def _both_modes(f, x):
    return float(jax.jacfwd(f)(x)), float(jax.grad(f)(x))


def assert_nan(f, x):
    forward, reverse = _both_modes(f, x)
    assert jnp.isnan(forward) and jnp.isnan(reverse)
    batched = jax.vmap(jax.grad(f))(jnp.array([x, x]))
    assert bool(jnp.all(jnp.isnan(batched)))


def test_gate_poisons_the_parameters_behind_a_constant_branch():
    # Reverse mode used to return zero here: the branch upstream swallowed the NaN.
    def f(p):
        return gate_derivative(jnp.where(p > 0, 0.0, p), jnp.array(False), p)

    assert_nan(f, 1.0)


def test_gate_is_the_identity_for_a_valid_result():
    assert _both_modes(lambda x: gate_derivative(x**3, jnp.array(True), x), 2.0) == (12.0, 12.0)
    second = jax.grad(jax.grad(lambda x: gate_derivative(x**3, jnp.array(True), x)))
    assert float(second(2.0)) == 12.0


@pytest.mark.parametrize("failed_first", [True, False])
def test_a_discarded_failure_contributes_a_zero_gradient(failed_first):
    def f(p):
        failed = gate_derivative(p**2, jnp.array(False), p)
        report = residual_report(jnp.array([1.0]))
        failed = nan_unless_converged(failed, report)
        return jnp.where(failed_first, 3.0 * p, 5.0 * p) + jnp.where(True, 0.0, failed)

    expected = 3.0 if failed_first else 5.0
    assert _both_modes(f, 2.0) == (expected, expected)


def test_a_failed_solve_poisons_a_parameter_that_its_residual_ignores():
    def f(a):
        solved = newton_system_with_info(
            lambda x, th: x**2 + 1.0 + jnp.where(th > 0, 0.0, th), a, jnp.array([1.0])
        )
        return solved.value[0]

    assert_nan(f, 2.0)


def test_rejected_single_phase_flash_has_nan_derivatives():
    # The liquid is unstable and splits into two, so its vapor fraction of zero
    # isn't an answer, and neither is its slope of zero.
    pkg = cubic_package(*_arrays(("water", "n-hexane")))
    assert not bool(flash_pt_checked(pkg, 300.0, 1e5, X).report.accepted)
    assert_nan(lambda p: flash_pt_checked(pkg, 300.0, p, X).value.beta, 1e5)


@pytest.mark.parametrize("form", ["value", "report"])
def test_out_of_domain_flash_has_nan_derivatives(form):
    names = ("ethanol", "water")
    pkg = gamma_phi_package(
        nrtl_from_database(list(names)), *_arrays(names), vapor_pressure=vapor_pressures_for(names)
    )

    def beta(t):
        if form == "value":
            return pkg.flash_pt(t, 1e5, X).beta
        return pkg.flash_pt_with_info(t, 1e5, X).value.beta

    solved = pkg.flash_pt_with_info(700.0, 1e5, X)
    assert int(solved.report.status) == SolveStatus.OUT_OF_DOMAIN
    assert_nan(beta, 700.0)


def test_a_failed_energy_flash_has_nan_derivatives():
    pkg = cubic_package(*_arrays(("propane", "n-butane")))
    for option in ("flash_ph", "flash_ps"):

        def beta(target, option=option):
            return getattr(pkg, option)(1e5, target, X).beta

        assert_nan(beta, 1e9)


def test_absent_vapor_pressure_has_nan_derivatives():
    tc, pc, omega, _ = _arrays(("methane", "n-butane"))

    def one(t, i):
        return saturation_pressures(PR, t, tc, pc, omega)[i]

    assert_nan(lambda t: one(t, 0), 300.0)
    slopes = _both_modes(lambda t: one(t, 1), 300.0)
    assert slopes[0] == pytest.approx(slopes[1])
    assert slopes[0] > 0.0
