"""Differentiable parameter estimation for activity-coefficient models.

Because every equilibrium output is differentiable with respect to the
activity-model parameters (see `fugacio.thermo.gammaphi`,
`fugacio.thermo.lle`), fitting a model to data is *plain* gradient-based
optimization: no finite-difference parameter sweeps, no black-box derivatives.
This module supplies:

* a self-contained optimizer, `levenberg_marquardt`, for nonlinear least squares
  (exact Gauss-Newton Hessian, adaptive damping) over an arbitrary parameter *pytree*;
* residual builders that turn experimental data into a residual vector:
  `bubble_pressure_residuals` (isothermal/isobaric P-x-y VLE),
  `activity_residuals` (measured ``ln gamma``), and
  `lle_residuals` (mutual-solubility / tie-line data); and
* convenience fitters (`fit_nrtl_binary`, `fit_uniquac_binary`) that
  wire a model factory to the optimizer and return a ready model object.

A "model factory" is any ``theta -> ActivityModel`` mapping; the optimizer fits
``theta`` (the differentiable leaves you choose to expose), so you control which
parameters are free and which are fixed.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from typing import Any

import jax
import jax.numpy as jnp
from jax import Array

from fugacio.thermo._iteration import ravel_floats
from fugacio.thermo.activity.models import NRTL, UNIQUAC, ActivityModel
from fugacio.thermo.components import Component, component_arrays, resolve
from fugacio.thermo.data import uniquac_rq
from fugacio.thermo.diagnostics import FugacioWarning, warn_caller
from fugacio.thermo.gammaphi import bubble_pressure_gamma
from fugacio.thermo.groupcontrib.dortmund import modified_unifac_activity
from fugacio.thermo.groupcontrib.unifac import unifac_activity
from fugacio.thermo.vapor_pressure import (
    VaporPressure,
    given_or_estimated,
    vapor_pressures_for,
    warn_of_estimates,
)

ArrayLike = Array | float
ResidualFn = Callable[[Any], Array]
ModelFactory = Callable[[Any], ActivityModel]


#: Pairs of interaction coefficients (K) to try after the caller's own. A cost with a
#: second minimum usually has it where one coefficient is large and the other negative.
_OTHER_STARTS = ((-500.0, 2000.0), (2000.0, -500.0))


def levenberg_marquardt(
    residual: ResidualFn,
    theta0: Any,
    *,
    max_iter: int = 100,
    lambda0: float = 1e-2,
    factor: float = 5.0,
    tol: float = 1e-12,
    others: Sequence[Any] = (),
) -> tuple[Any, Array]:
    """Minimize ``0.5 * sum(residual(theta)**2)`` by Levenberg-Marquardt.

    A trust-region blend of Gauss-Newton and gradient descent: each step solves
    ``(J^T J + lambda diag(J^T J)) delta = -J^T r`` with the exact Jacobian ``J``
    (via `jax.jacobian`), shrinking ``lambda`` after an accepted step and
    growing it after a rejected one. Operates on any parameter pytree ``theta0``.

    Args:
        residual: Function from the parameters to a vector of residuals.
        theta0: First estimate: any pytree of arrays.
        max_iter: Largest number of iterations.
        lambda0: First damping factor.
        factor: Factor by which the damping grows or shrinks.
        tol: Decrease of the cost that ends the fit.
        others: Other first estimates. A fit can have several minima, so each estimate
            that gives finite residuals is improved too, and the lowest cost wins.

    Returns:
        ``(theta, cost)``: the fitted parameter pytree and the final
        half-sum-of-squares cost. A `FugacioWarning` says so if ``max_iter`` ran
        out while the cost was still falling.

    Raises:
        ValueError: If the residuals or their Jacobian aren't finite at the start or
            at an accepted step, so no search direction exists.
    """
    flat0, unravel = ravel_floats(theta0)

    # Compile the residual and its Jacobian *once*: both are called repeatedly on
    # identically-shaped inputs, so jitting here turns ``max_iter`` recompilations
    # of a (potentially expensive, implicit-diff) graph into a single compile.
    r_of_vec = jax.jit(lambda v: residual(unravel(v)))
    jac_of_vec = jax.jit(jax.jacobian(lambda v: residual(unravel(v))))

    def cost_of(v: Array) -> float:
        r = r_of_vec(v)
        return 0.5 * float(jnp.sum(r * r))

    def descend(v: Array, cost: float) -> tuple[Array, float, bool]:
        lam = lambda0
        for _ in range(max_iter):
            r = r_of_vec(v)
            jac = jac_of_vec(v)
            if not bool(jnp.all(jnp.isfinite(jac))):
                raise ValueError(
                    f"the residual Jacobian isn't finite at the parameters {unravel(v)}"
                )
            g = jac.T @ r
            h = jac.T @ jac
            diag = jnp.diag(jnp.clip(jnp.diag(h), 1e-12, None))
            step = jnp.linalg.solve(h + lam * diag, -g)
            v_new = v + step
            cost_new = cost_of(v_new)
            if cost_new < cost:
                improvement = cost - cost_new
                v, cost = v_new, cost_new
                lam = lam / factor
                if improvement < tol:
                    return v, cost, True
            else:
                lam = lam * factor
                if lam > 1e12:
                    return v, cost, True
        return v, cost, max_iter == 0

    cost = cost_of(flat0)
    if not math.isfinite(cost):
        bad = jnp.flatnonzero(~jnp.isfinite(r_of_vec(flat0))).tolist()
        raise ValueError(
            f"the residuals aren't finite at the starting parameters (entries {bad}); check those "
            "data points, or start from other parameters"
        )
    best, least, finished = descend(flat0, cost)
    for other in others:
        # An estimate that isn't the caller's may leave the model's domain.
        start = ravel_floats(other)[0]
        cost = cost_of(start)
        if least <= tol or not math.isfinite(cost):
            continue
        try:
            v, cost, done = descend(start, cost)
        except ValueError:
            continue
        if cost < least * (1.0 - 1e-6) - tol:
            best, least, finished = v, cost, done
    if not finished:
        warn_caller(
            FugacioWarning(
                f"the fit stopped after {max_iter} iterations with the cost still falling"
            )
        )
    return unravel(best), jnp.asarray(least)


def bubble_pressure_residuals(
    make_model: ModelFactory,
    t: Array,
    x: Array,
    p_exp: Array,
    tc: Array,
    pc: Array,
    omega: Array,
    *,
    y_exp: Array | None = None,
    p_scale: ArrayLike | None = None,
    y_weight: float = 1.0,
    vapor_pressure: VaporPressure | None = None,
    **opts: Any,
) -> ResidualFn:
    """Residuals of predicted vs. measured bubble pressure (and optionally vapor).

    Args:
        make_model: ``theta -> ActivityModel`` factory.
        t: Temperatures (K), shape ``(m,)``.
        x: Liquid compositions, shape ``(m, n)``.
        p_exp: Measured bubble pressures (Pa), shape ``(m,)``.
        tc: Component critical temperatures (K).
        pc: Component critical pressures (Pa).
        omega: Component acentric factors.
        y_exp: Optional measured vapor compositions, shape ``(m, n)``.
        p_scale: Pressure normalizer (defaults to ``mean(p_exp)``).
        y_weight: Relative weight on the vapor-composition residuals.
        vapor_pressure: Vapor pressures of the components. An error in them ends up in the
            fitted parameters. ``None`` estimates them from the critical constants, with a
            warning.
        **opts: Options of `bubble_pressure_gamma`.

    Returns:
        ``residual(theta) -> 1-D array`` for use with `levenberg_marquardt`.
    """
    t = jnp.asarray(t)
    x = jnp.asarray(x)
    p_exp = jnp.asarray(p_exp)
    curves = given_or_estimated(vapor_pressure, tc, pc, omega)
    scale = jnp.mean(p_exp) if p_scale is None else jnp.asarray(p_scale)

    def residual(theta: Any) -> Array:
        model = make_model(theta)

        def one(t_i: Array, x_i: Array) -> tuple[Array, Array]:
            return bubble_pressure_gamma(
                model, t_i, x_i, tc, pc, omega, vapor_pressure=curves, **opts
            )

        p_pred, y_pred = jax.vmap(one)(t, x)
        parts = [(p_pred - p_exp) / scale]
        if y_exp is not None:
            parts.append(y_weight * (y_pred - jnp.asarray(y_exp)).reshape(-1))
        return jnp.concatenate(parts)

    return residual


def activity_residuals(
    make_model: ModelFactory, t: Array, x: Array, ln_gamma_exp: Array
) -> ResidualFn:
    """Residuals of predicted vs. measured log activity coefficients.

    ``t`` is shape ``(m,)``, ``x`` and ``ln_gamma_exp`` are shape ``(m, n)``.

    Args:
        make_model: Function that builds an activity model from the fitted parameters.
        t: Temperatures (K), shape ``(m,)``.
        x: Liquid mole fractions, shape ``(m, n)``.
        ln_gamma_exp: Measured log activity coefficients, shape ``(m, n)``.

    Returns:
        Function from the parameters to the residuals, in ``ln gamma``.
    """
    t = jnp.asarray(t)
    x = jnp.asarray(x)
    ln_gamma_exp = jnp.asarray(ln_gamma_exp)

    def residual(theta: Any) -> Array:
        model = make_model(theta)
        pred = jax.vmap(lambda t_i, x_i: model.ln_gamma(x_i, t_i))(t, x)
        return (pred - ln_gamma_exp).reshape(-1)

    return residual


def lle_residuals(
    make_model: ModelFactory, t: Array, x_i_exp: Array, x_ii_exp: Array
) -> ResidualFn:
    """Isoactivity residuals at measured liquid-liquid tie-line ends.

    A consistent model makes each experimental conjugate pair iso-active:
    ``x_i^I gamma_i^I = x_i^II gamma_i^II``. ``t`` is ``(m,)``; the compositions
    are ``(m, n)``.

    Args:
        make_model: Function that builds an activity model from the fitted parameters.
        t: Temperatures (K), shape ``(m,)``.
        x_i_exp: Measured mole fractions in the first liquid, shape ``(m, n)``.
        x_ii_exp: Measured mole fractions in the second liquid, shape ``(m, n)``.

    Returns:
        Function from the parameters to the residuals, in activity.
    """
    t = jnp.asarray(t)
    x_i_exp = jnp.asarray(x_i_exp)
    x_ii_exp = jnp.asarray(x_ii_exp)

    def residual(theta: Any) -> Array:
        model = make_model(theta)

        def one(t_i: Array, xi: Array, xii: Array) -> Array:
            a_i = xi * jnp.exp(model.ln_gamma(xi, t_i))
            a_ii = xii * jnp.exp(model.ln_gamma(xii, t_i))
            return jnp.log(a_i) - jnp.log(a_ii)

        return jax.vmap(one)(t, x_i_exp, x_ii_exp).reshape(-1)

    return residual


def _pure_components(
    components: Sequence[str] | Sequence[Component], t: Array, vapor_pressure: VaporPressure | None
) -> tuple[tuple[Array, Array, Array], VaporPressure]:
    """Critical constants and vapor pressures of a fitted pair, with a warning about estimates."""
    records = resolve(components)
    if len(records) != 2:
        raise ValueError(f"a binary fit needs two component names, not {len(records)}")
    constants = component_arrays(records)
    if vapor_pressure is None:
        vapor_pressure = vapor_pressures_for(records)
        warn_of_estimates([c.name for c in records], vapor_pressure, t)
    return (constants["tc"], constants["pc"], constants["omega"]), vapor_pressure


def fit_nrtl_binary(
    components: Sequence[str] | Sequence[Component],
    t: Array,
    x: Array,
    p_exp: Array,
    *,
    alpha: float = 0.3,
    y_exp: Array | None = None,
    vapor_pressure: VaporPressure | None = None,
    b0: tuple[float, float] = (0.0, 0.0),
    max_iter: int = 80,
    **opts: Any,
) -> tuple[NRTL, Array]:
    """Fit binary NRTL ``b`` parameters (fixed ``alpha``) to bubble-point data.

    The free parameters are the two ``1/T`` interaction coefficients
    ``b12``, ``b21`` (Kelvin); ``a = 0`` and the non-randomness ``alpha`` are held
    fixed. For standard errors, or coefficients ``a`` as well, use
    `fugacio.thermo.measured_regression.fit_measured_nrtl`.

    Args:
        components: The two component names, or `Component` records.
        t: Temperatures (K), shape ``(m,)``.
        x: Liquid mole fractions, shape ``(m, 2)``.
        p_exp: Measured bubble pressures (Pa), shape ``(m,)``.
        alpha: Fixed nonrandomness factor.
        y_exp: Measured vapor mole fractions, shape ``(m, 2)``, if any.
        vapor_pressure: Vapor pressures of the pure components. ``None`` takes the measured
            curves of `vapor_pressures_for`, and warns if it has to estimate or extrapolate one.
        b0: First estimates (K) of ``b12`` and ``b21``.
        max_iter: Largest number of iterations.
        **opts: Options of `bubble_pressure_residuals`.

    Returns:
        ``(model, cost)``.

    Raises:
        ValueError: If there aren't two components, or the residuals aren't finite at the start.
    """
    constants, curves = _pure_components(components, jnp.asarray(t), vapor_pressure)
    alpha_m = jnp.array([[0.0, alpha], [alpha, 0.0]])

    def make_model(theta: Array) -> NRTL:
        b = jnp.array([[0.0, theta[0]], [theta[1], 0.0]])
        zeros = jnp.zeros((2, 2))
        return NRTL(a=zeros, b=b, alpha=alpha_m, e=zeros)

    residual = bubble_pressure_residuals(
        make_model, t, x, p_exp, *constants, y_exp=y_exp, vapor_pressure=curves, **opts
    )
    others = [jnp.asarray(start) for start in _OTHER_STARTS]
    theta, cost = levenberg_marquardt(residual, jnp.asarray(b0), max_iter=max_iter, others=others)
    return make_model(theta), cost


def unifac_ln_gamma_grid(
    components: list[str],
    t: ArrayLike,
    *,
    points: int = 11,
    dortmund: bool = False,
    x_min: float = 0.02,
) -> tuple[Array, Array, Array]:
    """Sample (modified) UNIFAC ``ln gamma`` on a binary composition/temperature grid.

    This turns a *predictive* group-contribution model into pseudo-data for fitting
    a *correlative* NRTL/UNIQUAC model, the standard way to obtain binary
    interaction parameters for a pair that has no measured VLE.

    Args:
        components: Exactly two component names with UNIFAC group assignments.
        t: Temperature(s) (K); a scalar or 1-D array. The grid is the outer product
            of the temperatures with the composition samples.
        points: Number of liquid compositions sampled in ``(x_min, 1 - x_min)``.
        dortmund: Use modified UNIFAC (Dortmund) instead of classic UNIFAC.
        x_min: Smallest mole fraction sampled (kept away from the pure limits).

    Returns:
        ``(t_grid, x_grid, ln_gamma_grid)`` with shapes ``(m,)``, ``(m, 2)``,
        ``(m, 2)`` where ``m = points * n_temperatures``.

    Raises:
        ValueError: if ``components`` isn't a binary pair.
    """
    if len(components) != 2:
        raise ValueError("UNIFAC->binary-parameter prediction expects exactly 2 components")
    temps = jnp.atleast_1d(jnp.asarray(t, dtype=float))
    x1 = jnp.linspace(x_min, 1.0 - x_min, points)
    activity = modified_unifac_activity if dortmund else unifac_activity
    t_list: list[Array] = []
    x_list: list[Array] = []
    g_list: list[Array] = []
    for t_i in temps:
        for x1_i in x1:
            x_vec = jnp.array([x1_i, 1.0 - x1_i])
            t_list.append(t_i)
            x_list.append(x_vec)
            g_list.append(activity(components, x_vec, t_i))
    return jnp.stack(t_list), jnp.stack(x_list), jnp.stack(g_list)


def predict_nrtl_from_unifac(
    components: list[str],
    t: ArrayLike,
    *,
    alpha: float = 0.3,
    dortmund: bool = False,
    points: int = 11,
    x_min: float = 0.02,
    b0: tuple[float, float] = (0.0, 0.0),
    max_iter: int = 120,
) -> tuple[NRTL, Array]:
    """Predict binary NRTL ``b`` parameters by fitting to UNIFAC activity coefficients.

    UNIFAC supplies ``ln gamma`` over a composition (and temperature) grid; the two
    NRTL ``1/T`` coefficients ``b12``, ``b21`` (with ``a = 0`` and fixed ``alpha``)
    are fitted to it by `levenberg_marquardt`. Use it to bootstrap a
    correlative model for a pair without measured data.

    Args:
        components: The two component names.
        t: Temperature or temperatures (K) of the grid.
        alpha: Fixed nonrandomness factor.
        dortmund: Whether to use modified UNIFAC (Dortmund).
        points: Number of compositions on the grid.
        x_min: Distance of the grid from the pure components, as a mole fraction.
        b0: First estimates (K) of ``b12`` and ``b21``.
        max_iter: Largest number of iterations.

    Returns:
        ``(fitted NRTL, final cost)``.
    """
    t_grid, x_grid, ln_gamma = unifac_ln_gamma_grid(
        components, t, points=points, dortmund=dortmund, x_min=x_min
    )
    alpha_m = jnp.array([[0.0, alpha], [alpha, 0.0]])

    def make_model(theta: Array) -> NRTL:
        b = jnp.array([[0.0, theta[0]], [theta[1], 0.0]])
        zeros = jnp.zeros((2, 2))
        return NRTL(a=zeros, b=b, alpha=alpha_m, e=zeros)

    residual = activity_residuals(make_model, t_grid, x_grid, ln_gamma)
    others = [jnp.asarray(start) for start in _OTHER_STARTS]
    theta, cost = levenberg_marquardt(residual, jnp.asarray(b0), max_iter=max_iter, others=others)
    return make_model(theta), cost


def predict_uniquac_from_unifac(
    components: list[str],
    t: ArrayLike,
    *,
    r: Array | None = None,
    q: Array | None = None,
    dortmund: bool = False,
    points: int = 11,
    x_min: float = 0.02,
    b0: tuple[float, float] = (0.0, 0.0),
    max_iter: int = 120,
) -> tuple[UNIQUAC, Array]:
    """Predict binary UNIQUAC ``b`` parameters by fitting to UNIFAC activity coefficients.

    Like `predict_nrtl_from_unifac`, but for UNIQUAC. The surface/volume
    parameters ``r``, ``q`` default to the curated values
    (`fugacio.thermo.data.uniquac_rq`); the free parameters are the ``1/T``
    coefficients of ``tau = exp(b/T)``.

    Args:
        components: The two component names.
        t: Temperature or temperatures (K) of the grid.
        r: UNIQUAC volume parameters, shape ``(2,)``.
        q: UNIQUAC surface-area parameters, shape ``(2,)``.
        dortmund: Whether to use modified UNIFAC (Dortmund).
        points: Number of compositions on the grid.
        x_min: Distance of the grid from the pure components, as a mole fraction.
        b0: First estimates (K) of ``b12`` and ``b21``.
        max_iter: Largest number of iterations.

    Returns:
        ``(fitted UNIQUAC, final cost)``.
    """
    if r is None or q is None:
        r, q = uniquac_rq(components)
    r = jnp.asarray(r)
    q = jnp.asarray(q)
    t_grid, x_grid, ln_gamma = unifac_ln_gamma_grid(
        components, t, points=points, dortmund=dortmund, x_min=x_min
    )

    def make_model(theta: Array) -> UNIQUAC:
        b = jnp.array([[0.0, theta[0]], [theta[1], 0.0]])
        return UNIQUAC(r=r, q=q, a=jnp.zeros((2, 2)), b=b)

    residual = activity_residuals(make_model, t_grid, x_grid, ln_gamma)
    others = [jnp.asarray(start) for start in _OTHER_STARTS]
    theta, cost = levenberg_marquardt(residual, jnp.asarray(b0), max_iter=max_iter, others=others)
    return make_model(theta), cost


def fit_uniquac_binary(
    components: Sequence[str] | Sequence[Component],
    t: Array,
    x: Array,
    p_exp: Array,
    *,
    r: Array | None = None,
    q: Array | None = None,
    y_exp: Array | None = None,
    vapor_pressure: VaporPressure | None = None,
    b0: tuple[float, float] = (0.0, 0.0),
    max_iter: int = 80,
    **opts: Any,
) -> tuple[UNIQUAC, Array]:
    """Fit binary UNIQUAC ``b`` parameters to bubble-point data.

    Free parameters are the ``1/T`` coefficients of ``ln tau = a + b/T`` with
    ``a = 0``.

    Args:
        components: The two component names, or `Component` records.
        t: Temperatures (K), shape ``(m,)``.
        x: Liquid mole fractions, shape ``(m, 2)``.
        p_exp: Measured bubble pressures (Pa), shape ``(m,)``.
        r: Volume parameters, shape ``(2,)``. The default is `uniquac_rq`.
        q: Surface-area parameters, shape ``(2,)``. The default is `uniquac_rq`.
        y_exp: Measured vapor mole fractions, shape ``(m, 2)``, if any.
        vapor_pressure: Vapor pressures of the pure components. ``None`` takes the measured
            curves of `vapor_pressures_for`, and warns if it has to estimate or extrapolate one.
        b0: First estimates (K) of ``b12`` and ``b21``.
        max_iter: Largest number of iterations.
        **opts: Options of `bubble_pressure_residuals`.

    Returns:
        ``(model, cost)``.

    Raises:
        ValueError: If there aren't two components, or the residuals aren't finite at the start.
    """
    constants, curves = _pure_components(components, jnp.asarray(t), vapor_pressure)
    if r is None or q is None:
        r, q = uniquac_rq([c.name for c in resolve(components)])
    r = jnp.asarray(r)
    q = jnp.asarray(q)

    def make_model(theta: Array) -> UNIQUAC:
        b = jnp.array([[0.0, theta[0]], [theta[1], 0.0]])
        return UNIQUAC(r=r, q=q, a=jnp.zeros((2, 2)), b=b)

    residual = bubble_pressure_residuals(
        make_model, t, x, p_exp, *constants, y_exp=y_exp, vapor_pressure=curves, **opts
    )
    others = [jnp.asarray(start) for start in _OTHER_STARTS]
    theta, cost = levenberg_marquardt(residual, jnp.asarray(b0), max_iter=max_iter, others=others)
    return make_model(theta), cost
