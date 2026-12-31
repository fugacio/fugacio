"""Binary phase diagrams, azeotropes, and residue curves for a property package.

Conceptual design and column screening lean on the binary picture: the P-x-y and
T-x-y envelopes and, above all, *where the azeotrope is* (it bounds what ordinary
distillation can reach). These helpers turn any property package (see
`fugacio.sim.package_for`) into:

* `pxy_diagram` / `txy_diagram`: the bubble (liquid) and the
  equilibrium-vapor curves on a composition grid, from one bubble sweep each;
* `azeotrope_pressure` / `azeotrope_temperature`: the azeotropic
  composition (where ``y_1 = x_1``) at fixed ``T`` or ``P``, returned with an
  ``exists`` flag and a NaN locus for a non-azeotropic system, so none is faked; and
* `residue_curve` / `residue_curve_map`: the paths of a boiling liquid.

A liquid that splits in two boils like either of its two liquids. With an
activity-coefficient package, every function here finds that split, so the liquid line
of a diagram is flat across a miscibility gap and a heterogeneous azeotrope is found
like any other. An equation-of-state package has no liquid-liquid flash; a point where
its single liquid is unstable is NaN.

All outputs are differentiable, so an azeotrope's sensitivity to a model parameter is a
single `jax.grad` away.
"""

from __future__ import annotations

from typing import Any, NamedTuple

import jax
import jax.numpy as jnp
from jax import Array

from fugacio.sim import unit_limits as limits
from fugacio.sim.dynamics.integrate import odeint
from fugacio.sim.numerics import only_if
from fugacio.sim.units import _f, _run
from fugacio.thermo import PropertyPackage
from fugacio.thermo._iteration import primal_call
from fugacio.thermo._kernel import compile_kernel
from fugacio.thermo.diagnostics import SolveStatus
from fugacio.thermo.henry import HenryReferences
from fugacio.thermo.implicit import gate_derivative, implicit_solution
from fugacio.thermo.lle import flash_lle_with_info
from fugacio.thermo.package import GammaPhiPackage
from fugacio.thermo.stability import liquid_stability

ArrayLike = Array | float

#: Tangent-plane distance below which an equation-of-state liquid counts as unstable. The
#: bubble point itself has a distance of zero, within the tolerance of its solve.
_UNSTABLE = -1e-6
#: Compositions in each sweep of an azeotrope search, and the number of sweeps. Each sweep
#: narrows the range by a factor of 40, to about 1e-11.
_SEARCH, _SWEEPS = 41, 7
#: Temperatures scanned for a cell that holds a bubble point.
_SCAN = 24
#: Mole fraction where the search for a dilute azeotrope starts.
_DILUTE = 1e-6


class PxyDiagram(NamedTuple):
    """Isothermal P-x-y data for a binary.

    Attributes:
        x1: Liquid mole fraction of component 1 (the grid); of both liquids together
            where the liquid splits.
        y1: Equilibrium vapor mole fraction of component 1 (the bubble vapor).
        p: Bubble pressure at each ``x1`` (Pa).
        t: The (fixed) temperature (K).
    """

    x1: Array
    y1: Array
    p: Array
    t: Array


class TxyDiagram(NamedTuple):
    """Isobaric T-x-y data for a binary.

    Attributes:
        x1: Liquid mole fraction of component 1 (the grid); of both liquids together
            where the liquid splits.
        y1: Equilibrium vapor mole fraction of component 1.
        t: Bubble temperature at each ``x1`` (K).
        p: The (fixed) pressure (Pa).
    """

    x1: Array
    y1: Array
    t: Array
    p: Array


class AzeotropeResult(NamedTuple):
    """A binary azeotrope.

    Attributes:
        exists: Whether an azeotrope was found.
        x1: Azeotropic composition (``y_1 = x_1`` there); NaN unless ``exists``.
        t: Temperature (K); NaN unless ``exists`` (for a fixed-pressure search).
        p: Pressure (Pa); NaN unless ``exists`` (for a fixed-temperature search).
        heterogeneous: Whether the liquid at the azeotrope is two liquids, with ``x1``
            their overall composition. `fugacio.sim.decanter` separates them.
    """

    exists: Array
    x1: Array
    t: Array
    p: Array
    heterogeneous: Array


# --------------------------------------------------------------------------- #
# Boiling, with a liquid that can split
# --------------------------------------------------------------------------- #
def _liquid(model: PropertyPackage, t: Array, x: Array) -> tuple[Array, Array]:
    """A stable liquid that boils like ``x`` at ``t``, and whether ``x`` splits."""
    if not isinstance(model, GammaPhiPackage):
        return x, jnp.asarray(False)
    verdict = liquid_stability(model.activity, t, x)

    def split(_: None) -> tuple[Array, Array]:
        present = x > 0.0
        guess = jnp.where(present, verdict.trial / jnp.where(present, x, 1.0), 1.0)
        solved = flash_lle_with_info(model.activity, t, x, k_guess=guess)
        # At the edge of the gap, the two liquids can be too alike to tell apart.
        one = solved.report.status == int(SolveStatus.TRIVIAL)
        liquid = only_if(solved.report.converged, solved.value.x_i, model, t, x)
        return jnp.where(one, x, liquid), ~one

    return jax.lax.cond(verdict.stable, lambda _: (x, jnp.asarray(False)), split, None)


def _checked(model: PropertyPackage, t: Array, p: Array, x: Array, y: Array) -> tuple[Array, ...]:
    """NaN where an equation of state's bubble point has an unstable liquid."""
    if isinstance(model, GammaPhiPackage):
        return t, p, y
    found = model.stability(t, p, x)
    ok = ~(found.tpd < _UNSTABLE)
    return tuple(only_if(ok, v, model, t, p, x) for v in (t, p, y))


class _Search(NamedTuple):
    """State of the bubble-temperature search: a cell, its end values, and the last point."""

    lo: Array
    hi: Array
    f_lo: Array
    f_hi: Array
    held: Array  # whether the cell holds the root
    side: Array  # which end moved last
    i: Array
    f: Array
    t: Array
    y: Array
    two: Array


def _boil_at_t(model: PropertyPackage, t: Array, x: Array) -> tuple[Array, Array, Array]:
    """Bubble pressure and vapor at ``t``, and whether the liquid splits."""
    liquid, two = _liquid(model, t, x)
    p, y = model.bubble_pressure(t, liquid)
    _, p, y = _checked(model, t, p, x, y)
    return p, y, two


def _boil_at_p(
    model: PropertyPackage, p: Array, x: Array, bracket: dict[str, Array], *, check: bool = True
) -> tuple[Array, Array, Array]:
    """Bubble temperature and vapor at ``p``, and whether the liquid splits."""
    if not isinstance(model, GammaPhiPackage):
        t, y = model.bubble_temperature(p, x, **bracket)
        if check:
            t, _, y = _checked(model, t, p, x, y)
        return t, y, jnp.asarray(False)

    low, high = model.saturation_bracket(x)
    low, high = bracket.get("t_min", low), bracket.get("t_max", high)

    def evaluate(t: Array, params: Any) -> tuple[Array, Array, Array]:
        package, pressure, z = params
        liquid, two = _liquid(package, t, z)
        found, y = package.bubble_pressure(t, liquid)
        return jnp.log(found / pressure), y, two

    def search(params: Any) -> tuple[Array, Array, Array]:
        """Scan the range for the first cell that holds the root, then close the cell.

        One loop does both, so that it compiles the liquid-liquid split only once. It isn't
        needed if the unsplit liquid is stable where it boils: two liquids never have a
        higher bubble pressure than the unsplit one, so they can't boil at a lower temperature.
        """
        (at, lower, upper) = params
        package, pressure, z = at
        whole, vapor = package.bubble_temperature(pressure, z, t_min=lower, t_max=upper)
        verdict = liquid_stability(package.activity, whole, z)
        easy = jnp.isfinite(whole) & verdict.stable & verdict.converged

        def cond(state: _Search) -> Array:
            width = state.hi - state.lo
            open_ = (jnp.abs(state.f) > 1e-12) & (width > 1e-12 * state.hi)
            return (state.i < _SCAN) & ~state.held | (state.held & open_ & (state.i < 200))

        def body(state: _Search) -> _Search:
            lo, hi, f_lo, f_hi, held = state.lo, state.hi, state.f_lo, state.f_hi, state.held
            chord = lo - f_lo * (hi - lo) / jnp.where(held, f_hi - f_lo, 1.0)
            inside = jnp.isfinite(chord) & (chord > lo) & (chord < hi)
            scan = lower + (upper - lower) * state.i / (_SCAN - 1)
            t = jnp.where(held, jnp.where(inside, chord, 0.5 * (lo + hi)), scan)
            f, y, two = evaluate(t, at)
            below = f <= 0.0
            # While scanning, move up to the first rise through zero.
            started = jnp.isfinite(f_lo) & (f > 0.0)
            # While closing, halve the value of an end that's kept twice (Illinois).
            new_lo = jnp.where(held, jnp.where(below, t, lo), jnp.where(started, lo, t))
            new_f_lo = jnp.where(
                held,
                jnp.where(below, f, jnp.where(state.side > 0, 0.5 * f_lo, f_lo)),
                jnp.where(started, f_lo, jnp.where(below, f, jnp.nan)),
            )
            new_hi = jnp.where(held, jnp.where(below, hi, t), t)
            new_f_hi = jnp.where(
                held, jnp.where(below, jnp.where(state.side < 0, 0.5 * f_hi, f_hi), f), f
            )
            side = jnp.where(held, jnp.where(below, -1, 1), 0)
            return _Search(
                new_lo, new_hi, new_f_lo, new_f_hi, held | started, side, state.i + 1, f, t, y, two
            )

        nan = jnp.asarray(jnp.nan)
        none = jnp.asarray(False)
        first = _Search(
            nan, nan, nan, nan, none, jnp.asarray(0), jnp.asarray(0), nan, nan, at[2] * nan, none
        )
        first = first._replace(held=easy, f=jnp.where(easy, 0.0, nan), t=whole, y=vapor)
        last = jax.lax.while_loop(cond, body, first)
        ok = last.held & (jnp.abs(last.f) < 1e-9)
        return jnp.append(last.y, last.t), ok, last.two

    def equations(state: Array, params: Any) -> Array:
        f, y, _ = evaluate(state[-1], params)
        return jnp.append(state[:-1] - y, f)

    params = (model, p, x)
    found, ok, two = primal_call(search, ((params, low, high),))
    root = implicit_solution(equations, found, params, ok)
    root = gate_derivative(jnp.where(ok, root, jnp.nan), ok, params)
    return root[-1], root[:-1], ok & two


def _bracket(t_min: ArrayLike | None, t_max: ArrayLike | None) -> dict[str, Array]:
    given = {"t_min": t_min, "t_max": t_max}
    return {name: _f(value) for name, value in given.items() if value is not None}


def _require_binary(model: PropertyPackage) -> None:
    if not isinstance(model, PropertyPackage):
        raise TypeError(
            f"a diagram needs a property package, such as package_for(components, 'nrtl'); "
            f"got {type(model).__name__}"
        )
    if model.n_components != 2:
        raise ValueError(f"a binary diagram needs two components, got {model.n_components}")
    if isinstance(model, GammaPhiPackage) and isinstance(model.vapor_pressure, HenryReferences):
        raise ValueError(
            "a diagram covers every composition, but Henry's law holds only for a dilute gas; use "
            "the package's bubble_pressure at small mole fractions, or an equation of state"
        )


# --------------------------------------------------------------------------- #
# Diagrams
# --------------------------------------------------------------------------- #
def _pair(x1: Array) -> Array:
    return jnp.stack([x1, 1.0 - x1])


def _pxy_impl(t: Array, x1: Array, model: PropertyPackage) -> tuple[Array, Array]:
    def one(x: Array) -> tuple[Array, Array]:
        p, y, _ = _boil_at_t(model, t, _pair(x))
        return p, y[0]

    return jax.lax.map(one, x1)


def _txy_impl(
    p: Array, x1: Array, bracket: dict[str, Array], model: PropertyPackage
) -> tuple[Array, Array]:
    def one(x: Array) -> tuple[Array, Array]:
        t, y, _ = _boil_at_p(model, p, _pair(x), bracket)
        return t, y[0]

    return jax.lax.map(one, x1)


_pxy_kernel = compile_kernel(_pxy_impl)
_txy_kernel = compile_kernel(_txy_impl)


def _grid(n: int, eps: float) -> Array:
    if n < 2 or not 0.0 <= eps < 0.5:
        raise ValueError("a diagram needs at least two points, and eps between 0 and 0.5")
    return jnp.linspace(eps, 1.0 - eps, n)


def pxy_diagram(
    model: PropertyPackage, t: ArrayLike, *, n: int = 51, eps: float = 0.0
) -> PxyDiagram:
    """Isothermal P-x-y curves for a binary on an ``n``-point composition grid.

    Both curves come from a single bubble-pressure sweep: plot ``(x1, p)`` for the
    liquid line and ``(y1, p)`` for the vapor line. The curves end, in NaN, at the
    mixture's critical point if a component is above its critical temperature.

    Args:
        model: Binary property package.
        t: Temperature (K).
        n: Number of compositions.
        eps: Mole fraction that the grid stays away from each pure component.

    Returns:
        The compositions, and the bubble and dew pressures (Pa).

    Raises:
        TypeError: If ``model`` isn't a property package.
        ValueError: If ``model`` isn't binary or uses Henry's law, or for an unusable grid.
    """
    _require_binary(model)
    x1 = _grid(n, eps)
    p, y1 = _run(_pxy_kernel, _pxy_impl, model, _f(t), x1)
    return PxyDiagram(x1=x1, y1=y1, p=p, t=_f(t))


def txy_diagram(
    model: PropertyPackage,
    p: ArrayLike,
    *,
    n: int = 51,
    eps: float = 0.0,
    t_min: ArrayLike | None = None,
    t_max: ArrayLike | None = None,
) -> TxyDiagram:
    """Isobaric T-x-y curves for a binary on an ``n``-point composition grid.

    Each grid point solves a bubble temperature and returns the equilibrium vapor, giving
    both the liquid line ``(x1, t)`` and the vapor line ``(y1, t)`` from one sweep. The
    curves end, in NaN, at the mixture's critical point if ``p`` is above a component's
    critical pressure.

    Args:
        model: Binary property package.
        p: Pressure (Pa).
        n: Number of compositions.
        eps: Mole fraction that the grid stays away from each pure component.
        t_min: Lower temperature (K) of the search; defaults to the package's.
        t_max: Upper temperature (K) of the search; defaults to the package's.

    Returns:
        The compositions, and the bubble and dew temperatures (K).

    Raises:
        TypeError: If ``model`` isn't a property package.
        ValueError: If ``model`` isn't binary or uses Henry's law, or for an unusable grid.
    """
    _require_binary(model)
    x1 = _grid(n, eps)
    t, y1 = _run(_txy_kernel, _txy_impl, model, _f(p), x1, _bracket(t_min, t_max))
    return TxyDiagram(x1=x1, y1=y1, t=t, p=_f(p))


# --------------------------------------------------------------------------- #
# Azeotropes
# --------------------------------------------------------------------------- #
def _azeotrope_impl(
    fixed: Array,
    x_lo: Array,
    x_hi: Array,
    bracket: dict[str, Array],
    model: PropertyPackage,
    *,
    isothermal: bool,
) -> AzeotropeResult:
    def gap(x1: Array, y: Array) -> Array:
        """``y1 - x1`` over ``x1 x2``, which stays finite toward a pure component."""
        return (y[0] - x1) / (x1 * (1.0 - x1))

    def boil(x1: Array, params: Any) -> tuple[Array, Array, Array]:
        at, package, temperatures = params
        if isothermal:
            other, y, two = _boil_at_t(package, at, _pair(x1))
        else:
            other, y, two = _boil_at_p(package, at, _pair(x1), temperatures)
        return gap(x1, y), other, two

    def search(settings: Any) -> tuple[Array, Array, Array]:
        """Sweep a grid for a change of sign, and sweep that cell again until it closes."""
        params, lowest, highest = settings
        fine = jnp.sin(jnp.linspace(0.0, 0.5 * jnp.pi, _SEARCH)) ** 2
        even = jnp.linspace(0.0, 1.0, _SEARCH)

        def sweep(level: Array, state: tuple[Array, ...]) -> tuple[Array, ...]:
            lo, hi, exists, _, _, _ = state
            grid = lo + (hi - lo) * jnp.where(level == 0, fine, even)
            values, other, two = jax.vmap(lambda x1: boil(x1, params))(grid)
            ends = values[:-1] * values[1:]  # NaN next to a point without a bubble point
            changes = (ends < 0.0) | (jnp.isfinite(ends) & (values[1:] == 0.0))
            cell = jnp.argmax(changes)
            nearer = cell + (jnp.abs(values[cell + 1]) < jnp.abs(values[cell]))
            exists = exists & jnp.any(changes)
            best = jnp.array([grid[nearer], other[nearer]])
            return grid[cell], grid[cell + 1], exists, best, values[nearer], two[nearer]

        none = jnp.asarray(False)
        start = (lowest, highest, ~none, jnp.zeros(2), jnp.asarray(0.0), none)
        _, _, exists, best, error, two = jax.lax.fori_loop(0, _SWEEPS, sweep, start)
        return best, exists & (jnp.abs(error) < 1e-6), two

    def equations(state: Array, params: Any) -> Array:
        at, package, _ = params
        x1, other = state
        t, p = (at, other) if isothermal else (other, at)
        liquid, _ = _liquid(package, t, _pair(x1))
        found, y = package.bubble_pressure(t, liquid)
        return jnp.array([gap(x1, y), jnp.log(found / p)])

    params = (fixed, model, bracket)
    best, exists, two = primal_call(search, ((params, x_lo, x_hi),))
    root = implicit_solution(equations, best, params, exists)
    x1, other = gate_derivative(jnp.where(exists, root, jnp.nan), exists, params)
    t, p = (fixed, other) if isothermal else (other, fixed)
    return AzeotropeResult(exists=exists, x1=x1, t=t, p=p, heterogeneous=exists & two)


_azeotrope_kernel = compile_kernel(_azeotrope_impl, static_argnames=("isothermal",))


def _azeotrope(
    model: PropertyPackage,
    fixed: ArrayLike,
    x_lo: float,
    x_hi: float,
    bracket: dict[str, Array],
    *,
    isothermal: bool,
) -> AzeotropeResult:
    _require_binary(model)
    limits.require(
        jnp.asarray((x_lo > 0.0) & (x_lo < x_hi) & (x_hi < 1.0)),
        "the composition range must lie inside (0, 1), with x_lo below x_hi",
    )
    result: AzeotropeResult = _run(
        _azeotrope_kernel,
        _azeotrope_impl,
        model,
        _f(fixed),
        _f(x_lo),
        _f(x_hi),
        bracket,
        isothermal=isothermal,
    )
    return result


def azeotrope_pressure(
    model: PropertyPackage,
    t: ArrayLike,
    *,
    x_lo: float = _DILUTE,
    x_hi: float = 1.0 - _DILUTE,
) -> AzeotropeResult:
    """Find the binary azeotrope at fixed temperature ``t`` (where ``y_1 = x_1``).

    Scans the composition range for a change of sign in ``y_1 - x_1`` and solves for the
    root. A pair can have two azeotropes: this returns the one with the smaller ``x1``,
    and a narrower range finds the other. The result is differentiable in ``t`` and in the
    model's parameters.

    Args:
        model: Binary property package.
        t: Temperature (K).
        x_lo: Lower end of the search, as a mole fraction of component 1.
        x_hi: Upper end of the search.

    Returns:
        The composition, the pressure (Pa), and a report.

    Raises:
        TypeError: If ``model`` isn't a property package.
        ValueError: If ``model`` isn't binary or uses Henry's law, or for a range outside
            ``(0, 1)``.
    """
    return _azeotrope(model, t, x_lo, x_hi, {}, isothermal=True)


def azeotrope_temperature(
    model: PropertyPackage,
    p: ArrayLike,
    *,
    x_lo: float = _DILUTE,
    x_hi: float = 1.0 - _DILUTE,
    t_min: ArrayLike | None = None,
    t_max: ArrayLike | None = None,
) -> AzeotropeResult:
    """Find the binary azeotrope at fixed pressure ``p`` (where ``y_1 = x_1``).

    As `azeotrope_pressure`, but at constant pressure.

    Args:
        model: Binary property package.
        p: Pressure (Pa).
        x_lo: Lower end of the search, as a mole fraction of component 1.
        x_hi: Upper end of the search.
        t_min: Lower temperature (K) of the bubble search; defaults to the package's.
        t_max: Upper temperature (K) of the bubble search; defaults to the package's.

    Returns:
        The composition, the temperature (K), and a report.

    Raises:
        TypeError: If ``model`` isn't a property package.
        ValueError: If ``model`` isn't binary or uses Henry's law, or for a range outside
            ``(0, 1)``.
    """
    return _azeotrope(model, p, x_lo, x_hi, _bracket(t_min, t_max), isothermal=False)


# --------------------------------------------------------------------------- #
# Residue curves
# --------------------------------------------------------------------------- #
class ResidueCurve(NamedTuple):
    """A simple-distillation residue curve: the still-liquid composition path.

    Attributes:
        x: Liquid composition along the curve, shape ``(steps + 1, n)`` (each row a
            mole-fraction vector on the composition simplex).
        t: Bubble (boiling) temperature at each point (K), shape ``(steps + 1,)``.
        p: The (fixed) pressure of the map (Pa).
    """

    x: Array
    t: Array
    p: Array


# Points are mapped one at a time throughout. A batched ``cond`` would split every liquid,
# stable or not, and JAX can't differentiate it in reverse mode inside an implicit solve.
def _curves_impl(
    starts: Array,
    p: Array,
    ds: Array,
    signs: Array,
    bracket: dict[str, Array],
    model: PropertyPackage,
    *,
    steps: int,
) -> tuple[Array, Array]:
    """Compositions and temperatures from each start in each direction."""

    def curve(x0: Array, sign: Array) -> Array:
        present = x0 > 0.0

        def composition(ln_x: Array) -> Array:
            # The floor keeps a component that has boiled away from underflowing.
            return jnp.where(present, jnp.maximum(jax.nn.softmax(ln_x), 1e-200), 0.0)

        def slope(_: Array, ln_x: Array, theta: Any) -> Array:
            x = composition(ln_x)
            _, y, _ = _boil_at_p(model, p, x, bracket, check=False)
            # d(ln x)/d(tau) = 1 - y / x keeps every mole fraction positive.
            rate = jnp.where(present, 1.0 - y / jnp.where(present, x, 1.0), 0.0)
            speed = jnp.sqrt(jnp.sum(x * rate**2) + 1e-30)
            return sign * rate / jnp.maximum(speed, 1.0)

        ln_x0 = jnp.where(present, jnp.log(jnp.where(present, x0, 1.0)), -jnp.inf)
        path = odeint(slope, ln_x0, ds * jnp.arange(steps + 1))
        return jax.vmap(composition)(path)

    def both(x0: Array) -> tuple[Array, Array]:
        x = jax.lax.map(lambda sign: curve(x0, sign), signs)
        flat = x.reshape(-1, x.shape[-1])
        t = jax.lax.map(lambda z: _boil_at_p(model, p, z, bracket, check=False)[0], flat)
        t = t.reshape(x.shape[:-1])
        return x, t

    return jax.lax.map(both, starts)


_curves_kernel = compile_kernel(_curves_impl, static_argnames=("steps",))


def _curves(
    model: PropertyPackage,
    starts: Array,
    p: ArrayLike,
    signs: list[float],
    steps: int,
    ds: float,
    bracket: dict[str, Array],
) -> tuple[Array, Array]:
    if not isinstance(model, PropertyPackage):
        raise TypeError(f"a residue curve needs a property package, got {type(model).__name__}")
    if steps < 1 or ds <= 0.0:
        raise ValueError("a residue curve needs at least one step, of a positive size")
    starts = jnp.asarray(starts, dtype=float)
    if starts.shape[-1] != model.n_components:
        raise ValueError(
            f"a starting composition needs {model.n_components} mole fractions, "
            f"got {starts.shape[-1]}"
        )
    total = jnp.sum(starts, axis=1, keepdims=True)
    limits.require(
        jnp.all(starts >= 0.0) & jnp.all(total > 0.0),
        "a starting composition can't have a negative mole fraction, or none at all",
    )
    x, t = _run(
        _curves_kernel,
        _curves_impl,
        model,
        starts / total,
        _f(p),
        _f(ds),
        jnp.asarray(signs),
        bracket,
        steps=int(steps),
    )
    return x, t


def residue_curve(
    model: PropertyPackage,
    x0: Array,
    p: ArrayLike,
    *,
    steps: int = 200,
    ds: float = 0.05,
    direction: float = 1.0,
    t_min: ArrayLike | None = None,
    t_max: ArrayLike | None = None,
) -> ResidueCurve:
    """Integrate one residue curve of open (Rayleigh) distillation at fixed ``P``.

    Solves the residue-curve ODE ``dx_i/dtau = x_i - y_i(x)``, where ``y(x)`` is the
    bubble-point vapor in equilibrium with the still liquid ``x``. With
    ``direction = +1`` the curve advances toward the high-boiling stable node
    (the still-pot residue enriches in heavy components); ``direction = -1`` traces
    it back toward the low-boiling node.

    The integration is a fourth-order Runge-Kutta march in the logarithms of the mole
    fractions, so none turns negative, and a component that isn't there at the start
    stays absent. Where the composition changes fast, the pseudo-time slows down, which
    changes the spacing of the points but not the path.

    Args:
        model: A property package (see `fugacio.sim.package_for`).
        x0: Starting liquid composition, shape ``(n,)``.
        p: Pressure (Pa).
        steps: Number of integration steps.
        ds: Step size; about the largest relative change of composition in a step.
        direction: Positive toward heavies, negative toward lights.
        t_min: Lower temperature (K) of the bubble search; defaults to the package's.
        t_max: Upper temperature (K) of the bubble search; defaults to the package's.

    Returns:
        A `ResidueCurve` with the composition and temperature path
        (``steps + 1`` points), NaN from where a bubble point can't be found.

    Raises:
        TypeError: If ``model`` isn't a property package.
        ValueError: For an unusable start, step, or number of steps.
    """
    sign = 1.0 if direction >= 0 else -1.0
    start = jnp.asarray(x0, dtype=float)[None, :]
    x, t = _curves(model, start, p, [sign], steps, ds, _bracket(t_min, t_max))
    return ResidueCurve(x=x[0, 0], t=t[0, 0], p=_f(p))


def residue_curve_map(
    model: PropertyPackage,
    starts: Array,
    p: ArrayLike,
    *,
    steps: int = 150,
    ds: float = 0.05,
    t_min: ArrayLike | None = None,
    t_max: ArrayLike | None = None,
) -> list[ResidueCurve]:
    """Trace a residue-curve map: one full curve through each starting composition.

    Each start is integrated *both* directions (toward the light and the heavy node)
    and the two halves are stitched into a single curve passing through the start.
    This is the ternary distillation designer's master diagram: distillation
    boundaries and reachable products fall out of the family of curves.

    Args:
        model: A property package (see `fugacio.sim.package_for`).
        starts: Starting compositions, shape ``(k, n)``.
        p: Pressure (Pa).
        steps: Steps taken in *each* direction (the curve has ``2*steps + 1`` points).
        ds: Step size, as in `residue_curve`.
        t_min: Lower temperature (K) of the bubble search; defaults to the package's.
        t_max: Upper temperature (K) of the bubble search; defaults to the package's.

    Returns:
        A list of ``k`` `ResidueCurve` objects.

    Raises:
        TypeError: If ``model`` isn't a property package.
        ValueError: For unusable starts, steps, or number of steps.
    """
    starts = jnp.atleast_2d(jnp.asarray(starts, dtype=float))
    x, t = _curves(model, starts, p, [-1.0, 1.0], steps, ds, _bracket(t_min, t_max))
    # Reverse the backward half, and drop its copy of the start.
    x_full = jnp.concatenate([x[:, 0, :0:-1], x[:, 1]], axis=1)
    t_full = jnp.concatenate([t[:, 0, :0:-1], t[:, 1]], axis=1)
    return [ResidueCurve(x=xs, t=ts, p=_f(p)) for xs, ts in zip(x_full, t_full, strict=True)]


__all__ = [
    "AzeotropeResult",
    "PxyDiagram",
    "ResidueCurve",
    "TxyDiagram",
    "azeotrope_pressure",
    "azeotrope_temperature",
    "pxy_diagram",
    "residue_curve",
    "residue_curve_map",
    "txy_diagram",
]
