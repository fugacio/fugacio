"""Rigorous equilibrium-stage columns: simultaneous-correction MESH solve.

The shortcut methods in `fugacio.sim.column` are design-screening tools. This module
is the rigorous counterpart a process simulator is judged by: every stage carries its
own **M**aterial balances, **E**quilibrium relations, **S**ummation constraints, and
energy (**H**eat) balance, and the whole set is solved *simultaneously* by Newton's
method in the manner of Naphtali and Sandholm (1971), with the Jacobian supplied
exactly by JAX autodiff. Because the stage energy balances are included, the internal
vapor and liquid traffic varies up the column as the real heats of vaporization and
mixing dictate, which is what the constant-molar-overflow assumption discards.

The column is described generically enough to cover the separations that make
up a plant:

* any number of feeds, each on its own stage (`ColumnFeed`), entering at
  whatever thermal condition the feed stream carries;
* liquid or vapor side draws (`SideDraw`) with a set rate, or as a ratio to the flow
  that goes on past the stage, and per-stage heat duties (`StageDuty`) for intercoolers and
  interreboilers;
* a total or partial condenser (or none, for an absorber), a kettle reboiler
  (or none, for a stripper), and an optional subcooled-reflux temperature;
* Murphree vapor efficiencies per stage or for the whole column;
* a linear pressure profile between the top and bottom stages;
* any two column specifications (`ColumnSpec`) to close the condenser and
  reboiler degrees of freedom: reflux ratio, distillate or bottoms rate, boilup
  ratio, a duty, a product purity, a component recovery, or a stage temperature;
* any property package (`fugacio.sim.models.package_for`), so an ethanol/water
  column runs on NRTL and a demethanizer on Peng-Robinson with the same code.

Unknowns are the logarithms of the component liquid and vapor flows leaving
every stage (so flows stay positive through the Newton iteration) plus the stage
temperatures and the condenser/reboiler duties; the equilibrium relations are
written in logarithmic form so trace components are as well conditioned as bulk
ones. Newton's method alone converges only from a profile that is already close, so
the solve starts from an estimate of the products and a few bubble-point sweeps,
follows the start-up of a column with a set reflux ratio and product rate to its
steady state, and then moves the specifications to their targets. The converged column
is differentiable with respect to the feeds, the pressure profile, the specifications,
the side draws, the duties, and the property package by the implicit function
theorem, so column design variables can be optimized by gradient descent through a
fully rigorous model.

`absorber` and `stripper` are thin wrappers for the two-feed, no-condenser,
no-reboiler configurations.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from functools import partial
from typing import Any, NamedTuple

import jax
import jax.numpy as jnp
from jax import Array

from fugacio.sim.compilation import make_room, share_kernels
from fugacio.sim.properties import Model, _composition, molar_enthalpy, resolve_package
from fugacio.sim.reaction_units import reaction_parameter_validity
from fugacio.sim.stream import Stream, component_index
from fugacio.sim.unit_limits import (
    COLUMN_PRESSURE_FALLS,
    FEED_BELOW_STAGE,
    feed_enters,
    require,
)
from fugacio.sim.units import warn_of_two_liquids
from fugacio.thermo import PropertyPackage
from fugacio.thermo._iteration import primal_call
from fugacio.thermo._kernel import compile_kernel
from fugacio.thermo.components import get
from fugacio.thermo.diagnostics import (
    SolveReport,
    SolveStatus,
    require_converged,
    residual_report,
    with_status,
)
from fugacio.thermo.implicit import fixed_point_with_info, gate_derivative, implicit_solution
from fugacio.thermo.linear import BlockLayout, DenseJacobian
from fugacio.thermo.package import GammaPhiPackage
from fugacio.thermo.reaction_system import ReactionSet

ArrayLike = Array | float

#: Temperature scale (K) that nondimensionalizes the stage temperatures.
_T_SCALE = 100.0
#: Molar enthalpy scale (J/mol) for the stage energy balances.
_H_MOLAR_SCALE = 1.0e4
#: Bubble-point sweeps that shape the starting profile.
_SWEEPS = 4
#: Changes in mole fraction and in temperature (K) that one relaxation step aims for.
_RELAX_X, _RELAX_T = 0.15, 20.0
#: Inverse relaxation step that all but fixes the liquids, and how many shortened steps
#: may then bring the temperatures and the vapor flows in line with them.
_HELD, _DAMPED_STEPS = 10.0, 25
#: What a stage of the first column may generate and consume, as a share of the feed.
_CONVERSION = 0.1
#: What the reactions leave of the reactant that runs out first, in the feeds of a hot column.
_UNREACTED = 0.01
#: First distance between the columns of a search, in the units of `_Scan.place`.
_FIRST_LEAP = 0.1
#: How far from its first column a search goes.
_SCAN_REACH = 7.0
#: Factors on the estimated reflux ratio for more first columns, if both specifications are of
#: products. With too much reflux, a purity no longer responds to it.
_OTHER_REFLUX = (0.1, 4.0, 0.3, 0.03)
#: Every kind of column specification.
COLUMN_SPECS = (
    "reflux_ratio",
    "reflux_rate",
    "distillate_rate",
    "bottoms_rate",
    "boilup_ratio",
    "condenser_duty",
    "reboiler_duty",
    "mole_fraction",
    "recovery",
    "component_flow",
    "stage_temperature",
)
#: Ways to set a side draw.
_DRAW_KINDS = ("rate", "ratio")
#: Floor on any component flow used to seed the logarithmic unknowns (mol/s).
_FLOW_FLOOR = 1.0e-12
# Least vapor on a stage of the stand-in column, as a share of the feed. A stage that
# dries out has no equilibrium to solve.
_LEAST_VAPOR = 0.3


# --------------------------------------------------------------------------- #
# Column description
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class ColumnFeed:
    """A feed stream entering the column on a given stage.

    Attributes:
        stream: The feed `Stream` (its temperature and pressure set its
            enthalpy, so a subcooled, saturated, or partially vaporized feed is
            handled without a separate quality parameter).
        stage: Stage number, counted from the top with the condenser (when
            present) as stage 1 and the reboiler (when present) as stage
            ``n_stages``.
    """

    stream: Stream
    stage: int


@dataclass(frozen=True)
class SideDraw:
    """A side product withdrawn from a stage. Give its ``rate`` or its ``ratio``.

    Attributes:
        stage: Stage number (1 = top).
        phase: ``"liquid"`` or ``"vapor"``.
        rate: Flow of the draw (mol/s). Differentiable.
        ratio: Flow of the draw divided by the flow of that phase that goes on to the next
            stage. A value ``s`` withdraws a share ``s / (1 + s)`` of the phase, so 0.25
            withdraws 20%. To withdraw a share ``f``, pass ``f / (1 - f)``. Differentiable.
    """

    stage: int
    phase: str = "liquid"
    rate: ArrayLike | None = field(default=None, kw_only=True)
    ratio: ArrayLike | None = field(default=None, kw_only=True)

    def __post_init__(self) -> None:
        if self.phase not in ("liquid", "vapor"):
            raise ValueError(f"a side draw's phase must be 'liquid' or 'vapor', got {self.phase!r}")
        if (self.rate is None) == (self.ratio is None):
            raise ValueError("a side draw needs either its rate (mol/s) or its ratio")


@dataclass(frozen=True)
class StageDuty:
    """An external heat duty on an intermediate stage (intercooler / interreboiler).

    Attributes:
        stage: Stage number (1 = top).
        duty: Heat added to the stage (W); negative removes heat.
    """

    stage: int
    duty: ArrayLike


@dataclass(frozen=True)
class ColumnSpec:
    """A column specification closing one condenser/reboiler degree of freedom.

    Build these with the helper constructors (`reflux_ratio`, `distillate_rate`,
    `purity`, ...) rather than by hand.

    Attributes:
        kind: One of ``"reflux_ratio"``, ``"reflux_rate"``, ``"distillate_rate"``,
            ``"bottoms_rate"``, ``"boilup_ratio"``, ``"condenser_duty"``,
            ``"reboiler_duty"``, ``"mole_fraction"``, ``"recovery"``,
            ``"component_flow"``, ``"stage_temperature"``.
        value: Target value (differentiable).
        component: Component name or index for composition / recovery / flow specs.
        product: ``"distillate"``, ``"bottoms"``, or ``"draw:<k>"`` (the ``k``-th
            side draw, zero-based) for product-based specs.
        stage: Stage number for ``"stage_temperature"``.
    """

    kind: str
    value: ArrayLike
    component: int | str | None = None
    product: str = "distillate"
    stage: int | None = None


def reflux_ratio(value: ArrayLike) -> ColumnSpec:
    """Set the molar reflux ratio, ``L_1 / D``.

    Args:
        value: Ratio of the reflux to the distillate.

    Returns:
        The specification.
    """
    return ColumnSpec("reflux_ratio", value)


def reflux_rate(value: ArrayLike) -> ColumnSpec:
    """Set the flow of the reflux, ``L_1``.

    Args:
        value: Flow (mol/s).

    Returns:
        The specification.
    """
    return ColumnSpec("reflux_rate", value)


def distillate_rate(value: ArrayLike) -> ColumnSpec:
    """Set the flow of the distillate, ``D``.

    Args:
        value: Flow (mol/s).

    Returns:
        The specification.
    """
    return ColumnSpec("distillate_rate", value)


def bottoms_rate(value: ArrayLike) -> ColumnSpec:
    """Set the flow of the bottoms, ``B``.

    Args:
        value: Flow (mol/s).

    Returns:
        The specification.
    """
    return ColumnSpec("bottoms_rate", value)


def boilup_ratio(value: ArrayLike) -> ColumnSpec:
    """Set the boilup ratio, ``V_N / B``.

    Args:
        value: Ratio of the reboiler's vapor to the bottoms.

    Returns:
        The specification.
    """
    return ColumnSpec("boilup_ratio", value)


def condenser_duty(value: ArrayLike) -> ColumnSpec:
    """Set the duty of the condenser.

    Args:
        value: Duty (W), negative for heat removed.

    Returns:
        The specification.
    """
    return ColumnSpec("condenser_duty", value)


def reboiler_duty(value: ArrayLike) -> ColumnSpec:
    """Set the duty of the reboiler.

    Args:
        value: Duty (W), positive for heat added.

    Returns:
        The specification.
    """
    return ColumnSpec("reboiler_duty", value)


def purity(component: int | str, product: str, value: ArrayLike) -> ColumnSpec:
    """Set the mole fraction of a component in a product.

    Args:
        component: Name or index of the component.
        product: ``"distillate"``, ``"bottoms"``, or ``"draw:<k>"`` for side draw
            ``k``, counting from zero.
        value: Mole fraction, between 0 and 1.

    Returns:
        The specification.
    """
    return ColumnSpec("mole_fraction", value, component=component, product=product)


def recovery(component: int | str, product: str, value: ArrayLike) -> ColumnSpec:
    """Set the fraction of a fed component that leaves in a product.

    Args:
        component: Name or index of the component.
        product: ``"distillate"``, ``"bottoms"``, or ``"draw:<k>"`` for side draw
            ``k``, counting from zero.
        value: Fraction, between 0 and 1.

    Returns:
        The specification.
    """
    return ColumnSpec("recovery", value, component=component, product=product)


def component_flow(component: int | str, product: str, value: ArrayLike) -> ColumnSpec:
    """Set the flow of a component in a product.

    Args:
        component: Name or index of the component.
        product: ``"distillate"``, ``"bottoms"``, or ``"draw:<k>"`` for side draw
            ``k``, counting from zero.
        value: Flow (mol/s).

    Returns:
        The specification.
    """
    return ColumnSpec("component_flow", value, component=component, product=product)


def stage_temperature(stage: int, value: ArrayLike) -> ColumnSpec:
    """Set the temperature of a stage.

    Args:
        stage: Stage number (1 = top).
        value: Temperature (K).

    Returns:
        The specification.
    """
    return ColumnSpec("stage_temperature", value, stage=stage)


class RigorousColumnResult(NamedTuple):
    """Converged rigorous column.

    Attributes:
        distillate: Top product (liquid for a total condenser, vapor for a
            partial condenser, the overhead vapor for an absorber).
        bottoms: Bottom liquid product.
        side_draws: Side products in the order the `SideDraw` entries were given.
        condenser_duty: Condenser duty (W, negative = heat removed); zero if none.
        reboiler_duty: Reboiler duty (W); zero if none.
        t: Stage temperatures (K), top to bottom.
        p: Stage pressures (Pa).
        x: Liquid mole fractions per stage, shape ``(n_stages, n_components)``.
        y: Vapor mole fractions per stage.
        k: K-values per stage.
        liquid_flow: Total liquid leaving each stage (mol/s), including any draw.
        vapor_flow: Total vapor leaving each stage (mol/s), including any draw.
        reflux_ratio: ``L_1 / D`` at the solution.
        boilup_ratio: ``V_N / B`` at the solution.
        residual_norm: Max-norm of the scaled MESH residual at the solution.
        report: Numerical convergence report in the original equation order.
        stage_liquid: Internal liquid component flows, excluding side products.
        stage_vapor: Internal vapor component flows, excluding side products.
        solver_code: Array code for the selected linear strategy, 1 for block and 0 for dense.
        jacobian_size: Scalar number of simultaneous unknowns.
        generation: Per-stage component generation (mol/s), zero without reactions.
        reaction_rates: Per-stage intensive reaction rates (mol/(m^3 s)).
        reaction_heat: Formation-energy source (W); already included in stage balances.
        reaction_volumes: Reacting-phase volume on each stage (m^3).
        stage_duties: Intermediate heat duty on each stage (W), zero where none.
    """

    distillate: Stream
    bottoms: Stream
    side_draws: tuple[Stream, ...]
    condenser_duty: Array
    reboiler_duty: Array
    t: Array
    p: Array
    x: Array
    y: Array
    k: Array
    liquid_flow: Array
    vapor_flow: Array
    reflux_ratio: Array
    boilup_ratio: Array
    residual_norm: Array
    report: SolveReport
    stage_liquid: Array
    stage_vapor: Array
    solver_code: Array
    jacobian_size: Array
    generation: Array
    reaction_rates: Array
    reaction_heat: Array
    reaction_volumes: Array
    stage_duties: Array

    @property
    def outlets(self) -> tuple[Stream, ...]:
        """``(distillate, bottoms, *side_draws)``, as a flowsheet output tuple."""
        return (self.distillate, self.bottoms, *self.side_draws)

    @property
    def heat(self) -> Array:
        """Total external heat into the column (W): condenser, reboiler, and stage duties."""
        return self.condenser_duty + self.reboiler_duty + jnp.sum(self.stage_duties)

    def warm_start(self) -> dict[str, Array]:
        """Full stage state for ``rigorous_column(..., guess=result.warm_start())``."""
        return {
            "liquid": self.stage_liquid,
            "vapor": self.stage_vapor,
            "t": self.t,
            "condenser_duty": self.condenser_duty,
            "reboiler_duty": self.reboiler_duty,
        }

    @property
    def converged(self) -> Array:
        """Whether the stage balances and specifications converged."""
        return self.report.converged

    def solver_info(self) -> dict[str, Any]:
        """Describe the selected Jacobian strategy for this concrete column."""
        stages, components = self.x.shape
        size = int(self.jacobian_size)
        border = size - stages * (2 * components + 1)
        block = bool(self.solver_code)
        return {
            "linear_solver": "block" if block else "dense",
            "unknowns": size,
            "jacobian_directions": min(stages, 3) * (2 * components + 1) + border
            if block
            else size,
            "border_reverse_directions": border if block else 0,
        }


# --------------------------------------------------------------------------- #
# Static structure and differentiable parameters
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class _Structure:
    """Everything about the column that is fixed during a solve (Python-static)."""

    n: int
    c: int
    components: tuple[str, ...]
    condenser: str | None
    reboiler: str | None
    feed_stages: tuple[int, ...]
    draw_stages: tuple[int, ...]
    draw_phases: tuple[str, ...]
    duty_stages: tuple[int, ...]
    spec_kinds: tuple[str, ...]
    spec_components: tuple[int | None, ...]
    spec_products: tuple[str, ...]
    spec_stages: tuple[int | None, ...]
    subcooled: bool
    draws_by_ratio: bool = False
    reacting: bool = False

    @property
    def has_condenser(self) -> bool:
        return self.condenser is not None

    @property
    def has_reboiler(self) -> bool:
        return self.reboiler is not None

    @property
    def seeks_rate(self) -> bool:
        """Whether a stripper's one specification rises with the rate of its top product."""
        sought = self.spec_kinds in (("boilup_ratio",), ("reboiler_duty",))
        return sought and not self.has_condenser and not self.reacting

    @property
    def scans(self) -> int | None:
        """Which specification a search over a product rate or a reflux ratio can meet.

        The other specification has to set the reflux ratio, so that the search is over the
        rate, or a product rate, so that it's over the ratio.
        """
        if self.reacting or not (self.has_condenser and self.has_reboiler):
            return None
        direct = [
            kind in ("reflux_ratio", "distillate_rate", "bottoms_rate") for kind in self.spec_kinds
        ]
        if direct.count(True) != 1 or "reflux_rate" in self.spec_kinds:
            return None
        return direct.index(False)

    @property
    def restarts(self) -> bool:
        """Whether to try other reflux ratios for the first column."""
        products = all(kind in _PRODUCT_SPECS for kind in self.spec_kinds)
        return (
            len(self.spec_kinds) == 2
            and products
            and self.has_condenser
            and self.has_reboiler
            and not self.reacting
        )

    @property
    def n_unknowns(self) -> int:
        return self.n * (2 * self.c + 1) + int(self.has_condenser) + int(self.has_reboiler)


class _Unknowns(NamedTuple):
    ln_l: Array
    ln_v: Array
    t: Array
    q_c: Array
    q_r: Array


def _unpack(u: Array, st: _Structure) -> _Unknowns:
    n, c = st.n, st.c
    ln_l = u[: n * c].reshape(n, c)
    ln_v = u[n * c : 2 * n * c].reshape(n, c)
    t = u[2 * n * c : 2 * n * c + n] * _T_SCALE
    k = 2 * n * c + n
    q_c = u[k] if st.has_condenser else jnp.asarray(0.0)
    if st.has_condenser:
        k += 1
    q_r = u[k] if st.has_reboiler else jnp.asarray(0.0)
    return _Unknowns(ln_l, ln_v, t, q_c, q_r)


def _pack(ln_l: Array, ln_v: Array, t: Array, q_c: Array, q_r: Array, st: _Structure) -> Array:
    parts = [ln_l.reshape(-1), ln_v.reshape(-1), t / _T_SCALE]
    if st.has_condenser:
        parts.append(jnp.reshape(q_c, (1,)))
    if st.has_reboiler:
        parts.append(jnp.reshape(q_r, (1,)))
    return jnp.concatenate(parts)


def _stage_index(stage: int, n: int, what: str) -> int:
    if not 1 <= stage <= n:
        raise ValueError(f"{what} stage {stage} is outside 1..{n}")
    return stage - 1


def _draw_ratios(liquid: Array, vapor: Array, theta: dict[str, Any]) -> tuple[Array, Array]:
    """Side draws of each stage, as ratios to the flows that go on past it.

    ``liquid`` and ``vapor`` hold the total flows that go on.
    """
    draws = theta["draws"]
    return (
        draws["liquid_ratio"] + draws["liquid_rate"] / liquid,
        draws["vapor_ratio"] + draws["vapor_rate"] / vapor,
    )


def _draw_share(k: int, liq: Array, v: Array, theta: dict[str, Any], st: _Structure) -> ArrayLike:
    """What the draw ``k`` takes of everything drawn from its phase on its stage."""
    places = list(zip(st.draw_stages, st.draw_phases, strict=True))
    if places.count(places[k]) == 1:
        return 1.0
    onward = jnp.sum((liq if st.draw_phases[k] == "liquid" else v)[st.draw_stages[k]])
    taken = theta["each_draw"]["ratio"] * onward + theta["each_draw"]["rate"]
    together = jnp.sum(jnp.stack([taken[i] for i, at in enumerate(places) if at == places[k]]))
    return taken[k] / jnp.where(together > 0.0, together, 1.0)


def _product_flows(name: str, liq: Array, v: Array, theta: dict[str, Any], st: _Structure) -> Array:
    """Component flows of a product by name."""
    if name == "distillate":
        return v[0]
    if name == "bottoms":
        return liq[st.n - 1]
    if name.startswith("draw:"):
        k = int(name.split(":", 1)[1])
        j = st.draw_stages[k]
        s_l, s_v = _draw_ratios(jnp.sum(liq, axis=1), jnp.sum(v, axis=1), theta)
        share = _draw_share(k, liq, v, theta, st)
        return share * (s_l[j] * liq[j] if st.draw_phases[k] == "liquid" else s_v[j] * v[j])
    raise ValueError(f"unknown product {name!r}; use 'distillate', 'bottoms', or 'draw:<k>'")


# --------------------------------------------------------------------------- #
# Residuals
# --------------------------------------------------------------------------- #


@compile_kernel
def _incipient_vapor_k(pkg: PropertyPackage, t: Array, p: Array, x: Array) -> Array:
    """Self-consistent incipient-vapor K-values above a specified liquid.

    A total condenser's distillate composition is liquid, so it cannot also be
    used as the vapor composition in a phi-phi bubble equation. Converge that
    absent vapor separately and differentiate its fixed point implicitly.
    Ideal-vapor gamma-phi packages need no composition iteration.
    """
    if isinstance(pkg, GammaPhiPackage) and pkg.vapor == "ideal":
        return pkg.k_values(t, p, x, x)
    seed = pkg.k_seed(t, p, x) * x
    seed = seed / jnp.sum(seed)

    def update(y: Array, theta: Any) -> Array:
        model, temperature, pressure, liquid = theta
        proposed = model.k_values(temperature, pressure, liquid, y) * liquid
        return proposed / jnp.sum(proposed)

    solved = fixed_point_with_info(update, (pkg, t, p, x), seed, tol=1e-12, max_iter=100)
    k = pkg.k_values(t, p, x, solved.value)
    return jnp.where(solved.report.converged, k, jnp.nan)


@jax.custom_jvp
def _bubble_sum(pkg: PropertyPackage, t: Array, p: Array, x: Array) -> Array:
    """Bubble closure with a Gibbs-Duhem reduction of its implicit derivative."""
    return jnp.sum(_incipient_vapor_k(pkg, t, p, x) * x)


@_bubble_sum.defjvp
def _bubble_sum_jvp(primals: tuple, tangents: tuple) -> tuple[Array, Array]:
    pkg, t, p, x = primals
    k = _incipient_vapor_k(pkg, t, p, x)
    value = jnp.sum(k * x)
    y = k * x / value
    # At the normalized fixed point, K*x = S*y. The contribution from
    # changing y to dS is -S * sum(y_i * d ln(phi_i^V)), which vanishes by
    # Gibbs-Duhem. Hold y fixed in this first directional derivative to avoid
    # nesting another implicit Jacobian inside the MESH and recycle Jacobians.
    # Keep y differentiable above: higher derivatives still include its motion.
    _, tangent = jax.jvp(
        lambda model, tt, pp, xx: jnp.sum(model.k_values(tt, pp, xx, y) * xx),
        primals,
        tangents,
    )
    return value, tangent


def _stage_properties(
    pkg: PropertyPackage, t: Array, p: Array, x: Array, y: Array, st: _Structure
) -> tuple[Array, Array, Array]:
    """K-values and phase enthalpies on every stage (vectorized over stages)."""
    k = jax.vmap(lambda tj, pj, xj, yj: pkg.k_values(tj, pj, xj, yj))(t, p, x, y)
    h_l = jax.vmap(lambda tj, pj, xj: pkg.enthalpy(tj, pj, xj, phase="liquid"))(t, p, x)
    h_v = jax.vmap(lambda tj, pj, yj: pkg.enthalpy(tj, pj, yj, phase="vapor"))(t, p, y)
    if st.condenser == "total":
        # The "vapor" leaving a total condenser is the liquid distillate.
        h_d = pkg.enthalpy(t[0], p[0], y[0], phase="liquid")
        h_v = h_v.at[0].set(h_d)
    return k, h_l, h_v


def _reaction_sources(
    theta: dict[str, Any],
    t: Array,
    p: Array,
    x: Array,
    y: Array,
    st: _Structure,
) -> tuple[Array, Array, Array]:
    """Local reaction sources preserve the nearest-neighbor MESH sparsity."""
    if not st.reacting:
        return jnp.zeros_like(x), jnp.zeros((st.n, 0)), jnp.zeros(st.n)
    system = theta["reactions"]
    z = x if system.phase == "liquid" else y
    rates = jax.vmap(lambda ti, pi, zi: system.rates(theta["pkg"], ti, pi, zi))(t, p, z)
    generation = theta["reaction_volumes"][:, None] * (rates @ system.nu)
    # With sensible/residual stream enthalpies, the formation term is -S Hf.
    # Adding a separate heat-of-reaction correlation would count it twice.
    return generation, rates, -generation @ system.formation_enthalpy


_FRACTION_SPECS = ("mole_fraction", "recovery")


def _spec_goals(theta: dict[str, Any], st: _Structure) -> Array:
    """Targets of the column specifications, in the coordinates of `_spec_measures`."""
    goals = []
    for kind, value in zip(st.spec_kinds, theta["specs"], strict=True):
        if kind == "mole_fraction" or (kind == "recovery" and not st.reacting):
            goals.append(jnp.log(value) - jnp.log1p(-value))
        elif kind in ("recovery", "component_flow"):
            goals.append(jnp.log(value))
        else:
            goals.append(value)
    return jnp.reshape(jnp.asarray(goals, dtype=float), (len(goals),))


def _spec_measures(
    un: _Unknowns, liq: Array, v: Array, theta: dict[str, Any], st: _Structure
) -> Array:
    """What the column makes of each specified quantity.

    A purity or a recovery is measured by the logarithm of its ratio to the rest, and a
    component flow by its logarithm. Newton's method then sees a tight specification,
    such as 99.99%, about as easily as a loose one.
    """
    top, bottom = jnp.sum(v[0]), jnp.sum(liq[st.n - 1])
    out = []
    for kind, comp, prod, stage in zip(
        st.spec_kinds, st.spec_components, st.spec_products, st.spec_stages, strict=True
    ):
        if kind == "reflux_ratio":
            out.append(jnp.sum(liq[0]) / top)
        elif kind == "reflux_rate":
            out.append(jnp.sum(liq[0]))
        elif kind == "distillate_rate":
            out.append(top)
        elif kind == "bottoms_rate":
            out.append(bottom)
        elif kind == "boilup_ratio":
            out.append(jnp.sum(v[st.n - 1]) / bottom)
        elif kind == "condenser_duty":
            out.append(un.q_c)
        elif kind == "reboiler_duty":
            out.append(un.q_r)
        elif kind == "stage_temperature":
            out.append(un.t[stage])
        elif kind in ("mole_fraction", "recovery", "component_flow"):
            flows = _product_flows(prod, liq, v, theta, st)
            wanted = jnp.log(flows[comp])
            if kind == "mole_fraction":
                others = jnp.arange(st.c) != comp
                out.append(wanted - jnp.log(jnp.sum(jnp.where(others, flows, 0.0))))
            elif kind == "component_flow":
                out.append(wanted)
            elif st.reacting:
                out.append(wanted - jnp.log(jnp.sum(theta["f"][:, comp])))
            else:
                # The other products hold the rest of the component.
                names = (
                    "distillate",
                    "bottoms",
                    *(f"draw:{k}" for k in range(len(st.draw_stages))),
                )
                rest = [
                    _product_flows(name, liq, v, theta, st)[comp] for name in names if name != prod
                ]
                out.append(wanted - jnp.log(jnp.sum(jnp.stack(rest))))
        else:
            raise ValueError(f"unknown column spec kind {kind!r}")
    return jnp.reshape(jnp.asarray(out, dtype=float), (len(out),))


def _spec_rows(un: _Unknowns, liq: Array, v: Array, theta: dict[str, Any], st: _Structure) -> Array:
    """Scaled residual of every column specification."""
    f_total = theta["f_total"]
    goals = _spec_goals(theta, st)
    path = theta.get("path")
    if path is not None:
        goals = path["goals"]
    scales = []
    for kind, value in zip(st.spec_kinds, theta["specs"], strict=True):
        if kind in ("reflux_ratio", "boilup_ratio"):
            scales.append(jnp.maximum(jnp.abs(value), 1.0))
        elif kind in ("reflux_rate", "distillate_rate", "bottoms_rate"):
            scales.append(f_total)
        elif kind in ("condenser_duty", "reboiler_duty"):
            scales.append(f_total * _H_MOLAR_SCALE)
        elif kind == "stage_temperature":
            scales.append(jnp.asarray(_T_SCALE))
        else:
            scales.append(jnp.asarray(1.0))
    rows = (_spec_measures(un, liq, v, theta, st) - goals) / jnp.reshape(
        jnp.asarray(scales, dtype=float), goals.shape
    )
    if path is None:
        return rows
    # The stand-in column has a set reflux ratio and product rate.
    easy = []
    if st.has_condenser:
        ratio = theta["traffic"]["reflux_ratio"]
        easy.append((jnp.sum(liq[0]) / jnp.sum(v[0]) - ratio) / jnp.maximum(ratio, 1.0))
    if st.has_condenser and st.has_reboiler:
        easy.append((jnp.sum(v[0]) - theta["traffic"]["distillate_rate"]) / f_total)
    elif st.has_reboiler:
        rate = f_total - theta["traffic"]["distillate_rate"]
        easy.append((jnp.sum(liq[st.n - 1]) - rate) / f_total)
    return jnp.where(
        path["relaxing"], jnp.reshape(jnp.asarray(easy, dtype=float), rows.shape), rows
    )


def _residuals(u: Array, theta: dict[str, Any], st: _Structure) -> Array:
    """Scaled MESH residual vector plus the column specifications."""
    pkg: PropertyPackage = theta["pkg"]
    n, c = st.n, st.c
    un = _unpack(u, st)
    liq = jnp.exp(un.ln_l)
    v = jnp.exp(un.ln_v)
    big_l = jnp.sum(liq, axis=1)
    big_v = jnp.sum(v, axis=1)
    x = liq / big_l[:, None]
    y = v / big_v[:, None]
    t = un.t
    p = theta["p"]
    s_l, s_v = _draw_ratios(big_l, big_v, theta)
    eta = theta["eta"]
    f = theta["f"]
    hf = theta["hf"]
    f_total = theta["f_total"]
    q = theta["q"]
    if st.has_condenser:
        q = q.at[0].add(un.q_c)
    if st.has_reboiler:
        q = q.at[n - 1].add(un.q_r)

    k, h_l, h_v = _stage_properties(pkg, t, p, x, y, st)

    generation, _, reaction_heat = _reaction_sources(theta, t, p, x, y, st)

    # Streams entering from the neighboring stages (zero beyond the ends).
    l_above = jnp.concatenate([jnp.zeros((1, c)), liq[:-1]], axis=0)
    v_below = jnp.concatenate([v[1:], jnp.zeros((1, c))], axis=0)
    big_l_above = jnp.sum(l_above, axis=1)
    big_v_below = jnp.sum(v_below, axis=1)
    h_l_above = jnp.concatenate([jnp.zeros(1), h_l[:-1]])
    h_v_below = jnp.concatenate([h_v[1:], jnp.zeros(1)])

    # M: component material balances (scaled by the total feed).
    mat = (
        l_above + v_below + f + generation - (1.0 + s_l)[:, None] * liq - (1.0 + s_v)[:, None] * v
    ) / f_total

    if "path" in theta:
        # Relaxation holds the liquid on each stage back, as its inventory would. The
        # term is zero here, but its derivative isn't.
        mat = mat - theta["path"]["rate"] * (x - jax.lax.stop_gradient(x))

    # E: Murphree-corrected equilibrium in log form. The vapor from below is
    # the composition leaving the stage underneath; the bottom stage has none, so
    # its efficiency is effectively one.
    y_below = jnp.where(
        (big_v_below > 0.0)[:, None],
        v_below / jnp.where(big_v_below > 0.0, big_v_below, 1.0)[:, None],
        k * x,
    )
    y_eq = y_below + eta[:, None] * (k * x - y_below)
    equil = un.ln_v - jnp.log(big_v)[:, None] - jnp.log(jnp.clip(y_eq, 1e-300, None))
    if st.condenser == "total":
        # Total condenser: distillate and reflux share one composition, and the reflux is
        # saturated or at the specified subcooled temperature. The fractions add up to 1,
        # so one equality is redundant. Leave out the largest fraction's, because the
        # others can't be found from it when they're traces.
        equality = (un.ln_v[0] - jnp.log(big_v[0])) - (un.ln_l[0] - jnp.log(big_l[0]))
        top = (
            (t[0] - theta["t_reflux"]) / _T_SCALE
            if st.subcooled
            else _bubble_sum(pkg, t[0], p[0], x[0]) - 1.0
        )
        largest = jnp.arange(c) == jnp.argmax(x[0])
        equil = equil.at[0].set(jnp.where(largest, top, equality))

    # H: stage energy balances (scaled by the feed enthalpy-flow scale).
    energy = (
        big_l_above * h_l_above
        + big_v_below * h_v_below
        + hf
        + q
        + reaction_heat
        - (1.0 + s_l) * big_l * h_l
        - (1.0 + s_v) * big_v * h_v
    ) / (f_total * _H_MOLAR_SCALE)

    specs = _spec_rows(un, liq, v, theta, st)
    return jnp.concatenate([mat.reshape(-1), equil.reshape(-1), energy, specs])


# --------------------------------------------------------------------------- #
# Initialization (bubble-point sweeps)
# --------------------------------------------------------------------------- #


def _k_estimate(pkg: PropertyPackage, t: Array, p: Array, x: Array) -> Array:
    """K-values of a liquid ``x`` against the vapor its own seed K-values imply.

    A phi-phi package evaluated with ``y == x`` returns ``K = 1`` wherever the
    EOS has a single density root, so the vapor composition is first estimated
    from the package's composition-light `k_seed` (Wilson for a cubic) and the
    rigorous K-values are then evaluated against that vapor. A liquid far below its
    boiling point, such as the water in a scrubber, only coexists with a vapor of its
    gases, however little of them it holds. Where even that leaves the EOS with one
    root, the seed values stand.
    """
    seed = pkg.k_seed(t, p, x)
    y = seed * x
    gases = jnp.where(seed > 1.0, y, 0.0)
    held = jnp.sum(gases)
    filled = jnp.where(seed > 1.0, y * (1.0 - jnp.sum(y - gases)) / jnp.where(held > 0, held, 1), y)
    y = jnp.where((jnp.sum(y) < 0.5) & (held > 0.0), filled, y)
    k = pkg.k_values(t, p, x, y / jnp.sum(y))
    present = x > 1e-8

    def spread(values: Array) -> Array:
        logs = jnp.log(values)
        return jnp.max(jnp.where(present, logs, -jnp.inf)) - jnp.min(
            jnp.where(present, logs, jnp.inf)
        )

    usable = jnp.all(jnp.isfinite(k) & (k > 0.0)) & (spread(k) > 0.4 * spread(seed))
    return jnp.where(usable, jnp.where(usable, k, 1.0), seed)


def _stage_temperatures(
    pkg: PropertyPackage,
    t: Array,
    p: Array,
    z: Array,
    vapor: Array | float = 0.0,
    steps: int = 3,
) -> Array:
    """Temperatures that vaporize a given fraction of the contents ``z`` of each stage.

    Without vapor, these are boiling points. A few bounded Newton steps solve
    ``ln(sum K_i x_i) = 0``, which is close to linear in ``1/T``.
    """

    def one(tj: Array, pj: Array, zj: Array, share: Array) -> Array:
        def g(inverse: Array) -> Array:
            seed = pkg.k_seed(1.0 / inverse, pj, zj)
            liquid = zj / (1.0 - share + share * jax.lax.stop_gradient(seed))
            xj = liquid / jnp.sum(liquid)
            k = _k_estimate(pkg, 1.0 / inverse, pj, xj)
            liquid = zj / (1.0 - share + share * k)
            return jnp.log(jnp.sum(k * liquid) / jnp.sum(liquid))

        def update(_: int, inverse: Array) -> Array:
            val, slope = jax.value_and_grad(g)(inverse)
            step = -val / jnp.where(slope < -1.0, slope, -1.0e3)
            bounded = jnp.clip(step, -0.1 * inverse, 0.1 * inverse)
            return jnp.clip(inverse + bounded, 1.0 / 1500.0, 1.0 / 60.0)

        return 1.0 / jax.lax.fori_loop(0, steps, update, 1.0 / tj)

    return jax.vmap(one)(t, p, z, jnp.broadcast_to(vapor, t.shape))


def _flash_temperature(pkg: PropertyPackage, p: Array, z: Array, vapor: ArrayLike) -> Array:
    """Approximate temperature that vaporizes a fraction of ``z``, from the seed K-values."""

    def halve(_: int, bounds: tuple[Array, Array]) -> tuple[Array, Array]:
        cold, hot = bounds
        middle = jnp.sqrt(cold * hot)
        k = pkg.k_seed(middle, p, z)
        boils = jnp.sum(z * (k - 1.0) / (1.0 - vapor + vapor * k)) > 0.0
        return jnp.where(boils, cold, middle), jnp.where(boils, middle, hot)

    cold, hot = jax.lax.fori_loop(0, 30, halve, (jnp.asarray(60.0), jnp.asarray(1500.0)))
    return jnp.sqrt(cold * hot)


def _mixed_temperature(pkg: PropertyPackage, p: Array, z: Array, h: Array) -> Array:
    """Approximate temperature of a mixture of enthalpy ``h`` (J/mol), from estimated K-values."""

    def split(k: Array) -> tuple[Array, Array]:
        """Vapor fraction and liquid of the mixture for given K-values."""

        def halve(_: int, bounds: tuple[Array, Array]) -> tuple[Array, Array]:
            low, high = bounds
            middle = 0.5 * (low + high)
            more = jnp.sum(z * (k - 1.0) / (1.0 + middle * (k - 1.0))) > 0.0
            return jnp.where(more, middle, low), jnp.where(more, high, middle)

        low, high = jax.lax.fori_loop(0, 40, halve, (jnp.asarray(0.0), jnp.asarray(1.0)))
        vapor = 0.5 * (low + high)
        x = z / (1.0 + vapor * (k - 1.0))
        return vapor, x / jnp.sum(x)

    def enthalpy(t: Array) -> Array:
        # The seeds find a liquid without most of the gas, which the package can evaluate.
        k = _k_estimate(pkg, t, p, split(pkg.k_seed(t, p, z))[1])
        vapor, x = split(k)
        y = k * x
        h_l = pkg.enthalpy(t, p, x, phase="liquid")
        h_v = pkg.enthalpy(t, p, y / jnp.sum(y), phase="vapor")
        # A phase that's absent may have no enthalpy at this temperature.
        return jnp.where(vapor < 1.0 - 1e-9, (1.0 - vapor) * h_l, 0.0) + jnp.where(
            vapor > 1e-9, vapor * h_v, 0.0
        )

    def bisect(_: int, bounds: tuple[Array, Array]) -> tuple[Array, Array]:
        cold, hot = bounds
        middle = jnp.sqrt(cold * hot)
        cooler = enthalpy(middle) > h
        return jnp.where(cooler, cold, middle), jnp.where(cooler, middle, hot)

    cold, hot = jax.lax.fori_loop(0, 20, bisect, (jnp.asarray(60.0), jnp.asarray(1500.0)))
    return jnp.sqrt(cold * hot)


def _distillate_estimate(
    pkg: PropertyPackage, theta: dict[str, Any], rate: Array | None, st: _Structure
) -> Array:
    """Component flows of a distillate that agrees with the specifications on the products.

    The components divide as they would at total reflux: ``ln(d/b)`` is linear in the
    logarithm of the volatility. A search over the volatility that divides equally and
    over the slope finds the line closest to the specifications, and to ``rate``, if it's
    known.
    """
    f_total = theta["f_total"]
    fed = jnp.sum(theta["f"], axis=0)
    z = fed / f_total
    wanted = []
    ends: list[tuple[str, Array]] = []
    for kind, comp, prod, stage, value in zip(
        st.spec_kinds,
        st.spec_components,
        st.spec_products,
        st.spec_stages,
        theta["specs"],
        strict=True,
    ):
        if kind in ("mole_fraction", "recovery", "component_flow") and "draw" not in prod:
            wanted.append((kind, comp, prod, value))
        # The temperature of an end stage is the boiling or dew point of a product.
        if kind == "stage_temperature" and stage == 0 and st.has_condenser and not st.subcooled:
            ends.append((st.condenser or "", pkg.k_seed(value, theta["p"][0], z)))
        if kind == "stage_temperature" and stage == st.n - 1 and st.has_reboiler:
            ends.append(("reboiler", pkg.k_seed(value, theta["p"][-1], z)))
    if not wanted and not ends and rate is None:
        rate = 0.5 * f_total
    p = jnp.mean(theta["p"])
    t = _flash_temperature(pkg, p, z, 0.5)
    volatility = jnp.log(_k_estimate(pkg, t, p, z))
    low, high = jnp.min(volatility), jnp.max(volatility)

    def split(cut: Array, slope: Array) -> Array:
        return fed * jax.nn.sigmoid(slope * (volatility - cut))

    def mismatch(cut: Array, slope: Array) -> Array:
        top = split(cut, slope)
        total = jnp.asarray(0.0)
        for kind, comp, prod, value in wanted:
            flows = top if prod == "distillate" else fed - top
            if kind == "mole_fraction":
                share = flows[comp] / jnp.sum(flows)
            else:
                share = flows[comp] / fed[comp]
                value = value if kind == "recovery" else value / fed[comp]
            share, value = jnp.clip(share, 1e-9, 1 - 1e-9), jnp.clip(value, 1e-9, 1 - 1e-9)
            total = total + (jax.scipy.special.logit(share) - jax.scipy.special.logit(value)) ** 2
        for end, k in ends:
            product = fed - top if end == "reboiler" else top
            sums = product / k if end == "partial" else product * k
            total = total + jnp.log(jnp.sum(sums) / jnp.sum(product)) ** 2
        if rate is not None:
            total = total + (20.0 * (jnp.sum(top) - rate) / f_total) ** 2
        return total

    # Zoom in on the best point of a grid. It's cheap, and the surface has kinks.
    # One condition leaves the slope open: take half of the stages.
    conditions = len(wanted) + len(ends) + int(rate is not None)
    center = jnp.array([0.5 * (low + high), jnp.log(0.5 * st.n)])
    width = jnp.array([0.5 * (high - low) + 1.0, 3.0 if conditions > 1 else 0.0])
    unit = jnp.linspace(-1.0, 1.0, 25)
    offsets = jnp.stack(jnp.meshgrid(unit, unit, indexing="ij"), axis=-1).reshape(-1, 2)

    def zoom(_: int, state: tuple[Array, Array]) -> tuple[Array, Array]:
        middle, half = state
        points = middle + offsets * half
        scores = jax.vmap(lambda q: mismatch(q[0], jnp.exp(q[1])))(points)
        return points[jnp.nanargmin(scores)], half / 6.0

    best, _ = jax.lax.fori_loop(0, 6, zoom, (center, width))
    top = split(best[0], jnp.exp(best[1]))
    total = jnp.sum(top)
    return top * jnp.clip(total, 0.01 * f_total, 0.99 * f_total) / total


def _sustainable_draws(theta: dict[str, Any], ratio: Array, st: _Structure) -> dict[str, Array]:
    """Side draws that leave the start-up column enough bottoms.

    That column has a set reflux ratio and distillate rate, so its internal flows are
    known. Together, the draws may take half of what the distillate leaves of the feed.
    """
    draws: dict[str, Array] = theta["draws"]
    if not st.has_condenser:
        return draws
    distillate = theta["traffic"]["distillate_rate"]
    count = sum(jnp.sum(draw > 0.0) for draw in draws.values())
    most = 0.5 * jnp.maximum(theta["f_total"] - distillate, 0.0) / jnp.maximum(count, 1)
    fed = jnp.cumsum(jnp.sum(theta["f"], axis=1))
    flows = {"liquid": ratio * distillate + fed, "vapor": (ratio + 1.0) * distillate}

    def limit(name: str) -> Array:
        phase, kind = name.split("_")
        return most if kind == "rate" else most / jnp.maximum(flows[phase] - most, 0.05 * most)

    return {name: jnp.minimum(draw, limit(name)) for name, draw in draws.items()}


def _liquid_fed(pkg: PropertyPackage, feeds: Sequence[Stream]) -> Array:
    """Total liquid in the feeds, at their own conditions (mol/s)."""
    shares = [(1.0 - pkg.flash_pt(fd.t, fd.p, _composition(fd.n)).beta) * fd.total for fd in feeds]
    return jnp.sum(jnp.stack(shares))


def _boiled_off(
    pkg: PropertyPackage, theta: dict[str, Any], feeds: Sequence[Stream], st: _Structure
) -> Array:
    """Rough rate of the vapor from the top of a stripper with a set boilup or duty (mol/s).

    The heat balance of the whole column gives what the reboiler must do for a rate, if the
    products divide as in one flash. The reboiler also heats the feed, so a cold feed needs
    some boilup before any vapor leaves the top at all.
    """
    f_total = theta["f_total"]
    z = jnp.sum(theta["f"], axis=0) / f_total
    p = jnp.mean(theta["p"])
    brought = jnp.sum(theta["hf"] + theta["q"]) / f_total

    def needed(share: Array) -> Array:
        t = _flash_temperature(pkg, p, z, share)
        k = pkg.k_seed(t, p, z)
        x = z / (1.0 - share + share * k)
        x = x / jnp.sum(x)
        k = _k_estimate(pkg, t, p, x)
        x = z / (1.0 - share + share * k)
        y = k * x
        x, y = x / jnp.sum(x), y / jnp.sum(y)
        bottom = _stage_temperatures(pkg, t[None], p[None], x[None], steps=6)[0]
        steam = _k_estimate(pkg, bottom, p, x) * x
        h_l = pkg.enthalpy(bottom, p, x, phase="liquid")
        latent = pkg.enthalpy(bottom, p, steam / jnp.sum(steam), phase="vapor") - h_l
        duty = share * pkg.enthalpy(t, p, y, phase="vapor") + (1.0 - share) * h_l - brought
        if st.spec_kinds == ("reboiler_duty",):
            return duty * f_total
        return duty / ((1.0 - share) * jnp.maximum(latent, 0.1 * _H_MOLAR_SCALE))

    def halve(_: int, bounds: tuple[Array, Array]) -> tuple[Array, Array]:
        low, high = bounds
        middle = 0.5 * (low + high)
        enough = needed(middle) > theta["specs"][0]
        return jnp.where(enough, low, middle), jnp.where(enough, middle, high)

    # No less can leave than the vapor that comes with the feeds.
    least = 1.0 - _liquid_fed(pkg, feeds) / f_total
    least = jnp.clip(least + 0.002, 0.002, 0.97)
    low, high = jax.lax.fori_loop(0, 14, halve, (least, jnp.asarray(0.98)))
    return 0.5 * (low + high) * f_total


def _calm_volume(u: Array, theta: dict[str, Any], st: _Structure) -> Array:
    """Share of the reacting volume that converts little of the feed on a stage.

    The profile ``u`` is a start, so it can be far from chemical equilibrium.
    """
    if not st.reacting:
        return jnp.asarray(1.0)
    un = _unpack(u, st)
    x, y = jax.nn.softmax(un.ln_l, axis=1), jax.nn.softmax(un.ln_v, axis=1)
    # Every stage may become as hot as the hottest one, where the reaction is fastest.
    hottest = jnp.full_like(un.t, jnp.max(un.t))
    generation, _, _ = _reaction_sources(theta, hottest, theta["p"], x, y, st)
    most = jnp.max(jnp.sum(jnp.abs(generation), axis=1))
    calm = _CONVERSION * theta["f_total"] / jnp.where(most > 0.0, most, 1.0)
    return jnp.where((most > 0.0) & jnp.isfinite(most), jnp.clip(calm, 1e-12, 1.0), 1.0)


def _converted_feeds(theta: dict[str, Any]) -> dict[str, Any]:
    """The feeds after their reactions, with the heat that those set free.

    Each reaction uses nearly all of the reactant that runs out first. What's made enters
    with that reactant, which hardly gets away from its feed stage in a hot column.
    """
    system = theta["reactions"]
    fed = jnp.sum(theta["f"], axis=0)
    left = fed
    for nu in system.nu:

        def possible(change: Array, left: Array = left) -> Array:
            used = change < 0.0
            return jnp.min(jnp.where(used, left / jnp.where(used, -change, 1.0), jnp.inf))

        ahead = possible(nu)
        extent = jnp.where(ahead > 0.0, ahead, -possible(-nu))
        left = left + (1.0 - _UNREACTED) * extent * nu
    lost = jnp.maximum(fed - left, 0.0)
    part = lost / jnp.where(fed > 0.0, fed, 1.0)
    used = jnp.sum(jnp.where(part >= jnp.max(part), theta["f"], 0.0), axis=1)
    where = used / jnp.where(jnp.sum(used) > 0.0, jnp.sum(used), 1.0)
    f = theta["f"] * (1.0 - part) + where[:, None] * jnp.maximum(left - fed, 0.0)
    heat = -(left - fed) @ system.formation_enthalpy
    return {"f": f, "hf": theta["hf"] + where * heat, "f_total": jnp.sum(f)}


class _Traffic(NamedTuple):
    """Flows on every stage of the starting profile, and the reflux ratio."""

    liquid: Array
    vapor: Array
    ratio: Array


def _barely_boiled(
    pkg: PropertyPackage, theta: dict[str, Any], vapor_fed: Array, flow: _Traffic
) -> tuple[Array, Array, _Traffic]:
    """Profile of a stripper whose reboiler makes little more than what leaves the top.

    Every stage then holds the feeds' own liquid, at their own temperature. Only the last
    one is hotter, because its liquid has lost what the vapor took.
    """
    f_total, rate, n = theta["f_total"], theta["traffic"]["distillate_rate"], theta["p"].size
    fed = jnp.sum(theta["f"], axis=0)
    z, p = fed / f_total, theta["p"]
    t = _mixed_temperature(pkg, jnp.mean(p), z, jnp.sum(theta["hf"] + theta["q"]) / f_total)
    share = jnp.clip(vapor_fed / f_total, 0.0, 0.98)
    x = z / (1.0 - share + share * pkg.k_seed(t, jnp.mean(p), z))
    k = _k_estimate(pkg, t, jnp.mean(p), x / jnp.sum(x))
    x = z / (1.0 - share + share * k)
    x = x / jnp.sum(x)
    top = k * x
    left = jnp.maximum(fed - rate * top / jnp.sum(top), 1e-3 * fed)
    left = left / jnp.sum(left)
    hot = _stage_temperatures(pkg, t[None], p[-1:], left[None], steps=8)[0]
    risen = jnp.maximum(rate - vapor_fed, 1e-3 * f_total)
    liquid = jnp.full(n, f_total - rate + risen).at[-1].set(f_total - rate)
    vapor = jnp.full(n, risen).at[0].set(rate)
    return (
        jnp.full(n, t).at[-1].set(hot),
        jnp.tile(x, (n, 1)).at[-1].set(left),
        flow._replace(liquid=liquid, vapor=vapor),
    )


def _seed(
    pkg: PropertyPackage,
    st: _Structure,
    theta: dict[str, Any],
    feeds: Sequence[Stream],
    guess: dict[str, Any],
) -> tuple[Array, Array, Array]:
    """Starting profiles, and the reflux ratio of the stand-in column.

    The first profile comes from a few boiling-point sweeps. The second one is a column
    filled with its feed, flashed on every stage. It's further away, but it's consistent
    where the sweeps fail, as they do in a section with little more than a gas.

    The ratio rises as far as it must to keep vapor on every stage.
    """
    n, c = st.n, st.c
    f = theta["f"]
    f_total = theta["f_total"]
    z = jnp.sum(f, axis=0) / f_total
    p = theta["p"]

    # Vapor / liquid portions of every feed at its own conditions.
    f_vap = jnp.zeros(n)
    f_liq = jnp.zeros(n)
    for fd, j in zip(feeds, st.feed_stages, strict=True):
        beta = pkg.flash_pt(fd.t, fd.p, _composition(fd.n)).beta
        f_vap = f_vap.at[j].add(beta * fd.total)
        f_liq = f_liq.at[j].add((1.0 - beta) * fd.total)

    # An absorber or a stripper starts at the temperature of its mixed feeds.
    refine_t = st.has_condenser or st.has_reboiler
    d_guess = theta["traffic"]["distillate_rate"]
    r_guess = theta["traffic"]["reflux_ratio"]
    cum_liq = jnp.cumsum(f_liq)
    vap_from_below = jnp.cumsum(f_vap[::-1])[::-1]
    if st.has_condenser:
        big_v = jnp.full(n, d_guess * (r_guess + 1.0))
        big_v = big_v.at[0].set(d_guess)
        big_l = r_guess * d_guess + cum_liq
        big_l = big_l.at[n - 1].set(jnp.maximum(f_total - d_guess, 0.05 * f_total))
    elif st.has_reboiler:
        # What leaves the top has come up from the reboiler, or in with a vapor feed.
        big_v = d_guess - (jnp.sum(f_vap) - vap_from_below)
        big_l = cum_liq.at[n - 1].set(f_total - d_guess)
    else:
        # The gas can be a small part of the feeds, as in a water scrubber.
        big_v = jnp.maximum(vap_from_below, 1e-3 * f_total)
        big_l = jnp.maximum(cum_liq, 1e-3 * f_total)
    least = 0.02 * f_total if refine_t else 0.0
    big_l, big_v = jnp.maximum(big_l, least), jnp.maximum(big_v, least)

    s_l, s_v = _draw_ratios(big_l, big_v, theta)

    balanced = st.has_condenser and st.has_reboiler
    coldest, hottest = jnp.asarray(60.0), jnp.asarray(1500.0)
    if balanced:
        # The products bracket the stage temperatures.
        top = theta["traffic"]["distillate"]
        ends = jnp.stack([top / jnp.sum(top), (jnp.sum(f, axis=0) - top) / (f_total - d_guess)])
        start_t = jnp.full(2, theta["t_feed"])
        coldest, hottest = _stage_temperatures(pkg, start_t, p[jnp.array([0, -1])], ends, steps=8)
        if st.condenser == "partial":
            coldest = _flash_temperature(pkg, p[0], ends[0], 1.0)
        coldest, hottest = jnp.minimum(coldest, hottest), jnp.maximum(coldest, hottest)

    def cold_temperature(_: Any = None) -> Array:
        if balanced:
            return jnp.linspace(coldest, hottest, n)
        if refine_t:
            return _stage_temperatures(
                pkg, jnp.full(n, theta["t_feed"]), p, jnp.tile(z, (n, 1)), steps=6
            )
        # The combined feed of an absorber or a stripper has no meaningful bubble point.
        # Its enthalpy balance has one temperature, whatever the feeds' own ones: a hot gas
        # hardly warms the liquid that it meets.
        brought = jnp.sum(theta["hf"] + theta["q"]) / f_total
        return jnp.full(n, _mixed_temperature(pkg, jnp.mean(p), z, brought))

    if "t" in guess:
        t = jnp.asarray(guess["t"], dtype=float)
        if "_use_profile" in guess:
            t = jax.lax.cond(guess["_use_profile"] > 0.5, lambda _: t, cold_temperature, None)
    else:
        t = cold_temperature()

    def traffic(t: Array, x: Array, y: Array, before: _Traffic) -> _Traffic:
        """Flows that close the energy balance from the condenser down to each stage."""
        h_l = jax.vmap(lambda a, b, z: pkg.enthalpy(a, b, z, phase="liquid"))(t, p, x)[:-1]
        h_v = jax.vmap(lambda a, b, z: pkg.enthalpy(a, b, z, phase="vapor"))(t, p, y)[1:]
        fed = jnp.cumsum(jnp.sum(f, axis=1))[:-1]
        brought = jnp.cumsum(theta["hf"] + theta["q"])[:-1] - fed * h_l
        latent = jnp.maximum(h_v - h_l, 0.1 * _H_MOLAR_SCALE)
        carried = brought - d_guess * (h_l[0] - h_l)
        per_cooling = d_guess * latent[0]
        least = jnp.max(_LEAST_VAPOR * f_total * latent + carried) / per_cooling - 1.0
        ratio = jnp.maximum(jnp.minimum(least, 1e3), r_guess)
        vapor = ((ratio + 1.0) * per_cooling - carried) / latent
        vapor = jnp.clip(vapor, 0.02 * f_total, 3.0 * (ratio + 1.0) * d_guess + f_total)
        liquid = jnp.maximum(vapor + fed - d_guess, 0.02 * f_total)
        after = _Traffic(
            before.liquid.at[:-1].set(liquid).at[0].set(ratio * d_guess),
            before.vapor.at[1:].set(vapor),
            ratio,
        )
        sound = jnp.all(jnp.isfinite(vapor)) & jnp.isfinite(ratio)
        return jax.tree_util.tree_map(partial(jnp.where, sound), after, before)

    def stripping(t: Array, x: Array, y: Array, before: _Traffic) -> _Traffic:
        """Flows that close the energy balance from the top vapor down to each stage.

        The vapor from a reboiler also heats the feed on its way down, which can take
        several times as much as what leaves the top.
        """
        h_l = jax.vmap(lambda a, b, z: pkg.enthalpy(a, b, z, phase="liquid"))(t, p, x)[:-1]
        h_v = jax.vmap(lambda a, b, z: pkg.enthalpy(a, b, z, phase="vapor"))(t, p, y)
        fed = jnp.cumsum(jnp.sum(f, axis=1))[:-1]
        brought = jnp.cumsum(theta["hf"] + theta["q"])[:-1] - fed * h_l
        latent = jnp.maximum(h_v[1:] - h_l, 0.1 * _H_MOLAR_SCALE)
        vapor = (d_guess * (h_v[0] - h_l) - brought) / latent
        vapor = jnp.clip(vapor, 0.02 * f_total, 20.0 * f_total)
        liquid = jnp.maximum(vapor + fed - d_guess, 0.02 * f_total)
        after = _Traffic(
            before.liquid.at[:-1].set(liquid), before.vapor.at[1:].set(vapor), before.ratio
        )
        sound = jnp.all(jnp.isfinite(vapor))
        return jax.tree_util.tree_map(partial(jnp.where, sound), after, before)

    def liquid_part(t: Array, held: Array, share: Array) -> Array:
        """Liquid that a stage's contents leave when the given fraction vaporizes."""

        def one(tj: Array, pj: Array, zj: Array, b: Array) -> Array:
            liquid = zj / (1.0 - b + b * pkg.k_seed(tj, pj, zj))
            k = _k_estimate(pkg, tj, pj, liquid / jnp.sum(liquid))
            liquid = zj / (1.0 - b + b * k)
            return liquid / jnp.sum(liquid)

        return jax.vmap(one)(t, p, held, share)

    def sweep(_: int, state: tuple[Array, Array, _Traffic]) -> tuple[Array, Array, _Traffic]:
        t, x, flow = state
        k = jax.vmap(lambda tj, pj, xj: _k_estimate(pkg, tj, pj, xj))(t, p, x)
        if st.condenser == "total":
            k = k.at[0].set(jnp.ones(c))
        # Tridiagonal component balances with v_ji = K_ji (V_j / L_j) l_ji.
        ratio = k * (flow.vapor / flow.liquid)[:, None]
        l_new = []
        for i in range(c):
            diag = -((1.0 + s_l) + (1.0 + s_v) * ratio[:, i])
            upper = ratio[1:, i]  # coefficient of l_{j+1}
            a = jnp.diag(diag) + jnp.diag(jnp.ones(n - 1), -1) + jnp.diag(upper, 1)
            l_new.append(jnp.linalg.solve(a, -f[:, i]))
        l_mat = jnp.clip(jnp.stack(l_new, axis=1), _FLOW_FLOOR, None)
        x = l_mat / jnp.sum(l_mat, axis=1)[:, None]
        if refine_t:
            # The flows and contents of a stage set its temperature. The boiling point of
            # its liquid alone doesn't exist if the liquid holds too much of a gas.
            held = l_mat * (1.0 + ratio)
            share = flow.vapor / (flow.vapor + flow.liquid)
            if st.condenser == "total":
                held, share = held.at[0].set(l_mat[0]), share.at[0].set(0.0)
            held = held / jnp.sum(held, axis=1)[:, None]
            t = _stage_temperatures(pkg, t, p, held, share)
            t = jnp.clip(t, coldest - 10.0, hottest + 10.0)
            x = liquid_part(t, held, share)
        if st.has_reboiler:
            y = k * x
            close = traffic if balanced else stripping
            flow = close(t, x, y / jnp.sum(y, axis=1)[:, None], flow)
        return t, x, flow

    # Keep initialization loops compact: unrolling the nested EOS derivatives
    # duplicates large graphs and can exhaust a cold CI runner during compilation.
    start = _Traffic(big_l, big_v, r_guess)
    x = jnp.tile(z, (n, 1))
    if refine_t:
        share = big_v / (big_v + big_l)
        if st.condenser == "total":
            share = share.at[0].set(0.0)
        t = _stage_temperatures(pkg, t, p, x, share, steps=6)
        x = liquid_part(t, x, share)
    swept, x_swept, flow = jax.lax.fori_loop(0, _SWEEPS, sweep, (t, x, start))

    def profile(t: Array, x: Array, traffic: _Traffic) -> Array:
        k = jax.vmap(lambda tj, pj, xj: _k_estimate(pkg, tj, pj, xj))(t, p, x)
        if st.condenser == "total":
            k = k.at[0].set(jnp.ones(c))
        y = k * x
        y = y / jnp.sum(y, axis=1)[:, None]
        l_mat = jnp.clip(x * traffic.liquid[:, None], _FLOW_FLOOR, None)
        v_mat = jnp.clip(y * traffic.vapor[:, None], _FLOW_FLOOR, None)
        # The equations are linear in the duties, so any start will do.
        idle = jnp.asarray(0.0)
        return _pack(jnp.log(l_mat), jnp.log(v_mat), t, idle, idle, st)

    starts = jax.tree_util.tree_map(
        lambda a, b: jnp.stack([a, b]), (swept, x_swept, flow), (t, x, start)
    )
    best, plain = jax.vmap(profile)(*starts)
    if st.has_reboiler and not st.has_condenser:
        plain = profile(*_barely_boiled(pkg, theta, jnp.sum(f_vap), flow))
        # The first one to try depends on how much vapor rises inside the column.
        calm = (jnp.sum(f_vap) > 0.0) & (d_guess - jnp.sum(f_vap) < 0.1 * jnp.sum(f_liq))
        best, plain = jnp.where(calm, plain, best), jnp.where(calm, best, plain)
    return best, plain, flow.ratio


def _structured_system(st: _Structure, theta: dict[str, Any]) -> tuple[Any, ...]:
    """Order stage unknowns and place endpoint duties inside the chain.

    A total condenser's local energy row is dependent on its material rows
    when the condenser duty is held outside the block. Exchange that duty
    with one endpoint flow unknown; do the analogous exchange at the reboiler.
    The displaced flow unknowns form the small border. No equation is changed.
    """
    n, c = st.n, st.c
    b = 2 * c + 1
    border = int(st.has_condenser) + int(st.has_reboiler)
    ordering = tuple(
        i
        for stage in range(n)
        for i in (
            *range(stage * c, (stage + 1) * c),
            *range(n * c + stage * c, n * c + (stage + 1) * c),
            2 * n * c + stage,
        )
    ) + tuple(range(n * b, n * b + border))
    rows = jnp.asarray(ordering)
    columns = rows
    pivot = jnp.argmax(jnp.sum(theta["f"], axis=0))
    edge = n * b
    if st.has_condenser:
        endpoint = c + pivot
        displaced = columns[endpoint]
        columns = columns.at[endpoint].set(edge).at[edge].set(displaced)
        edge += 1
    if st.has_reboiler:
        endpoint = (n - 1) * b + pivot
        displaced = columns[endpoint]
        columns = columns.at[endpoint].set(edge).at[edge].set(displaced)
    inverse = jnp.argsort(columns)
    scales = jnp.ones(st.n_unknowns).at[n * b :].set(theta["f_total"] * _H_MOLAR_SCALE)
    scales = jax.lax.stop_gradient(scales[columns])
    layout = BlockLayout(n, b, border)

    def encode(u: Array) -> Array:
        return u[columns] / scales

    def decode(v: Array) -> Array:
        return (v * scales)[inverse]

    def residual(v: Array, th: Any) -> Array:
        # Custom derivative callbacks must close over static structure only.
        # Dynamic coordinate data travels in theta, never in a cached closure.
        original = (v * th["_column_scales"])[jnp.argsort(th["_column_columns"])]
        return _residuals(original, th, st)[jnp.asarray(ordering)]

    def specifications(v: Array, th: Any) -> Array:
        un = _unpack((v * th["_column_scales"])[jnp.argsort(th["_column_columns"])], st)
        return _spec_rows(un, jnp.exp(un.ln_l), jnp.exp(un.ln_v), th, st)

    def jacobian(v: Array, th: Any) -> Any:
        return layout.linearize(residual, v, th, specifications)

    return encode, decode, residual, jacobian, rows, columns, scales


class _Scan(NamedTuple):
    """A search along the columns that meet the first of two specifications.

    The place of a column is the logarithm of its reflux ratio, or that of the ratio of its
    distillate to the rest of its feed.
    """

    side: Array  # 0 before the search, 1 on its first side, and 2 on the other one
    place: Array  # where the next column is
    stride: Array  # signed distance between places
    near: Array  # place of `accepted`, and what it makes of the other specification
    far: Array  # the same for a column on the other side of the target, if there's one
    first: Array  # the relaxed column
    start: Array  # its place and what it makes
    back: Array  # the stride that this side began with
    closest: Array  # the column that comes closest to the target
    miss: Array  # how far off that one is
    calm: Array  # whether the next column is relaxed, after Newton's method alone failed
    spent: Array  # iterations toward the next column


class _March(NamedTuple):
    """Progress of a column from its starting profile to its specifications."""

    u: Array
    accepted: Array  # the last converged column, or the starting profile
    relaxing: Array
    restarted: Array  # whether the first starting profile failed
    relaxed: Array  # whether `accepted` is a converged column
    rate: Array  # inverse of the relaxation step
    origin: Array  # what the relaxed column makes of the specified quantities
    reached: Array  # share of the way from there to the specifications
    goal: Array
    stride: Array
    tries: Array  # Newton steps taken toward the goal
    iterations: Array
    volume: Array  # share of the reacting volume that the relaxed column has
    hot: Array  # whether the path starts from converted feeds
    floor: Array  # largest residual at `u` if rounding keeps it above the tolerance
    top: Array  # distillate rate of the relaxed column
    kept: Array  # distillate rate of `accepted`
    low: Array  # largest rate known to be too small for the specification, and its value
    high: Array  # smallest rate known to be too large for the specification, and its value
    scan: _Scan
    shift: Array  # how many other reflux ratios have been tried
    done: Array
    failed: Array


def _system(st: _Structure, theta: dict[str, Any], linear_solver: str) -> tuple[Any, ...]:
    """The equations of a column in the coordinates of its linear solver.

    Returns the maps to and from those coordinates, the residual and its Jacobian there,
    the original number of each equation, and what the residual needs in ``theta``.
    """
    if linear_solver == "block":
        *system, columns, scales = _structured_system(st, theta)
        return *system, {"_column_columns": columns, "_column_scales": scales}

    def same(u: Array) -> Array:
        return u

    def residual(u: Array, th: Any) -> Array:
        return _residuals(u, th, st)

    def jacobian(u: Array, th: Any) -> Any:
        return DenseJacobian(jax.jacfwd(residual)(u, th))

    return same, same, residual, jacobian, jnp.arange(st.n_unknowns), {}


@partial(compile_kernel, static_argnames=("st", "linear_solver"))
@share_kernels
def _attach_derivative(
    u: Array, theta: dict[str, Any], converged: Array, st: _Structure, linear_solver: str
) -> Array:
    """Give a converged column the derivative that its equations imply.

    This is apart from `_solve` so that a gradient doesn't compile the solver again.
    """
    detached = jax.lax.stop_gradient(theta)
    encode, decode, residual, jacobian, _, extra = _system(st, detached, linear_solver)
    root = implicit_solution(residual, encode(u), {**theta, **extra}, converged, jacobian)
    return decode(root)


@partial(jax.jit, static_argnames=("st", "tol", "max_iter", "linear_solver"))
@share_kernels
def _solve(
    theta: dict[str, Any],
    feeds: list[Stream],
    hints: dict[str, Any],
    st: _Structure,
    tol: float,
    max_iter: int,
    linear_solver: str = "block",
) -> tuple[Array, SolveReport]:
    """Converge the MESH system; compiled once per column *structure*.

    Newton's method on the full system only converges from a profile that is already
    close, so the solver gets there in two stages:

    1. *Relaxation.* A column with a set reflux ratio and product rate settles into its
       steady state when it runs, whatever it starts from. Implicit steps that grow as
       the changes shrink follow it there. The last steps are plain Newton steps.
    2. *Continuation.* The specified quantities move from their values in that column to
       their targets, and so do side draws that are too large for that column, and
       reacting volumes that would convert it at once. The first attempt goes all the
       way. If Newton's method fails, the stride gets shorter.

    The path of a cold reactive column can end where its reaction takes off. The solver
    then starts again from feeds that have reacted already, which make a hot column, and
    turns them into the real ones before it moves the specifications.

    A full warm start tries the specifications directly first, and so does an absorber or
    a stripper, whose profile is close and which has no specifications.

    Everything that varies between calls (feeds, pressures, spec values, the
    package parameters) is a pytree argument, so a column of the same shape,
    say the same unit evaluated at another point of a recycle iteration or an
    optimization, reuses the compiled solver instead of retracing it. The arguments
    are detached: `_attach_derivative` adds the derivative.
    """
    pkg = theta["pkg"]
    fixed = dict(theta)
    fixed["t_feed"] = sum(fd.total * fd.t for fd in feeds) / fixed["f_total"]
    known = hints.get("distillate_rate")
    top = _distillate_estimate(pkg, fixed, known, st)
    rate = jnp.sum(top) if known is None else known
    if st.reacting:
        # A reaction can make more moles than are fed, but it's slow in the first column.
        rate = jnp.clip(rate, 0.05 * fixed["f_total"], 0.95 * fixed["f_total"])
    if known is None and st.seeks_rate:
        rate = _boiled_off(pkg, fixed, feeds, st)
    ratio = hints.get("reflux_ratio", jnp.asarray(1.5))
    if "reflux_ratio" not in hints and known is not None and not st.has_reboiler:
        # Without a reboiler, the condenser returns what's left of the vapor that was fed.
        vapor = fixed["f_total"] - _liquid_fed(pkg, feeds)
        ratio = jnp.clip(vapor / rate - 1.0, 0.1, 100.0)
    if "reflux_rate" in st.spec_kinds:
        ratio = fixed["specs"][st.spec_kinds.index("reflux_rate")] / rate
    fixed["traffic"] = {
        "distillate": top * rate / jnp.sum(top),
        "distillate_rate": rate,
        "reflux_ratio": ratio,
    }

    start = {**fixed, "draws": _sustainable_draws(fixed, ratio, st)}
    converted: dict[str, Any] = {}
    heats = jnp.asarray(False)
    if st.reacting:
        converted = _converted_feeds(fixed)
        heats = jnp.sum(converted["hf"]) > jnp.sum(fixed["hf"])
        burnt = {**start, **converted}
        top = _distillate_estimate(pkg, burnt, known, st)
        rate = jnp.clip(jnp.sum(top) if known is None else known, 0.0, 0.95 * burnt["f_total"])
        burnt["traffic"] = {
            "distillate": top * rate / jnp.sum(top),
            "distillate_rate": rate,
            "reflux_ratio": ratio,
        }

        def seed(varying: dict[str, Any]) -> tuple[Array, Array, Array]:
            return _seed(pkg, st, {**start, **varying}, feeds, {})

        # One loop over both columns compiles only once.
        varying = ("f", "hf", "f_total", "traffic")
        pair = [{name: th[name] for name in varying} for th in (start, burnt)]
        seeds = jax.lax.map(seed, jax.tree_util.tree_map(lambda *a: jnp.stack(a), *pair))
        cold_seed, hot_seed = (tuple(part[i] for part in seeds) for i in (0, 1))
        converted["traffic"] = {**burnt["traffic"], "reflux_ratio": hot_seed[2]}

    def cold(_: Any = None) -> tuple[Array, Array, Array]:
        if st.reacting and "t" not in hints:
            return cold_seed
        return _seed(pkg, st, start, feeds, hints)

    warm = jnp.asarray(False)
    if "liquid" in hints and "vapor" in hints:
        warm = hints.get("_use_profile", jnp.asarray(1.0)) > 0.5
        profile = _pack(
            jnp.log(jnp.maximum(hints["liquid"], 1e-300)),
            jnp.log(jnp.maximum(hints["vapor"], 1e-300)),
            hints["t"],
            hints["condenser_duty"],
            hints["reboiler_duty"],
            st,
        )
        u0, plain, ratio = (
            jax.lax.cond(warm, lambda _: (profile, profile, ratio), cold, None)
            if "_use_profile" in hints
            else (profile, profile, ratio)
        )
    else:
        u0, plain, ratio = cold()
    if st.scans is not None and "reflux_ratio" in st.spec_kinds:
        # A feed with a lot of vapor needs more reflux than an estimated product rate gives.
        # The specified ratio returns as much of it from a larger product.
        given = fixed["specs"][st.spec_kinds.index("reflux_ratio")]
        larger = rate * (ratio + 1.0) / (given + 1.0)
        enough = (ratio > given) & (larger < 0.95 * fixed["f_total"])
        fixed["traffic"]["distillate_rate"] = jnp.where(enough, larger, rate)
        ratio = jnp.where(enough, given, ratio)
    fixed["traffic"]["reflux_ratio"] = ratio
    hot_starts = hot_seed[:2] if st.reacting else (u0, plain)
    # An absorber or a stripper has no specifications to reach, and starts close to its
    # solution, so it needs neither stage unless Newton's method fails.
    direct = not (st.has_condenser or st.has_reboiler or st.reacting)

    flows = 2 * st.n * st.c
    is_flow = jnp.arange(u0.size) < flows
    is_t = (jnp.arange(u0.size) >= flows) & (jnp.arange(u0.size) < flows + st.n)
    lower = jnp.where(is_flow, -700.0, jnp.where(is_t, 50.0 / _T_SCALE, -jnp.inf))
    upper = jnp.where(is_flow, 700.0, jnp.where(is_t, 2000.0 / _T_SCALE, jnp.inf))

    encode, decode, residual, jacobian, rows, extra = _system(st, fixed, linear_solver)
    fixed = {**fixed, **extra}

    zero, one = jnp.asarray(0.0), jnp.asarray(1.0)
    targets = _spec_goals(fixed, st)
    first_draws = _sustainable_draws(fixed, fixed["traffic"]["reflux_ratio"], st)

    first_volume = _calm_volume(u0, fixed, st)

    def composition(u: Array) -> Array:
        return jax.nn.softmax(_unpack(u, st).ln_l, axis=1)

    def measures(u: Array, th: dict[str, Any]) -> Array:
        un = _unpack(u, st)
        return _spec_measures(un, jnp.exp(un.ln_l), jnp.exp(un.ln_v), th, st)

    def settle(u: Array) -> Array:
        """Bring each stage to the boiling point of its liquid."""
        un = _unpack(u, st)
        x = jax.nn.softmax(un.ln_l, axis=1)
        t = _stage_temperatures(fixed["pkg"], un.t, fixed["p"], x, steps=3)
        t = jnp.where(jnp.isfinite(t), t, un.t)
        if st.subcooled:
            t = t.at[0].set(un.t[0])
        return u.at[flows : flows + st.n].set(t / _T_SCALE)

    def equations(m: _March) -> dict[str, Any]:

        def along(origin: Array, target: Array, share: Array) -> Array:
            return jnp.where(share < 1.0, origin + share * (target - origin), target)

        # A hot column gets its volume and the real feeds on the first half of the way, and
        # its specifications on the second half.
        first = jnp.where(m.hot, jnp.minimum(2.0 * m.goal, 1.0), m.goal)
        ahead = jnp.where(m.hot, jnp.maximum(2.0 * m.goal - 1.0, 0.0), m.goal)
        goals = along(m.origin, targets, ahead)
        rate = jnp.where(m.relaxing & ((m.scan.side == 0) | m.scan.calm), m.rate, 0.0)
        share = jnp.where(m.relaxing, 0.0, ahead)
        draws = {
            name: along(easy, fixed["draws"][name], share) for name, easy in first_draws.items()
        }
        path = {"relaxing": m.relaxing, "goals": goals, "rate": rate}
        changed: dict[str, Any] = {"draws": draws, "path": path}
        if st.seeks_rate:
            changed["traffic"] = {**fixed["traffic"], "distillate_rate": m.top}
        if st.scans is not None:
            ratio, top = fixed["traffic"]["reflux_ratio"], fixed["traffic"]["distillate_rate"]
            if by_rate:
                there = fixed["f_total"] * jax.nn.sigmoid(m.scan.place)
                top = jnp.where(m.scan.side > 0, there, top)
            else:
                ratio = jnp.where(m.scan.side > 0, jnp.exp(m.scan.place), ratio)
            changed["traffic"] = {
                **fixed["traffic"],
                "reflux_ratio": ratio,
                "distillate_rate": top,
            }
        if st.restarts:
            ratio = fixed["traffic"]["reflux_ratio"] * reflux_factors[m.shift]
            changed["traffic"] = {**fixed["traffic"], "reflux_ratio": ratio}
        if st.reacting:
            # A fast reaction reaches equilibrium long before the full volume, so equal
            # steps in the logarithm of the volume are about equally hard.
            first = jnp.where(m.relaxing, 0.0, first)
            changed["reaction_volumes"] = fixed["reaction_volumes"] * m.volume ** (1.0 - first)
            # Where the reaction is fast, the reactants are traces that grow with their feeds,
            # so the steps are equal in the logarithm of the unreacted share, too.
            real = (_UNREACTED ** (1.0 - first) - _UNREACTED) / (1.0 - _UNREACTED)
            real = jnp.where(m.hot & (first < 1.0), real, 1.0)
            for name in ("f", "hf", "f_total"):
                changed[name] = along(converted[name], fixed[name], real)
            changed["traffic"] = jax.tree_util.tree_map(
                partial(jnp.where, m.hot), converted["traffic"], fixed["traffic"]
            )
        return {**fixed, **changed}

    def restart(m: _March) -> _March:
        """Start again from a column with another reflux ratio, and keep the closest one."""
        miss = jnp.max(jnp.abs(measures(m.accepted, fixed) - targets))
        nearer = m.relaxed & (miss < m.scan.miss)
        closest = jnp.where(nearer, m.accepted, m.scan.closest)
        least = jnp.where(nearer, miss, m.scan.miss)
        last = m.shift + 1 >= reflux_factors.size
        return m._replace(
            u=closest,
            accepted=closest,
            relaxing=jnp.asarray(True),
            restarted=jnp.asarray(True),
            rate=jnp.asarray(1e-2),
            reached=zero,
            goal=one,
            stride=one,
            tries=jnp.asarray(0),
            shift=jnp.minimum(m.shift + 1, reflux_factors.size - 1),
            failed=last,
            scan=m.scan._replace(closest=closest, miss=least),
        )

    def arrive(m: _March, th: dict[str, Any]) -> _March:
        """Go on from a converged column: to the specifications, or closer to them."""
        whole = jnp.where(m.hot, 0.5, 1.0)
        stride = jnp.where(m.relaxing, whole, jnp.where(m.tries <= 5, 3.0, 1.5) * m.stride)
        reached = jnp.where(m.relaxing, 0.0, m.goal)
        if st.seeks_rate:
            made = measures(m.u, th)[0]
            here = jnp.stack([m.top, made])
            m = m._replace(
                kept=jnp.where(m.relaxing, m.top, m.kept),
                low=jnp.where(m.relaxing & (made < targets[0]), here, m.low),
                high=jnp.where(m.relaxing & (made >= targets[0]), here, m.high),
            )
        after = m._replace(
            accepted=m.u,
            origin=jnp.where(m.relaxing, measures(m.u, th), m.origin),
            done=~m.relaxing & (m.goal >= 1.0),
            relaxing=jnp.asarray(False),
            relaxed=jnp.asarray(True),
            reached=reached,
            stride=stride,
            goal=jnp.minimum(reached + stride, 1.0),
            tries=jnp.asarray(0),
            floor=jnp.where(m.relaxing | (m.goal < 1.0), 0.0, m.floor),
        )
        return after if st.scans is None else survey(m, after, measures(m.u, th)[sought])

    by_rate = "reflux_ratio" in st.spec_kinds
    reflux_factors = jnp.asarray((1.0, *_OTHER_REFLUX))
    sought = st.scans or 0
    target = zero if st.scans is None else targets[sought]

    def locate(u: Array) -> Array:
        """The place of a column in a search."""
        un = _unpack(u, st)
        top = jnp.sum(jnp.exp(un.ln_v[0]))
        if by_rate:
            return jnp.log(top) - jnp.log(jnp.maximum(fixed["f_total"] - top, 1e-9 * top))
        return jnp.log(jnp.sum(jnp.exp(un.ln_l[0]))) - jnp.log(top)

    def begin(m: _March) -> _March:
        """Search on one side, then on the other one, and then give up.

        The path came closer to the target, so go on in its direction from its last column.
        The target can also be on the other side of the relaxed column.
        """
        scan = m.scan
        opens = scan.side == 0
        last = jnp.stack([locate(m.accepted), measures(m.accepted, fixed)[sought]])
        way = jnp.where(locate(m.u) < scan.start[0], -_FIRST_LEAP, _FIRST_LEAP)
        way = jnp.where(opens, way, -scan.back)
        near = jnp.where(opens, last, scan.start)
        u = jnp.where(opens, m.accepted, scan.first)
        return m._replace(
            u=u,
            accepted=u,
            relaxing=jnp.asarray(True),
            goal=one,
            stride=one,
            tries=jnp.asarray(0),
            failed=scan.side >= 2,
            scan=scan._replace(
                side=scan.side + 1,
                back=way,
                near=near,
                stride=way,
                place=near[0] + way,
                calm=jnp.asarray(False),
                spent=jnp.asarray(0),
            ),
        )

    def attempt(m: _March) -> _March:
        """Leave a side from its closest column, in case the search stepped over the target."""
        return m._replace(
            u=m.scan.closest,
            accepted=m.scan.closest,
            relaxing=jnp.asarray(False),
            tries=jnp.asarray(0),
        )

    def survey(m: _March, after: _March, made: Array) -> _March:
        """Note a converged column, and move on if the target isn't next to it."""
        scan = m.scan
        here = jnp.stack([jnp.where(scan.side > 0, scan.place, locate(m.u)), made])
        miss = jnp.abs(made - target)
        nearer = miss < scan.miss
        scan = scan._replace(
            closest=jnp.where(nearer, m.u, scan.closest), miss=jnp.where(nearer, miss, scan.miss)
        )
        begun = m.relaxing & (scan.side == 0)
        scan = scan._replace(
            first=jnp.where(begun, m.u, scan.first), start=jnp.where(begun, here, scan.start)
        )
        crossed = (made >= target) != (scan.near[1] >= target)
        far = jnp.where(crossed, scan.near, scan.far)
        between = jnp.isfinite(far[0])
        easy = ~scan.calm & (m.tries <= 4)
        stride = jnp.where(easy, 2.0, 1.0) * scan.stride
        stride = jnp.where(between, scan.stride, stride)
        moved = scan._replace(
            near=here,
            far=far,
            stride=stride,
            place=jnp.clip(
                here[0] + stride, scan.start[0] - _SCAN_REACH, scan.start[0] + _SCAN_REACH
            ),
            calm=jnp.asarray(False),
            spent=jnp.asarray(0),
        )
        # With the target between two columns, go straight to the specifications.
        onward = m._replace(accepted=m.u, tries=jnp.asarray(0), iterations=m.iterations + 1)
        found = m.relaxing & (scan.side > 0)
        after = after._replace(scan=jax.tree_util.tree_map(partial(jnp.where, found), moved, scan))
        onward = onward._replace(scan=moved)
        gone = jnp.abs(here[0] - scan.start[0]) >= _SCAN_REACH
        gone |= (scan.side == 1) & (miss > 1.001 * jnp.abs(scan.near[1] - target))
        onward = jax.tree_util.tree_map(partial(jnp.where, gone), attempt(onward), onward)
        return jax.tree_util.tree_map(partial(jnp.where, found & ~between), onward, after)

    def look(m: _March) -> _March:
        """Go on with a search, or begin one, after a step that failed."""
        scan = m.scan
        begins = scan.side == 0
        between = jnp.isfinite(scan.far[0])
        # A column that's too far from the last one isn't worth insisting on.
        stride = 0.25 * jnp.where(between, scan.place - scan.near[0], scan.stride)
        part = (target - scan.near[1]) / (scan.far[1] - scan.near[1])
        halfway = (0.25 + 0.5 * jnp.clip(part, 0.0, 1.0)) * (scan.far[0] - scan.near[0])
        stride = jnp.where(between & ~m.relaxing, halfway, stride)
        closer = m._replace(
            u=m.accepted,
            relaxing=jnp.asarray(True),
            goal=one,
            stride=one,
            tries=jnp.asarray(0),
            failed=jnp.abs(stride) < 1e-7,
            scan=scan._replace(
                stride=stride,
                place=scan.near[0] + stride,
                calm=jnp.asarray(False),
                spent=jnp.asarray(0),
            ),
        )
        calm = m._replace(
            u=m.accepted,
            rate=jnp.asarray(1e-2),
            tries=jnp.asarray(0),
            scan=scan._replace(calm=jnp.asarray(True), spent=jnp.asarray(0)),
        )
        ends = ~between & (jnp.abs(stride) < 0.01)
        after = jax.tree_util.tree_map(partial(jnp.where, ends), attempt(m), closer)
        leaves = begins | (~between & ~m.relaxing)
        after = jax.tree_util.tree_map(partial(jnp.where, leaves), begin(m), after)
        relax = ~begins & m.relaxing & ~scan.calm
        return jax.tree_util.tree_map(partial(jnp.where, relax), calm, after)

    def step(m: _March, th: dict[str, Any], r: Array) -> _March:
        matrix = jacobian(encode(m.u), th)
        newton = decode(matrix.solve(-r))
        usable = jnp.all(jnp.isfinite(newton))
        newton = jnp.where(usable, newton, 0.0)

        # Each phase's part of a component's flow from a stage.
        share = jax.nn.softmax(m.u[:flows].reshape(2, st.n, st.c), axis=0)

        def move(alpha: Array, linear: Array) -> Array:
            # Two updates agree to first order: a step in the logarithms of the flows, and
            # one that is linear in the flows, as the balances are. In the second one, a
            # component's total on a stage changes linearly, and its split between the
            # phases changes with the logarithms, because its equilibrium does.
            d = alpha * newton
            change = d[:flows].reshape(2, st.n, st.c)
            total = jnp.sum(share * change, axis=0)
            by_flow = jnp.log1p(jnp.maximum(total, -0.999)) + change - total
            d = jnp.where(linear, d.at[:flows].set(by_flow.ravel()), d)
            return jnp.clip(m.u + d, lower, upper)

        def merit(u: Array) -> Array:
            values = residual(encode(u), th)
            if st.reacting:
                # The rate of a fast reaction is a small difference between two large terms,
                # so a good step can add to the balances' residuals. Compare the corrections
                # that the residuals call for instead.
                values = jax.lax.cond(m.relaxing, lambda r: r, matrix.solve, values)
            score = jnp.sum(values * values)
            return jnp.where(jnp.isfinite(score), score, jnp.inf)

        # A search moves from one column to the next without relaxation.
        starting = m.relaxing & ((m.scan.side == 0) | m.scan.calm)
        before = jnp.sum(r * r)
        if st.reacting:
            before = jnp.where(m.relaxing, before, jnp.sum(newton * newton))

        def unsatisfied(state: tuple[Array, Array, Array]) -> Array:
            trial, _, score = state
            shortest = jnp.where(starting, 1, 16)
            both = starting | (trial % 2 == 0)
            return (trial < shortest) & ~(both & (trial > 0) & (score < 0.9 * before))

        def search(state: tuple[Array, Array, Array]) -> tuple[Array, Array, Array]:
            trial, best, score = state
            u = move(0.4 ** (trial // 2), trial % 2 == 0)
            value = merit(u)
            better = (trial == 0) | (value < score)
            return trial + 1, jnp.where(better, u, best), jnp.where(better, value, score)

        _, u, score = jax.lax.while_loop(
            unsatisfied, search, (jnp.asarray(0), m.u, jnp.asarray(jnp.inf))
        )

        def relax(_: None) -> _March:
            # The column's own dynamics are stable, so its residual may grow for a while.
            # Only a step that changes the profile too much is taken again.
            change = jnp.maximum(
                jnp.max(jnp.abs(composition(u) - composition(m.u))) / _RELAX_X,
                jnp.max(jnp.abs(jnp.where(is_t, newton, 0.0))) * _T_SCALE / _RELAX_T,
            )
            # The relative changes of each phase's total flow.
            each = jax.nn.softmax(m.u[:flows].reshape(share.shape), axis=2)
            totals = jnp.sum(each * newton[:flows].reshape(share.shape), axis=2)
            flow_change = jnp.max(jnp.abs(totals))
            good = usable & jnp.isfinite(score) & (change <= 2.0) & (flow_change <= 20.0)
            faster = m.rate / jnp.clip(1.0 / jnp.maximum(change, 1e-9), 0.3, 10.0)
            rate = jnp.where(good, faster, jnp.maximum(10.0 * m.rate, 1e-4))
            # The temperatures of a long step miss the boiling points of its liquid.
            settled = jax.lax.cond(change > 0.3, settle, lambda w: w, u)
            # Holding the liquid back harder doesn't help if the temperatures and the vapor
            # flows are inconsistent with it, so go part of the way toward the ones that are.
            damped = ~good & usable & (m.rate >= _HELD) & (m.tries < _DAMPED_STEPS)
            part = move(1.0 / jnp.maximum(jnp.maximum(change, flow_change), 1.0), jnp.asarray(True))
            tries = jnp.where(good, 0, jnp.where(damped, m.tries + 1, m.tries))
            stuck = rate > 1e9
            # A reaction can also run away while the column starts up, or light and go out
            # again and again.
            cycles = ~m.relaxed & (m.iterations >= max_iter // 3)
            ignite = st.reacting & ~m.hot & ((stuck & m.restarted) | (cycles & heats))
            again = stuck & ~m.restarted & ~ignite
            second = jnp.where(m.hot, hot_starts[1], plain)
            u_next = jnp.where(good, settled, jnp.where(damped, part, m.u))
            if st.seeks_rate:
                # A new rate that's too far from the last column's isn't worth insisting on.
                far = m.relaxed & ~good & (m.rate > 1.0)
                nearer = m.kept + 0.25 * (m.top - m.kept)
                tiny = jnp.abs(nearer - m.kept) < 1e-6 * fixed["f_total"]
                back = m._replace(u=m.accepted, top=nearer, rate=jnp.asarray(1e-6), failed=tiny)
            after = m._replace(
                u=jnp.where(ignite, hot_starts[0], jnp.where(again, second, u_next)),
                rate=jnp.where(again | ignite, 1e-6, jnp.where(damped, m.rate, rate)),
                tries=jnp.where(again | ignite, 0, tries),
                hot=m.hot | ignite,
                restarted=(m.restarted | again) & ~ignite,
                failed=stuck & m.restarted & ~ignite,
            )
            if st.seeks_rate:
                after = jax.tree_util.tree_map(partial(jnp.where, far), back, after)
            if st.scans is not None:
                lost = m.scan.calm & ((rate > 1e3) | (m.scan.spent >= 25))
                after = jax.tree_util.tree_map(partial(jnp.where, lost), look(m), after)
            if st.restarts:
                lost = after.failed & m.relaxed
                after = jax.tree_util.tree_map(partial(jnp.where, lost), restart(m), after)
            return after

        def track(_: None) -> _March:
            tries = m.tries + 1
            good = usable & (score < before) & (tries < jnp.where(m.scan.side > 0, 6, 15))
            stride = 0.25 * m.stride
            retry = m._replace(
                u=m.accepted,
                # A warm start that fails goes through the relaxed column after all.
                relaxing=~m.relaxed,
                stride=stride,
                goal=jnp.where(m.relaxed, jnp.minimum(m.reached + stride, 1.0), 1.0),
                tries=jnp.asarray(0),
                failed=m.relaxed & (stride < 1e-3),
            )
            # The path of a cold reactive column ends where its reaction takes off. The hot
            # column beyond has converted its feeds, so go there first and come back.
            ignite = st.reacting & ~m.hot & retry.relaxed & (stride < 0.03)
            retry = retry._replace(
                u=jnp.where(ignite, hot_starts[0], retry.u),
                hot=m.hot | ignite,
                relaxing=retry.relaxing | ignite,
                relaxed=retry.relaxed & ~ignite,
                restarted=m.restarted & ~ignite,
                rate=jnp.where(ignite, 1e-6, m.rate),
                stride=jnp.where(ignite, 1.0, stride),
                goal=jnp.where(ignite, 1.0, retry.goal),
                failed=retry.failed & ~ignite,
            )
            if st.seeks_rate:
                # Where a little boilup changes the product a lot, steps in the boilup fail,
                # but a column with a set rate still converges. So search for the rate.
                width = m.high[0] - m.low[0]
                part = (targets[0] - m.low[1]) / (m.high[1] - m.low[1])
                part = jnp.where(jnp.isfinite(part), 0.25 + 0.5 * jnp.clip(part, 0.0, 1.0), 0.5)
                retry = m._replace(
                    u=m.accepted,
                    relaxing=jnp.asarray(True),
                    restarted=m.restarted | m.relaxed,
                    rate=jnp.asarray(1e-6),
                    top=jnp.where(m.relaxed, m.low[0] + part * width, m.top),
                    goal=one,
                    stride=one,
                    tries=jnp.asarray(0),
                    failed=m.relaxed & (width < 1e-6 * fixed["f_total"]),
                )
            if st.scans is not None:
                # The specified quantity can turn around on the way to its target, and there
                # the path ends. A column with a set rate and ratio still converges, though.
                search = (m.scan.side > 0) | (m.relaxed & (stride < 0.1))
                retry = jax.tree_util.tree_map(partial(jnp.where, search), look(m), retry)
            if st.restarts:
                retry = jax.tree_util.tree_map(partial(jnp.where, retry.failed), restart(m), retry)
            return jax.tree_util.tree_map(
                partial(jnp.where, good), m._replace(u=u, tries=tries), retry
            )

        m = m._replace(scan=m.scan._replace(spent=m.scan.spent + 1))
        after = jax.lax.cond(starting, relax, track, None)
        if st.reacting:
            # Newton's method can't improve a column that it would hardly change.
            worst = jnp.max(jnp.abs(r))
            exact = ~m.relaxing & usable & (jnp.max(jnp.abs(newton)) <= tol) & (worst <= 1e3 * tol)
            after = jax.tree_util.tree_map(
                partial(jnp.where, exact), m._replace(floor=worst), after
            )
        return after._replace(iterations=m.iterations + 1)

    def cond(m: _March) -> Array:
        return ~m.done & ~m.failed & (m.iterations <= max_iter)

    def body(m: _March) -> _March:
        th = equations(m)
        r = residual(encode(m.u), th)
        close = jnp.max(jnp.abs(r)) <= jnp.maximum(tol, m.floor)
        spent = m._replace(failed=jnp.asarray(True))
        return jax.lax.cond(
            close,
            lambda _: arrive(m, th),
            lambda _: jax.lax.cond(
                m.iterations < max_iter, lambda _: step(m, th, r), lambda _: spent, None
            ),
            None,
        )

    march = jax.lax.while_loop(
        cond,
        body,
        _March(
            u=u0,
            accepted=u0,
            relaxing=~(warm | direct),
            restarted=jnp.asarray(False),
            relaxed=jnp.asarray(False),
            rate=jnp.asarray(1e-6),
            origin=targets,
            reached=zero,
            goal=one,
            stride=one,
            tries=jnp.asarray(0),
            iterations=jnp.asarray(0),
            volume=first_volume,
            hot=jnp.asarray(False),
            floor=zero,
            top=rate,
            kept=rate,
            low=jnp.stack([fixed["f_total"] - _liquid_fed(pkg, feeds), jnp.asarray(jnp.nan)]),
            high=jnp.stack([fixed["f_total"], jnp.asarray(jnp.nan)]),
            shift=jnp.asarray(0),
            scan=_Scan(
                side=jnp.asarray(0),
                place=zero,
                stride=zero,
                near=jnp.full(2, jnp.nan),
                far=jnp.full(2, jnp.nan),
                first=u0,
                start=jnp.full(2, jnp.nan),
                back=zero,
                closest=u0,
                miss=jnp.asarray(jnp.inf),
                calm=jnp.asarray(False),
                spent=jnp.asarray(0),
            ),
            done=jnp.asarray(False),
            failed=jnp.asarray(False),
        ),
    )
    kept = jnp.where(march.scan.side > 0, march.scan.closest, march.accepted)
    best = encode(jnp.where(march.done | ~march.relaxed, march.u, kept))
    failure = jnp.where(
        march.iterations >= max_iter, SolveStatus.MAX_ITERATIONS, SolveStatus.STALLED
    )
    # A little more, because the profile goes back and forth between two coordinates.
    allowed = jnp.maximum(tol, jnp.where(march.done, 2.0 * march.floor, 0.0))
    report = residual_report(residual(best, fixed), allowed, iterations=march.iterations)
    report = report._replace(
        status=jnp.where(report.status == SolveStatus.MAX_ITERATIONS, failure, report.status),
        worst_equation=rows[report.worst_equation],
    )
    return decode(best), report


# --------------------------------------------------------------------------- #
# Public solver
# --------------------------------------------------------------------------- #


#: The specifications of a component in a product.
_PRODUCT_SPECS = ("mole_fraction", "recovery", "component_flow")


def _check_spec(spec: ColumnSpec, n_draws: int) -> None:
    """Reject a specification that names nothing in the column."""
    if spec.kind not in COLUMN_SPECS:
        known = ", ".join(COLUMN_SPECS)
        raise ValueError(f"unknown column spec kind {spec.kind!r}; choose from {known}")
    if spec.kind == "stage_temperature" and spec.stage is None:
        raise ValueError("a stage_temperature specification needs its stage")
    if spec.kind in _PRODUCT_SPECS:
        if spec.component is None:
            raise ValueError(f"a {spec.kind} specification needs its component")
        products = ["distillate", "bottoms", *(f"draw:{k}" for k in range(n_draws))]
        if spec.product not in products:
            raise ValueError(f"there's no product {spec.product!r} among {', '.join(products)}")


def _check_request(theta: dict[str, Any], st: _Structure) -> None:
    """Reject values that no column can have. Traced values pass."""

    def known(value: Array) -> bool:
        return not isinstance(value, jax.core.Tracer)

    if known(theta["p"]) and not bool(jnp.all(theta["p"] > 0.0)):
        raise ValueError("the column pressure must be positive")
    if known(theta["p"]) and float(theta["p"][-1]) < float(theta["p"][0]):
        raise ValueError(f"{COLUMN_PRESSURE_FALLS}; p_bottom must be at least p_top")
    if known(theta["eta"]) and not bool(jnp.all((theta["eta"] > 0.0) & (theta["eta"] <= 1.0))):
        raise ValueError("the stage efficiency must be above 0 and at most 1")
    draws = theta["draws"]
    if any(known(draw) and bool(jnp.any(draw < 0.0)) for draw in draws.values()):
        raise ValueError("a side draw can't be negative")
    drawn = jnp.sum(draws["liquid_rate"] + draws["vapor_rate"])
    described = list(zip(st.spec_kinds, st.spec_components, st.spec_products, strict=True))
    if len(set(zip(described, st.spec_stages, strict=True))) < len(described):
        raise ValueError("the two specifications set the same quantity")
    rates = {"distillate_rate", "bottoms_rate"}
    if rates == set(st.spec_kinds) and not st.draws_by_ratio and not st.reacting:
        raise ValueError(
            "distillate_rate and bottoms_rate say the same thing, because the products add up "
            "to the feed; replace one, for example with a reflux ratio"
        )
    for kind, comp, value in zip(st.spec_kinds, st.spec_components, theta["specs"], strict=True):
        if not known(value):
            continue
        number, name = float(value), kind.replace("_", " ")
        if comp is not None:
            name = f"{name} of {st.components[comp]}"
        if kind in _FRACTION_SPECS and not (0.0 < number < 1.0) and not st.reacting:
            raise ValueError(f"the {name} must be between 0 and 1, exclusive; got {number:g}")
        if not kind.endswith("_duty") and not number > 0.0:
            raise ValueError(f"the {name} must be positive; got {number:g}")
        fed = theta["f_total"] if comp is None else jnp.sum(theta["f"][:, comp])
        limited = kind in (*rates, "component_flow") and not st.reacting
        if limited and known(fed) and number >= float(fed):
            raise ValueError(f"the {name}, {number:g} mol/s, must be below the {fed:g} mol/s fed")
        if limited and comp is None and known(fed - drawn) and number >= float(fed - drawn):
            raise ValueError(
                f"the {name}, {number:g} mol/s, and the side draws, {float(drawn):g} mol/s, must "
                f"add up to less than the {float(fed):g} mol/s fed"
            )
    if not st.reacting and known(drawn - theta["f_total"]) and not drawn < theta["f_total"]:
        raise ValueError(
            f"the side draws, {float(drawn):g} mol/s, must be below the "
            f"{float(theta['f_total']):g} mol/s fed"
        )


def rigorous_column(
    feeds: Sequence[ColumnFeed],
    n_stages: int,
    *,
    p: ArrayLike | None = None,
    p_top: ArrayLike | None = None,
    p_bottom: ArrayLike | None = None,
    condenser: str | None = "total",
    reboiler: str | None = "kettle",
    specs: Sequence[ColumnSpec] = (),
    side_draws: Sequence[SideDraw] = (),
    stage_duties: Sequence[StageDuty] = (),
    efficiency: ArrayLike = 1.0,
    reflux_temperature: ArrayLike | None = None,
    reactions: ReactionSet | None = None,
    reaction_volumes: ArrayLike = 0.0,
    model: Model = None,
    guess: dict[str, Any] | None = None,
    tol: float = 1e-9,
    max_iter: int = 300,
    check: bool = True,
    linear_solver: str = "block",
) -> RigorousColumnResult:
    """Solve a rigorous multistage column by simultaneous correction (MESH).

    Args:
        feeds: One or more `ColumnFeed` entries (stream + stage).
        n_stages: Total number of equilibrium stages *including* the condenser
            and reboiler when present (stage 1 is the top).
        p: Uniform column pressure (Pa); or give ``p_top`` and ``p_bottom`` for a
            linear profile.
        p_top: Top-stage pressure (Pa) when a profile is wanted.
        p_bottom: Bottom-stage pressure (Pa) when a profile is wanted.
        condenser: ``"total"`` (liquid distillate, saturated or subcooled
            reflux), ``"partial"`` (vapor distillate from an equilibrium
            stage), or ``None`` (no condenser; the top stage is an ordinary
            stage, as in an absorber).
        reboiler: ``"kettle"`` (an equilibrium stage with a heat duty) or ``None``.
        specs: Column specifications; exactly one per condenser/reboiler present
            (two for a conventional column, one for a reboiled absorber, none
            for an absorber or stripper).
        side_draws: Side products, each set by its rate or its ratio (see `SideDraw`).
        stage_duties: Intermediate heat duties (W).
        efficiency: Murphree vapor efficiency, a scalar or one value per stage. It has
            no effect on the bottom stage or a total condenser, but it does apply to a
            partial condenser.
        reflux_temperature: Subcooled reflux temperature (K) for a total
            condenser; ``None`` returns saturated reflux.
        reactions: Optional validated kinetic reaction set. Local reaction sources
            enter material and energy equations without changing MESH unknowns.
        reaction_volumes: Reacting-phase volumes (m^3). A scalar applies to interior
            stages; an n_stages vector explicitly selects every stage. Vapor-phase
            reaction in a total condenser is rejected.
        model: Property package (see `fugacio.sim.models.package_for`); defaults
            to Peng-Robinson.
        guess: Optional seeding hints: ``"reflux_ratio"``, ``"distillate_rate"``
            (used for the internal-traffic seed) and ``"t"`` (a stage temperature
            profile). Specs of those kinds are used automatically. A previous
            result's ``warm_start()`` also works.
        check: Raise for a failed concrete solve; compiled failures return NaNs.
        tol: Maximum accepted scaled equation residual.
        max_iter: Cap on the number of linear solves on the way to the specifications.
        linear_solver: ``"block"`` uses the stage structure of the equations, so its cost
            grows linearly with the number of stages. ``"dense"`` ignores the structure and
            serves as a reference.

    Returns:
        A `RigorousColumnResult` with the products, duties, and stage profiles, all
        differentiable with respect to the feeds, pressures, specifications,
        side draws, duties, and the package parameters.

    Raises:
        ValueError: for an inconsistent description (bad stage numbers, wrong
            number of specs, unknown condenser/reboiler type, mismatched
            components) or a value that no column can have, such as a purity above 1.
        ConvergenceError: if a concrete solve fails and ``check`` is true.

    Warns:
        PhysicalAcceptanceWarning: If the liquid on a stage would split into two liquids,
            for a concrete column. The equations have only one liquid.
    """
    if not feeds:
        raise ValueError("a column needs at least one feed")
    if linear_solver not in ("block", "dense"):
        raise ValueError("linear_solver must be 'block' or 'dense'")
    if condenser not in (None, "total", "partial"):
        raise ValueError(f"unknown condenser type {condenser!r}; use 'total', 'partial', or None")
    if reboiler not in (None, "kettle"):
        raise ValueError(f"unknown reboiler type {reboiler!r}; use 'kettle' or None")
    if n_stages < (least := 2 if condenser and reboiler else 1):
        reason = " for a condenser and a reboiler" if least == 2 else ""
        raise ValueError(f"n_stages must be at least {least}{reason}")
    components = feeds[0].stream.components
    for fd in feeds:
        if fd.stream.components != components:
            raise ValueError("all column feeds must share one component list")
    n_specs_needed = int(condenser is not None) + int(reboiler is not None)
    if len(specs) != n_specs_needed:
        raise ValueError(
            f"this column has {n_specs_needed} degree(s) of freedom "
            f"(condenser: {condenser}, reboiler: {reboiler}) but {len(specs)} spec(s) were given"
        )
    if reflux_temperature is not None and condenser != "total":
        raise ValueError("reflux_temperature applies to a total condenser only")
    if condenser == "total" and any(sd.stage == 1 and sd.phase == "vapor" for sd in side_draws):
        raise ValueError("a total condenser has no vapor to draw; use condenser='partial'")
    for sp in specs:
        _check_spec(sp, len(side_draws))

    pkg = resolve_package(components, model)
    if reactions is not None:
        if reactions.components != components or not reactions.rate_laws:
            raise ValueError("column reactions need matching components and kinetic laws")
        reactions.check_package(pkg)
    n, c = n_stages, len(components)
    st = _Structure(
        n=n,
        c=c,
        components=components,
        condenser=condenser,
        reboiler=reboiler,
        feed_stages=tuple(_stage_index(fd.stage, n, "feed") for fd in feeds),
        draw_stages=tuple(_stage_index(sd.stage, n, "side draw") for sd in side_draws),
        draw_phases=tuple(sd.phase for sd in side_draws),
        draws_by_ratio=any(sd.ratio is not None for sd in side_draws),
        duty_stages=tuple(_stage_index(sq.stage, n, "stage duty") for sq in stage_duties),
        spec_kinds=tuple(sp.kind for sp in specs),
        spec_components=tuple(
            None if sp.component is None else component_index(components, sp.component)
            for sp in specs
        ),
        spec_products=tuple(sp.product for sp in specs),
        spec_stages=tuple(
            None if sp.stage is None else _stage_index(sp.stage, n, "spec") for sp in specs
        ),
        subcooled=reflux_temperature is not None,
        reacting=reactions is not None,
    )

    # Pressure profile.
    if p is not None and (p_top is not None or p_bottom is not None):
        raise ValueError("give either p (uniform) or both p_top and p_bottom")
    if p is not None:
        p_prof = jnp.full(n, jnp.asarray(p, dtype=float))
    elif p_top is not None and p_bottom is not None:
        p_prof = jnp.linspace(
            jnp.asarray(p_top, dtype=float), jnp.asarray(p_bottom, dtype=float), n
        )
    else:
        raise ValueError("give either p (uniform) or both p_top and p_bottom")

    # Differentiable parameter pytree.
    f = jnp.zeros((n, c))
    hf = jnp.zeros(n)
    feed_streams = [fd.stream for fd in feeds]
    for stream, j in zip(feed_streams, st.feed_stages, strict=True):
        f = f.at[j].add(stream.n)
        hf = hf.at[j].add(stream.total * molar_enthalpy(stream, model=pkg))
    # A component absent from every feed has no finite log-flow; a trace of it
    # (far below any tolerance) keeps the unknowns finite without perturbing the
    # balances of the components that are present.
    absent = jnp.sum(f, axis=0) <= _FLOW_FLOOR
    f = f.at[st.feed_stages[0]].add(jnp.where(absent, _FLOW_FLOOR, 0.0))
    draw_flows = {
        f"{phase}_{kind}": jnp.zeros(n) for phase in ("liquid", "vapor") for kind in _DRAW_KINDS
    }
    for sd, j in zip(side_draws, st.draw_stages, strict=True):
        for kind in _DRAW_KINDS:
            value = getattr(sd, kind)
            if value is not None:
                name = f"{sd.phase}_{kind}"
                draw_flows[name] = draw_flows[name].at[j].add(jnp.asarray(value, dtype=float))
    each_draw = {
        kind: jnp.asarray([0.0 if (d := getattr(sd, kind)) is None else d for sd in side_draws])
        for kind in _DRAW_KINDS
    }
    q = jnp.zeros(n)
    for sq, j in zip(stage_duties, st.duty_stages, strict=True):
        q = q.at[j].add(jnp.asarray(sq.duty, dtype=float))
    eta = jnp.broadcast_to(jnp.asarray(efficiency, dtype=float), (n,))
    theta: dict[str, Any] = {
        "pkg": pkg,
        "p": p_prof,
        "f": f,
        "hf": hf,
        "f_total": jnp.sum(f),
        "draws": draw_flows,
        "each_draw": each_draw,
        "q": q,
        "eta": eta,
        "specs": [jnp.asarray(sp.value, dtype=float) for sp in specs],
        "t_reflux": (
            jnp.asarray(0.0)
            if reflux_temperature is None
            else jnp.asarray(reflux_temperature, dtype=float)
        ),
    }

    _check_request(theta, st)
    enters = jnp.asarray(True)
    for stream, j in zip(feed_streams, st.feed_stages, strict=True):
        ok = feed_enters(stream.p, p_prof[j]) | (stream.total <= 0.0)
        enters &= require(ok, f"the feed on stage {j + 1}: {FEED_BELOW_STAGE}")
    raw_volumes = jnp.asarray(reaction_volumes, dtype=float)
    volumes = raw_volumes
    if volumes.ndim == 0:
        volumes = jnp.full(n, volumes).at[0].set(0.0).at[-1].set(0.0)
    if volumes.shape != (n,):
        raise ValueError("reaction_volumes must be a scalar or one value per stage")
    if reactions is not None:
        theta.update(reactions=reactions, reaction_volumes=volumes)
    elif not isinstance(raw_volumes, jax.core.Tracer) and bool(jnp.any(raw_volumes != 0)):
        raise ValueError("reaction volumes require a reaction set")

    # The iteration's starting point, which carries no gradient.
    hints = dict(guess or {})
    for sp in specs:
        if sp.kind in ("reflux_ratio", "distillate_rate") and sp.kind not in hints:
            hints[sp.kind] = sp.value
        if sp.kind == "bottoms_rate" and "distillate_rate" not in hints:
            drawn = jnp.sum(draw_flows["liquid_rate"] + draw_flows["vapor_rate"])
            hints["distillate_rate"] = theta["f_total"] - jnp.asarray(sp.value, dtype=float) - drawn
    # Canonical dtypes so repeated calls with the same structure hit the jit cache
    # whether the caller passed Python floats or arrays.
    canon = [
        Stream(
            n=jnp.asarray(s.n, dtype=float),
            t=jnp.asarray(s.t, dtype=float),
            p=jnp.asarray(s.p, dtype=float),
            components=s.components,
            vapor_n=jnp.asarray(s.vapor_n, dtype=float),
        )
        for s in feed_streams
    ]
    hints = {k: jnp.asarray(v, dtype=float) for k, v in hints.items()}
    make_room()
    solver = partial(_solve, st=st, tol=tol, max_iter=max_iter, linear_solver=linear_solver)
    u_star, solve_report = primal_call(solver, (theta, canon, hints))
    u_star = _attach_derivative(u_star, theta, solve_report.converged, st, linear_solver)
    valid = enters & jnp.all(jnp.isfinite(raw_volumes)) & jnp.all(raw_volumes >= 0)
    if reactions is not None:
        valid &= reaction_parameter_validity(reactions)
        if reactions.phase == "vapor" and condenser == "total":
            valid &= volumes[0] == 0
    else:
        valid &= jnp.all(raw_volumes == 0)
    solve_report = solve_report._replace(
        status=jnp.where(valid, solve_report.status, SolveStatus.INVALID_INPUT)
    )
    if st.subcooled:
        boils = ~_reflux_is_liquid(u_star, theta, st)
        solve_report = with_status(
            solve_report, solve_report.converged & boils, SolveStatus.INFEASIBLE
        )
    if check:
        labels = tuple(
            [f"stage {stage + 1}: material {comp}" for stage in range(n) for comp in components]
            + [
                f"stage {stage + 1}: equilibrium {comp}"
                for stage in range(n)
                for comp in components
            ]
            + [f"stage {stage + 1}: energy" for stage in range(n)]
            + [f"specification: {sp.kind}" for sp in specs]
        )
        hint = ""
        if not isinstance(solve_report.status, jax.core.Tracer) and not solve_report.converged:
            attempt = jax.lax.stop_gradient((u_star, theta))
            hint = (
                _boiling_reflux(*attempt, st)
                or _closest_column(*attempt, st)
                or _boiled_by_reaction(*attempt, st)
                or _uncondensed(*attempt, st)
                or _one_phase(attempt[1], st)
            )
        require_converged(solve_report, "rigorous column", labels, hint)
        u_star = jnp.where(solve_report.converged, u_star, jnp.nan)
    # After the mask, which would hide the derivative of a failed solve.
    u_star = gate_derivative(u_star, solve_report.converged, theta)

    # Assemble the result.
    un = _unpack(u_star, st)
    liq = jnp.exp(un.ln_l)
    v = jnp.exp(un.ln_v)
    big_l = jnp.sum(liq, axis=1)
    big_v = jnp.sum(v, axis=1)
    x = liq / big_l[:, None]
    y = v / big_v[:, None]
    k = jax.vmap(lambda tj, pj, xj, yj: pkg.k_values(tj, pj, xj, yj))(un.t, p_prof, x, y)
    if condenser == "total" and not st.subcooled:
        k = k.at[0].set(_incipient_vapor_k(pkg, un.t[0], p_prof[0], x[0]))
    distillate = Stream(
        n=v[0],
        t=un.t[0],
        p=p_prof[0],
        components=components,
        vapor_n=jnp.zeros_like(v[0]) if condenser == "total" else v[0],
    )
    bottoms = Stream(
        n=liq[n - 1],
        t=un.t[n - 1],
        p=p_prof[n - 1],
        components=components,
        vapor_n=jnp.zeros_like(liq[n - 1]),
    )
    s_l, s_v = _draw_ratios(big_l, big_v, theta)
    draws = []
    for kdx, j in enumerate(st.draw_stages):
        flows = _product_flows(f"draw:{kdx}", liq, v, theta, st)
        draws.append(
            Stream(
                n=flows,
                t=un.t[j],
                p=p_prof[j],
                components=components,
                vapor_n=flows if side_draws[kdx].phase == "vapor" else jnp.zeros_like(flows),
            )
        )
    generation, rates, reaction_heat = _reaction_sources(theta, un.t, p_prof, x, y, st)
    if not isinstance(solve_report.status, jax.core.Tracer) and solve_report.converged:
        warn_of_two_liquids(pkg, un.t, p_prof, x)
    return RigorousColumnResult(
        distillate=distillate,
        bottoms=bottoms,
        side_draws=tuple(draws),
        condenser_duty=un.q_c,
        reboiler_duty=un.q_r,
        t=un.t,
        p=p_prof,
        x=x,
        y=y,
        k=k,
        liquid_flow=(1.0 + s_l) * big_l,
        vapor_flow=(1.0 + s_v) * big_v,
        reflux_ratio=big_l[0] / big_v[0],
        boilup_ratio=big_v[n - 1] / big_l[n - 1],
        residual_norm=solve_report.residual_norm,
        report=solve_report,
        stage_liquid=liq,
        stage_vapor=v,
        solver_code=jnp.asarray(int(linear_solver == "block")),
        jacobian_size=jnp.asarray(st.n_unknowns),
        generation=generation,
        reaction_rates=rates,
        reaction_heat=reaction_heat,
        reaction_volumes=volumes,
        stage_duties=q,
    )


def _reflux_is_liquid(u: Array, theta: dict[str, Any], st: _Structure) -> Array:
    """Whether the set temperature of the reflux is at most its bubble point."""
    un = _unpack(u, st)
    x = jax.nn.softmax(un.ln_l[0])
    return _bubble_sum(theta["pkg"], un.t[0], theta["p"][0], x) <= 1.0 + 1e-6


def _boiling_reflux(u: Array, theta: dict[str, Any], st: _Structure) -> str:
    """Say so if the reflux would boil at its set temperature."""
    if not st.subcooled or bool(_reflux_is_liquid(u, theta, st)):
        return ""
    x = jax.nn.softmax(_unpack(u, st).ln_l[0])
    boiling, _ = theta["pkg"].bubble_temperature(theta["p"][0], x)
    if not float(theta["t_reflux"]) > float(boiling):
        return ""
    return (
        f"The reflux temperature, {float(theta['t_reflux']):.5g} K, is above the bubble point "
        f"of the distillate, {float(boiling):.5g} K. Leave out reflux_temperature for a "
        "saturated reflux."
    )


def _closest_column(u: Array, theta: dict[str, Any], st: _Structure) -> str:
    """Describe the last column that converged on the way to unmet specifications."""
    un = _unpack(u, st)
    liq, v = jnp.exp(un.ln_l), jnp.exp(un.ln_v)
    settled = dict(theta, specs=[jnp.asarray(0.5)] * len(theta["specs"]))
    balances = _residuals(u, settled, st)[: st.n * (2 * st.c + 1)]
    if not st.spec_kinds or not float(jnp.max(jnp.abs(balances))) < 1e-5:
        return ""
    made = []
    pairs = zip(st.spec_kinds, _spec_measures(un, liq, v, theta, st), theta["specs"], strict=True)
    for kind, measure, target in pairs:
        if kind == "mole_fraction" or (kind == "recovery" and not st.reacting):
            measure = jax.nn.sigmoid(measure)
        elif kind in ("recovery", "component_flow"):
            measure = jnp.exp(measure)
        digits = 6
        while digits < 12 and f"{float(measure):.{digits}g}" == f"{float(target):.{digits}g}":
            digits += 1
        made.append(f"{kind} {float(measure):.{digits}g} instead of {float(target):.{digits}g}")
    ratio = float(jnp.sum(liq[0]) / jnp.sum(v[0]))
    reflux = f", at a reflux ratio of {ratio:.3g}" if st.has_condenser else ""
    closest = f"The closest column makes {' and '.join(made)}{reflux}."
    if set(st.spec_kinds) == {"condenser_duty", "reboiler_duty"}:
        closest += (
            " The energy balance nearly fixes one duty from the other, so set only one of them, "
            "with a reflux ratio or a product rate."
        )
    elif st.restarts and len(set(st.spec_products)) == 1:
        closest += (
            f" If little else gets into the {st.spec_products[0]}, its recovery and its purity "
            "nearly fix each other. Then set only one of them, with a reflux ratio or a product "
            "rate."
        )
    return closest


def _boiled_by_reaction(u: Array, theta: dict[str, Any], st: _Structure) -> str:
    """Say so if a reaction makes most of the vapor that the condenser takes."""
    if not (st.reacting and st.has_condenser and st.has_reboiler):
        return ""
    vapor = jnp.sum(jnp.exp(_unpack(u, st).ln_v), axis=1)
    heats = float(jnp.sum(_converted_feeds(theta)["hf"])) > float(jnp.sum(theta["hf"]))
    if not heats or not float(vapor[-1]) < 0.5 * float(vapor[1]):
        return ""
    return (
        "The heat of reaction makes most of the vapor, which can be more than the condenser "
        "takes. Try more reflux or distillate, or cool the stages with stage_duties."
    )


def _uncondensed(u: Array, theta: dict[str, Any], st: _Structure) -> str:
    """Name the gases that keep a total condenser from making a liquid."""
    # A gas that's fed can react before it gets to the condenser.
    if st.condenser != "total" or st.reacting:
        return ""
    top = float(_unpack(u, st).t[0])
    fed = jnp.sum(theta["f"], axis=0) / theta["f_total"]
    gases = [
        name
        for name, share in zip(st.components, fed, strict=True)
        if float(share) > 1e-6 and get(name).tc < 0.95 * top
    ]
    if not gases:
        return ""
    return f"A total condenser can't condense {' or '.join(gases)}; use condenser='partial'."


def _one_phase(theta: dict[str, Any], st: _Structure) -> str:
    """Say so if the feeds of an absorber or a stripper make a single phase together."""
    if st.has_condenser or st.has_reboiler or st.reacting:
        return ""
    pkg, p = theta["pkg"], jnp.mean(theta["p"])
    z = jnp.sum(theta["f"], axis=0) / theta["f_total"]
    t = _mixed_temperature(pkg, p, z, jnp.sum(theta["hf"] + theta["q"]) / theta["f_total"])
    flash = pkg.flash_pt_with_info(t, p, z)
    if not flash.report.converged or 0.0 < float(flash.value.beta) < 1.0:
        return ""
    lost = "liquid can evaporate" if float(flash.value.beta) > 0.0 else "gas can dissolve"
    return (
        f"Together, the feeds make a single phase at {float(t):.4g} K and "
        f"{float(p) / 1e5:.4g} bar, so all of the {lost}."
    )


def absorber(
    *,
    gas: Stream,
    liquid: Stream,
    n_stages: int,
    p: ArrayLike | None = None,
    p_top: ArrayLike | None = None,
    p_bottom: ArrayLike | None = None,
    efficiency: ArrayLike = 1.0,
    model: Model = None,
    **kwargs: Any,
) -> RigorousColumnResult:
    """Countercurrent absorber: lean solvent to the top stage, rich gas to the bottom.

    No condenser, no reboiler, no specifications: the column is fully determined
    by its two feeds.

    Args:
        gas: Rich gas, fed to the bottom stage.
        liquid: Lean solvent, fed to the top stage.
        n_stages: Number of equilibrium stages.
        p: Uniform pressure (Pa); or give ``p_top`` and ``p_bottom`` for a linear profile.
        p_top: Pressure of the top stage (Pa).
        p_bottom: Pressure of the bottom stage (Pa).
        efficiency: Murphree vapor efficiency, a scalar or one value per stage.
        model: Property package; defaults to Peng-Robinson.
        **kwargs: Other arguments of `rigorous_column`.

    Returns:
        The column. Its ``distillate`` is the treated gas from the top, and its
        ``bottoms`` the rich solvent.
    """
    return rigorous_column(
        [ColumnFeed(liquid, 1), ColumnFeed(gas, n_stages)],
        n_stages,
        p=p,
        p_top=p_top,
        p_bottom=p_bottom,
        condenser=None,
        reboiler=None,
        efficiency=efficiency,
        model=model,
        **kwargs,
    )


def stripper(
    *,
    gas: Stream,
    liquid: Stream,
    n_stages: int,
    p: ArrayLike | None = None,
    p_top: ArrayLike | None = None,
    p_bottom: ArrayLike | None = None,
    efficiency: ArrayLike = 1.0,
    model: Model = None,
    **kwargs: Any,
) -> RigorousColumnResult:
    """Countercurrent stripper: rich liquid to the top stage, stripping gas to the bottom.

    It's the same column as an `absorber`, and takes the same arguments.

    Args:
        gas: Stripping gas, fed to the bottom stage.
        liquid: Rich liquid, fed to the top stage.
        n_stages: Number of equilibrium stages.
        p: Uniform pressure (Pa); or give ``p_top`` and ``p_bottom`` for a linear profile.
        p_top: Pressure of the top stage (Pa).
        p_bottom: Pressure of the bottom stage (Pa).
        efficiency: Murphree vapor efficiency, a scalar or one value per stage.
        model: Property package; defaults to Peng-Robinson.
        **kwargs: Other arguments of `rigorous_column`.

    Returns:
        The column. Its ``distillate`` is the loaded stripping gas from the top, and its
        ``bottoms`` the stripped liquid.
    """
    return rigorous_column(
        [ColumnFeed(liquid, 1), ColumnFeed(gas, n_stages)],
        n_stages,
        p=p,
        p_top=p_top,
        p_bottom=p_bottom,
        condenser=None,
        reboiler=None,
        efficiency=efficiency,
        model=model,
        **kwargs,
    )


__all__ = [
    "ColumnFeed",
    "ColumnSpec",
    "RigorousColumnResult",
    "SideDraw",
    "StageDuty",
    "absorber",
    "boilup_ratio",
    "bottoms_rate",
    "component_flow",
    "condenser_duty",
    "distillate_rate",
    "purity",
    "reboiler_duty",
    "recovery",
    "reflux_rate",
    "reflux_ratio",
    "rigorous_column",
    "stage_temperature",
    "stripper",
]
