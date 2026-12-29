"""Area, unit-count, and capital targeting, and the capital-energy trade-off.

Energy targets (`fugacio.sim.integration.targeting`) fix the *operating*
cost floor; to trade it against *capital* you need the network's area and unit
count before designing it. This module supplies the classic targets:

* `area_target`: the **Bath formula** minimum heat-transfer area from the
  balanced composite curves (vertical heat exchange), accounting for individual
  stream film coefficients;
* `units_target`: the minimum number of heat-exchange units from Euler's
  graph relation, respecting the pinch division (the MER unit count);
* `capital_cost_target`: an installed-capital estimate from the area and
  unit targets via a smooth exchanger cost law;
* `supertarget` and `total_annual_cost_target`: the total annual
  cost (annualized capital plus utilities) at a given ``dt_min``;
* `optimal_dt_min`: the ``dt_min`` that minimizes total annual cost,
  found by a grid scan and a golden-section search on the targets (the
  "supertargeting" curve).

Everything is differentiable in the stream data and ``dt_min``.
"""

from __future__ import annotations

from typing import Any, NamedTuple

import jax
import jax.numpy as jnp
from jax import Array, lax

from fugacio.sim.economics import (
    HOURS_PER_YEAR,
    Utility,
    _priced,
    annualized_capital,
    lmtd,
    only_if,
    utility_cost,
)
from fugacio.sim.integration.streams import (
    DEFAULT_UTILITY_FILM_COEFFICIENT,
    HeatStream,
    require,
    stack,
    utility_range,
)
from fugacio.sim.integration.targeting import (
    _DUTY_TOL,
    _side_segments,
    heat_cascade,
)

ArrayLike = Array | float

#: Reciprocal golden ratio, for the golden-section search in `optimal_dt_min`.
_INV_PHI = 0.6180339887498949

#: Default smooth exchanger installed-cost law ``cost = a + b * A**c`` ($, A in m^2).
DEFAULT_AREA_COST = (0.0, 1200.0, 0.6)


def _process_duties(streams: list[HeatStream]) -> tuple[Array, Array]:
    """Total hot and cold process duties ``(Q_hot, Q_cold)`` (W)."""
    t_supply, t_target, cp, _ = stack(streams)
    is_hot = t_supply > t_target
    duty = cp * jnp.abs(t_supply - t_target)
    q_hot = jnp.sum(jnp.where(is_hot, duty, 0.0))
    q_cold = jnp.sum(jnp.where(is_hot, 0.0, duty))
    return q_hot, q_cold


def _temperature_extents(streams: list[HeatStream]) -> tuple[Array, Array]:
    """Hottest and coldest process temperatures across all streams (K)."""
    t_supply, t_target, _, _ = stack(streams)
    t_max = jnp.maximum(jnp.max(t_supply), jnp.max(t_target))
    t_min = jnp.minimum(jnp.min(t_supply), jnp.min(t_target))
    return t_max, t_min


def _side_index(boundaries_hi: Array, point: Array) -> Array:
    """Index of the interval (with ascending upper bounds) that contains ``point``."""
    n = boundaries_hi.shape[0]
    return jnp.clip(jnp.searchsorted(boundaries_hi, point, side="left"), 0, n - 1)


def _temperature_at(
    enthalpy: Array, h_lo: Array, h_hi: Array, t_lo: Array, t_hi: Array, idx: Array
) -> Array:
    """Linear-interpolated temperature at ``enthalpy`` within interval ``idx``."""
    lo = h_lo[idx]
    hi = h_hi[idx]
    span = hi - lo
    frac = jnp.where(span > 1e-12, (enthalpy - lo) / jnp.where(span > 1e-12, span, 1.0), 0.0)
    return t_lo[idx] + (t_hi[idx] - t_lo[idx]) * frac


def _utility_stream(
    t_in: Array, t_out: Array, duty: Array, h: ArrayLike, *, hot: bool
) -> HeatStream:
    """A utility with a temperature range, as a stream of the balanced composite curves."""
    # A range of zero would lose the duty, so keep a trace of one.
    span = jnp.maximum(jnp.abs(t_in - t_out), 1e-6)
    t_out = t_in - span if hot else t_in + span
    return HeatStream(t_in, t_out, duty / span, jnp.asarray(h, dtype=float), "utility")


def area_target(
    streams: list[HeatStream],
    dt_min: ArrayLike,
    *,
    hot_utility_t: ArrayLike | tuple[ArrayLike, ArrayLike] | None = None,
    cold_utility_t: ArrayLike | tuple[ArrayLike, ArrayLike] | None = None,
    hot_utility_h: ArrayLike = DEFAULT_UTILITY_FILM_COEFFICIENT,
    cold_utility_h: ArrayLike = DEFAULT_UTILITY_FILM_COEFFICIENT,
) -> Array:
    """Minimum heat-transfer area target (m^2) from the balanced composite curves.

    Implements the Bath formula: the balanced composite curves (process streams
    plus the utility duties that close the enthalpy balance) are split into
    enthalpy intervals, and within each the area for vertical heat exchange is

        ``A_k = (dH_k / dT_lm,k) * (r_hot + r_cold)``

    where each ``r`` is the average of ``1 / h_i`` over the streams on that side,
    weighted by ``CP_i``, and ``dT_lm`` is the log-mean of
    the hot-cold temperature gaps at the interval ends. The sum over the intervals
    is the minimum area when all the film coefficients are equal, and a close
    estimate otherwise. Differentiable in the stream data, film coefficients, and ``dt_min``.

    Args:
        streams: Hot and cold process streams (each carrying a film coefficient
            ``h``).
        dt_min: Minimum approach temperature (K).
        hot_utility_t: Hot-utility temperature (K), or a pair of its inlet and outlet
            temperatures. It defaults to ``dt_min`` above the hottest process temperature,
            which overstates the area if your utility is hotter.
        cold_utility_t: Cold-utility temperature (K), or a pair, such as ``(293.0,
            303.0)`` for cooling water. It defaults to ``dt_min`` below the coldest
            process temperature.
        hot_utility_h: Hot-utility film coefficient (W/m^2/K).
        cold_utility_h: Cold-utility film coefficient (W/m^2/K).

    Returns:
        The area target (m^2). It's NaN if a utility temperature you gave can't deliver
        or remove the heat, and infinite if ``dt_min`` is zero and the curves touch.

    Raises:
        ValueError: If a hot utility leaves warmer than it enters, or a cold one colder.
    """
    casc = heat_cascade(streams, dt_min)
    q_h = casc.hot_utility
    q_c = casc.cold_utility
    q_hot, _q_cold = _process_duties(streams)
    h_total = q_hot + q_h

    t_max, t_min = _temperature_extents(streams)
    dt = jnp.asarray(dt_min, dtype=float)
    t_hu, t_hu_out = utility_range(hot_utility_t, t_max + dt, hot=True)
    t_cu, t_cu_out = utility_range(cold_utility_t, t_min - dt, hot=False)

    # A utility with a temperature range joins the composite curve of its side. One at a
    # single temperature goes at the end of it.
    balanced = list(streams)
    if isinstance(hot_utility_t, tuple):
        balanced.append(_utility_stream(t_hu, t_hu_out, q_h, hot_utility_h, hot=True))
        q_hot, q_h = h_total, jnp.zeros_like(q_h)
    if isinstance(cold_utility_t, tuple):
        balanced.append(_utility_stream(t_cu, t_cu_out, q_c, cold_utility_h, hot=False))
        q_c = jnp.zeros_like(q_c)
    hot = _side_segments(balanced, hot=True)
    cold = _side_segments(balanced, hot=False)

    # Hot side: process composite [0, q_hot] then the (isothermal) hot utility.
    hot_h_lo = jnp.concatenate([hot.h_lo, jnp.atleast_1d(q_hot)])
    hot_h_hi = jnp.concatenate([hot.h_hi, jnp.atleast_1d(h_total)])
    hot_t_lo = jnp.concatenate([hot.t_lo, jnp.atleast_1d(t_hu)])
    hot_t_hi = jnp.concatenate([hot.t_hi, jnp.atleast_1d(t_hu)])
    hot_inv = jnp.concatenate([hot.inv_h, jnp.atleast_1d(1.0 / jnp.asarray(hot_utility_h))])

    # Cold side: the (isothermal) cold utility [0, q_c] then the process composite.
    cold_h_lo = jnp.concatenate([jnp.zeros((1,)), cold.h_lo + q_c])
    cold_h_hi = jnp.concatenate([jnp.atleast_1d(q_c), cold.h_hi + q_c])
    cold_t_lo = jnp.concatenate([jnp.atleast_1d(t_cu), cold.t_lo])
    cold_t_hi = jnp.concatenate([jnp.atleast_1d(t_cu), cold.t_hi])
    cold_inv = jnp.concatenate([jnp.atleast_1d(1.0 / jnp.asarray(cold_utility_h)), cold.inv_h])

    # Common enthalpy grid = union of every interval boundary on both sides. A larger
    # dt_min moves the cold curve up. Where its boundaries coincide with hot ones, look at
    # it from a hair further up: the empty interval between them is about to open, which
    # changes the derivatives though not the area.
    zero_duty = _DUTY_TOL * h_total
    hair = 4.0 * lax.stop_gradient(zero_duty)
    boundaries = jnp.concatenate([hot_h_lo, hot_h_hi, cold_h_lo, cold_h_hi])
    n_hot = 2 * hot_h_lo.shape[0]
    nudged = lax.stop_gradient(boundaries).at[n_hot:].add(hair)
    order = jnp.argsort(nudged)
    boundaries, nudged = boundaries[order], nudged[order]
    a = boundaries[:-1]
    b = boundaries[1:]
    dh = b - a
    mid = 0.5 * (nudged[:-1] + nudged[1:])

    hot_idx = _side_index(hot_h_hi, mid)
    cold_idx = _side_index(cold_h_hi + hair, mid)
    hot_t_a = _temperature_at(a, hot_h_lo, hot_h_hi, hot_t_lo, hot_t_hi, hot_idx)
    hot_t_b = _temperature_at(b, hot_h_lo, hot_h_hi, hot_t_lo, hot_t_hi, hot_idx)
    cold_t_a = _temperature_at(a, cold_h_lo, cold_h_hi, cold_t_lo, cold_t_hi, cold_idx)
    cold_t_b = _temperature_at(b, cold_h_lo, cold_h_hi, cold_t_lo, cold_t_hi, cold_idx)

    dt_a = hot_t_a - cold_t_a
    dt_b = hot_t_b - cold_t_b
    inv_h_sum = hot_inv[hot_idx] + cold_inv[cold_idx]
    # Roundoff makes slivers of intervals whose temperatures mean nothing.
    exists = dh > zero_duty
    opens = ~exists & (nudged[1:] - nudged[:-1] > zero_duty)
    gap = jnp.minimum(dt_a, dt_b)
    closest = jnp.where(exists, gap, 1.0)
    works = gap > 1e-9
    counts = (exists | opens) & works
    lm = lmtd(jnp.where(counts, dt_a, 1.0), jnp.where(counts, dt_b, 1.0))
    areas = jnp.where(counts, dh / lm * inv_h_sum, 0.0)
    total = jnp.sum(jnp.where(exists & ~works, jnp.inf, areas))
    return only_if(jnp.min(closest) >= -1e-9, total)


class UnitsTarget(NamedTuple):
    """Minimum heat-exchange unit count target.

    Attributes:
        units: Minimum number of units (MER count when a pinch exists, else the
            single-region ``N - 1``).
        above_pinch: Stream + utility count above the pinch. Without a pinch, this and
            the next count mean nothing.
        below_pinch: Stream + utility count below the pinch.
    """

    units: Array
    above_pinch: Array
    below_pinch: Array


def units_target(streams: list[HeatStream], dt_min: ArrayLike) -> UnitsTarget:
    """Minimum number of heat-exchange units (Euler's relation, pinch-respecting).

    For a network of ``S`` streams (including utilities) the minimum unit count
    is ``S - 1``; designing for minimum energy splits the problem at the pinch, so
    the MER target sums ``(S - 1)`` over the above- and below-pinch regions.

    Args:
        streams: Hot and cold streams, from `make_stream` or `heat_stream`.
        dt_min: Minimum approach temperature (K).

    Returns:
        The number of units.
    """
    casc = heat_cascade(streams, dt_min)
    t_supply, t_target, cp, _ = stack(streams)
    half = 0.5 * casc.dt_min
    is_hot = t_supply > t_target
    shift = jnp.where(is_hot, -half, half)
    sh_hi = jnp.maximum(t_supply, t_target) + shift
    sh_lo = jnp.minimum(t_supply, t_target) + shift
    pinch = casc.pinch_shifted_temperature
    duty = cp * jnp.abs(t_supply - t_target)
    exists = duty > 0.0
    zero_duty = _DUTY_TOL * jnp.sum(duty)
    needs_heating = (casc.hot_utility > zero_duty).astype(float)
    needs_cooling = (casc.cold_utility > zero_duty).astype(float)

    n_above = jnp.sum(exists & (sh_hi > pinch + 1e-6)) + needs_heating
    n_below = jnp.sum(exists & (sh_lo < pinch - 1e-6)) + needs_cooling
    n_total = jnp.sum(exists) + needs_heating + needs_cooling
    mer_units = jnp.maximum(n_above - 1.0, 0.0) + jnp.maximum(n_below - 1.0, 0.0)
    units = jnp.where(casc.has_pinch, mer_units, jnp.maximum(n_total - 1.0, 0.0))
    return UnitsTarget(units=units, above_pinch=n_above, below_pinch=n_below)


def _capital(area: Array, units: Array, area_cost: tuple[ArrayLike, ...]) -> Array:
    a, b, c = area_cost
    units = jnp.maximum(units, 1.0)
    return units * (a + b * (area / units) ** c)


def capital_cost_target(
    streams: list[HeatStream],
    dt_min: ArrayLike,
    *,
    area_cost: tuple[float, float, float] = DEFAULT_AREA_COST,
    area_kwargs: dict | None = None,
) -> Array:
    """Installed-capital target ($) from the area and unit targets.

    Distributes the area target equally over the unit target and costs each
    exchanger by the smooth law ``a + b * (A / N)**c``; differentiable in the
    stream data and ``dt_min``.

    Args:
        streams: Hot and cold streams, from `make_stream` or `heat_stream`.
        dt_min: Minimum approach temperature (K).
        area_cost: The coefficients ``(a, b, c)`` of the cost law, for an area in m^2.
        area_kwargs: Extra arguments for `area_target`, such as utility temperatures.

    Returns:
        Cost ($).
    """
    area = area_target(streams, dt_min, **(area_kwargs or {}))
    units = units_target(streams, dt_min).units
    return _capital(area, units, area_cost)


class SuperTargetResult(NamedTuple):
    """Total-annual-cost target and its breakdown at a given ``dt_min``.

    Attributes:
        dt_min: Minimum approach temperature (K).
        hot_utility: Minimum hot-utility duty (W).
        cold_utility: Minimum cold-utility duty (W).
        area: Area target (m^2).
        units: Unit-count target.
        capital: Installed-capital target ($).
        annualized_capital: Annualized capital charge ($/yr).
        utility_cost: Annual utility (operating) cost ($/yr).
        total_annual_cost: Annualized capital plus utilities ($/yr).
    """

    dt_min: Array
    hot_utility: Array
    cold_utility: Array
    area: Array
    units: Array
    capital: Array
    annualized_capital: Array
    utility_cost: Array
    total_annual_cost: Array


def total_annual_cost_target(
    streams: list[HeatStream],
    dt_min: ArrayLike,
    *,
    hot_utility: str | Utility = "hp_steam",
    cold_utility: str | Utility = "cooling_water",
    hours_per_year: ArrayLike = HOURS_PER_YEAR,
    interest_rate: ArrayLike = 0.1,
    years: ArrayLike = 10.0,
    area_cost: tuple[float, float, float] = DEFAULT_AREA_COST,
    area_kwargs: dict | None = None,
) -> SuperTargetResult:
    """Total annual cost (annualized capital + utilities) at a given ``dt_min``.

    Args:
        streams: Hot and cold process streams.
        dt_min: Minimum approach temperature (K).
        hot_utility: Hot utility, as a key of `fugacio.sim.economics.UTILITIES` or a
            `fugacio.sim.economics.Utility` with your own price.
        cold_utility: Cold utility, given in the same way.
        hours_per_year: Operating hours per year.
        interest_rate: Annual interest rate for the capital-recovery factor.
        years: Project life (years) for the capital-recovery factor.
        area_cost: ``(a, b, c)`` exchanger cost-law coefficients.
        area_kwargs: Extra keyword arguments forwarded to `area_target`.

    Returns:
        A `SuperTargetResult`.
    """
    dt = _f(dt_min)
    require(dt >= 0.0, "dt_min can't be negative")
    settings = _settings(
        hot_utility=hot_utility,
        cold_utility=cold_utility,
        hours_per_year=hours_per_year,
        interest_rate=interest_rate,
        years=years,
        area_cost=area_cost,
        area_kwargs=area_kwargs,
    )
    return _tac_kernel(streams, dt, settings)


def _f(value: ArrayLike) -> Array:
    return jnp.asarray(value, dtype=float)


def _settings(
    *,
    hot_utility: str | Utility = "hp_steam",
    cold_utility: str | Utility = "cooling_water",
    hours_per_year: ArrayLike = HOURS_PER_YEAR,
    interest_rate: ArrayLike = 0.1,
    years: ArrayLike = 10.0,
    area_cost: tuple[float, float, float] = DEFAULT_AREA_COST,
    area_kwargs: dict | None = None,
) -> Any:
    """The numbers that a cost target depends on, as arrays for its compiled kernel."""
    kwargs = area_kwargs or {}
    for name, hot in (("hot_utility_t", True), ("cold_utility_t", False)):
        utility_range(kwargs.get(name), 0.0, hot=hot)  # the kernel can't raise an error
    prices = _priced(hot_utility).price_per_gj, _priced(cold_utility).price_per_gj
    numbers = (prices, hours_per_year, interest_rate, years, tuple(area_cost), kwargs)
    return jax.tree_util.tree_map(_f, numbers)


def _tac(streams: list[HeatStream], dt_min: Array, settings: Any) -> SuperTargetResult:
    (hot_price, cold_price), hours, rate, years, area_cost, area_kwargs = settings
    casc = heat_cascade(streams, dt_min)
    area = area_target(streams, dt_min, **area_kwargs)
    units = units_target(streams, dt_min).units
    capital = _capital(area, units, area_cost)
    ann_cap = annualized_capital(capital, rate=rate, years=years)
    heating = utility_cost(casc.hot_utility, Utility("hot", hot_price), hours_per_year=hours)
    cooling = utility_cost(casc.cold_utility, Utility("cold", cold_price), hours_per_year=hours)
    return SuperTargetResult(
        dt_min=casc.dt_min,
        hot_utility=casc.hot_utility,
        cold_utility=casc.cold_utility,
        area=area,
        units=units,
        capital=capital,
        annualized_capital=ann_cap,
        utility_cost=heating + cooling,
        total_annual_cost=ann_cap + heating + cooling,
    )


_tac_kernel = jax.jit(_tac)
_tac_curve = jax.jit(jax.vmap(_tac, in_axes=(None, 0, None)))


def supertarget(
    streams: list[HeatStream],
    dt_min_grid: ArrayLike,
    **kwargs: Any,
) -> SuperTargetResult:
    """Vectorized `total_annual_cost_target` over a grid of ``dt_min`` values.

    Returns a `SuperTargetResult` whose fields are arrays aligned with
    ``dt_min_grid``, the data behind the supertargeting (cost-vs-``dt_min``)
    plot.

    Args:
        streams: Hot and cold streams, from `make_stream` or `heat_stream`.
        dt_min_grid: Approach temperatures to evaluate (K).
        **kwargs: Arguments for `total_annual_cost_target`.

    Returns:
        The costs at each temperature difference.
    """
    grid = jnp.atleast_1d(jnp.asarray(dt_min_grid, dtype=float))
    require(jnp.all(grid >= 0.0), "dt_min can't be negative")
    return _tac_curve(streams, grid, _settings(**kwargs))


class OptimalDtMin(NamedTuple):
    """Result of the capital-energy trade-off optimization.

    Attributes:
        dt_min: Optimal minimum approach temperature (K).
        total_annual_cost: Total annual cost at the optimum ($/yr).
        target: The full `SuperTargetResult` at the optimum.
    """

    dt_min: Array
    total_annual_cost: Array
    target: SuperTargetResult


def optimal_dt_min(
    streams: list[HeatStream],
    *,
    bounds: tuple[float, float] = (1.0, 60.0),
    grid: int = 121,
    refine_iters: int = 40,
    hot_utility: str | Utility = "hp_steam",
    cold_utility: str | Utility = "cooling_water",
    hours_per_year: ArrayLike = HOURS_PER_YEAR,
    interest_rate: ArrayLike = 0.1,
    years: ArrayLike = 10.0,
    area_cost: tuple[float, float, float] = DEFAULT_AREA_COST,
    area_kwargs: dict | None = None,
) -> OptimalDtMin:
    """Find the ``dt_min`` that minimizes total annual cost (supertargeting).

    The capital-energy trade-off curve is broadly U-shaped (the area target
    diverges as ``dt_min`` -> 0 while utilities rise with ``dt_min``), but it is
    only piecewise-smooth: the integer unit-count target steps at the
    threshold/pinch transitions, so the curve has genuine kinks and small jumps.
    A smooth gradient step would stall on those, so the optimum is found by a
    vectorized **grid scan** (which locates the global basin despite the jumps)
    followed by a **golden-section polish** inside the smooth neighboring bracket.
    The total-annual-cost target itself is fully differentiable between kinks (see
    `total_annual_cost_target`).

    Args:
        streams: Hot and cold process streams.
        bounds: ``(lower, upper)`` search interval for ``dt_min`` (K).
        grid: Number of grid points for the global scan.
        refine_iters: Golden-section iterations for the local polish.
        hot_utility: Hot-utility key, forwarded to `total_annual_cost_target`.
        cold_utility: Cold-utility key, forwarded to `total_annual_cost_target`.
        hours_per_year: Operating hours per year, forwarded to `total_annual_cost_target`.
        interest_rate: Annual interest rate, forwarded to `total_annual_cost_target`.
        years: Project life (years), forwarded to `total_annual_cost_target`.
        area_cost: Exchanger cost-law coefficients, forwarded to `total_annual_cost_target`.
        area_kwargs: Extra `area_target` keyword arguments, forwarded to the target.

    Returns:
        An `OptimalDtMin` with the optimal approach temperature and the
        full target breakdown there. If the optimum sits at one of ``bounds``, a wider
        search may find a cheaper one.

    Raises:
        ValueError: If ``bounds`` aren't in ascending order above zero, ``grid`` is
            below 2, or no approach in the range has a finite cost, for example because
            a utility temperature in ``area_kwargs`` can't serve the streams.
    """
    settings = _settings(
        hot_utility=hot_utility,
        cold_utility=cold_utility,
        hours_per_year=hours_per_year,
        interest_rate=interest_rate,
        years=years,
        area_cost=area_cost,
        area_kwargs=area_kwargs,
    )

    def tac(dt: float) -> float:
        return float(_tac_kernel(streams, _f(dt), settings).total_annual_cost)

    lo, hi = float(bounds[0]), float(bounds[1])
    if not 0.0 < lo < hi:
        raise ValueError(f"bounds must satisfy 0 < lower < upper, not {lo:g} and {hi:g} K")
    if grid < 2:
        raise ValueError("grid must be at least 2")
    xs = jnp.linspace(lo, hi, grid)
    fs = _tac_curve(streams, xs, settings).total_annual_cost
    fs = jnp.where(jnp.isnan(fs), jnp.inf, fs)
    i = int(jnp.argmin(fs))
    if not bool(jnp.isfinite(fs[i])):
        raise ValueError(
            f"no approach between {lo:g} and {hi:g} K has a finite cost; check the "
            "utility temperatures and the cost law"
        )
    # Golden-section polish within the bracket around the best grid point.
    a = float(xs[max(i - 1, 0)])
    b = float(xs[min(i + 1, grid - 1)])
    c = b - _INV_PHI * (b - a)
    d = a + _INV_PHI * (b - a)
    fc, fd = tac(c), tac(d)
    for _ in range(refine_iters):
        if fc < fd:
            b, d, fd = d, c, fc
            c = b - _INV_PHI * (b - a)
            fc = tac(c)
        else:
            a, c, fc = c, d, fd
            d = a + _INV_PHI * (b - a)
            fd = tac(d)
    # The bracket can hold a jump in the unit count, so keep the best point seen.
    candidates = [(float(fs[i]), float(xs[i])), (tac(0.5 * (a + b)), 0.5 * (a + b))]
    dt_star = jnp.asarray(min(candidates)[1])
    target = _tac_kernel(streams, _f(dt_star), settings)
    return OptimalDtMin(
        dt_min=dt_star,
        total_annual_cost=target.total_annual_cost,
        target=target,
    )
