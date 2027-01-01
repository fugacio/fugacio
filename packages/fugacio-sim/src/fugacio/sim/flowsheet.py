"""Process construction, execution, and checked implicit sensitivities.

A Flowsheet builds a shared ProcessGraph from physical unit kernels and named
streams. Sequential execution orders acyclic units and converges cyclic
partitions by tearing. Simultaneous execution solves the connection equations
with locally assembled sparse Newton steps. Both strategies differentiate the
same converged graph using local unit Jacobians and a sparse implicit solve.

Concrete process iterations run on the host, preserving compiled unit kernels.
An explicit enclosing JIT stages the orchestration. Unit reports, independent
stream checks, and optional physical audits remain acceptance requirements.
The standalone tear_solve functions also support arbitrary floating pytrees;
their small fixed-point derivative uses a dense reference system.
"""

from __future__ import annotations

import warnings
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from functools import lru_cache
from typing import Any, NamedTuple

import jax
import jax.numpy as jnp
from jax import Array
from jax.flatten_util import ravel_pytree
from jax.interpreters import ad

from fugacio.sim.compilation import make_room
from fugacio.sim.continuation import ContinuationResult, continuation_solve
from fugacio.sim.graph import (
    CompiledGraph,
    Partition,
    ProcessGraph,
    ProcessUnit,
    UnitFailure,
    call_unit,
    unit_outlets,
)
from fugacio.sim.numerics import is_traced, newton_iterations, while_loop
from fugacio.sim.stream import Stream, flow_floor
from fugacio.thermo._iteration import captures_tracer, primal_call, ravel_floats
from fugacio.thermo.diagnostics import (
    FugacioWarning,
    SolveReport,
    SolveResult,
    SolveStatus,
    require_converged,
    residual_report,
    with_status,
)
from fugacio.thermo.implicit import gate_tree, implicit_solution
from fugacio.thermo.linear import dense_jacobian

# What JAX raises when a unit closes over a value that's being differentiated.
_CAPTURE_ERRORS = (
    jax.errors.UnexpectedTracerError,
    getattr(ad, "CustomJVPException", jax.errors.UnexpectedTracerError),
)

TEAR_METHODS: tuple[str, ...] = ("anderson", "wegstein", "newton")
"""Recycle convergence methods accepted by `tear_solve` and `Flowsheet.solve`."""


class TearResult(NamedTuple):
    """Recycle state and the independently checked fixed-point residual."""

    value: Any
    report: SolveReport


#: Most that one step may change a flow, and a temperature or pressure, of a recycle by.
_FLOW_FACTOR, _STATE_FACTOR = 10.0, 2.0
#: Largest flow of a component in a recycle, next to everything that enters or starts there.
_LARGEST_RECYCLE = 1e6
#: Flow, next to all feeds, that a failed solve reports as a sign of accumulation.
_LARGE_FLOW = 20.0
#: Shortest part of a step to try before a plain pass replaces it.
_SHORTEST = 1 / 16
#: Change in the gain of a flow, next to the change in the flow, that counts as none.
_UNRESPONSIVE = 1e-9
#: Passes that an Anderson step combines, and how much their weights are damped.
_MEMORY, _DAMPING = 8, 1e-12


def _step_factors(tear: Any) -> Array:
    """The factor by which a step may change each number of a tear, or infinity.

    Only the numbers of a stream have one: they can't be negative, and an extrapolation from
    two passes that hardly differ can be off by many orders of magnitude.
    """

    def factors(part: Any) -> Any:
        if not isinstance(part, Stream):
            return jnp.full(jnp.shape(part), jnp.inf)
        flow, state = jnp.full_like(part.n, _FLOW_FACTOR), jnp.asarray(_STATE_FACTOR)
        return Stream(flow, state, state, part.components, flow)

    limits = jax.tree_util.tree_map(factors, tear, is_leaf=lambda x: isinstance(x, Stream))
    return ravel_floats(limits)[0]


def magnitudes(streams: Mapping[str, Stream], floor: Array) -> dict[str, Stream]:
    """The smallest size that counts for each number of the streams, to scale errors with.

    Args:
        streams: Streams by name.
        floor: Smallest flow that counts (mol/s), from `flow_floor`.

    Returns:
        A stream for each name, with the sizes instead of values.
    """
    one = jnp.asarray(1.0)
    return {
        name: Stream(jnp.full_like(s.n, floor), one, one, s.components, jnp.full_like(s.n, floor))
        for name, s in streams.items()
    }


def _tear_iterations(
    g: Callable[[Array, Any], Array],
    x0: Array,
    theta: Any,
    method: str,
    q_min: float,
    q_max: float,
    tol: float,
    atol: float,
    max_iter: int,
    mapped0: Array | None,
    limit: Array,
    ceiling: Array,
) -> SolveResult:
    """Converge a recycle while retaining iterations and a residual check."""
    limited = jnp.isfinite(limit)

    def grown(x: Array) -> Array:
        """Whether a flow has passed the ceiling."""
        return jnp.any((limit == _FLOW_FACTOR) & (x > ceiling))

    # Below 1 mol/s, flows are compared with everything that enters.
    floor = jnp.where(limit == _FLOW_FACTOR, flow_floor(ceiling / _LARGEST_RECYCLE), 1.0)
    scale = jnp.maximum(jnp.abs(x0), floor)

    def residual(y: Array, th: Any) -> Array:
        x = y * scale
        return (g(x, th) - x) / scale

    if method == "newton":
        result = newton_iterations(
            residual,
            lambda x, p: dense_jacobian(residual, x, p, vectorize=False),
            x0 / scale,
            theta,
            tolerance=tol,
            max_iterations=max_iter,
            scale=jnp.ones_like(x0),
        )
        x = result.value * scale
        return SolveResult(x, with_status(result.report, grown(x), SolveStatus.INFEASIBLE))

    def error(x: Array, r: Array) -> Array:
        return jnp.max(jnp.abs(r) / (atol + jnp.maximum(jnp.abs(x), floor)))

    def within_reach(following: Array, x: Array, gx: Array) -> Array:
        """Keep the extrapolated numbers of a stream near those of the last pass."""
        smallest, largest = x / limit, limit * jnp.maximum(jnp.maximum(x, gx), 0.0)
        near = jnp.clip(following, smallest, largest)
        return jnp.where(limited & (x >= 0.0), near, following)

    gx0 = g(x0, theta) if mapped0 is None else mapped0

    def cond(carry: tuple) -> Array:
        x, gx, _, _, _, i, _, _ = carry
        going = (error(x, gx - x) > tol) & jnp.all(jnp.isfinite(gx)) & (i < max_iter)
        return going & ~grown(x)

    def accelerated(x: Array, gx: Array, responses: Array, changes: Array) -> Array:
        """Combine the last passes so that their errors cancel as well as they can.

        Each row of ``responses`` says how the error changed from one pass to the next, and
        the same row of ``changes`` how the result did. The best weights solve a least-squares
        problem, whose rows are normalized because they shrink from pass to pass.
        """
        size = jnp.linalg.norm(responses, axis=1)
        size = jnp.where(size > 0.0, size, 1.0)
        unit = responses / size[:, None]
        gram = unit @ unit.T + _DAMPING * jnp.eye(_MEMORY)
        weights = jnp.linalg.solve(gram, unit @ ((gx - x) / scale)) / size
        return gx - weights @ changes

    def body(carry: tuple) -> tuple:
        x, gx, prev_x, prev_g, memory, i, _, _ = carry
        if method == "wegstein":
            dx = x - prev_x
            slope = (gx - prev_g) / jnp.where(jnp.abs(dx) > 1e-13, dx, 1.0)
            slope = jnp.where((i > 0) & (jnp.abs(dx) > 1e-13), slope, 0.0)
            denominator = slope - 1.0
            q = slope / jnp.where(jnp.abs(denominator) > 1e-13, denominator, 1.0)
            q = jnp.where(jnp.abs(denominator) > 1e-13, q, 0.0)
            q = jnp.clip(q, q_min, q_max)
            x_new = within_reach(q * x + (1.0 - q) * gx, x, gx)
            g_new = g(x_new, theta)
        else:
            # The first row is zero, because the first two passes are the same one.
            latest = jnp.stack([((gx - x) - (prev_g - prev_x)) / scale, gx - prev_g])
            memory = memory.at[:, i % _MEMORY].set(latest)
            following = accelerated(x, gx, *memory)
            # A flow that gains the same amount whatever its size has no steady state in sight.
            moved, response = x - prev_x, (gx - x) - (prev_g - prev_x)
            gains = (limit == _FLOW_FACTOR) & (gx - x > tol * scale) & (jnp.abs(moved) > 0.0)
            endless = gains & (jnp.abs(response) <= _UNRESPONSIVE * jnp.abs(moved))
            following = within_reach(jnp.where(endless, jnp.inf, following), x, gx)

            def search_cond(state: tuple) -> Array:
                return ~state[3]

            def search_body(state: tuple) -> tuple:
                alpha, point, _, _ = state
                mapped = g(point, theta)
                retry = (alpha > 0.0) & ~jnp.all(jnp.isfinite(mapped))
                # The last resort is a plain pass, which can always be repeated.
                alpha = jnp.where(retry, jnp.where(alpha > _SHORTEST, alpha / 2, 0.0), alpha)
                shorter = jnp.where(alpha > 0.0, x + alpha * (following - x), gx)
                return alpha, jnp.where(retry, shorter, point), mapped, ~retry

            # One call site for every trial, including alpha=1. Embedding g
            # before AND inside the search duplicates a full column/exchanger
            # graph in XLA. The map in the final state always belongs to x_new.
            _, x_new, g_new, _ = while_loop(
                search_cond, search_body, (jnp.asarray(1.0), following, gx, jnp.asarray(False))
            )
        step = error(x_new, x_new - x)
        return x_new, g_new, x, gx, memory, i + 1, step, error(x_new, g_new - x_new)

    memory = jnp.zeros((2, _MEMORY, x0.size))
    initial = (x0, gx0, x0, gx0, memory, jnp.asarray(0), jnp.asarray(0.0), error(x0, gx0 - x0))
    x, gx, _, _, _, iterations, step, _ = while_loop(cond, body, initial)
    r = (gx - x) / (atol + jnp.maximum(jnp.abs(x), floor))
    report = residual_report(r, tol, iterations=iterations, step_norm=step)
    return SolveResult(x, with_status(report, grown(x), SolveStatus.INFEASIBLE))


def _make_flat_map(g: Callable[..., Any], unravel: Callable[..., Any]) -> Callable[..., Any]:
    def flat_map(x: Array, theta: Any) -> Array:
        return ravel_pytree(g(unravel(x), theta))[0]

    return flat_map


_cached_flat_map = lru_cache(maxsize=32)(_make_flat_map)


def tear_solve_with_info(
    g: Callable[[Any, Any], Any],
    tear0: Any,
    theta: Any = None,
    *,
    method: str = "anderson",
    q_min: float = -5.0,
    q_max: float = 0.0,
    tol: float = 1e-10,
    atol: float = 1e-12,
    max_iter: int = 200,
) -> TearResult:
    """Solve a recycle, reporting its actual fixed-point residual.

    ``g(tear, theta)`` and ``tear0`` must have identical pytree structures.
    Both JVPs and VJPs solve the linearized fixed-point equations independently
    of the forward acceleration. An unconverged iterate has nonfinite
    sensitivities. ``q_max`` may be raised toward one to damp oscillatory maps.

    Args:
        g: One flowsheet pass.
        tear0: Starting recycle state, as any floating-point pytree.
        theta: Differentiable operating parameters and upstream streams.
        method: ``"anderson"``, ``"wegstein"``, or ``"newton"``.
        q_min: Minimum Wegstein acceleration factor.
        q_max: Maximum Wegstein acceleration factor.
        tol: Scaled fixed-point residual tolerance.
        atol: Absolute floor added to the per-variable scaling.
        max_iter: Forward iteration cap.

    Returns:
        The best recycle state and its solve report.

    Raises:
        ValueError: For an unknown method or invalid numerical options.
    """
    return _solve_tear(
        g,
        tear0,
        theta,
        jnp.asarray(jnp.inf),
        method=method,
        q_min=q_min,
        q_max=q_max,
        tol=tol,
        atol=atol,
        max_iter=max_iter,
    )


def _solve_tear(
    g: Callable[[Any, Any], Any],
    tear0: Any,
    theta: Any,
    ceiling: Array,
    *,
    method: str,
    q_min: float = -5.0,
    q_max: float = 0.0,
    tol: float,
    atol: float = 1e-12,
    max_iter: int,
    mapped0: Any = None,
) -> TearResult:
    """Solve a recycle, and stop once a component's flow exceeds ``ceiling``.

    Something that enters a loop and can't leave accumulates. The recycle would grow until
    the feed is lost in its roundoff, and then pass for converged.
    """
    if method not in TEAR_METHODS:
        raise ValueError(f"unknown tear method {method!r}; choose from {TEAR_METHODS}")
    if tol <= 0 or atol <= 0 or max_iter < 0 or q_min > q_max:
        raise ValueError("invalid tear solver tolerances, iteration cap, or acceleration bounds")
    flat0, unravel = ravel_pytree(tear0)

    # The iteration kernel stages this map for the forward solve. Leave the
    # map itself unstaged so implicit linearization can call the individual
    # unit kernels without compiling a combined column/exchanger derivative.
    # Stable callback identities let the forward kernel reuse its executable.
    try:
        hash((g, unravel))
    except TypeError:
        # Arbitrary callable objects remain supported even if they can't be
        # cache keys. JAX's ordinary ravel inverse is hashable by tree/shape.
        g_flat = _make_flat_map(g, unravel)
    else:
        g_flat = _cached_flat_map(g, unravel)

    start, params = jax.lax.stop_gradient((flat0, theta))
    # A modular host solve can reuse compiled unit kernels for this initial
    # pass. Keep it out of the iteration executable, where it would duplicate
    # the complete recycle body. Under an enclosing JIT it remains traceable.
    if method == "newton":
        mapped = None
    elif mapped0 is None:
        mapped = g_flat(start, params)
    else:
        mapped = jax.lax.stop_gradient(ravel_pytree(mapped0)[0])
    raw = _tear_iterations(
        g_flat,
        start,
        params,
        method,
        q_min,
        q_max,
        tol,
        atol,
        max_iter,
        mapped,
        _step_factors(tear0),
        jax.lax.stop_gradient(ceiling),
    )
    report = jax.lax.stop_gradient(raw.report)

    def residual(x: Array, th: Any) -> Array:
        return g_flat(x, th) - x

    value = implicit_solution(
        residual,
        jax.lax.stop_gradient(raw.value),
        theta,
        report.converged,
        "sequential",
    )
    return TearResult(unravel(value), report)


def _finite(tree: Any) -> bool:
    """Whether every number of a concrete pytree is finite."""
    return all(bool(jnp.all(jnp.isfinite(x))) for x in jax.tree_util.tree_leaves(tree))


def _nan_unless(ok: Array, value: Any, inputs: Any) -> Any:
    """Mask a rejected result, and give it NaN derivatives in every input."""
    masked = jax.tree_util.tree_map(lambda x: jnp.where(ok, x, jnp.nan), value)
    return gate_tree(masked, ok, inputs)


def tear_solve(
    g: Callable[[Any, Any], Any],
    tear0: Any,
    theta: Any = None,
    *,
    method: str = "anderson",
    q_min: float = -5.0,
    q_max: float = 0.0,
    tol: float = 1e-10,
    atol: float = 1e-12,
    max_iter: int = 200,
    check: bool = True,
) -> Any:
    """Return a converged recycle, with implicit forward and reverse derivatives.

    Eager calls raise on failure by default. Under JAX transforms the failed
    value is nonfinite; use `tear_solve_with_info` to retain diagnostics
    and the best iterate. ``check=False`` also returns that best iterate.

    Args:
        g: One pass around the loop, ``g(tear, theta)``, which returns the new tear.
        tear0: First guess of the tear, as any pytree.
        theta: Parameters to differentiate with respect to.
        method: ``"anderson"``, ``"wegstein"``, or ``"newton"``.
        q_min: Lower limit on Wegstein's acceleration factor.
        q_max: Upper limit on Wegstein's acceleration factor.
        tol: Relative tolerance on the tear.
        atol: Absolute tolerance on the tear, in its own units.
        max_iter: Iteration cap.
        check: Raise if an eager solve fails.

    Returns:
        The converged recycle, with the structure of ``tear0``.

    Raises:
        ConvergenceError: If an eager calculation doesn't converge.
        ValueError: If numerical options are invalid.
    """
    result = tear_solve_with_info(
        g,
        tear0,
        theta,
        method=method,
        q_min=q_min,
        q_max=q_max,
        tol=tol,
        atol=atol,
        max_iter=max_iter,
    )
    if check:
        require_converged(result.report, "recycle")
        return _nan_unless(result.report.converged, result.value, theta)
    return result.value


UnitFn = Callable[..., Any]


def _record(result: Any, failure: UnitFailure | None) -> UnitRecord:
    """The energy and report evidence a unit returned."""
    zero, evidence = jnp.asarray(0.0), hasattr(result, "outlets")
    report = residual_report(jnp.zeros(1))
    if evidence:
        report = getattr(result, "report", report)
    # A traced unit that returns plain streams can only say that it failed with NaN.
    finite = [jnp.isfinite(v) for s in unit_outlets(result) for v in (*s.n, s.t, s.p)]
    failed = report.converged & ~jnp.all(jnp.asarray(finite))
    report = with_status(report, failed, SolveStatus.NONFINITE)
    return UnitRecord(
        heat=jnp.asarray(getattr(result, "heat", zero)) if evidence else zero,
        work=jnp.asarray(getattr(result, "work", zero)) if evidence else zero,
        report=report if failure is None else failure.report,
        failure="" if failure is None else failure.context,
    )


@dataclass(frozen=True)
class UnitRecord:
    """Energy and solve evidence a unit returned alongside its outlets.

    Attributes:
        heat: Heat into the fluid (W); zero if the unit reports none.
        work: Shaft work into the fluid (W); zero if the unit reports none.
        report: The unit's own solve report (a converged placeholder for units
            that return plain streams).
        failure: What an eager unit was calculating when it failed, or an empty string.
    """

    heat: Array
    work: Array
    report: SolveReport
    failure: str = ""


@dataclass(frozen=True)
class FlowsheetResult:
    """Named streams with per-block convergence, unit evidence, and physical audits.

    Attributes:
        streams: All feeds and computed streams.
        reports: Solve reports keyed by ``unit:``, ``recycle:``, or ``stream:`` name. A
            simultaneous solve has one ``process`` report instead of the recycles'.
        units: Heat, work, and report retained from each unit's result.
        audits: Physical acceptance of each stream (empty without a model).
        unit_results: Complete unit pytrees when ``retain_results=True``.
        feeds: Names of the streams that enter the plant.
    """

    streams: dict[str, Stream]
    reports: dict[str, SolveReport]
    units: dict[str, UnitRecord] = field(default_factory=dict)
    audits: dict[str, Any] = field(default_factory=dict)
    unit_results: dict[str, Any] = field(default_factory=dict)
    feeds: tuple[str, ...] = ()

    @property
    def converged(self) -> Array:
        """Whether every recycle, unit, and stream-structure check succeeded."""
        return jnp.all(jnp.asarray([r.converged for r in self.reports.values()]))

    @property
    def accepted(self) -> Array:
        """Converged, and every non-empty audited stream passed physical acceptance.

        Without audits (no flowsheet ``model``), this equals `converged`: no
        physical acceptance is claimed that wasn't checked.
        """
        ok = [
            (self.streams[name].total <= 0) | report.accepted
            for name, report in self.audits.items()
        ]
        return self.converged & jnp.all(jnp.asarray(ok if ok else [True]))

    @property
    def report(self) -> SolveReport:
        """The first failed block report, or the largest converged residual."""
        reports = tuple(self.reports.values())
        if not reports:
            return residual_report(jnp.zeros(0))
        scores = jnp.array([jnp.where(r.converged, r.residual_norm, jnp.inf) for r in reports])
        index = jnp.argmax(scores)
        return jax.tree_util.tree_map(lambda *values: jnp.stack(values)[index], *reports)

    def __getitem__(self, name: str) -> Stream:
        return self.streams[name]

    def check(self) -> None:
        """Raise with the responsible block's name if any calculation failed.

        Raises:
            ConvergenceError: For a failed recycle, unit, or stream structure.
            PhysicalAcceptanceError: For an audited stream that failed physical
                acceptance (for example, a vapor-liquid state that is actually
                liquid-liquid unstable).
        """
        from fugacio.thermo.acceptance import require_accepted

        def later(item: tuple[str, SolveReport]) -> bool:
            """Whether a report comes after that of a recycle that grows without limit."""
            endless = item[1].status == SolveStatus.INFEASIBLE
            return not (item[0].startswith("recycle:") and not is_traced(endless) and bool(endless))

        for name, report in sorted(self.reports.items(), key=later):
            kind, _, unit = name.partition(":")
            failure = self.units[unit].failure if kind == "unit" else ""
            require_converged(
                report,
                f"unit {unit}: {failure}" if failure else name,
                hint=self._advice(kind, report) if kind in ("recycle", "process") else "",
            )
        for name, audit in self.audits.items():
            total = self.streams[name].total
            if not is_traced(total) and float(total) > 0:
                require_accepted(audit, f"stream {name}")

    def _advice(self, kind: str, report: SolveReport) -> str:
        """What may help a recycle that failed."""
        if hint := self._accumulation(report):
            return hint
        if kind != "process" or is_traced(report) or bool(report.converged):
            return ""
        return 'strategy="sequential" converges from farther away'

    def _accumulation(self, report: SolveReport) -> str:
        """A hint for a recycle that has grown out of proportion to the feeds."""
        advice = (
            "Something that enters may be unable to leave. Give it an outlet, such as a purge, or "
            "change the conditions"
        )
        if is_traced((report, self.streams)) or bool(report.converged):
            return ""
        if int(report.status) == SolveStatus.INFEASIBLE:
            return f"The recycle grows without limit. {advice}"
        fed = sum(float(self.streams[name].total) for name in self.feeds)
        name, flow = max(
            ((name, float(s.total)) for name, s in self.streams.items()),
            key=lambda item: item[1] if item[1] == item[1] else -1.0,
        )
        if not flow > _LARGE_FLOW * fed > 0.0:
            return ""
        return f"Stream {name} has grown to {flow / fed:.0f} times the feeds. {advice}"


@dataclass
class Flowsheet:
    """A declarative flowsheet: named streams produced by connected units.

    Build a flowsheet by registering feeds and units, then call `solve`. Each
    unit is a plain function of its input streams (and the shared ``theta``)
    returning one or more output streams. The flowsheet works out the
    calculation order itself: `partition` groups the units into strongly
    connected blocks, orders the blocks, and chooses tear streams inside every
    recycle loop. `tear` optionally designates a tear by hand together with its
    starting guess; automatically selected tears are seeded by one pass of the
    loop with an empty recycle.

    Example::

        fs = Flowsheet()
        fs.feed("fresh", fresh_stream)
        fs.unit("mixer", lambda fresh, rec, th: mix([fresh, rec]),
                inputs=("fresh", "recycle"), outputs=("mixed",))
        fs.unit("drum", lambda mixed, th: flash_drum(mixed, th["T"], th["P"]),
                inputs=("mixed",), outputs=("vapor", "liquid"))
        fs.unit("split", lambda liq, th: splitter(liq, [th["r"], 1 - th["r"]]),
                inputs=("liquid",), outputs=("recycle", "purge"))
        streams = fs.solve({"T": 320.0, "P": 2e6, "r": 0.6})
        product = streams["vapor"]

    Attributes:
        feeds: Feed streams by name.
        units: Registered units, in order.
        tears: Tear streams set by hand, with their starting guesses.
        model: Property package used to audit the streams.
    """

    feeds: dict[str, Stream] = field(default_factory=dict)
    units: list[ProcessUnit] = field(default_factory=list)
    tears: dict[str, Stream] = field(default_factory=dict)
    model: Any = None
    _maps: dict[Partition, Any] = field(default_factory=dict, repr=False, compare=False)
    _graphs: dict[Any, CompiledGraph] = field(default_factory=dict, repr=False, compare=False)

    def feed(self, name: str, stream: Stream) -> Flowsheet:
        """Register a fresh feed stream by name. Returns ``self`` for chaining.

        Raises:
            ValueError: If the name is already taken. To change an existing feed,
                assign to ``feeds[name]``.
        """
        if name in self.feeds:
            raise ValueError(f"duplicate feed name {name!r}")
        self.feeds[name] = stream
        return self

    def unit(
        self,
        name: str,
        fn: UnitFn,
        *,
        inputs: str | Sequence[str],
        outputs: str | Sequence[str],
    ) -> Flowsheet:
        """Register a unit ``fn(*input_streams, theta) -> output stream(s)``.

        ``fn`` receives the named input streams positionally followed by the shared
        ``theta`` pytree, and returns either a single `Stream` (for one
        output name) or a tuple/list of streams aligned with ``outputs``. A unit
        may close over constants, but anything you differentiate has to arrive
        through ``theta`` or a feed.

        Args:
            name: Unique unit name, used in reports and errors.
            fn: The unit's calculation.
            inputs: Input stream names, or one name.
            outputs: Output stream names, or one name.

        Returns:
            ``self`` for chaining.

        Raises:
            ValueError: If the unit name is already taken.
        """
        inputs = (inputs,) if isinstance(inputs, str) else tuple(inputs)
        outputs = (outputs,) if isinstance(outputs, str) else tuple(outputs)
        if any(u.name == name for u in self.units):
            raise ValueError(f"duplicate unit name {name!r}")
        self.units.append(ProcessUnit(name, fn, inputs, outputs))
        self._maps.clear()
        self._graphs.clear()
        return self

    def tear(self, name: str, guess: Stream) -> Flowsheet:
        """Designate stream ``name`` as a recycle tear with an initial ``guess``.

        Hand-designated tears are honored by `partition` (and supplemented if
        they don't break every loop). Designating a tear is also the way to
        provide a starting guess for a stream whose component list differs from
        the feeds', which the automatic seed cannot infer.
        """
        self.tears[name] = guess
        self._maps.clear()
        self._graphs.clear()
        return self

    # -- structure ---------------------------------------------------------- #
    @property
    def graph(self) -> ProcessGraph:
        """The canonical graph used by every execution strategy."""
        return ProcessGraph(tuple(self.feeds), tuple(self.units), tuple(self.tears))

    def partition(self) -> list[Partition]:
        """Validate connectivity and choose recycle partitions in the shared graph."""
        return self.graph.partition()

    # -- evaluation --------------------------------------------------------- #
    def _run_units(
        self,
        names: Sequence[str],
        streams: dict[str, Stream],
        theta: Any,
        records: dict[str, UnitRecord] | None = None,
        *,
        trial: bool = False,
    ) -> dict[str, Stream]:
        by_name = {u.name: u for u in self.units}
        for name in names:
            u = by_name[name]
            result, failure = call_unit(u, [streams[s] for s in u.inputs], theta, trial=trial)
            produced = unit_outlets(result)
            if len(produced) != len(u.outputs):
                raise ValueError(
                    f"unit {u.name!r} produced {len(produced)} outputs, expected {len(u.outputs)}"
                )
            for out_name, out_stream in zip(u.outputs, produced, strict=True):
                streams[out_name] = out_stream
            if records is not None:
                records[u.name] = _record(result, failure)
        return streams

    def _run_from_feeds(
        self, block: Partition, streams: dict[str, Stream], wanted: Sequence[str], theta: Any
    ) -> Stream:
        """Run a block's units into ``streams`` until each ``wanted`` one is there.

        The pass goes forward from the streams that are known. An inlet that isn't known yet
        is empty, at the state of another inlet of the same unit, so that it enters at a
        pressure that the unit expects. Returns the last empty stream.
        """

        def empty_at(stream: Stream) -> Stream:
            return Stream(jnp.zeros_like(stream.n), stream.t, stream.p, stream.components)

        empty = empty_at(next(iter(streams.values())))
        pending = [u for u in self.units if u.name in block.units]
        while pending and not all(name in streams for name in wanted):
            unknown = [sum(name not in streams for name in u.inputs) for u in pending]
            # Units that know all of their inlets come first, then those that know the most.
            started = [
                (missing, i)
                for i, (u, missing) in enumerate(zip(pending, unknown, strict=True))
                if missing < len(u.inputs)
            ]
            unit = pending.pop(min(started)[1] if started else 0)
            known = [streams[name] for name in unit.inputs if name in streams]
            sound = [s for s in known if is_traced(s) or bool(s.report.converged)]
            if sound:
                empty = empty_at(sound[0])
            local = {**{name: empty for name in unit.inputs}, **streams}
            self._run_units((unit.name,), local, theta)
            streams.update({name: local[name] for name in unit.outputs})
        return empty

    def _seed_tears(
        self,
        block: Partition,
        streams: dict[str, Stream],
        theta: Any,
        given: Mapping[str, Stream],
    ) -> tuple[Stream, ...]:
        """Starting guesses for a block's tears: the ``given`` ones, else one empty pass."""
        guesses = dict(given)
        missing = [t for t in block.tears if t not in given]
        if missing:
            if not streams:
                raise ValueError(
                    f"recycle block {', '.join(block.units)} has no upstream stream to seed "
                    f"its tear(s) {', '.join(missing)}; supply a guess with Flowsheet.tear"
                )
            trial = {**streams, **given}
            with warnings.catch_warnings():
                # What a unit says about the empty recycle isn't about the answer.
                warnings.simplefilter("ignore", FugacioWarning)
                empty = self._run_from_feeds(block, trial, missing, theta)
            for t in missing:
                # If a unit fails on the empty recycle, start there anyway: the solve then
                # stops at the point that shows which unit it was.
                failed = not is_traced(trial[t]) and not bool(trial[t].report.converged)
                guesses[t] = empty if failed else trial[t]
        return tuple(jax.lax.stop_gradient(guesses[t]) for t in block.tears)

    def _starting_tears(
        self,
        block: Partition,
        streams: dict[str, Stream],
        theta: Any,
        guess: Mapping[str, Stream] | None,
    ) -> tuple[tuple[Stream, ...], tuple[Stream, ...] | None]:
        """The first tears of a block, and what one pass makes of them if that's known.

        A guess often comes from a plant at other pressures. A unit that would have to raise
        a pressure refuses that state, though nothing is wrong with the new plant. So where
        a given guess doesn't run, its pressures come from a pass at the new conditions.
        """
        known = {**self.tears, **(guess or {})}
        given = {name: known[name] for name in block.tears if name in known}
        tears = self._seed_tears(block, streams, theta, given)
        if not given or not streams or is_traced((tears, streams, theta)):
            return tears, None
        following = self._block_map(block)(tears, (theta, dict(streams)))
        if _finite(following):
            return tears, following
        fresh = self._seed_tears(block, streams, theta, {})
        restated = tuple(replace(g, p=s.p) for g, s in zip(tears, fresh, strict=True))
        again = self._block_map(block)(restated, (theta, dict(streams)))
        return (restated, again) if _finite(again) else (tears, following)

    def _solve_primal(
        self,
        parameters: Any,
        guess: Mapping[str, Stream] | None,
        strategy: str,
        linear_solver: str,
        method: str,
        tol: float,
        max_iter: int,
    ) -> tuple[dict[str, Stream], dict[str, SolveReport], dict[str, UnitRecord]]:
        """Converge numerical states independently of the surrounding AD trace."""
        raw_theta, raw_feeds = jax.lax.stop_gradient(parameters)
        streams: dict[str, Stream] = dict(raw_feeds)
        reports: dict[str, SolveReport] = {}
        records: dict[str, UnitRecord] = {}
        for block in self.partition():
            if not block.cyclic:
                self._run_units(block.units, streams, raw_theta, records)
            else:
                guesses, following = self._starting_tears(block, streams, raw_theta, guess)
                if strategy == "simultaneous":
                    streams.update(zip(block.tears, guesses, strict=True))
                    self._run_units(block.units, streams, raw_theta, records)
                    continue
                inside = {name for u in self.units if u.name in block.units for name in u.outputs}
                entering = [
                    streams[name]
                    for u in self.units
                    if u.name in block.units
                    for name in u.inputs
                    if name not in inside
                ]
                supply = sum((s.total for s in (*entering, *guesses)), jnp.asarray(0.0))
                converged = _solve_tear(
                    self._block_map(block),
                    guesses,
                    (raw_theta, dict(streams)),
                    _LARGEST_RECYCLE * supply,
                    method=method,
                    tol=tol,
                    max_iter=max_iter,
                    mapped0=following,
                )
                reports["recycle:" + ",".join(block.units)] = converged.report
                streams.update(zip(block.tears, converged.value, strict=True))
                self._run_units(block.units, streams, raw_theta, records)
        if self.units:
            graph = self.compile(streams, linear_solver=linear_solver)
            value = jax.lax.stop_gradient(graph.pack(streams))
            if strategy == "simultaneous":
                floor = flow_floor(sum(s.total for s in raw_feeds.values()))
                solved = newton_iterations(
                    graph.residual,
                    lambda x, p: graph.linearize(x, p)[0],
                    value,
                    (raw_theta, raw_feeds),
                    scale=jnp.maximum(jnp.abs(value), graph.pack(magnitudes(streams, floor))),
                    tolerance=tol,
                    max_iterations=max_iter,
                )
                value = solved.value
                reports["process"] = solved.report
                streams = graph.unpack(value, raw_feeds)
        return streams, reports, records

    def solve_with_info(
        self,
        theta: Any = None,
        *,
        guess: Mapping[str, Stream] | None = None,
        audit: bool = True,
        strategy: str = "sequential",
        linear_solver: str = "sparse",
        method: str = "anderson",
        tol: float = 1e-10,
        max_iter: int = 200,
        retain_results: bool = False,
    ) -> FlowsheetResult:
        """Solve every block and retain reports, unit evidence, and stream audits.

        A numerical failure never raises. A recycle that doesn't converge keeps its best
        iterate for diagnosis. A unit that fails has NaN outlets, its report is under
        ``unit:`` and its name, and the units downstream of it aren't run. Use
        ``result.check()`` at an application boundary, or inspect ``result.converged``
        and ``result.accepted`` inside JIT.

        Args:
            theta: Differentiable parameters, passed to every unit.
            guess: Starting streams by name. Only those that a recycle is torn at matter.
                If a unit refuses their pressures, because they come from other operating
                conditions, a call outside JIT takes the pressures from a fresh pass.
            audit: With a flowsheet ``model``, audit every stream for physical
                acceptance. ``model`` isn't passed to the units.
            strategy: ``"sequential"`` runs the units in order and converges each
                recycle; ``"simultaneous"`` solves all connections together by
                Newton's method on the same graph.
            linear_solver: ``"sparse"``, or ``"dense"`` for a small reference solve.
                The sparse solver never falls back to a dense plant matrix.
            method: How the sequential strategy converges a recycle:
                ``"anderson"``, ``"wegstein"``, or ``"newton"``.
            tol: Scaled residual tolerance of a recycle, or of the simultaneous solve.
            max_iter: Iteration cap of a recycle, or of the simultaneous solve.
            retain_results: Keep each unit's complete result in ``unit_results``.

        Returns:
            A `FlowsheetResult`.

        Raises:
            ValueError: If an option is unknown, or if a unit closes over a value
                that's being differentiated.
        """
        if strategy not in ("sequential", "simultaneous"):
            raise ValueError("strategy must be sequential or simultaneous")
        if method not in TEAR_METHODS:
            raise ValueError(f"unknown recycle method {method!r}; choose from {TEAR_METHODS}")
        if tol <= 0 or max_iter < 0:
            raise ValueError("tol must be positive and max_iter must be nonnegative")
        parameters = (theta, self.feeds)
        make_room()

        def forward(parameters: Any, guesses: Any) -> Any:
            return self._solve_primal(
                parameters, guesses, strategy, linear_solver, method, tol, max_iter
            )

        try:
            streams, reports, records = primal_call(forward, (parameters, guess))
        except _CAPTURE_ERRORS as exc:
            captured = [u.name for u in self.units if captures_tracer(u.fn)]
            if not captured:
                raise
            raise ValueError(
                f"unit {captured[0]!r} closes over a value that's being differentiated; "
                "pass it through theta instead"
            ) from exc
        unit_results: dict[str, Any] = {}
        if self.units:
            graph = self.compile(streams, linear_solver=linear_solver)
            value = graph.pack(streams)
            valid = jnp.all(jnp.asarray([r.converged for r in reports.values()]))
            if strategy == "sequential":
                valid &= jnp.all(jnp.asarray([r.report.converged for r in records.values()]))
            valid &= jnp.all(jnp.asarray([s.report.converged for s in streams.values()]))
            attached = graph.attach(value, parameters, valid)
            streams = graph.unpack(attached, self.feeds)
            # Retained duties need the same implicit stream derivatives. Replay
            # each unit independently, never overwriting another unit's inputs.
            if is_traced(parameters) or strategy == "simultaneous" or retain_results:
                for unit in self.units:
                    result, failure = call_unit(unit, [streams[k] for k in unit.inputs], theta)
                    # A failure leaves no recycle to replay, so keep the record that names it.
                    if failure is None or all(not r.failure for r in records.values()):
                        records[unit.name] = _record(result, failure)
                    if retain_results:
                        unit_results[unit.name] = result
        else:
            # A feed-only graph has no implicit state to attach. Its supplied
            # streams still carry their ordinary input derivatives.
            streams = dict(self.feeds)
        # In order of calculation, so that the unit that failed comes before the recycle and
        # the units that it stopped.
        order = [name for block in self.partition() for name in block.units]
        reports = {"unit:" + name: records[name].report for name in order} | reports
        for name, stream in streams.items():
            reports["stream:" + name] = stream.report
        valid = jnp.all(jnp.asarray([r.converged for r in reports.values()]))
        streams, records, unit_results = gate_tree(
            (streams, records, unit_results), valid, parameters
        )
        audits: dict[str, Any] = {}
        if audit and self.model is not None:
            from fugacio.sim.acceptance import audit_stream

            audits = {name: audit_stream(s, self.model) for name, s in streams.items()}
        return FlowsheetResult(streams, reports, records, audits, unit_results, tuple(self.feeds))

    def compile(
        self, streams: Mapping[str, Stream], *, linear_solver: str = "sparse"
    ) -> CompiledGraph:
        """Reuse structural layouts without retaining a numerical solution."""
        graph = self.graph
        key = (
            graph.feeds,
            tuple((u.name, id(u.fn), u.inputs, u.outputs) for u in graph.units),
            tuple((name, streams[name].components) for u in graph.units for name in u.outputs),
            linear_solver,
        )
        if key not in self._graphs:
            self._graphs[key] = graph.compile(streams, linear_solver=linear_solver)
        return self._graphs[key]

    def solve(self, theta: Any = None, *, check: bool = True, **options: Any) -> dict[str, Stream]:
        """Return named streams after checked recycle convergence and acceptance.

        Eager failures identify the responsible block, unit, or stream. Compiled
        failures produce nonfinite streams; `solve_with_info` retains the
        reports and best iterates for inspection. Set ``check=False`` to return
        best iterates. ``options`` are the keywords of `solve_with_info`.

        Raises:
            ConvergenceError: If an eager block, unit, or stream check fails.
            PhysicalAcceptanceError: If an audited stream fails acceptance.
        """
        result = self.solve_with_info(theta, **options)
        if not check:
            return result.streams
        result.check()
        streams: dict[str, Stream] = _nan_unless(
            result.accepted, result.streams, (theta, self.feeds)
        )
        return streams

    def solve_path(
        self,
        start: Any,
        target: Any,
        *,
        solve_options: Mapping[str, Any] | None = None,
        **options: Any,
    ) -> ContinuationResult:
        """Step from one set of parameters to another, starting each solve from the last.

        Use this for conditions that don't converge from a cold start. A step that
        fails is shortened. The result isn't differentiable; to get derivatives, solve
        at ``target`` with ``guess=path.value.streams``.

        Args:
            start: Parameters that the flowsheet can solve from a cold start.
            target: Parameters to reach, with the same names.
            solve_options: Options for each solve, such as its tolerance.
            **options: Options for `continuation_solve`, such as ``initial_step``.

        Returns:
            The result at ``target``, with its report and every step that was tried.

        Raises:
            ConvergenceError: If the path doesn't reach ``target``.
        """

        def solve(params: Any, previous: Any) -> tuple[FlowsheetResult, SolveReport]:
            settings = dict(solve_options or {})
            if previous is not None:
                settings["guess"] = previous.streams
            result = self.solve_with_info(params, **settings)
            return result, result.report

        return continuation_solve(solve, start, target, **options)

    def _block_map(
        self, block: Partition
    ) -> Callable[[tuple[Stream, ...], tuple[Any, dict[str, Stream]]], tuple[Stream, ...]]:
        """The recycle map ``g(tears, (theta, upstream)) -> tears`` of one cyclic block.

        Maps are cached per partition so explicit enclosing transformations
        reuse function identities. Registering a unit or tear clears the cache.
        """
        if block in self._maps:
            return self._maps[block]

        def g(
            tear_tuple: tuple[Stream, ...], params: tuple[Any, dict[str, Stream]]
        ) -> tuple[Stream, ...]:
            th, base = params
            local = dict(base)
            local.update(zip(block.tears, tear_tuple, strict=True))
            self._run_units(block.units, local, th, trial=True)
            return tuple(local[name] for name in block.tears)

        self._maps[block] = g
        return g


jax.tree_util.register_dataclass(
    UnitRecord, data_fields=["heat", "work", "report"], meta_fields=["failure"]
)
jax.tree_util.register_dataclass(
    FlowsheetResult,
    data_fields=["streams", "reports", "units", "audits", "unit_results"],
    meta_fields=["feeds"],
)

__all__ = [
    "TEAR_METHODS",
    "Flowsheet",
    "FlowsheetResult",
    "Partition",
    "TearResult",
    "UnitRecord",
    "tear_solve",
    "tear_solve_with_info",
]
