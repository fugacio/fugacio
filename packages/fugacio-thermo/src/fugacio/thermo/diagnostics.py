"""Numerical solve reports shared by thermodynamics and process simulation.

Reports contain only arrays and are JAX pytrees. Host applications can raise a
descriptive exception with `require_converged`; compiled applications
inspect ``report.converged`` and retain the report alongside their results.
"""

from __future__ import annotations

import sys
import warnings
from enum import IntEnum
from typing import Any, NamedTuple

import jax
import jax.numpy as jnp
from jax import Array

from fugacio.thermo._gating import gate_tree


class SolveStatus(IntEnum):
    """Stable, machine-readable termination codes.

    ``OUT_OF_DOMAIN`` marks a well-posed request outside a model's domain (for
    example, a saturation pressure above the critical temperature).
    ``TRIVIAL`` marks an equilibrium iteration that collapsed onto identical
    phases where a distinct phase was required.
    """

    CONVERGED = 0
    MAX_ITERATIONS = 1
    NONFINITE = 2
    SINGULAR = 3
    STALLED = 4
    INVALID_INPUT = 5
    INFEASIBLE = 6
    OUT_OF_DOMAIN = 7
    TRIVIAL = 8

    @property
    def meaning(self) -> str:
        """What the status says about a calculation, such as "didn't converge"."""
        return _MEANINGS[self]


_MEANINGS = {
    SolveStatus.CONVERGED: "converged",
    SolveStatus.MAX_ITERATIONS: "didn't converge",
    SolveStatus.NONFINITE: "has no finite solution",
    SolveStatus.SINGULAR: "has a singular system of equations",
    SolveStatus.STALLED: "stopped before it converged",
    SolveStatus.INVALID_INPUT: "can't work with this input",
    SolveStatus.INFEASIBLE: "can't meet its specification",
    SolveStatus.OUT_OF_DOMAIN: "is outside the range of the property model",
    SolveStatus.TRIVIAL: "found no separate phases",
}


class SolveReport(NamedTuple):
    """Termination information for a nonlinear or linear calculation.

    Attributes:
        status: A `SolveStatus` code.
        iterations: Number of attempted iterations.
        residual_norm: Maximum absolute scaled residual.
        step_norm: Maximum absolute scaled last step.
        worst_equation: Index of the largest scaled residual, or -1 if absent.
    """

    status: Array
    iterations: Array
    residual_norm: Array
    step_norm: Array
    worst_equation: Array

    @property
    def converged(self) -> Array:
        """Whether the residual passed its tolerance and is finite."""
        return (self.status == SolveStatus.CONVERGED) & jnp.isfinite(self.residual_norm)

    def to_dict(self) -> dict[str, Any]:
        """Return a strict-JSON-compatible report for a concrete calculation."""
        import math

        status = SolveStatus(int(self.status))
        if status == SolveStatus.CONVERGED and not bool(self.converged):
            status = SolveStatus.NONFINITE  # Only the residual shows it.
        residual = float(self.residual_norm)
        step = float(self.step_norm)
        return {
            "converged": bool(self.converged),
            "status": status.name.lower(),
            "iterations": int(self.iterations),
            "residual_norm": residual if math.isfinite(residual) else None,
            "step_norm": step if math.isfinite(step) else None,
            "worst_equation": int(self.worst_equation),
        }


class SolveResult(NamedTuple):
    """A best available solution and its independently checked solve report."""

    value: Array
    report: SolveReport


def nan_unless_converged(value: Any, report: SolveReport) -> Any:
    """Replace every leaf of ``value`` with NaN when ``report`` didn't converge.

    This is the value-only contract of Fugacio's public equilibrium calls: a
    failed solve never returns a finite number, or a finite derivative. A failed
    result that the caller goes on to discard contributes a gradient of zero.

    Args:
        value: Any pytree of arrays.
        report: Report of the solve.

    Returns:
        ``value``, or NaN in every floating leaf.
    """
    ok = report.converged

    def mask(leaf: Any) -> Any:
        leaf = jnp.asarray(leaf)
        if not jnp.issubdtype(leaf.dtype, jnp.inexact):
            return leaf
        return jnp.where(ok, leaf, jnp.nan)

    return gate_tree(jax.tree_util.tree_map(mask, value), ok, value)


def with_status(report: SolveReport, failed: Array, status: SolveStatus | Array) -> SolveReport:
    """Override a report's status with ``status`` (a code or a status array) where ``failed``.

    Args:
        report: Report of the solve.
        failed: Where the check failed.
        status: The status to report there.

    Returns:
        The updated report.
    """
    return report._replace(status=jnp.where(failed, status, report.status))


def canonical_report(report: SolveReport) -> SolveReport:
    """Give every report field a fixed dtype.

    Reports assembled on different code paths can differ in integer width or
    JAX weak typing; `jax.lax.cond` and `jax.lax.switch` require identical
    branch outputs, so branches return canonical reports.

    Args:
        report: Report of the solve.

    Returns:
        The same report with fixed dtypes.
    """
    return SolveReport(
        status=jnp.asarray(report.status, dtype=jnp.int32),
        iterations=jnp.asarray(report.iterations, dtype=jnp.int32),
        residual_norm=jnp.asarray(report.residual_norm, dtype=float),
        step_norm=jnp.asarray(report.step_norm, dtype=float),
        worst_equation=jnp.asarray(report.worst_equation, dtype=jnp.int32),
    )


class ConvergenceError(RuntimeError):
    """A failed calculation, with its machine-readable report attached."""

    def __init__(
        self,
        report: SolveReport,
        context: str = "calculation",
        labels: tuple[str, ...] = (),
        hint: str = "",
    ) -> None:
        self.report = report
        self.context = context
        status = SolveStatus(int(report.status))
        if status == SolveStatus.CONVERGED:  # The residual isn't finite.
            status = SolveStatus.NONFINITE
        index, count = int(report.worst_equation), int(report.iterations)
        where = labels[index] if 0 <= index < len(labels) else f"equation {index}"
        details = [
            f"status {status.name.lower()}",
            *([f"{count} iteration{'s' * (count != 1)}"] if count > 0 else []),
            f"scaled residual {float(report.residual_norm):.3g}" + f" in {where}" * (index >= 0),
        ]
        message = f"{context} failed: it {status.meaning} ({', '.join(details)})"
        super().__init__(f"{message}. {hint}" if hint else message)


class FugacioWarning(UserWarning):
    """Something to know about a result that isn't wrong enough for an error.

    Every warning from Fugacio is one, so one filter covers them all.
    """


def warn_caller(warning: FugacioWarning) -> None:
    """Warn at the line that called into Fugacio, past its own frames and those of JAX.

    Args:
        warning: The warning.
    """
    level, frame = 1, sys._getframe()
    while frame.f_back and frame.f_globals.get("__name__", "").startswith(("fugacio.", "jax.")):
        level, frame = level + 1, frame.f_back
    warnings.warn(warning, stacklevel=level)


def require_converged(
    report: SolveReport,
    context: str = "calculation",
    labels: tuple[str, ...] = (),
    hint: str = "",
) -> None:
    """Raise for a concrete failed report; leave traced reports to compiled callers.

    This function performs no callbacks or side effects inside JAX transforms.
    Differentiable solver values use nonfinite derivatives on failed solves;
    compiled callers should also inspect the returned report explicitly.

    Args:
        report: Report of the solve.
        context: What was solved, for the error message.
        labels: Names of the equations, for the error message.
        hint: A closing sentence for the error message.

    Raises:
        ConvergenceError: If a concrete report indicates failure.
    """
    if isinstance(report.status, jax.core.Tracer):
        return
    if not bool(report.converged):
        raise ConvergenceError(report, context, labels, hint)


def residual_report(
    residual: Array,
    tol: Array | float = 1e-8,
    *,
    iterations: Array | int = 0,
    step_norm: Array | float = 0.0,
    failure: SolveStatus = SolveStatus.MAX_ITERATIONS,
) -> SolveReport:
    """Grade a scaled residual independently of an iteration's stopping rule.

    Args:
        residual: Scaled residuals, of any shape.
        tol: Largest residual of a converged solve.
        iterations: Number of iterations made.
        step_norm: Size of the last step.
        failure: Status of a finite residual above ``tol``.

    Returns:
        The report.
    """
    flat = jnp.ravel(jnp.asarray(residual, dtype=float))
    norm = jnp.max(jnp.abs(flat), initial=0.0)
    finite = jnp.all(jnp.isfinite(flat))
    status = jnp.where(
        finite, jnp.where(norm <= tol, SolveStatus.CONVERGED, failure), SolveStatus.NONFINITE
    )
    worst = jnp.argmax(jnp.abs(flat)) if flat.size else jnp.asarray(-1)
    return jax.lax.stop_gradient(
        SolveReport(status, jnp.asarray(iterations), norm, jnp.asarray(step_norm), worst)
    )
