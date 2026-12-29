"""Structured Jacobians and checked, implicitly differentiated linear solves.

The block representation stores a nearest-neighbor chain and a small dense
border. Coloring assembles its Jacobian without a stage-sized autodiff batch.
Orthogonal elimination works through the chain once, so its cost is proportional
to the number of blocks, and it's as stable as a dense QR factorization. Each
solution is checked against the original equations.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, NamedTuple, Protocol

import jax
import jax.numpy as jnp
from jax import Array
from jax.scipy.linalg import solve_triangular


class LinearReport(NamedTuple):
    """Independent check of a linear solution.

    ``backward_error`` compares the residual with the sizes of the matrix and the
    solution. ``relative_residual`` compares it with the right-hand side, apart from the
    unavoidable rounding of each equation's own terms.
    """

    accepted: Array
    backward_error: Array
    relative_residual: Array

    def to_dict(self) -> dict[str, Any]:
        """Return concrete JSON data, retaining a nonfinite residual as null."""
        import math

        error = float(self.backward_error)
        residual = float(self.relative_residual)
        return {
            "accepted": bool(self.accepted),
            "backward_error": error if math.isfinite(error) else None,
            "relative_residual": residual if math.isfinite(residual) else None,
        }


class LinearResult(NamedTuple):
    """Solution and residual evidence; a rejected solution has nonfinite values."""

    value: Array
    report: LinearReport


class Jacobian(Protocol):
    """Matrix operations required by Newton and implicit differentiation."""

    def solve(self, rhs: Array) -> Array:
        """Solve for one or several right-hand sides."""
        ...

    def scaled(self, rows: Array, columns: Array) -> Jacobian:
        """Return ``diag(rows) @ self @ diag(columns)``."""
        ...

    def to_dense(self) -> Array:
        """Materialize the matrix for a reference solve or diagnosis."""
        ...


JacobianFn = Callable[[Array, Any], Jacobian]


def residual_errors(
    matvec: Callable[[Array], Array],
    magnitude_matvec: Callable[[Array], Array],
    x: Array,
    rhs: Array,
) -> tuple[Array, Array]:
    """Backward error and relative residual of ``A x = rhs``, as in `LinearReport`.

    Args:
        matvec: Multiplies ``A`` by a vector or by several columns.
        magnitude_matvec: The same for the matrix of absolute values.
        x: Solution to check.
        rhs: Right-hand side, or several columns.

    Returns:
        ``(backward_error, relative_residual)`` of each column, both dimensionless.
    """
    # Normwise errors for each RHS. Tiny individual equations or exactly zero
    # solution components mustn't impose componentwise relative accuracy on a
    # pivoted solve. Both scales are homogeneous in RHS/metric units.
    tiny = jnp.finfo(rhs.dtype).tiny
    matrix_norm = jnp.max(magnitude_matvec(jnp.ones_like(x)), axis=0)
    rhs_norm = jnp.max(jnp.abs(rhs), axis=0)
    scale = jnp.maximum(matrix_norm * jnp.max(jnp.abs(x), axis=0) + rhs_norm, tiny)
    error = jnp.abs(matvec(x) - rhs)
    # A backward-stable result can still leave an unusably large Newton
    # residual when the solution contains very large components. Also require
    # accuracy relative to each RHS as a whole. An equation whose terms cancel
    # can't be satisfied to better than the rounding of those terms, so that
    # part of its residual doesn't count.
    rounding = 32 * jnp.finfo(rhs.dtype).eps * (magnitude_matvec(jnp.abs(x)) + jnp.abs(rhs))
    residual = jnp.max(jnp.maximum(error - rounding, 0.0), axis=0)
    return jnp.max(jnp.max(error, axis=0) / scale), jnp.max(residual / jnp.maximum(rhs_norm, tiny))


def _tolerance(dtype: Any) -> float:
    return max(1e-10, 100 * float(jnp.finfo(dtype).eps))


class DenseJacobian(NamedTuple):
    """A dense Jacobian using JAX's pivoted linear solve."""

    matrix: Array

    def solve(self, rhs: Array) -> Array:
        """Solve using the differentiable dense reference implementation."""
        return jnp.linalg.solve(self.matrix, rhs)

    def scaled(self, rows: Array, columns: Array) -> DenseJacobian:
        """Apply independent equation and unknown scales."""
        return DenseJacobian(rows[:, None] * self.matrix * columns[None, :])

    def to_dense(self) -> Array:
        """Return the stored matrix."""
        return self.matrix


def dense_jacobian(
    residual: Callable[..., Array], x: Array, theta: Any, *, vectorize: bool = True
) -> DenseJacobian:
    """Linearize a square residual, optionally evaluating directions sequentially.

    ``vectorize=False`` retains one primal linearization and maps over tangent
    directions with a compiled loop. Nested unit solves then needn't acquire
    another tangent batch dimension. The resulting matrix and solve remain
    dense; this option bounds derivative working storage, not matrix storage.

    Args:
        residual: Square system ``residual(x, theta)``.
        x: Point of evaluation, shape ``(n,)``.
        theta: Parameters of the residual.
        vectorize: Whether to evaluate all directions at once, which takes more memory.

    Returns:
        The factored Jacobian.
    """
    if vectorize:
        matrix = jax.jacfwd(lambda u: residual(u, theta))(x).reshape(x.size, x.size)
    else:
        _, push = jax.linearize(lambda u: residual(u, theta), x)
        directions = jnp.eye(x.size, dtype=x.dtype)
        matrix = jax.lax.map(lambda v: push(v.reshape(x.shape)).ravel(), directions).T
    return DenseJacobian(matrix)


class _ChainFactor(NamedTuple):
    """QR factors of a bordered chain, one step per block, and those of its border."""

    q: Array
    r: Array
    next: Array  # the coefficients of the next two blocks
    after: Array
    tail: Array  # the combination of border rows that acts on all later blocks
    border: Array
    q_border: Array
    r_border: Array


class BorderedBlockJacobian(NamedTuple):
    """Block tridiagonal matrix with a small, unrestricted border.

    ``lower``, ``diagonal``, and ``upper`` have shape ``(n, b, b)``. The first
    lower and last upper blocks are zero. Border columns have shape
    ``(n, b, k)``, border rows ``(k, n, b)``, and the corner ``(k, k)``.
    Unknowns and residuals are ordered by block, followed by border entries.
    """

    lower: Array
    diagonal: Array
    upper: Array
    border_columns: Array
    border_rows: Array
    corner: Array

    @property
    def shape(self) -> tuple[int, int]:
        """Square matrix shape."""
        n, b, _ = self.diagonal.shape
        size = n * b + self.corner.shape[0]
        return size, size

    def matvec(self, x: Array) -> Array:
        """Multiply a vector or a matrix of right-hand sides without densifying."""
        n, b, _ = self.diagonal.shape
        tail = x.shape[1:]
        core = x[: n * b].reshape(n, b, -1)
        edge = x[n * b :].reshape(self.corner.shape[0], core.shape[-1])
        previous = jnp.concatenate((jnp.zeros_like(core[:1]), core[:-1]))
        following = jnp.concatenate((core[1:], jnp.zeros_like(core[:1])))
        result = (
            self.lower @ previous
            + self.diagonal @ core
            + self.upper @ following
            + self.border_columns @ edge
        )
        border = (
            self.border_rows.reshape(self.corner.shape[0], n * b) @ core.reshape(n * b, -1)
            + self.corner @ edge
        )
        return jnp.concatenate((result.reshape(n * b, -1), border)).reshape((self.shape[0], *tail))

    def transpose(self) -> BorderedBlockJacobian:
        """Transpose both the chain and its border."""
        zeros = jnp.zeros_like(self.diagonal[:1])
        return BorderedBlockJacobian(
            jnp.swapaxes(jnp.concatenate((zeros, self.upper[:-1])), 1, 2),
            jnp.swapaxes(self.diagonal, 1, 2),
            jnp.swapaxes(jnp.concatenate((self.lower[1:], zeros)), 1, 2),
            jnp.transpose(self.border_rows, (1, 2, 0)),
            jnp.transpose(self.border_columns, (2, 0, 1)),
            self.corner.T,
        )

    def scaled(self, rows: Array, columns: Array) -> BorderedBlockJacobian:
        """Apply row and column scales while preserving the sparsity pattern."""
        n, b, _ = self.diagonal.shape
        r, c = rows[: n * b].reshape(n, b), columns[: n * b].reshape(n, b)
        before = jnp.concatenate((jnp.ones_like(c[:1]), c[:-1]))
        after = jnp.concatenate((c[1:], jnp.ones_like(c[:1])))
        return BorderedBlockJacobian(
            r[:, :, None] * self.lower * before[:, None, :],
            r[:, :, None] * self.diagonal * c[:, None, :],
            r[:, :, None] * self.upper * after[:, None, :],
            r[:, :, None] * self.border_columns * columns[n * b :],
            rows[n * b :, None, None] * self.border_rows * c[None, :, :],
            rows[n * b :, None] * self.corner * columns[None, n * b :],
        )

    def to_dense(self) -> Array:
        """Materialize a reference matrix without differentiating the residual again."""
        n, b, _ = self.diagonal.shape
        size = n * b
        row = jnp.arange(size).reshape(n, b)
        out = jnp.zeros(self.shape, dtype=self.diagonal.dtype)
        out = out.at[row[:, :, None], row[:, None, :]].set(self.diagonal)
        if n > 1:
            out = out.at[row[1:, :, None], row[:-1, None, :]].set(self.lower[1:])
            out = out.at[row[:-1, :, None], row[1:, None, :]].set(self.upper[:-1])
        out = out.at[:size, size:].set(self.border_columns.reshape(size, -1))
        out = out.at[size:, :size].set(self.border_rows.reshape(self.corner.shape[0], size))
        return out.at[size:, size:].set(self.corner)

    def _rows_ahead(self, offset: int) -> Array:
        """Border rows by block, with those of the block ``offset`` steps ahead."""
        n, b, k = self.border_columns.shape
        rows = jnp.swapaxes(self.border_rows, 0, 1)
        return jnp.concatenate((rows, jnp.zeros((offset, k, b), rows.dtype)))[offset : offset + n]

    def _factor(self) -> _ChainFactor:
        """Eliminate the blocks in order with Householder reflections.

        A block's unknowns occur in its own equations, in those of its neighbors, and in
        the border rows. Each step reduces all of the equations that still hold them, so
        no pivot can be small unless the matrix is nearly singular. The reflections mix
        border rows into the others. The mixture stays compact: it's the product of a few
        coefficients (``tail``) and the original rows.
        """
        _, b, k = self.border_columns.shape

        def eliminate(
            active: tuple[Array, ...], step: tuple[Array, ...]
        ) -> tuple[tuple[Array, ...], tuple[Array, ...]]:
            here, following, tail, border = active
            lower, diagonal, upper, columns, rows = step
            none = jnp.zeros((b, k), here.dtype)
            stack = jnp.block(
                [
                    [here, following, tail @ rows, tail, border],
                    [lower, diagonal, upper, none, columns],
                ]
            )
            q, r = jnp.linalg.qr(stack[:, :b], mode="complete")
            rest = q.T @ stack[:, b:]
            parts = jnp.split(rest, (b, 2 * b, 2 * b + k), axis=1)
            top = tuple(part[:b] for part in parts)
            return tuple(part[b:] for part in parts), (q, r[:b], *top)

        def ahead(blocks: Array) -> Array:
            return jnp.concatenate((blocks[1:], jnp.zeros_like(blocks[:1])))

        first, second = self._rows_ahead(0)[0], self._rows_ahead(1)[0]
        start: tuple[Array, ...] = (
            jnp.concatenate((self.diagonal[0], first)),
            jnp.concatenate((self.upper[0], second)),
            jnp.eye(b + k, k, -b, dtype=first.dtype),
            jnp.concatenate((self.border_columns[0], self.corner)),
        )
        blocks = (self.lower, self.diagonal, self.upper, self.border_columns)
        steps = (*(ahead(block) for block in blocks), self._rows_ahead(2))
        (_, _, _, left), factors = jax.lax.scan(eliminate, start, steps)
        border = tuple(jnp.linalg.qr(left)) if k else (left, self.corner)
        return _ChainFactor(*factors, *border)

    def _block_solve(self, rhs: Array, factor: _ChainFactor) -> Array:
        n, b, k = self.border_columns.shape
        core = rhs[: n * b].reshape(n, b, -1)

        def reduce(active: Array, step: tuple[Array, Array]) -> tuple[Array, Array]:
            q, entering = step
            rotated = q.T @ jnp.concatenate((active, entering))
            return rotated[b:], rotated[:b]

        start = jnp.concatenate((core[0], rhs[n * b :].reshape(k, core.shape[2])))
        entering = jnp.concatenate((core[1:], jnp.zeros_like(core[:1])))
        left, reduced = jax.lax.scan(reduce, start, (factor.q, entering))
        edge = left[:0]
        if k:
            edge = solve_triangular(factor.r_border, factor.q_border.T @ left)

        def substitute(
            known: tuple[Array, Array, Array], step: tuple[Array, ...]
        ) -> tuple[tuple[Array, Array, Array], Array]:
            following, after, later = known
            r, to_next, to_after, tail, border, rows, value = step
            value = value - to_next @ following - to_after @ after - tail @ later - border @ edge
            x = solve_triangular(r, value)
            return (x, following, later + rows @ after), x

        none = jnp.zeros_like(core[0])
        _, values = jax.lax.scan(
            substitute,
            (none, none, jnp.zeros((k, core.shape[2]), rhs.dtype)),
            (*factor[1:6], self._rows_ahead(2), reduced),
            reverse=True,
        )
        return jnp.concatenate((values.reshape(n * b, -1), edge)).reshape(rhs.shape)

    def _checked_solve(self, rhs: Array, solver: _ScaledSolver) -> tuple[Array, LinearReport]:
        value = solver.solve(rhs)
        value = value + solver.solve(rhs - self.matvec(value))
        magnitude = jax.tree_util.tree_map(jnp.abs, self)
        error, residual = residual_errors(self.matvec, magnitude.matvec, value, rhs)
        tol = _tolerance(rhs.dtype)
        accepted = jnp.all(jnp.isfinite(value)) & (error <= tol) & (residual <= tol)
        return jnp.where(accepted, value, jnp.nan), LinearReport(accepted, error, residual)

    def solve_with_info(self, rhs: Array) -> LinearResult:
        """Solve with implicit gradients and independently checked linear residuals.

        The factorization works on equations that are divided by the sum of their
        coefficients' magnitudes, so equations in very different units count equally. One
        step of iterative refinement and the residual check use the original ones.
        The transposed solve has its own factorization and residual check. The
        factorization isn't differentiated. Singular or unresolved equations return NaNs.
        """
        if rhs.ndim not in (1, 2) or rhs.shape[0] != self.shape[0]:
            raise ValueError("right-hand side must have shape (size,) or (size, nrhs)")
        # Assemble the forward factors outside the RHS-dependent primitive.
        # jax.linearize can then retain them once for every requested JVP.
        # The primitive differentiates A x = b through matvec, not through LU.
        # Detach before factorization so eager AD doesn't build unused pivot
        # and factor derivatives outside that primitive. matvec below keeps
        # the original matrix, including its higher-order dependence.
        numerical = jax.lax.stop_gradient(self)
        transposed = numerical.transpose()
        size = self.shape[0]
        ones = jnp.ones(size, dtype=self.diagonal.dtype)
        sums = jax.tree_util.tree_map(jnp.abs, numerical).matvec(ones)
        usable = (sums > 0.0) & jnp.isfinite(sums)
        weights = jnp.where(usable, 1.0 / jnp.where(usable, sums, 1.0), 1.0)
        balanced = numerical.scaled(weights, ones)
        forward = _ScaledSolver(balanced, balanced._factor(), weights, ones)
        flipped = balanced.transpose()
        backward = _ScaledSolver(flipped, flipped._factor(), ones, weights)
        value, report = jax.lax.custom_linear_solve(
            self.matvec,
            rhs,
            solve=lambda _, b: numerical._checked_solve(b, forward),
            transpose_solve=lambda _, b: transposed._checked_solve(b, backward),
            has_aux=True,
        )
        return LinearResult(value, jax.lax.stop_gradient(report))

    def solve(self, rhs: Array) -> Array:
        """Return the checked, differentiable linear solution."""
        return self.solve_with_info(rhs).value


class _ScaledSolver(NamedTuple):
    """Factors of a scaled matrix, with the scales of its equations and its solution."""

    matrix: BorderedBlockJacobian
    factor: _ChainFactor
    rows: Array
    columns: Array

    def solve(self, rhs: Array) -> Array:
        solution = self.matrix._block_solve((rhs.T * self.rows).T, self.factor)
        return (solution.T * self.columns).T


@dataclass(frozen=True)
class BlockLayout:
    """Static declaration of a chain's exact Jacobian sparsity pattern.

    Each core residual block may depend on its own and neighboring unknown
    blocks and every border unknown. Border equations may depend on every
    unknown. This is a structural contract, not a pattern inferred from zeros
    at one operating point. Use ``check`` against a dense Jacobian when adding
    a model adapter.
    """

    blocks: int
    block_size: int
    border_size: int = 0

    def __post_init__(self) -> None:
        if any(
            isinstance(v, bool) or not isinstance(v, int)
            for v in (self.blocks, self.block_size, self.border_size)
        ):
            raise ValueError("layout sizes must be integers")
        if self.blocks < 1 or self.block_size < 1 or self.border_size < 0:
            raise ValueError("invalid block layout sizes")

    @property
    def size(self) -> int:
        """Total number of unknowns and equations."""
        return self.blocks * self.block_size + self.border_size

    @property
    def directions(self) -> int:
        """Forward coloring directions, independent of chain length beyond three blocks."""
        return min(self.blocks, 3) * self.block_size + self.border_size

    def linearize(
        self,
        residual: Callable[..., Array],
        x: Array,
        theta: Any,
        border: Callable[..., Array] | None = None,
    ) -> BorderedBlockJacobian:
        """Assemble the exact block Jacobian using colored JVPs and border VJPs.

        ``border(x, theta)`` can return the border equations on their own. If they're much
        simpler than the rest, that saves the reverse pass through all of the equations.
        """
        if x.ndim != 1 or x.size != self.size:
            raise ValueError("unknown shape doesn't match the declared block layout")
        n, b, k = self.blocks, self.block_size, self.border_size
        colors = min(n, 3)
        _, push = jax.linearize(lambda u: residual(u, theta), x)
        slots = jnp.arange(n * b) % (colors * b)
        seeds = jnp.eye(self.directions, dtype=x.dtype)[:, slots]
        seeds = jnp.concatenate(
            (seeds, jnp.eye(self.directions, dtype=x.dtype)[:, colors * b :]), axis=1
        )
        compressed = jax.vmap(push)(seeds).T
        local = compressed[: n * b].reshape(n, b, self.directions)

        def band(offset: int) -> Array:
            neighbor = jnp.arange(n) + offset
            indices = (neighbor % colors)[:, None, None] * b + jnp.arange(b)[None, None, :]
            values = jnp.take_along_axis(local, indices, axis=2)
            return jnp.where(((neighbor >= 0) & (neighbor < n))[:, None, None], values, 0.0)

        if k:
            if border is None:
                pull = jax.linear_transpose(push, x)
                border_seeds = jnp.pad(jnp.eye(k, dtype=x.dtype), ((0, 0), (n * b, 0)))
            else:
                _, pull = jax.vjp(lambda u: border(u, theta), x)
                border_seeds = jnp.eye(k, dtype=x.dtype)
            rows = jax.vmap(lambda v: pull(v)[0])(border_seeds)[:, : n * b].reshape(k, n, b)
        else:
            rows = jnp.empty((0, n, b), dtype=x.dtype)
        return BorderedBlockJacobian(
            band(-1),
            band(0),
            band(1),
            local[:, :, colors * b :],
            rows,
            compressed[n * b :, colors * b :],
        )

    def check(
        self, residual: Callable[..., Array], x: Array, theta: Any, *, tolerance: float = 1e-9
    ) -> dict[str, Any]:
        """Compare declared structure with dense autodiff at a concrete point.

        This diagnostic detects missing couplings at the supplied point. It
        isn't a proof of a pattern's validity throughout the model domain.
        """
        dense = dense_jacobian(residual, x, theta).matrix
        structured = self.linearize(residual, x, theta).to_dense()
        error = float(jnp.max(jnp.abs(dense - structured) / jnp.maximum(jnp.abs(dense), 1.0)))
        return {
            "accepted": error <= tolerance,
            "relative_error": error,
            "size": self.size,
            "directions": self.directions,
        }
