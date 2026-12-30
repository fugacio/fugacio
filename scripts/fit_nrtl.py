"""Fit the NRTL pairs that ChemSep's parameters describe badly to the NIST ThermoML Archive.

    uv run python scripts/fit_nrtl.py [--cache FOLDER]

ChemSep's rows for these pairs split a liquid that was measured to be a single one. The fit
minimizes the relative error of the bubble pressure, with a penalty for a liquid that splits
at 293.15 K. First, a third of the papers is held out, to see whether the parameters predict
measurements that they weren't fitted to. Then all papers give the parameters that ship.

``FITTED_NRTL`` in ``scripts/gen_parameters.py`` has the results, and the held-out points are
in ``tests/test_data.py`` of `fugacio.thermo`. The papers' files are downloaded once.
"""

from __future__ import annotations

import argparse
import zlib
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from compare_archive import bubble_points
from scipy.optimize import least_squares

from fugacio.thermo import NRTL, nrtl, vapor_pressures_for

#: Papers with boiling points of each pair, found by a search in December 2026.
PAPERS = {
    ("cyclohexane", "ethanol"): (
        "10.1016/j.fluid.2006.01.023",
        "10.1016/j.fluid.2013.07.044",
        "10.1016/j.fluid.2018.07.013",
        "10.1016/j.jct.2012.11.005",
    ),
    ("ethanol", "isooctane"): (
        "10.1016/j.fluid.2005.01.007",
        "10.1016/j.fluid.2007.06.005",
        "10.1016/j.jct.2005.04.006",
        "10.1021/acs.jced.8b00680",
        "10.1021/je300847v",
    ),
}
#: Parameters are scaled by this temperature (K) while they're fitted.
SCALE = 300.0
#: First estimates of ``b_ij / SCALE`` and ``b_ji / SCALE``.
STARTS = ((1.0, 1.0), (3.0, 1.0), (1.0, 3.0), (2.0, 4.0))


def model(u: jax.Array) -> NRTL:
    """The model for ``(b_ij / SCALE, b_ji / SCALE, alpha)``."""
    b = jnp.array([[0.0, u[0]], [u[1], 0.0]]) * SCALE
    return nrtl(jnp.zeros((2, 2)), b, jnp.array([[0.0, u[2]], [u[2], 0.0]]))


@jax.jit
def pressures(u: jax.Array, t: jax.Array, x: jax.Array, ln_psat: jax.Array) -> jax.Array:
    """Bubble pressures (Pa) of an ideal vapor over the liquid."""

    def one(t: jax.Array, x: jax.Array, ln_psat: jax.Array) -> jax.Array:
        z = jnp.array([x, 1.0 - x])
        return z @ jnp.exp(model(u).ln_gamma(z, t) + ln_psat)

    return jax.vmap(one)(t, x, ln_psat)


@jax.jit
def stability(u: jax.Array) -> jax.Array:
    """Least slope of the first component's activity at 293.15 K. It's negative in a gap."""
    x = jnp.linspace(0.0025, 0.9975, 200)
    ln_gamma = jax.vmap(lambda x: model(u).ln_gamma(jnp.array([x, 1.0 - x]), 293.15)[0])(x)
    return jnp.min(jnp.diff(ln_gamma + jnp.log(x)) / jnp.diff(jnp.log(x / (1.0 - x))))


def fit(t: np.ndarray, p: np.ndarray, x: np.ndarray, ln_psat: np.ndarray) -> np.ndarray:
    """The best of the fits from all starts."""

    def residuals(u: np.ndarray) -> np.ndarray:
        error = np.nan_to_num(np.log(np.asarray(pressures(u, t, x, ln_psat)) / p), nan=5.0)
        return np.append(error / (0.01 * np.sqrt(t.size)), 100.0 * min(0.0, stability(u) - 0.03))

    fits = [
        least_squares(
            residuals,
            [*start, 0.4],
            bounds=([-20.0, -20.0, 0.1], [20.0, 20.0, 0.5]),
            loss="soft_l1",
        )
        for start in STARTS
    ]
    return np.asarray(min(fits, key=lambda found: found.cost).x)


def rms(u: np.ndarray, t: np.ndarray, p: np.ndarray, x: np.ndarray, ln_psat: np.ndarray) -> float:
    """Root-mean-square relative error of the pressure (%)."""
    error = np.asarray(pressures(jnp.asarray(u), t, x, ln_psat)) / p - 1.0
    return 100.0 * float(np.sqrt(np.mean(error**2)))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=Path("artifacts/thermoml"))
    cache = parser.parse_args().cache
    for pair, papers in PAPERS.items():
        # A checksum orders the papers, so nobody chose which ones are held out.
        papers = sorted(papers, key=lambda doi: zlib.crc32(doi.encode()))
        points = [
            point
            for doi in papers
            for point in bubble_points(doi, pair, cache)
            if 0.0 < point.x1 < 1.0 and 1e4 < point.p < 5e5
        ]
        t, p, x = (
            np.array([getattr(point, name) for point in points]) for name in ("t", "p", "x1")
        )
        columns = (t, p, x, np.asarray(jax.vmap(vapor_pressures_for(list(pair)).ln_pressure)(t)))
        held = np.isin([point.doi for point in points], papers[: len(papers) // 3])
        test = tuple(c[held] for c in columns)
        for name, u, part in (
            ("held out", fit(*(c[~held] for c in columns)), test),
            ("all", fit(*columns), columns),
        ):
            print(
                f"{pair} {name}: b {SCALE * u[0]:.4f} {SCALE * u[1]:.4f} alpha {u[2]:.4f}, "
                f"{part[0].size} points, {part[0].min():.2f} to {part[0].max():.2f} K, "
                f"RMS {rms(u, *part):.2f}%"
            )
        print("  held-out papers:", ", ".join(papers[: len(papers) // 3]))


if __name__ == "__main__":
    main()
