"""Fit curated NRTL and UNIQUAC pairs that are badly wrong to the NIST ThermoML Archive.

    uv run python scripts/fit_pairs.py [--cache FOLDER]

ChemSep's rows for these pairs split a liquid that was measured to be a single one. The fit
minimizes the relative error of the bubble pressure, with a penalty for a liquid that splits
at 293.15 K. First, a third of the papers is held out, to see whether the parameters predict
measurements that they weren't fitted to. Then all papers give the parameters. They ship if
they do no worse than ChemSep's on the held-out papers and the liquid stays whole.

Both NRTL pairs passed. No UNIQUAC pair did (December 2026): with two parameters, a liquid
that stays whole costs too much accuracy. With the penalty raised until the split was gone,
the error of the pressure on the held-out papers went from 2.0% to 3.0% for 1-propanol/water,
2.4% to 5.1% for acetonitrile/water, 2.2% to 7.3% for cyclohexane/ethanol, 3.1% to 10% for
ethanol/isooctane, and 6.3% to 13% for ethanol/n-octane. Tert-butanol/water improved there,
from 3.7% to 3.2%, but its error over all papers doubled.

``FITTED_NRTL`` in ``scripts/gen_parameters.py`` has the results, and the held-out points are
in ``tests/test_data.py`` of `fugacio.thermo`. The papers' files are downloaded once.
"""

from __future__ import annotations

import argparse
import zlib
from pathlib import Path
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from compare_archive import bubble_points
from scipy.optimize import least_squares

from fugacio.thermo import UNIQUAC, ActivityModel, nrtl, vapor_pressures_for
from fugacio.thermo.data import nrtl_params, uniquac_params, uniquac_rq

#: Papers with boiling points of each pair, found by a search in December 2026.
PAPERS = {
    ("1-propanol", "water"): (
        "10.1016/j.fluid.2011.08.009",
        "10.1016/j.fluid.2017.05.012",
        "10.1016/j.jct.2012.12.019",
        "10.1016/j.jct.2016.10.001",
        "10.1016/j.jct.2017.06.014",
        "10.1016/j.jct.2017.10.005",
        "10.1021/acs.jced.9b00102",
        "10.1021/je0342668",
        "10.1021/je800436u",
    ),
    ("acetonitrile", "water"): (
        "10.1016/j.fluid.2014.06.025",
        "10.1016/j.jct.2019.07.006",
        "10.1021/je400531a",
        "10.1021/je800557h",
    ),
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
    ("ethanol", "n-octane"): ("10.1016/j.fluid.2018.07.013", "10.1021/je400238j"),
    ("tert-butanol", "water"): (
        "10.1016/j.jct.2016.03.013",
        "10.1016/j.jct.2019.07.008",
        "10.1021/je501098j",
    ),
}
#: The pairs to fit for each model.
FITS = {
    "nrtl": [("cyclohexane", "ethanol"), ("ethanol", "isooctane")],
    "uniquac": list(PAPERS),
}
#: Parameters are scaled by this temperature (K) while they're fitted.
SCALE = 300.0
#: First estimates and bounds of ``b_ij / SCALE``, ``b_ji / SCALE``, and NRTL's ``alpha``.
STARTS = {
    "nrtl": ((1.0, 1.0, 0.4), (3.0, 1.0, 0.4), (1.0, 3.0, 0.4), (2.0, 4.0, 0.4)),
    "uniquac": ((0.0, 0.0), (-1.0, 0.0), (0.0, -1.0), (-2.0, 0.3), (0.3, -2.0)),
}
BOUNDS = {
    "nrtl": ([-20.0, -20.0, 0.1], [20.0, 20.0, 0.5]),
    "uniquac": ([-20.0, -20.0], [20.0, 20.0]),
}


class Data(NamedTuple):
    """Boiling points of one pair, and the UNIQUAC size and area of its components."""

    t: np.ndarray
    p: np.ndarray
    x: np.ndarray
    ln_psat: np.ndarray
    rq: tuple[jax.Array, jax.Array]

    def only(self, rows: np.ndarray) -> Data:
        return Data(self.t[rows], self.p[rows], self.x[rows], self.ln_psat[rows], self.rq)


def model(u: jax.Array, rq: tuple[jax.Array, jax.Array]) -> ActivityModel:
    """The model for the scaled parameters: NRTL if there are three, or else UNIQUAC."""
    b = jnp.array([[0.0, u[0]], [u[1], 0.0]]) * SCALE
    if len(u) == 2:
        return UNIQUAC(*rq, jnp.zeros((2, 2)), b)
    return nrtl(jnp.zeros((2, 2)), b, jnp.array([[0.0, u[2]], [u[2], 0.0]]))


@jax.jit
def pressures(u: jax.Array, data: Data) -> jax.Array:
    """Bubble pressures (Pa) of an ideal vapor over the liquid."""

    def one(t: jax.Array, x: jax.Array, ln_psat: jax.Array) -> jax.Array:
        z = jnp.array([x, 1.0 - x])
        return z @ jnp.exp(model(u, data.rq).ln_gamma(z, t) + ln_psat)

    return jax.vmap(one)(data.t, data.x, data.ln_psat)


@jax.jit
def stability(u: jax.Array, rq: tuple[jax.Array, jax.Array], t: float = 293.15) -> jax.Array:
    """Least slope of the first component's activity. It's negative in a gap."""
    x = jnp.linspace(0.0025, 0.9975, 200)
    ln_gamma = jax.vmap(lambda x: model(u, rq).ln_gamma(jnp.array([x, 1.0 - x]), t)[0])(x)
    return jnp.min(jnp.diff(ln_gamma + jnp.log(x)) / jnp.diff(jnp.log(x / (1.0 - x))))


def fit(method: str, data: Data) -> np.ndarray:
    """The best of the fits from all starts."""

    def residuals(u: np.ndarray) -> np.ndarray:
        error = np.nan_to_num(np.log(np.asarray(pressures(u, data)) / data.p), nan=5.0)
        split = 100.0 * min(0.0, stability(u, data.rq) - 0.03)
        return np.append(error / (0.01 * np.sqrt(data.t.size)), split)

    fits = [
        least_squares(residuals, start, bounds=BOUNDS[method], loss="soft_l1")
        for start in STARTS[method]
    ]
    return np.asarray(min(fits, key=lambda found: found.cost).x)


def rms(u: np.ndarray, data: Data) -> float:
    """Root-mean-square relative error of the pressure (%)."""
    error = np.asarray(pressures(jnp.asarray(u), data)) / data.p - 1.0
    return 100.0 * float(np.sqrt(np.mean(error**2)))


def read(pair: tuple[str, str], papers: list[str], cache: Path) -> tuple[Data, np.ndarray]:
    """All points between 10 and 500 kPa, and the paper of each."""
    points = [
        point
        for doi in papers
        for point in bubble_points(doi, pair, cache)
        if 0.0 < point.x1 < 1.0 and 1e4 < point.p < 5e5
    ]
    t, p, x = (np.array([getattr(point, name) for point in points]) for name in ("t", "p", "x1"))
    ln_psat = np.asarray(jax.vmap(vapor_pressures_for(list(pair)).ln_pressure)(t))
    return Data(t, p, x, ln_psat, uniquac_rq(list(pair))), np.array([q.doi for q in points])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=Path("artifacts/thermoml"))
    cache = parser.parse_args().cache
    for method, pairs in FITS.items():
        for pair in pairs:
            # A checksum orders the papers, so nobody chose which ones are held out.
            papers = sorted(PAPERS[pair], key=lambda doi: zlib.crc32(doi.encode()))
            data, dois = read(pair, papers, cache)
            out = papers[: max(1, len(papers) // 3)]
            held = np.isin(dois, out)
            current = nrtl_params(*pair) if method == "nrtl" else uniquac_params(*pair)
            assert current is not None
            shipped = np.array([current[0] / SCALE, current[1] / SCALE, *current[2:]])
            print(f"{method} {pair}: {data.t.size} points; held out: {', '.join(out)}")
            for name, u, part in (
                ("shipped, held out", shipped, data.only(held)),
                ("fitted without them, held out", fit(method, data.only(~held)), data.only(held)),
                ("shipped, all", shipped, data),
                ("fitted to all", fit(method, data), data),
            ):
                parameters = " ".join(f"{v:.4f}" for v in (*(SCALE * u[:2]), *u[2:]))
                slopes = min(float(stability(u, data.rq, t)) for t in (288.15, 303.15, 318.15))
                print(
                    f"  {name}: {parameters}, {part.t.size} points, {part.t.min():.2f} to "
                    f"{part.t.max():.2f} K, RMS {rms(u, part):.2f}%, "
                    f"{'splits' if slopes < 0.0 else 'one liquid'} at 288 to 318 K"
                )


if __name__ == "__main__":
    main()
