"""Fit NRTL to pairs of common liquids that ChemSep lacks, and keep the fits that predict.

    uv run python scripts/fit_new_pairs.py [--cache FOLDER] [--only "ethanol|water,..."]

For every pair of `LIQUIDS` without curated parameters, the script searches the NIST ThermoML
Archive for papers with boiling points, and it fits ``b_ij``, ``b_ji``, and ``alpha`` to them.
The rules were fixed in December 2026, before any of the fits was made. A pair needs:

* 30 boiling points from 5 to 500 kPa from three independent papers, without a gap of more
  than 0.3 in the mole fraction, and measured vapor pressures of both components;
* an error of the pressure of at most 5% (the median over the papers), and of at most 10% for
  two thirds of the papers, when each paper is predicted by a fit without it;
* an error of the vapor's mole fraction of at most 0.03 in the same predictions; and
* a liquid that splits from 288 to 318 K where a split was measured, and nowhere else.

The results go to ``scripts/new_nrtl_pairs.json``, with the reason for every rejection.
``scripts/gen_parameters.py`` reads the accepted pairs. With an empty cache, the thousands of
searches and downloads take about two hours. It needs the optional ``chemicals`` package.
"""

from __future__ import annotations

import argparse
import itertools
import json
import time
import zlib
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, NamedTuple

import chemicals
import compare_archive
import compare_kij
import jax
import jax.numpy as jnp
import numpy as np
from compare_archive import ARCHIVE, bubble_points, cells, fetch, tables
from fit_pairs import SCALE, model, stability
from scipy.optimize import least_squares

from fugacio.thermo import binary_binodal, get, vapor_pressures_for
from fugacio.thermo.data import nrtl_params

OUT = Path("scripts/new_nrtl_pairs.json")
LIQUIDS = """water; methanol; ethanol; 1-propanol; 2-propanol; 1-butanol; 2-butanol; isobutanol;
tert-butanol; 1-pentanol; isoamyl alcohol; 1-hexanol; cyclohexanol; 1-octanol; benzyl alcohol;
phenol; ethylene glycol; diethylene glycol; triethylene glycol; propylene glycol; 1,4-butanediol;
glycerol; 2-butoxyethanol; 2-ethoxyethanol; 2-methoxyethanol; acetone; 2-butanone; 2-pentanone;
mibk; cyclohexanone; acetaldehyde; formic acid; acetic acid; propionic acid; acrylic acid;
acetic anhydride; methyl acetate; ethyl acetate; n-propyl acetate; isopropyl acetate;
n-butyl acetate; vinyl acetate; methyl formate; methyl methacrylate; diethyl ether;
diisopropyl ether; mtbe; etbe; tame; dimethyl ether; tetrahydrofuran; 1,4-dioxane; methylal;
ethylene oxide; propylene oxide; acetonitrile; acrylonitrile; dimethylformamide;
dimethyl sulfoxide; nmp; furfural; aniline; pyridine; ammonia; monoethanolamine; diethanolamine;
mdea; ethylenediamine; diethylamine; triethylamine; n-pentane; n-hexane; n-heptane; n-octane;
n-decane; cyclohexane; methylcyclohexane; isooctane; isobutylene; 1-hexene; 1,3-butadiene;
isoprene; benzene; toluene; ethylbenzene; o-xylene; m-xylene; p-xylene; styrene; cumene;
chlorobenzene; dichloromethane; chloroform; carbon tetrachloride; 1,2-dichloroethane;
trichloroethylene; carbon disulfide; sulfur dioxide; sulfolane; propylene carbonate;
dimethyl carbonate; ethyl lactate; gamma-butyrolactone"""
#: Papers left out, and why.
EXCLUDED = {
    "10.1016/j.fluid.2011.08.009": "The archive has the mole fractions of its mixtures swapped: "
    "nearly pure 2-butanol has the vapor pressure of hexane there."
}
MIN_PAPERS, MIN_POINTS, MAX_GAP, FOLDS = 3, 30, 0.3, 5
PRESSURES = (5e3, 5e5)
#: Temperatures (K) at which the liquid must not split.
WHOLE_AT = (288.15, 303.15, 318.15)
STARTS = ((1.0, 1.0, 0.3), (3.0, 1.0, 0.3), (1.0, 3.0, 0.3), (-1.0, 1.0, 0.3), (1.0, -1.0, 0.3))
BOUNDS = ([-20.0, -20.0, 0.1], [20.0, 20.0, 0.5])


class Data(NamedTuple):
    """Boiling points of a pair, padded to a length with few different values."""

    t: np.ndarray
    p: np.ndarray
    x: np.ndarray
    y: np.ndarray
    ln_psat: np.ndarray
    weight: np.ndarray

    def only(self, rows: np.ndarray) -> Data:
        """The chosen points; the others stay in place without a weight."""
        return self._replace(weight=np.where(rows, self.weight, 0.0))


@jax.jit
def boil(u: jax.Array, data: Data) -> tuple[jax.Array, jax.Array]:
    """Bubble pressures (Pa) and vapor mole fractions of an ideal vapor over the liquid."""

    def one(t: jax.Array, x: jax.Array, ln_psat: jax.Array) -> tuple[jax.Array, jax.Array]:
        z = jnp.array([x, 1.0 - x])
        partial = z * jnp.exp(model(u, None).ln_gamma(z, t) + ln_psat)
        return partial.sum(), partial[0] / partial.sum()

    return jax.vmap(one)(data.t, data.x, data.ln_psat)


def _residuals(u: jax.Array, data: Data, whole: jax.Array) -> jax.Array:
    error = jnp.log(boil(u, data)[0] / data.p) * data.weight
    # A weak pull toward ordinary values: many sets of the parameters fit equally well.
    prior = jnp.array([(u[2] - 0.3) / 0.5, 0.05 * u[0], 0.05 * u[1]])
    slopes = jnp.stack([stability(u, None, t) for t in WHOLE_AT])
    split = 1000.0 * whole * jnp.minimum(0.0, slopes - 0.01)
    return jnp.concatenate([error / (0.01 * jnp.sqrt(data.weight.sum())), prior, split])


residuals = jax.jit(_residuals)
jacobian = jax.jit(jax.jacfwd(_residuals))


def fit(data: Data, whole: bool) -> np.ndarray:
    """The best of the fits from all starts. ``whole`` forbids a split."""

    def finite(f: Callable[..., jax.Array], bad: float) -> Callable[[np.ndarray], np.ndarray]:
        return lambda u: np.nan_to_num(np.asarray(f(u, data, float(whole))), nan=bad)

    fits = [
        least_squares(
            finite(residuals, 1e3), u, jac=finite(jacobian, 0.0), bounds=BOUNDS, loss="soft_l1"
        )
        for u in STARTS
    ]
    return np.asarray(min(fits, key=lambda found: found.cost).x)


def errors(u: np.ndarray, data: Data) -> tuple[float, float, float]:
    """RMS errors of the pressure (relative) and of the vapor, and the largest of the pressure."""
    p, y = (np.asarray(value) for value in boil(jnp.asarray(u), data))
    used = data.weight > 0.0
    in_p, in_y = (p / data.p - 1.0)[used], (y - data.y)[used & np.isfinite(data.y)]
    rms_y = float(np.sqrt(np.mean(in_y**2))) if in_y.size else np.nan
    return float(np.sqrt(np.mean(in_p**2))), rms_y, float(np.max(abs(in_p)))


def liquids(pair: tuple[str, str], papers: list[str], cache: Path) -> list[tuple[float, float]]:
    """Temperature (K) and mole fraction of every liquid measured beside another liquid."""
    found = []
    mw = [get(name).mw for name in pair]
    for doi in papers:
        for dataset, order in tables(doi, pair, cache):
            if "Gas" in dataset.phases or not any("mixture" in name for name in dataset.phases):
                continue
            for cell in cells(dataset, order):
                if "w1" in cell:
                    moles = cell["w1"] / mw[0], (1.0 - cell["w1"]) / mw[1]
                    cell["x1"] = moles[0] / sum(moles)
                if {"t", "x1"} <= cell.keys():
                    found.append((cell["t"], cell["x1"]))
    return found


def split_faults(u: np.ndarray, measured: list[tuple[float, float]]) -> list[str]:
    """What is wrong with the split at 298.15 K of a pair with two measured liquids."""
    near = np.array([x for t, x in measured if 283.0 < t < 313.0])
    if not near.size:
        return ["no liquid-liquid data near 298 K"]
    ends = sorted(float(x) for x in binary_binodal(model(jnp.asarray(u), None), 298.15))
    if not np.isfinite(ends).all():
        return ["misses the measured split"]
    middle = 0.5 * (near.min() + near.max())
    for end, side in zip(ends, (near[near < middle], near[near >= middle]), strict=True):
        if side.size and abs(end - np.median(side)) > 0.1:
            return ["wrong ends of the split"]
    dilute = near[near < middle]
    if dilute.size and not 1 / 3 < ends[0] / np.median(dilute) < 3:
        return ["wrong ends of the split"]
    return []


def independent(points: dict[str, list]) -> dict[str, list]:
    """The papers without those that repeat the measurements of an earlier one."""
    kept: dict[str, list] = {}
    seen: set[tuple[float, float, float]] = set()
    for doi in sorted(points):
        rows = {(round(q.t, 2), round(q.p), round(q.x1, 4)) for q in points[doi]}
        if rows and 2 * len(rows & seen) < len(rows):
            kept[doi] = points[doi]
            seen |= rows
    return kept


def study(pair: tuple[str, str], papers: list[str], cache: Path) -> dict[str, Any]:
    """Fit a pair, and judge the fit. The verdict is ``"accepted"`` or what is wrong."""
    papers = [doi for doi in papers if doi not in EXCLUDED]
    curves = vapor_pressures_for(list(pair))
    found = independent(
        {
            doi: [
                point
                for point in bubble_points(doi, pair, cache)
                if 0.0 < point.x1 < 1.0
                and PRESSURES[0] < point.p < PRESSURES[1]
                and point.t < float(curves.tc.min())
            ]
            for doi in papers
        }
    )
    points = [point for rows in found.values() for point in rows]
    result: dict[str, Any] = {"points": len(points), "papers": list(found)}
    if len(found) < MIN_PAPERS or len(points) < MIN_POINTS:
        return result | {"verdict": "too few measurements"}
    if any("stimat" in source for source in curves.sources):
        return result | {"verdict": "a vapor pressure is only an estimate"}
    if np.max(np.diff(np.sort([0.0, *(q.x1 for q in points), 1.0]))) > MAX_GAP:
        return result | {"verdict": "a wide gap in the compositions"}

    n = len(points)
    size = 2 ** int(np.ceil(np.log2(max(n, 32))))
    t, p, x, y = (
        np.resize([getattr(q, name) for q in points], size) for name in ("t", "p", "x1", "y1")
    )
    ln_psat = np.asarray(jax.vmap(curves.ln_pressure)(t))
    data = Data(t, p, x, y, ln_psat, np.where(np.arange(size) < n, 1.0, 0.0))
    paper = np.resize([q.doi for q in points], size)
    two = liquids(pair, papers, cache)

    # A checksum deals the papers out, so nobody chose which ones are held out together.
    order = sorted(found, key=lambda doi: zlib.crc32(doi.encode()))
    held: dict[str, tuple[float, float]] = {}
    for fold in range(min(FOLDS, len(order))):
        out = order[fold::FOLDS]
        u = fit(data.only(~np.isin(paper, out)), not two)
        held |= {doi: errors(u, data.only(paper == doi))[:2] for doi in out}
    in_p, in_y = np.array(list(held.values())).T
    u = fit(data, not two)
    rms_p, rms_y, _ = errors(u, data)
    vapor = float(np.nanmedian(in_y)) if np.isfinite(in_y).any() else None

    wrong = []
    if np.median(in_p) > 0.05:
        wrong.append(f"held-out papers are off by {np.median(in_p):.1%}")
    if np.mean(in_p <= 0.1) < 2 / 3:
        wrong.append("over a third of the papers are off by more than 10%")
    if vapor is not None and vapor > 0.03:
        wrong.append(f"the held-out vapor is off by {vapor:.3f}")
    if two:
        wrong += split_faults(u, two)
    elif min(float(stability(u, None, t)) for t in WHOLE_AT) < 0.0:
        wrong.append("splits a liquid without a measured split")
    return result | {
        "verdict": "; ".join(wrong) or "accepted",
        "b": [round(float(SCALE * u[0]), 4), round(float(SCALE * u[1]), 4)],
        "alpha": round(float(u[2]), 4),
        "temperatures": [float(t.min()), float(t.max())],
        "rms_pressure": round(rms_p, 4),
        "rms_vapor": None if np.isnan(rms_y) else round(rms_y, 4),
        "held_out_pressure": round(float(np.median(in_p)), 4),
        "held_out_vapor": None if vapor is None else round(vapor, 4),
    }


def patiently(call: Callable[[], Any]) -> Any:
    """Call a function that uses the network, up to four times."""
    for attempt in range(3):
        try:
            return call()
        except OSError:
            time.sleep(2.0 * (attempt + 1))
    return call()


def download(doi: str, cache: Path) -> None:
    """Keep a copy of a paper's file."""
    path = cache / f"{doi.replace('/', '_')}.xml"
    if not path.exists():
        path.write_bytes(patiently(lambda: fetch(f"{ARCHIVE}{doi}.xml")))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=Path("artifacts/thermoml"))
    parser.add_argument("--only", help="pairs to study, without writing the results")
    options = parser.parse_args()
    cache: Path = options.cache
    cache.mkdir(parents=True, exist_ok=True)

    names = [get(name.strip()).name for name in LIQUIDS.split(";")]
    for name in names:
        cas = get(name).cas
        if cas not in compare_kij.KEYS:
            key = chemicals.search_chemical(cas).InChI_key
            compare_kij.KEYS[cas] = key
            compare_archive.CAS[key] = cas
    fitted = json.loads(OUT.read_text())["accepted"] if OUT.exists() else {}
    pairs = [
        pair
        for pair in itertools.combinations(sorted(names), 2)
        if nrtl_params(*pair) is None or "|".join(pair) in fitted
    ]
    if options.only:
        pairs = [pair for pair in pairs if "|".join(pair) in options.only.split(",")]

    with ThreadPoolExecutor(4) as pool:
        found = pool.map(lambda pair: patiently(lambda: compare_kij.papers(pair, cache)), pairs)
        papers = {
            pair: dois for pair, dois in zip(pairs, found, strict=True) if len(dois) >= MIN_PAPERS
        }
        wanted = sorted({doi for dois in papers.values() for doi in dois})
        print(f"{len(pairs)} pairs, {len(papers)} with {MIN_PAPERS} papers; {len(wanted)} papers")
        list(pool.map(lambda doi: download(doi, cache), wanted))

    accepted, rejected = {}, {}
    for pair, dois in papers.items():
        result = study(pair, dois, cache)
        verdict = result.pop("verdict")
        if verdict == "too few measurements":
            continue
        print(f"{'|'.join(pair)}: {verdict} {result}", flush=True)
        if verdict == "accepted":
            accepted["|".join(pair)] = result
        else:
            rejected["|".join(pair)] = verdict
    if not options.only:
        results = {"accepted": accepted, "rejected": rejected, "excluded papers": EXCLUDED}
        OUT.write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()
