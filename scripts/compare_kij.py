"""Test the cubic equations' interaction parameters against the NIST ThermoML Archive.

    uv run python scripts/compare_kij.py [--cache FOLDER]

For every pair in the database, this looks up the papers that measured both components
together, and it compares the bubble pressures in them with Peng-Robinson and SRK, with the
database's ``kij`` and without. The archive has bubble points of about 60 of the 161 pairs.
The first run downloads some 700 files, one at a time.
"""

from __future__ import annotations

import argparse
import json
import urllib.parse
import urllib.request
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from compare_archive import CAS, Point, bubble_points

from fugacio.sim import package_for
from fugacio.thermo import get
from fugacio.thermo._eos_params import PR_KIJ

SEARCH = "https://trc.nist.gov/ThermoML-API/objects?"
KEYS = {cas: key for key, cas in CAS.items()}
#: Kinds of binary data, as the archive names them, that can hold a bubble point.
KINDS = ("CompositionAtPhaseEquilibrium", "VaporPBoilingTAzeotropTandP")


def papers(pair: tuple[str, str], cache: Path) -> list[str]:
    """DOIs of the papers with phase equilibria of a mixture of these two components."""
    stored = cache / f"search-{'-'.join(get(name).cas for name in pair)}.json"
    if not stored.exists():
        query = " AND ".join(
            f'/Compound/_/sStandardInChIKey:"{KEYS[get(name).cas]}"' for name in pair
        )
        found: list[str] = []
        page, size = 0, 1
        while page * 100 < size:
            terms = {
                "query": f"type:TRCTml4 AND {query}",
                "pageNum": page,
                "pageSize": 100,
                "requestContext": '{"Citation":true,"data_summary":true}',
            }
            with urllib.request.urlopen(SEARCH + urllib.parse.urlencode(terms), timeout=90) as r:
                reply = json.load(r)
            for result in reply["results"]:
                content = result["content"]
                binary = (content.get("data_summary") or {}).get("binary") or {}
                if any(kind in binary for kind in KINDS):
                    found.append(content["Citation"]["sDOI"])
            page, size = page + 1, reply["size"]
        cache.mkdir(parents=True, exist_ok=True)
        stored.write_text(json.dumps(found))
    return list(json.loads(stored.read_text()))


def errors(pair: tuple[str, str], method: str, database: bool, points: list[Point]) -> np.ndarray:
    """Relative error of each bubble pressure, or NaN where there's none."""
    package = package_for(pair, method, use_database_kij=database)

    def bubble(t: jax.Array, x1: jax.Array) -> jax.Array:
        return package.bubble_pressure(t, jnp.stack([x1, 1.0 - x1])).value

    t, p, x1 = (np.array([point[i] for point in points]) for i in (1, 2, 3))
    return np.asarray(jax.jit(jax.vmap(bubble))(t, x1)) / p - 1.0


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=Path("artifacts/thermoml"))
    cache = parser.parse_args().cache
    print("Median error of the bubble pressure, without kij and with the database's\n")
    print("| Pair | kij | Points | Papers | PR without | PR with | SRK without | SRK with |")
    print("| --- | --- | --- | --- | --- | --- | --- | --- |")
    medians = []
    for pair, kij in PR_KIJ.items():
        points = [q for doi in papers(pair, cache) for q in bubble_points(doi, pair, cache)]
        points = [q for q in points if 0.0 < q.x1 < 1.0 and q.p > 0.0]
        if not points:
            continue
        cases = [
            errors(pair, method, database, points)
            for method in ("pr", "srk")
            for database in (False, True)
        ]
        solved = np.all(np.isfinite(cases), axis=0)
        if not solved.any():
            continue
        medians.append([100.0 * np.median(np.abs(case[solved])) for case in cases])
        shown = " | ".join(f"{value:.1f}%" for value in medians[-1])
        count = f"{solved.sum()} of {len(points)} | {len({q.doi for q in points})}"
        print(f"| {' / '.join(pair)} | {kij} | {count} | {shown} |", flush=True)
        jax.clear_caches()
    table = np.array(medians)
    print(f"\n{len(table)} pairs; median over the pairs: {np.median(table, axis=0).round(1)}")
    for name, column in (("PR", 0), ("SRK", 2)):
        change = table[:, column + 1] - table[:, column]
        print(f"{name}: better by over 1 point for {(change < -1.0).sum()} pairs, ", end="")
        print(f"worse by over 1 point for {(change > 1.0).sum()}")


if __name__ == "__main__":
    main()
