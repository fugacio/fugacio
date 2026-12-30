"""Test Henry's law for gases dissolved in water against the NIST ThermoML Archive.

    uv run python scripts/compare_henry.py [--cache FOLDER]

For each gas with a constant, this looks up the papers that measured it together with water, and
it compares the pressures over the liquid with four models: Henry's law with an ideal vapor,
Henry's law with a Peng-Robinson vapor and the effect of pressure on the liquid, Peng-Robinson
for both phases, and PC-SAFT. It uses points inside the temperature range of the constant.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
from compare_archive import Point, bubble_points
from compare_kij import papers

from fugacio.sim import package_for
from fugacio.thermo.henry import HENRY_WATER

#: Upper pressures of the groups (Pa).
LIMITS = (10e5, 50e5, 100e5)
MODELS: tuple[tuple[str, str, dict[str, Any]], ...] = (
    ("Henry, ideal vapor", "ideal", {}),
    ("Henry, corrected", "ideal", {"vapor": "eos", "phi_saturation": True, "poynting": True}),
    ("PR", "pr", {}),
    ("PC-SAFT", "pcsaft", {}),
)


def errors(gas: str, method: str, options: dict[str, Any], points: list[Point]) -> np.ndarray:
    """Relative error of each bubble pressure, or NaN where there's none."""
    if method == "ideal":
        options = {**options, "henry": [gas]}
    package = package_for((gas, "water"), method, **options)

    def bubble(t: jax.Array, x1: jax.Array) -> jax.Array:
        return package.bubble_pressure(t, jnp.stack([x1, 1.0 - x1])).value

    t, p, x1 = (np.array([point[i] for point in points]) for i in (1, 2, 3))
    return np.asarray(jax.jit(jax.vmap(bubble))(t, x1)) / p - 1.0


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=Path("artifacts/thermoml"))
    cache = parser.parse_args().cache
    print("Median error of the pressure over the water, at the measured mole fraction\n")
    print(f"| Gas | Pressure (bar) | Points | Papers | {' | '.join(m[0] for m in MODELS)} |")
    print("| --- " * (4 + len(MODELS)) + "|")
    for gas, (*_, low, high) in HENRY_WATER.items():
        pair = (gas, "water")
        points = [q for doi in papers(pair, cache) for q in bubble_points(doi, pair, cache)]
        points = [q for q in points if 0.0 < q.x1 < 0.5 and low <= q.t <= high and q.p > 0.0]
        if not points:
            continue
        cases = [errors(gas, method, options, points) for _, method, options in MODELS]
        pressures = np.array([q.p for q in points])
        for start, end in zip((0.0, *LIMITS), (*LIMITS, np.inf), strict=True):
            chosen = (pressures > start) & (pressures <= end)
            if not chosen.any():
                continue
            count = len({q.doi for q, use in zip(points, chosen, strict=True) if use})
            shown = " | ".join(
                f"{100 * np.nanmedian(np.abs(case[chosen])):.1f}%"
                + (
                    f" ({np.isnan(case[chosen]).sum()} failed)"
                    if np.isnan(case[chosen]).any()
                    else ""
                )
                for case in cases
            )
            group = f"{start / 1e5:g} to {end / 1e5:g}"
            print(f"| {gas} | {group} | {chosen.sum()} | {count} | {shown} |", flush=True)
        jax.clear_caches()


if __name__ == "__main__":
    main()
