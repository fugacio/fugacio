"""Refit ideal-gas heat capacities in `components.py` to the TRC tables.

This is a one-shot authoring tool, like ``gen_components.py``, and it can run
again without changing anything. It replaces two kinds of rows:

* The common gases and solvents, which came from the Smith-Van Ness-Abbott table.
  That table starts at 298 K, and its ``1/T**2`` term makes the heat capacity of
  oxygen fall to zero near 80 K, where an air separation plant works.
* A few rows of the Poling table that disagree with every other source: the 2-butene
  isomers are swapped, and 3-methylpentane is in calories.

Run with ``uv run --group oracles python scripts/refit_ideal_gas_cp.py``. The
source is the TRC gas data in the open ``chemicals`` package.
"""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
from chemicals import heat_capacity as hc

from fugacio.thermo.components import get
from fugacio.thermo.constants import R

COMPONENTS_PY = Path("packages/fugacio-thermo/src/fugacio/thermo/components.py")
T_MAX = 1500.0
CORE = (250.0, 700.0)

#: Lowest temperature (K) of each fit: below the liquid range where the data allow it.
T_MIN: dict[str, float] = {
    "nitrogen": 60.0,
    "oxygen": 60.0,
    "hydrogen": 130.0,
    "carbon monoxide": 60.0,
    "carbon dioxide": 180.0,
    "water": 200.0,
    "ammonia": 180.0,
    "hydrogen sulfide": 170.0,
    "methane": 110.0,
    "ethane": 160.0,
    "propane": 150.0,
    "n-butane": 200.0,
    "isobutane": 180.0,
    "n-pentane": 200.0,
    "n-hexane": 200.0,
    "n-heptane": 200.0,
    "n-octane": 200.0,
    "cyclohexane": 250.0,
    "ethylene": 160.0,
    "propylene": 150.0,
    "benzene": 250.0,
    "toluene": 200.0,
    "methanol": 200.0,
    "ethanol": 200.0,
    "acetone": 200.0,
    "sulfur dioxide": 200.0,
    "cis-2-butene": 200.0,
    "trans-2-butene": 200.0,
    "formic acid": 250.0,
    "3-methylpentane": 200.0,
}


def fit(cas: str, t_min: float) -> tuple[tuple[float, ...], float, float]:
    """Coefficients of ``Cp/R = a + b T + c T**2 + e T**3 + d/T**2`` and two errors.

    The errors are the largest relative ones over the whole fit and over the
    temperatures of most processes (`CORE`), which weigh the most.
    """
    row = hc.TRC_gas_data.loc[cas]
    if not row["Tmin"] <= t_min < T_MAX <= row["Tmax"]:
        raise ValueError(f"{cas}: the table covers {row['Tmin']} to {row['Tmax']} K")
    t = np.linspace(t_min, T_MAX, 400)
    cp = np.array([hc.TRCCp(v, *(row[f"a{i}"] for i in range(8))) for v in t]) / R
    powers, scale = (0, 1, 2, 3, -2), 500.0
    basis = np.stack([(t / scale) ** k for k in powers], axis=1)
    core = (t >= CORE[0]) & (t <= CORE[1])
    weight = np.where(core, 3.0, np.where(t < CORE[0], 1.0, 0.5))
    scaled = np.linalg.lstsq(basis * (weight / cp)[:, None], weight, rcond=None)[0]
    error = np.abs(basis @ scaled / cp - 1.0)
    coefficients = tuple(float(v) / scale**k for k, v in zip(powers, scaled, strict=True))
    return coefficients, float(np.max(error)), float(np.max(error[core]))


def main() -> None:
    """Rewrite the heat-capacity line of every listed component."""
    source = COMPONENTS_PY.read_text()
    for name, t_min in T_MIN.items():
        cas = get(name).cas
        assert cas is not None
        (a, b, c, e, d), error, core = fit(cas, t_min)
        line = f"cp_ig=_cp({a:.6g}, {b:.6g}, {c:.6g}, {e:.6g}, {t_min}, {T_MAX}, {d:.6g}),"
        pattern = re.compile(
            rf'(_comp\(\n        "{re.escape(name)}",\n(?:(?!    \),\n).)*?)cp_ig=[^\n]*', re.S
        )
        source, count = pattern.subn(lambda m, line=line: m.group(1) + line, source)
        if count != 1:
            raise SystemExit(f"{name}: expected one heat-capacity line, found {count}")
        print(f"{name:20s} largest error {100 * error:.1f}%, core {100 * core:.1f}%")
    COMPONENTS_PY.write_text(source)


if __name__ == "__main__":
    main()
