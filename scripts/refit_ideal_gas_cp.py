"""Fit the ideal-gas heat capacities of common components in `components.py`.

This is a one-shot authoring tool, like ``gen_components.py``, and it can run
again without changing anything. It writes three kinds of rows:

* The common gases and solvents, which came from the Smith-Van Ness-Abbott table.
  That table starts at 298 K, and its ``1/T**2`` term makes the heat capacity of
  oxygen fall to zero near 80 K, where an air separation plant works.
* A few rows of the Poling table that disagree with every other source: the 2-butene
  isomers are swapped, and 3-methylpentane is in calories.
* Components that the Poling table lacks and another open source has (``OTHER``).

Each fit is a constant plus the contributions of up to three molecular vibrations. The
source is the TRC gas data in the open ``chemicals`` package, except for hydrogen and for
``OTHER``, where each entry names its source. For hydrogen, the
TRC row describes an equilibrium mixture of its spin isomers, and stored hydrogen
is "normal", as in the equation of state of Leachman et al. (2009).

Run with ``uv run --group oracles python scripts/refit_ideal_gas_cp.py``.
"""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
from chemicals import heat_capacity as hc
from CoolProp.CoolProp import PropsSI
from scipy.optimize import least_squares, nnls
from thermo.heat_capacity import HeatCapacityGas

from fugacio.thermo.components import get
from fugacio.thermo.constants import R

COMPONENTS_PY = Path("packages/fugacio-thermo/src/fugacio/thermo/components.py")
T_MAX = 1500.0
#: Largest relative error accepted.
TOLERANCE = 0.004
#: Ideal-gas part of the reference equation of normal hydrogen: 2.5 plus ``(g, theta)``.
NORMAL_HYDROGEN = (
    (1.616, 531.0),
    (-0.4117, 751.0),
    (-0.792, 1989.0),
    (0.758, 2484.0),
    (1.217, 6859.0),
)

#: Lowest temperature (K) of each fit: below the liquid range where the data allow it.
T_MIN: dict[str, float] = {
    "nitrogen": 60.0,
    "oxygen": 60.0,
    "hydrogen": 60.0,
    "carbon monoxide": 60.0,
    "carbon dioxide": 180.0,
    "water": 200.0,
    "ammonia": 180.0,
    "hydrogen sulfide": 170.0,
    "methane": 90.0,
    "ethane": 130.0,
    "propane": 150.0,
    "n-butane": 200.0,
    "isobutane": 180.0,
    "n-pentane": 200.0,
    "n-hexane": 200.0,
    "n-heptane": 200.0,
    "n-octane": 200.0,
    "cyclohexane": 250.0,
    "ethylene": 130.0,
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

#: Components that neither table has, each with the range of its fit (K) and its source:
#: "alkane" adds TRC's increment for each CH2 to n-eicosane, "janaf" is the JANAF table,
#: "coolprop" is the ideal-gas part of the reference equation in CoolProp, and "eos" is
#: that of a published equation as tabulated in the ``thermo`` package.
OTHER: dict[str, tuple[float, float, str]] = {
    "ethylene oxide": (200.0, 1500.0, "trc"),
    "cycloheptane": (250.0, 1500.0, "trc"),
    "1-octadecanol": (298.15, 1000.0, "trc"),
    "n-docosane": (250.0, 1000.0, "alkane"),
    "n-tetracosane": (250.0, 1000.0, "alkane"),
    "n-octacosane": (250.0, 1000.0, "alkane"),
    "n-triacontane": (250.0, 1000.0, "alkane"),
    "sulfur hexafluoride": (200.0, 1500.0, "janaf"),
    "nitrogen trifluoride": (200.0, 1500.0, "janaf"),
    "phosphine": (200.0, 1500.0, "janaf"),
    "tetramethylsilane": (300.0, 1500.0, "janaf"),
    "dimethyl carbonate": (280.0, 600.0, "coolprop"),
    "methyl palmitate": (300.0, 1000.0, "coolprop"),
    "methyl stearate": (300.0, 1000.0, "coolprop"),
    "methyl oleate": (300.0, 1000.0, "coolprop"),
    "r227ea": (200.0, 475.0, "coolprop"),
    "r236fa": (200.0, 400.0, "coolprop"),
    "r245fa": (200.0, 440.0, "coolprop"),
    "r365mfc": (240.0, 500.0, "coolprop"),
    "r1234yf": (220.0, 410.0, "coolprop"),
    "r1234ze": (200.0, 420.0, "coolprop"),
    "mm": (270.0, 580.0, "coolprop"),
    "mdm": (270.0, 575.0, "coolprop"),
    "md2m": (270.0, 600.0, "coolprop"),
    "md3m": (270.0, 600.0, "coolprop"),
    "d4": (290.0, 600.0, "coolprop"),
    "d5": (300.0, 600.0, "coolprop"),
    "d6": (300.0, 600.0, "coolprop"),
    "monoethanolamine": (285.0, 675.0, "eos"),
    "diethanolamine": (302.0, 740.0, "eos"),
}
#: Fields that come after the heat capacity.
AFTER_CP = ("hform_ig", "gform_ig")
RANGES = {name: (low, T_MAX) for name, low in T_MIN.items()} | {
    name: (low, high) for name, (low, high, _) in OTHER.items()
}


def einstein(x: np.ndarray) -> np.ndarray:
    """Heat capacity of a harmonic vibration over ``R`` at ``x = theta / T``."""
    return x**2 * np.exp(-x) / np.expm1(-x) ** 2


def source(name: str, t: np.ndarray) -> np.ndarray:
    """``Cp/R`` in the source data."""
    if name == "hydrogen":
        return 2.5 + sum(g * einstein(theta / t) for g, theta in NORMAL_HYDROGEN)
    cas, kind = get(name).cas, OTHER[name][2] if name in OTHER else "trc"
    if kind == "alkane":
        last, before = source("n-eicosane", t), source("n-nonadecane", t)
        return last + (int(get(name).formula[1:3]) - 20) * (last - before)
    if kind == "coolprop":
        # Near zero density, a real gas is ideal.
        return np.array([PropsSI("CP0MOLAR", "T", v, "Dmolar", 1e-3, cas) for v in t]) / R
    if kind in ("janaf", "eos"):
        method = {"janaf": "JANAF", "eos": "HEOS_FIT"}[kind]
        gas = HeatCapacityGas(CASRN=cas, MW=get(name).mw)
        return np.array([gas.calculate(v, method) for v in t]) / R
    row = hc.TRC_gas_data.loc[cas]
    if not row["Tmin"] <= t[0] < t[-1] <= row["Tmax"]:
        raise ValueError(f"{name}: the table covers {row['Tmin']} to {row['Tmax']} K")
    return np.array([hc.TRCCp(v, *(row[f"a{i}"] for i in range(8))) for v in t]) / R


def fit(name: str) -> tuple[float, list[tuple[float, float]], float]:
    """The constant, the ``(g, theta)`` pairs, and the largest relative error.

    The weights are positive, so the heat capacity rises steadily outside the fit too.
    Only hydrogen, whose rotation freezes above its boiling point, needs a negative one.
    """
    t = np.geomspace(*RANGES[name], 400)
    cp = source(name, t)

    def weights(theta: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        columns = [np.ones_like(t), *(einstein(v / t) for v in theta)]
        basis = np.stack(columns, axis=1) / cp[:, None]
        if name == "hydrogen":
            # The translational limit is known.
            free = np.linalg.lstsq(basis[:, 1:], 1.0 - 2.5 * basis[:, 0], rcond=None)[0]
            w = np.array([2.5, *free])
        else:
            w = nnls(basis, np.ones_like(t))[0]
        return w, basis @ w - 1.0

    random = np.random.default_rng(0)
    best: tuple[float, np.ndarray] | None = None
    for count in (2, 3, 4) if name == "hydrogen" else (2, 3):
        for _ in range(12):
            start = np.sort(random.uniform(np.log(300.0), np.log(6000.0), count))
            found = least_squares(
                lambda v: weights(np.exp(v))[1],
                start,
                bounds=(np.log(150.0), np.log(12000.0)),
                max_nfev=200,
            )
            theta = np.array([float(f"{v:.6g}") for v in np.exp(np.sort(found.x))])
            w, error = weights(theta)
            worst = float(np.max(np.abs(error)))
            if np.max(np.abs(w)) < max(100.0, 2.0 * cp.max()) and (best is None or worst < best[0]):
                best = worst, theta
        if best is not None and best[0] < TOLERANCE:
            break
    assert best is not None
    w = weights(best[1])[0]
    pairs = [(float(f"{g:.6g}"), float(v)) for g, v in zip(w[1:], best[1], strict=True) if g]
    return float(f"{w[0]:.6g}"), pairs, best[0]


def main() -> None:
    """Rewrite the heat-capacity line of every listed component."""
    text = COMPONENTS_PY.read_text()
    for name, (t_min, t_max) in RANGES.items():
        a, pairs, error = fit(name)
        if error > TOLERANCE:
            raise SystemExit(f"{name}: the largest error is {100 * error:.2f}%")
        vibrations = ", ".join(f"({g:g}, {theta:g})" for g, theta in pairs)
        line = f"cp_ig=_vib({a:g}, {vibrations}, t_min={t_min}, t_max={t_max}),"
        if get(name).cp_ig is None:
            # The first run adds the line, before the first field that follows it.
            start = text.index(f'_comp(\n        "{name}",\n')
            end = text.index("\n    ),\n", start) + 1
            found = [text.find(f"        {field}=", start, end) for field in AFTER_CP]
            place = min([v for v in found if v >= 0], default=end)
            text = text[:place] + "        cp_ig=_cp(),\n" + text[place:]
        pattern = re.compile(
            rf'(_comp\(\n        "{re.escape(name)}",\n(?:(?!    \),\n).)*?)'
            r"cp_ig=_(?:cp\([^\n]*|vib\(.*?t_max=[\d.]+,?\s*\)),",
            re.S,
        )
        text, count = pattern.subn(lambda m, line=line: m.group(1) + line, text)
        if count != 1:
            raise SystemExit(f"{name}: expected one heat-capacity entry, found {count}")
        print(f"{name:20s} {len(pairs)} vibrations, largest error {100 * error:.2f}%")
    COMPONENTS_PY.write_text(text)


if __name__ == "__main__":
    main()
