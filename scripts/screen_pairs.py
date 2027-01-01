"""Generate ``_pair_screen.py``: what the curated NRTL and UNIQUAC pairs predict.

    uv run python scripts/screen_pairs.py

For each pair, the script finds the azeotropes at 1 atm and the miscibility gap at 298.15 K
that the parameters give, and it sets them beside measurements from the NIST ThermoML
Archive. The tables below summarize those measurements, from a search in December 2026.
A gap counts as contradicted if a single liquid was measured well inside it. Predictions of
UNIFAC were used to look for suspects, but never as evidence.
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from fugacio.thermo import (
    ActivityModel,
    binary_binodal,
    nrtl_from_database,
    uniquac_from_database,
    vapor_pressures_for,
)
from fugacio.thermo._binary_params import NRTL_BINARY, UNIQUAC_BINARY, UNIQUAC_RQ
from fugacio.thermo.constants import ATM
from fugacio.thermo.vapor_pressure import VaporPressure

OUT = Path("packages/fugacio-thermo/src/fugacio/thermo/_pair_screen.py")

#: Single liquids inside a gap of either model: the lowest and highest mole fraction of the
#: first component, the lowest and highest temperature (K), and the papers.
SINGLE_LIQUID: dict[tuple[str, str], tuple[float, float, float, float, tuple[str, ...]]] = {
    ("1,4-butanediol", "water"): (
        0.847,
        0.945,
        288,
        318,
        (
            "10.1016/j.fluid.2013.06.041",
            "10.1016/j.jct.2005.06.018",
            "10.1016/j.jct.2009.11.018",
            "10.1021/acs.jced.6b00526",
            "10.1021/je0340755",
            "10.1021/je0341918",
        ),
    ),
    ("1-hexene", "ethanol"): (0.5, 0.7, 293, 313, ("10.1016/j.jct.2012.07.018",)),
    ("1-propanol", "n-heptane"): (
        0.2,
        0.72,
        293,
        318,
        ("10.1016/j.jct.2013.06.018", "10.1021/je030136n", "10.1021/je5004912"),
    ),
    ("1-propanol", "n-hexane"): (0.3, 0.5, 298, 298, ("10.1021/je0497303",)),
    ("1-propanol", "water"): (
        0.114,
        0.44,
        288,
        313,
        (
            "10.1016/j.fluid.2009.12.009",
            "10.1016/j.jct.2008.07.005",
            "10.1016/j.jct.2013.11.036",
            "10.1016/j.jct.2017.07.003",
            "10.1016/j.jct.2019.105880",
            "10.1021/acs.jced.7b00299",
            "10.1021/je4003515",
            "10.1021/je700700f",
            "10.1021/je800158z",
        ),
    ),
    ("2-butoxyethanol", "water"): (
        0.06,
        0.2,
        293,
        313,
        (
            "10.1021/je100259j",
            "10.1021/je1007197",
            "10.1021/je300737t",
            "10.1021/je4004405",
            "10.1021/je900478c",
            "10.1021/je901072c",
        ),
    ),
    ("3-picoline", "water"): (
        0.033,
        0.225,
        293,
        313,
        ("10.1016/j.jct.2004.11.009", "10.1021/je0496995"),
    ),
    ("4-picoline", "water"): (0.049, 0.114, 298, 318, ("10.1021/je8008182",)),
    ("acetonitrile", "water"): (
        0.226,
        0.52,
        288,
        318,
        (
            "10.1016/j.fluid.2011.09.016",
            "10.1016/j.jct.2005.08.009",
            "10.1016/j.jct.2010.04.019",
            "10.1021/je400473z",
            "10.1021/je700055p",
            "10.1021/je700645p",
        ),
    ),
    ("chlorobenzene", "methanol"): (
        0.499,
        0.799,
        288,
        313,
        ("10.1007/s10765-008-0444-7", "10.1016/j.fluid.2005.10.022"),
    ),
    ("cyclohexane", "ethanol"): (
        0.398,
        0.805,
        293,
        313,
        (
            "10.1016/j.jct.2004.09.017",
            "10.1016/j.jct.2006.06.008",
            "10.1016/j.jct.2012.07.018",
            "10.1021/je0497303",
        ),
    ),
    ("ethanol", "isooctane"): (
        0.15,
        0.7,
        288,
        318,
        (
            "10.1016/j.jct.2011.06.021",
            "10.1021/je049655w",
            "10.1021/je050010l",
            "10.1021/je0501639",
            "10.1021/je050367p",
            "10.1021/je700094y",
            "10.1021/je7003512",
            "10.1021/je7005743",
            "10.1021/je9001416",
        ),
    ),
    ("ethanol", "n-heptane"): (
        0.199,
        0.702,
        293,
        318,
        (
            "10.1016/j.fluid.2006.01.030",
            "10.1016/j.jct.2004.10.001",
            "10.1016/j.jct.2004.12.002",
            "10.1016/j.jct.2007.02.008",
            "10.1016/j.jct.2011.06.019",
            "10.1016/j.jct.2016.04.014",
            "10.1021/je050261u",
        ),
    ),
    ("ethanol", "n-hexane"): (
        0.199,
        0.677,
        293,
        303,
        ("10.1016/j.fluid.2005.08.001", "10.1016/j.jct.2007.02.008", "10.1021/je0497303"),
    ),
    ("ethanol", "n-octane"): (
        0.18,
        0.751,
        293,
        318,
        (
            "10.1016/j.jct.2016.04.014",
            "10.1016/j.tca.2015.11.024",
            "10.1021/je034053i",
            "10.1021/je4004806",
        ),
    ),
    ("ethylbenzene", "methanol"): (0.475, 0.475, 293, 315, ("10.1016/j.jct.2005.03.006",)),
    ("m-xylene", "methanol"): (0.3, 0.7, 303, 318, ("10.1021/acs.jced.7b00971",)),
    ("methanol", "p-xylene"): (0.301, 0.701, 303, 318, ("10.1021/acs.jced.7b00971",)),
    ("methanol", "toluene"): (
        0.3,
        0.55,
        298,
        298,
        ("10.1016/j.jct.2005.05.004", "10.1021/je0600799", "10.1021/je201277d"),
    ),
    ("pyridine", "water"): (0.05, 0.08, 297, 297, ("10.1016/j.fluid.2009.10.018",)),
    ("tert-butanol", "water"): (
        0.042,
        0.465,
        288,
        318,
        (
            "10.1016/j.fluid.2017.02.002",
            "10.1016/j.jct.2010.10.018",
            "10.1016/j.jct.2012.09.026",
            "10.1021/acs.jced.5b01080",
            "10.1021/acs.jced.6b00019",
            "10.1021/je800504n",
        ),
    ),
    ("tetrahydrofuran", "water"): (
        0.097,
        0.693,
        293,
        318,
        ("10.1016/j.jct.2009.06.014", "10.1016/j.jct.2012.08.033", "10.1021/je030196t"),
    ),
}

#: Measured gaps near 298 K (or the nearest temperature with data): the mole fraction of the
#: first component in each liquid, the number of papers, and one of them.
TWO_LIQUIDS: dict[tuple[str, str], tuple[float, float, int, str]] = {
    ("1-butanol", "water"): (0.0187, 0.4886, 21, "10.1016/j.fluid.2004.12.004"),
    ("1-hexanol", "water"): (0.0011, 0.6972, 7, "10.1016/j.jct.2004.07.016"),
    ("2-butanone", "water"): (0.0663, 0.6727, 2, "10.1016/j.jct.2011.11.020"),
    ("acetophenone", "water"): (0.001, 0.6026, 1, "10.1021/je500726x"),
    ("acrylonitrile", "water"): (0.0294, 0.9191, 1, "10.1021/je2009208"),
    ("aniline", "water"): (0.007, 0.7785, 2, "10.1021/je0505366"),
    ("benzyl alcohol", "water"): (0.0078, 0.5928, 2, "10.1021/je500195p"),
    ("cyclohexane", "methanol"): (0.177, 0.876, 3, "10.1016/j.fluid.2014.10.013"),
    ("cyclohexanol", "water"): (0.0062, 0.5931, 5, "10.1016/j.fluid.2007.01.021"),
    ("cyclohexanone", "water"): (0.0166, 0.7433, 4, "10.1016/j.jct.2005.01.014"),
    ("diisopropyl ether", "water"): (0.002, 0.9709, 9, "10.1016/j.fluid.2008.04.010"),
    ("ethanol", "n-hexadecane"): (0.2734, 0.9609, 1, "10.1021/je700233p"),
    ("ethyl acetate", "water"): (0.0164, 0.8488, 11, "10.1016/j.fluid.2005.08.009"),
    ("furfural", "water"): (0.0166, 0.7808, 9, "10.1016/j.fluid.2012.07.032"),
    ("isoamyl alcohol", "water"): (0.0055, 0.6668, 4, "10.1016/j.fluid.2018.10.021"),
    ("isobutanol", "water"): (0.0211, 0.5399, 6, "10.1016/j.jct.2018.01.013"),
    ("isooctane", "methanol"): (0.0943, 0.7973, 2, "10.1016/j.fluid.2013.10.048"),
    ("mesityl oxide", "water"): (0.0048, 0.8237, 1, "10.1021/acs.jced.6b00186"),
    ("methanol", "methylcyclohexane"): (0.2075, 0.825, 2, "10.1016/j.fluid.2005.09.025"),
    ("methanol", "n-heptane"): (0.1495, 0.9079, 4, "10.1016/j.fluid.2012.01.018"),
    ("methanol", "n-hexane"): (0.2265, 0.804, 4, "10.1016/j.fluid.2011.02.022"),
    ("methylal", "water"): (0.1004, 0.8241, 2, "10.1016/j.fluid.2016.05.017"),
    ("n-butyl acetate", "water"): (0.001, 0.932, 4, "10.1016/j.fluid.2018.02.003"),
    ("phenol", "water"): (0.0171, 0.3209, 5, "10.1016/j.fluid.2017.04.022"),
}

#: Pairs with a measured azeotrope, at the pressures of the measurements.
AZEOTROPIC = (
    ("1,2-dichloroethane", "1-propanol"),
    ("1-butanol", "n-butyl acetate"),
    ("1-butanol", "water"),
    ("1-propanol", "acetonitrile"),
    ("1-propanol", "benzene"),
    ("1-propanol", "di-n-propylamine"),
    ("1-propanol", "n-propyl acetate"),
    ("1-propanol", "water"),
    ("2-butanol", "dimethyl carbonate"),
    ("2-butanol", "n-hexane"),
    ("2-butanone", "cyclohexane"),
    ("2-butanone", "ethanol"),
    ("2-butanone", "methanol"),
    ("2-butanone", "n-heptane"),
    ("2-butanone", "water"),
    ("2-picoline", "water"),
    ("2-propanol", "dimethyl carbonate"),
    ("2-propanol", "isooctane"),
    ("2-propanol", "water"),
    ("acetone", "methanol"),
    ("acetonitrile", "ethanol"),
    ("acetonitrile", "methanol"),
    ("acetonitrile", "toluene"),
    ("acetonitrile", "water"),
    ("allyl alcohol", "water"),
    ("benzene", "cyclohexane"),
    ("benzene", "ethanol"),
    ("benzene", "methanol"),
    ("chloroform", "methanol"),
    ("cyclohexane", "ethanol"),
    ("dimethyl carbonate", "ethanol"),
    ("dimethyl carbonate", "methanol"),
    ("ethanol", "ethyl acetate"),
    ("ethanol", "isooctane"),
    ("ethanol", "n-heptane"),
    ("ethanol", "n-hexane"),
    ("ethanol", "n-octane"),
    ("ethanol", "n-pentane"),
    ("ethanol", "n-propyl acetate"),
    ("ethanol", "toluene"),
    ("ethanol", "water"),
    ("ethyl acetate", "methanol"),
    ("ethylenediamine", "water"),
    ("methanol", "methyl acetate"),
    ("methanol", "n-butane"),
    ("methanol", "n-heptane"),
    ("methanol", "tetrahydrofuran"),
    ("tert-butanol", "water"),
)
#: Pairs whose measurements, over nearly all compositions, show none.
ZEOTROPIC = (
    ("1,2-dibromoethane", "benzene"),
    ("1-propanol", "isoamyl alcohol"),
    ("1-propanol", "propionic acid"),
    ("2-propanol", "methanol"),
    ("acetic acid", "ethanol"),
    ("acetic acid", "water"),
    ("acetone", "ethanol"),
    ("benzene", "toluene"),
    ("cyclohexane", "n-heptane"),
    ("dimethyl sulfoxide", "toluene"),
    ("ethanol", "isobutanol"),
    ("ethanol", "n-butyl acetate"),
    ("ethylene glycol", "water"),
    ("methanol", "n-butyl acetate"),
    ("methanol", "water"),
    ("n-butylamine", "water"),
)

#: The ends of a gap are wrong if one is off by this much, or by this factor.
TOLERANCE, FACTOR = 0.1, 3.0
#: Mole fractions at which to compare the volatilities.
X = jnp.concatenate(
    [
        jnp.array([1e-6, 1e-4, 1e-3, 3e-3]),
        jnp.linspace(0.01, 0.99, 99),
        jnp.array([0.995, 0.998, 0.999, 0.9999, 1.0 - 1e-6]),
    ]
)


@jax.jit
def volatility(model: ActivityModel, curve: VaporPressure) -> jax.Array:
    """Log relative volatility along the boiling line at 1 atm."""

    def at(x: jax.Array) -> jax.Array:
        z = jnp.array([x, 1.0 - x])

        def partial(t: jax.Array) -> jax.Array:
            return model.ln_gamma(z, t) + curve.ln_pressure(t)

        def halve(ends: tuple[jax.Array, jax.Array], _: None) -> tuple:
            middle = 0.5 * (ends[0] + ends[1])
            boils = z @ jnp.exp(partial(middle)) > ATM
            return (jnp.where(boils, ends[0], middle), jnp.where(boils, middle, ends[1])), None

        ends, _ = jax.lax.scan(halve, (jnp.array(150.0), jnp.array(700.0)), None, length=45)
        ln_k = partial(0.5 * (ends[0] + ends[1]))
        return ln_k[0] - ln_k[1]

    return jax.vmap(at)(X)


def split_verdict(pair: tuple[str, str], gap: tuple[float, float] | None) -> str:
    """Whether measurements agree with the liquids that a model predicts."""
    if pair in SINGLE_LIQUID:
        low, high = SINGLE_LIQUID[pair][:2]
        if gap is None:
            return "confirmed"
        return "contradicted" if max(low, gap[0]) < min(high, gap[1]) else "untested"
    if pair not in TWO_LIQUIDS:
        return "untested"
    if gap is None:
        return "missing"
    measured = TWO_LIQUIDS[pair][:2]
    factor = gap[0] / measured[0]
    off = max(abs(a - b) for a, b in zip(gap, measured, strict=True)) > TOLERANCE
    return "wrong ends" if off or not 1 / FACTOR < factor < FACTOR else "confirmed"


def azeotrope_verdict(pair: tuple[str, str], found: tuple[float, ...]) -> str:
    """Whether measurements agree with the azeotropes that a model predicts."""
    if pair in AZEOTROPIC:
        return "confirmed" if found else "missing"
    if pair in ZEOTROPIC:
        return "contradicted" if found else "confirmed"
    return "untested"


def screen(model: ActivityModel, pair: tuple[str, str]) -> tuple:
    """Azeotropes at 1 atm, the gap at 298.15 K, and the verdict on each."""
    curve = replace(vapor_pressures_for(list(pair)), sources=())
    ln_a = np.asarray(volatility(model, curve))
    crossings = np.where(ln_a[1:] * ln_a[:-1] < 0.0)[0]
    found = tuple(
        round(float(X[i] + (X[i + 1] - X[i]) * ln_a[i] / (ln_a[i] - ln_a[i + 1])), 4)
        for i in crossings
    )
    ends = sorted(float(x) for x in binary_binodal(model, 298.15))
    gap = (round(ends[0], 4), round(ends[1], 4)) if np.isfinite(ends).all() else None
    return found, gap, azeotrope_verdict(pair, found), split_verdict(pair, gap)


def main() -> None:
    lines = [
        '"""Predictions of the curated NRTL and UNIQUAC pairs, and their evidence (generated).',
        "",
        "Generated by ``scripts/screen_pairs.py``, which says where the measurements come from.",
        "Do not edit by hand; regenerate instead.",
        '"""',
        "",
        "from __future__ import annotations",
        "",
        "# Model -> (name_i, name_j) sorted -> azeotropes at 1 atm (x_i), gap at 298.15 K",
        "# (x_i, x_i), evidence for the azeotropes, evidence for the gap.",
        "SCREEN: dict[",
        "    str,",
        "    dict[",
        "        tuple[str, str], tuple[tuple[float, ...], tuple[float, float] | None, str, str]",
        "    ],",
        "] = {",
    ]
    # Two UNIQUAC pairs have a component without r and q, so nothing can use them.
    known = [pair for pair in UNIQUAC_BINARY if set(pair) <= set(UNIQUAC_RQ)]
    build: Any
    for method, pairs, build in (
        ("nrtl", list(NRTL_BINARY), nrtl_from_database),
        ("uniquac", known, uniquac_from_database),
    ):
        lines.append(f"    {method!r}: {{")
        for number, pair in enumerate(pairs):
            if number % 20 == 0:
                jax.clear_caches()
            lines.append(f"        {pair}: {screen(build(list(pair)), pair)},")
        lines.append("    },")
    lines += ["}", "", "# Measured single liquids inside a gap that a model predicts."]
    lines.append(f"SINGLE_LIQUID: dict[tuple[str, str], tuple] = {SINGLE_LIQUID!r}")
    lines += ["", "# Measured gaps."]
    lines.append(
        f"TWO_LIQUIDS: dict[tuple[str, str], tuple[float, float, int, str]] = {TWO_LIQUIDS!r}"
    )
    OUT.write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
