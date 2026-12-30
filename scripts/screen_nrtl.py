"""Generate ``_nrtl_screen.py``: what the curated NRTL pairs predict, and what was measured.

    uv run python scripts/screen_nrtl.py

For each pair, the script finds the azeotropes at 1 atm and the miscibility gap at 298.15 K
that the parameters give, and it sets them beside measurements from the NIST ThermoML
Archive. The tables below summarize those measurements, from a search in December 2026.
A gap counts as contradicted if a single liquid was measured well inside it. Predictions of
UNIFAC were used to look for suspects, but never as evidence.
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from fugacio.thermo import binary_binodal, nrtl_from_database, vapor_pressures_for
from fugacio.thermo._binary_params import NRTL_BINARY
from fugacio.thermo.activity.models import NRTL
from fugacio.thermo.constants import ATM
from fugacio.thermo.vapor_pressure import VaporPressure

OUT = Path("packages/fugacio-thermo/src/fugacio/thermo/_nrtl_screen.py")

#: Single liquids inside a gap of the model: the lowest and highest mole fraction of the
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
    ("1-propanol", "n-hexane"): (0.300, 0.500, 298, 298, ("10.1021/je0497303",)),
    ("2-butoxyethanol", "water"): (
        0.060,
        0.200,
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
        (
            "10.1016/j.jct.2004.11.009",
            "10.1021/je0496995",
        ),
    ),
    ("4-picoline", "water"): (0.049, 0.114, 298, 318, ("10.1021/je8008182",)),
    ("cyclohexane", "ethanol"): (
        0.594,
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
        0.150,
        0.250,
        288,
        298,
        (
            "10.1016/j.jct.2011.06.021",
            "10.1021/je049655w",
            "10.1021/je050010l",
            "10.1021/je0501639",
            "10.1021/je050367p",
            "10.1021/je700094y",
            "10.1021/je7003512",
        ),
    ),
    ("ethanol", "n-hexane"): (
        0.199,
        0.677,
        293,
        303,
        (
            "10.1016/j.fluid.2005.08.001",
            "10.1016/j.jct.2007.02.008",
            "10.1021/je0497303",
        ),
    ),
    ("m-xylene", "methanol"): (0.300, 0.700, 303, 318, ("10.1021/acs.jced.7b00971",)),
    ("methanol", "p-xylene"): (0.301, 0.701, 303, 318, ("10.1021/acs.jced.7b00971",)),
    ("pyridine", "water"): (0.050, 0.080, 297, 297, ("10.1016/j.fluid.2009.10.018",)),
    ("tert-butanol", "water"): (
        0.042,
        0.267,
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
        0.391,
        293,
        318,
        (
            "10.1016/j.jct.2009.06.014",
            "10.1016/j.jct.2012.08.033",
            "10.1021/je030196t",
        ),
    ),
}

#: Measured gaps near 298 K (or the nearest temperature with data): the mole fraction of the
#: first component in each liquid, the number of papers, and one of them.
TWO_LIQUIDS: dict[tuple[str, str], tuple[float, float, int, str]] = {
    ("1-butanol", "water"): (0.0187, 0.4886, 21, "10.1016/j.fluid.2004.12.004"),
    ("1-hexanol", "water"): (0.0011, 0.6972, 7, "10.1016/j.jct.2004.07.016"),
    ("2-butanone", "water"): (0.0663, 0.6727, 2, "10.1016/j.jct.2011.11.020"),
    ("aniline", "water"): (0.0070, 0.7785, 2, "10.1021/je0505366"),
    ("benzyl alcohol", "water"): (0.0078, 0.5928, 2, "10.1021/je500195p"),
    ("cyclohexane", "methanol"): (0.1770, 0.8760, 3, "10.1016/j.fluid.2014.10.013"),
    ("cyclohexanol", "water"): (0.0062, 0.5931, 5, "10.1016/j.fluid.2007.01.021"),
    ("cyclohexanone", "water"): (0.0166, 0.7433, 4, "10.1016/j.jct.2005.01.014"),
    ("diisopropyl ether", "water"): (0.0020, 0.9709, 9, "10.1016/j.fluid.2008.04.010"),
    ("ethanol", "n-hexadecane"): (0.2734, 0.9609, 1, "10.1021/je700233p"),
    ("ethyl acetate", "water"): (0.0164, 0.8488, 11, "10.1016/j.fluid.2005.08.009"),
    ("furfural", "water"): (0.0166, 0.7808, 9, "10.1016/j.fluid.2012.07.032"),
    ("isoamyl alcohol", "water"): (0.0055, 0.6668, 4, "10.1016/j.fluid.2018.10.021"),
    ("isobutanol", "water"): (0.0211, 0.5399, 6, "10.1016/j.jct.2018.01.013"),
    ("isooctane", "methanol"): (0.0943, 0.7973, 2, "10.1016/j.fluid.2013.10.048"),
    ("mesityl oxide", "water"): (0.0048, 0.8237, 1, "10.1021/acs.jced.6b00186"),
    ("methanol", "methylcyclohexane"): (0.2075, 0.8250, 2, "10.1016/j.fluid.2005.09.025"),
    ("methanol", "n-heptane"): (0.1495, 0.9079, 4, "10.1016/j.fluid.2012.01.018"),
    ("methanol", "n-hexane"): (0.2265, 0.8040, 4, "10.1016/j.fluid.2011.02.022"),
    ("methylal", "water"): (0.1004, 0.8241, 2, "10.1016/j.fluid.2016.05.017"),
    ("n-butyl acetate", "water"): (0.0010, 0.9320, 4, "10.1016/j.fluid.2018.02.003"),
    ("phenol", "water"): (0.0171, 0.3209, 5, "10.1016/j.fluid.2017.04.022"),
}

#: Pairs with a measured azeotrope, at the pressures of the measurements.
AZEOTROPIC = (
    ("1,2-dichloroethane", "1-propanol"),
    ("1-butanol", "water"),
    ("1-propanol", "benzene"),
    ("1-propanol", "di-n-propylamine"),
    ("1-propanol", "n-propyl acetate"),
    ("2-butanone", "cyclohexane"),
    ("2-butanone", "ethanol"),
    ("2-butanone", "methanol"),
    ("2-butanone", "n-heptane"),
    ("2-butanone", "water"),
    ("2-picoline", "water"),
    ("acetone", "methanol"),
    ("acetonitrile", "ethanol"),
    ("acetonitrile", "methanol"),
    ("acetonitrile", "toluene"),
    ("benzene", "ethanol"),
    ("benzene", "methanol"),
    ("chloroform", "methanol"),
    ("cyclohexane", "ethanol"),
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
    ("acetic acid", "ethanol"),
    ("acetone", "ethanol"),
    ("benzene", "toluene"),
    ("dimethyl sulfoxide", "toluene"),
    ("ethanol", "isobutanol"),
    ("ethanol", "n-butyl acetate"),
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
def volatility(model: NRTL, curve: VaporPressure) -> jax.Array:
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


def verdict(pair: tuple[str, str], gap: tuple[float, float] | None) -> str:
    if pair in SINGLE_LIQUID:
        return "contradicted"
    if pair not in TWO_LIQUIDS:
        return "untested"
    if gap is None:
        return "missing"
    measured = TWO_LIQUIDS[pair][:2]
    factors = (gap[0] / measured[0], (1.0 - gap[1]) / (1.0 - measured[1]))
    off = max(abs(a - b) for a, b in zip(gap, measured, strict=True)) > TOLERANCE
    return "wrong ends" if off or not 1 / FACTOR < factors[0] < FACTOR else "confirmed"


def main() -> None:
    lines = [
        '"""Predictions of the curated NRTL pairs and their evidence (generated).',
        "",
        "Generated by ``scripts/screen_nrtl.py``, which says where the measurements come from.",
        "Do not edit by hand; regenerate instead.",
        '"""',
        "",
        "from __future__ import annotations",
        "",
        "# (name_i, name_j) sorted -> azeotropes at 1 atm (x_i), gap at 298.15 K (x_i, x_i),",
        "# evidence for the azeotropes, evidence for the gap.",
        "SCREEN: dict[",
        "    tuple[str, str], tuple[tuple[float, ...], tuple[float, float] | None, str, str]",
        "] = {",
    ]
    for number, pair in enumerate(NRTL_BINARY):
        if number % 20 == 0:
            jax.clear_caches()
        model = nrtl_from_database(list(pair))
        curve = replace(vapor_pressures_for(list(pair)), sources=())
        ln_a = np.asarray(volatility(model, curve))
        crossings = np.where(ln_a[1:] * ln_a[:-1] < 0.0)[0]
        found = tuple(
            round(float(X[i] + (X[i + 1] - X[i]) * ln_a[i] / (ln_a[i] - ln_a[i + 1])), 4)
            for i in crossings
        )
        ends = sorted(float(x) for x in binary_binodal(model, 298.15))
        gap = (round(ends[0], 4), round(ends[1], 4)) if np.isfinite(ends).all() else None
        measured = (
            ("confirmed" if found else "missing")
            if pair in AZEOTROPIC
            else ("contradicted" if found else "confirmed")
            if pair in ZEOTROPIC
            else "untested"
        )
        lines.append(f"    {pair}: ({found}, {gap}, {measured!r}, {verdict(pair, gap)!r}),")
    lines += ["}", "", "# Measured single liquids inside a predicted gap."]
    lines.append(f"SINGLE_LIQUID: dict[tuple[str, str], tuple] = {SINGLE_LIQUID!r}")
    lines += ["", "# Measured gaps."]
    lines.append(
        f"TWO_LIQUIDS: dict[tuple[str, str], tuple[float, float, int, str]] = {TWO_LIQUIDS!r}"
    )
    OUT.write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
