"""Compare the default property methods with measurements from the NIST ThermoML Archive.

    uv run python scripts/compare_archive.py [--cache FOLDER]

The systems and the method for each one were chosen before any comparison was made, and
every binary table that the archive listed for a pair is used, apart from those in
``EXCLUDED``. Two pairs of the first list had no such table, so n-heptane with toluene and
n-hexane with ethanol took their places. Methane with CO2 made Peng-Robinson use the
database's interaction parameters by default, because without them it missed by 14.6%.

The script downloads each paper's file once. The files aren't bundled, because they remain under
the archive's own terms.
"""

from __future__ import annotations

import argparse
import math
import time
import urllib.request
from pathlib import Path
from typing import Any, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from fugacio.sim import package_for
from fugacio.thermo import binodal_curve, get
from fugacio.thermo.helmholtz import reference_fluid, saturation_pressure, state_tp
from fugacio.thermo.thermoml import Dataset, ThermoMLData, read_thermoml

ARCHIVE = "https://trc.nist.gov/ThermoML/"
#: Papers with vapor-liquid tables of each pair, and the method that the guides suggest.
VAPOR_LIQUID: dict[tuple[str, str], tuple[str, list[str]]] = {
    ("acetone", "methanol"): (
        "nrtl",
        [
            "10.1016/j.fluid.2006.09.007",
            "10.1016/j.fluid.2012.12.006",
            "10.1016/j.fluid.2014.10.011",
            "10.1016/j.fluid.2017.03.014",
            "10.1016/j.fluid.2017.11.035",
            "10.1016/j.jct.2015.02.006",
            "10.1021/je049688b",
            "10.1021/je0603170",
            "10.1021/je5007373",
        ],
    ),
    ("methanol", "water"): (
        "nrtl",
        [
            "10.1016/j.fluid.2006.06.005",
            "10.1016/j.fluid.2007.07.049",
            "10.1016/j.fluid.2009.10.002",
            "10.1016/j.jct.2009.11.020",
            "10.1016/j.jct.2019.01.004",
            "10.1016/j.jct.2019.05.005",
            "10.1016/j.tca.2017.12.010",
            "10.1021/acs.jced.5b00849",
            "10.1021/acs.jced.9b00306",
            "10.1021/je049783k",
            "10.1021/je200341c",
            "10.1021/je300613v",
        ],
    ),
    ("2-propanol", "water"): (
        "uniquac",
        [
            "10.1016/j.fluid.2006.03.021",
            "10.1016/j.fluid.2014.02.006",
            "10.1016/j.fluid.2015.09.052",
            "10.1016/j.fluid.2015.11.034",
            "10.1016/j.fluid.2017.09.010",
            "10.1016/j.jct.2006.04.006",
            "10.1016/j.jct.2016.10.001",
            "10.1016/j.jct.2017.02.005",
            "10.1016/j.jct.2018.04.017",
            "10.1016/j.tca.2017.12.010",
            "10.1021/acs.jced.7b00523",
            "10.1021/acs.jced.7b00755",
            "10.1021/acs.jced.8b00228",
            "10.1021/acs.jced.8b00895",
            "10.1021/acs.jced.8b01116",
            "10.1021/je0501336",
            "10.1021/je7003808",
        ],
    ),
    ("ethyl acetate", "ethanol"): (
        "nrtl",
        [
            "10.1016/j.fluid.2005.07.010",
            "10.1016/j.fluid.2009.10.002",
            "10.1016/j.fluid.2009.11.013",
            "10.1016/j.fluid.2012.05.016",
            "10.1016/j.fluid.2017.09.016",
            "10.1021/je300886k",
            "10.1021/je700322p",
            "10.1021/je800175s",
        ],
    ),
    ("ethanol", "benzene"): (
        "nrtl",
        [
            "10.1016/j.fluid.2015.09.030",
        ],
    ),
    ("n-hexane", "ethanol"): (
        "nrtl",
        [
            "10.1016/j.fluid.2018.07.013",
        ],
    ),
    ("n-heptane", "toluene"): (
        "pr",
        [
            "10.1016/j.fluid.2014.12.025",
            "10.1021/acs.jced.7b00145",
            "10.1021/je0602115",
        ],
    ),
    ("methane", "carbon dioxide"): (
        "pr",
        [
            "10.1016/j.fluid.2013.11.009",
            "10.1016/j.jct.2019.03.027",
        ],
    ),
}
#: Tables that can't be right, with the reason. They're left out of the summary.
EXCLUDED = {
    "10.1016/j.fluid.2012.12.006": "101 kPa at 313 K, where pure acetone has 57 kPa",
    "10.1021/acs.jced.7b00145": "pressures above those of both pure components",
    "10.1016/j.fluid.2013.11.009": "labels methane as the main component of impure CO2",
}
LIQUID_LIQUID = [
    "10.1016/j.fluid.2004.12.004",
    "10.1016/j.fluid.2007.07.011",
    "10.1016/j.fluid.2007.12.003",
    "10.1016/j.fluid.2012.07.032",
    "10.1016/j.fluid.2014.07.011",
    "10.1016/j.fluid.2017.12.023",
    "10.1016/j.fluid.2018.10.021",
    "10.1016/j.fluid.2019.04.020",
    "10.1016/j.jct.2008.07.001",
    "10.1016/j.jct.2011.11.020",
    "10.1016/j.jct.2012.04.017",
    "10.1016/j.jct.2014.07.021",
    "10.1016/j.jct.2015.10.003",
    "10.1016/j.jct.2015.11.002",
    "10.1016/j.jct.2016.04.013",
    "10.1016/j.jct.2016.06.010",
    "10.1016/j.jct.2017.03.019",
    "10.1016/j.jct.2018.03.024",
    "10.1016/j.jct.2019.03.001",
    "10.1021/acs.jced.6b00941",
    "10.1021/acs.jced.7b00302",
    "10.1021/acs.jced.9b00305",
    "10.1021/je400501z",
    "10.1021/je5007218",
    "10.1021/je700411p",
]
REFRIGERANT = [
    "10.1016/j.fluid.2005.01.001",
    "10.1016/j.fluid.2006.02.016",
    "10.1016/j.fluid.2006.04.014",
    "10.1016/j.fluid.2006.09.017",
    "10.1016/j.fluid.2006.10.023",
    "10.1016/j.fluid.2008.04.002",
    "10.1016/j.fluid.2008.07.003",
    "10.1016/j.fluid.2013.09.056",
    "10.1016/j.fluid.2016.01.028",
    "10.1016/j.fluid.2016.10.011",
    "10.1016/j.fluid.2019.06.020",
    "10.1016/j.jct.2006.03.004",
    "10.1016/j.jct.2010.11.001",
    "10.1016/j.jct.2013.01.006",
    "10.1016/j.jct.2013.09.035",
    "10.1016/j.jct.2013.10.031",
    "10.1016/j.jct.2014.05.017",
    "10.1016/j.jct.2016.05.013",
    "10.1016/j.jct.2017.01.019",
    "10.1016/j.jct.2019.04.020",
    "10.1021/acs.jced.5b00385",
    "10.1021/acs.jced.5b00675",
    "10.1021/acs.jced.5b00747",
    "10.1021/acs.jced.8b00229",
    "10.1021/je0497496",
    "10.1021/je049817o",
    "10.1021/je060028b",
    "10.1021/je060330k",
    "10.1021/je2000952",
    "10.1021/je400919u",
    "10.1021/je700041v",
    "10.1021/je800505y",
    "10.1021/je801009z",
    "10.1021/je900306v",
    "10.1021/je900440t",
    "10.1021/je9009915",
]


class Point(NamedTuple):
    """One measured bubble point. ``y1`` is NaN if the paper has none."""

    doi: str
    t: float
    p: float
    x1: float
    y1: float


def fetch(url: str) -> bytes:
    """Download a file. The archive refuses the default name of Python's client."""
    request = urllib.request.Request(url, headers={"User-Agent": "thermoml-reader/1.0"})
    with urllib.request.urlopen(request, timeout=90) as reply:
        return bytes(reply.read())


def load(doi: str, cache: Path) -> ThermoMLData:
    path = cache / (doi.replace("/", "_") + ".xml")
    if not path.exists():
        cache.mkdir(parents=True, exist_ok=True)
        path.write_bytes(fetch(ARCHIVE + doi + ".xml"))
        time.sleep(0.25)
    return read_thermoml(path)


def tables(doi: str, names: tuple[str, ...], cache: Path) -> list[tuple[Dataset, dict[int, int]]]:
    """The paper's tables of exactly these components, with the position of each one."""
    data = load(doi, cache)
    wanted = [get(name).cas for name in names]
    found = []
    for dataset in data.datasets:
        cas = [
            data.compound(n).cas or CAS.get(data.compound(n).inchikey or "")
            for n in dataset.components
        ]
        if sorted(map(str, cas)) == sorted(map(str, wanted)):
            found.append(
                (
                    dataset,
                    {n: wanted.index(c) for n, c in zip(dataset.components, cas, strict=True)},
                )
            )
    return found


def cells(dataset: Dataset, order: dict[int, int]) -> list[dict[str, float]]:
    """Rows as ``{"t", "p", "x1", "y1", "w1", "rho"}`` in SI units, with what each one has."""
    rows = []
    for row in dataset.rows:
        cell: dict[str, float] = {}
        for column, value in zip(dataset.columns, row, strict=True):
            quantity, first = column.quantity, order.get(column.component or -1) == 0
            if quantity in ("Temperature", "Boiling temperature at pressure P"):
                cell["t"] = value
            elif quantity in ("Pressure", "Vapor or sublimation pressure"):
                cell["p"] = 1e3 * value
            elif quantity in ("Mole fraction", "Mass fraction"):
                name = "y1" if column.phase == "Gas" else "x1" if quantity[1] == "o" else "w1"
                cell[name] = value if first else 1.0 - value
            elif quantity == "Mass density":
                cell["rho"] = value
        rows.append(cell)
    return rows


#: CAS numbers by InChIKey, for the files that only have the latter.
CAS = {
    "WSLDOOZREJYCGB-UHFFFAOYSA-N": "107-06-2",  # 1,2-dichloroethane
    "KAKZBPTYRLMSJV-UHFFFAOYSA-N": "106-99-0",  # 1,3-butadiene
    "LRHPLDYGYMQRHN-UHFFFAOYSA-N": "71-36-3",  # 1-butanol
    "VXNZUUAINFGPBY-UHFFFAOYSA-N": "106-98-9",  # 1-butene
    "QPUYECUOLPXSFR-UHFFFAOYSA-N": "90-12-0",  # 1-methylnaphthalene
    "AMQJEAYHLZJPGS-UHFFFAOYSA-N": "71-41-0",  # 1-pentanol
    "BDERNNFJNOPAEC-UHFFFAOYSA-N": "71-23-8",  # 1-propanol
    "HNRMPXKDFBEGFZ-UHFFFAOYSA-N": "75-83-2",  # 2,2-dimethylbutane
    "ZFFMLCVRJBZUDZ-UHFFFAOYSA-N": "79-29-8",  # 2,3-dimethylbutane
    "AFABGHUZZDYHJO-UHFFFAOYSA-N": "107-83-5",  # 2-methylpentane
    "XNLICIUVMPYHGG-UHFFFAOYSA-N": "107-87-9",  # 2-pentanone
    "KFZMGEQAYNKOFK-UHFFFAOYSA-N": "67-63-0",  # 2-propanol
    "PFEOZHBOMNWTJB-UHFFFAOYSA-N": "96-14-0",  # 3-methylpentane
    "CSCPPACGZOOCGX-UHFFFAOYSA-N": "67-64-1",  # acetone
    "WEVYAHXRMPXWCK-UHFFFAOYSA-N": "75-05-8",  # acetonitrile
    "HSFWRNGVRCDJHI-UHFFFAOYSA-N": "74-86-2",  # acetylene
    "QGZKDVFQNNGYKY-UHFFFAOYSA-N": "7664-41-7",  # ammonia
    "XKRFYHLGVUSROY-UHFFFAOYSA-N": "7440-37-1",  # argon
    "UHOVQNZJYSORNB-UHFFFAOYSA-N": "71-43-2",  # benzene
    "CURLTUGMZLYLDI-UHFFFAOYSA-N": "124-38-9",  # carbon dioxide
    "UGFAIRIUMAVXCW-UHFFFAOYSA-N": "630-08-0",  # carbon monoxide
    "JJWKPURADFRFRB-UHFFFAOYSA-N": "463-58-1",  # carbonyl sulfide
    "XDTMQSROBMDMFD-UHFFFAOYSA-N": "110-82-7",  # cyclohexane
    "JHIVVAPYMSGYDF-UHFFFAOYSA-N": "108-94-1",  # cyclohexanone
    "HGCIXCUEYOPUTN-UHFFFAOYSA-N": "110-83-8",  # cyclohexene
    "RTZKZFJDLAIYFH-UHFFFAOYSA-N": "60-29-7",  # diethyl ether
    "CZZYITDELCSZES-UHFFFAOYSA-N": "101-81-5",  # diphenylmethane
    "OTMSDBZUPAUEDD-UHFFFAOYSA-N": "74-84-0",  # ethane
    "LFQSCWFLJHTTHZ-UHFFFAOYSA-N": "64-17-5",  # ethanol
    "XEKOWRVHYACXOJ-UHFFFAOYSA-N": "141-78-6",  # ethyl acetate
    "VGGSQFUCUMXWEO-UHFFFAOYSA-N": "74-85-1",  # ethylene
    "SWQJXJOGLNCZEY-UHFFFAOYSA-N": "7440-59-7",  # helium
    "UFHFLCQGNIYNRP-UHFFFAOYSA-N": "1333-74-0",  # hydrogen
    "RWSOTUBLDIXVET-UHFFFAOYSA-N": "7783-06-4",  # hydrogen sulfide
    "PHTQWCKDNZKARW-UHFFFAOYSA-N": "123-51-3",  # isoamyl alcohol
    "NNPPMTNAJDCUHE-UHFFFAOYSA-N": "75-28-5",  # isobutane
    "NHTMVDHEPJAVLT-UHFFFAOYSA-N": "540-84-1",  # isooctane
    "QWTDNUCVQCZILF-UHFFFAOYSA-N": "78-78-4",  # isopentane
    "DNNSSWSSYDEUBZ-UHFFFAOYSA-N": "7439-90-9",  # krypton
    "RLSSMJSEOOYNOY-UHFFFAOYSA-N": "108-39-4",  # m-cresol
    "IVSZLXZYQVIEFR-UHFFFAOYSA-N": "108-38-3",  # m-xylene
    "VNWKTOKETHGBQD-UHFFFAOYSA-N": "74-82-8",  # methane
    "OKKJLVBELUTLKV-UHFFFAOYSA-N": "67-56-1",  # methanol
    "KXKVLQRXCPHEJC-UHFFFAOYSA-N": "79-20-9",  # methyl acetate
    "IJDNQMDRQITEOD-UHFFFAOYSA-N": "106-97-8",  # n-butane
    "OCKPCBLVNKHBMX-UHFFFAOYSA-N": "104-51-8",  # n-butylbenzene
    "DIOQZVSQGTUSAI-UHFFFAOYSA-N": "124-18-5",  # n-decane
    "IMNFDUFMRHMDMM-UHFFFAOYSA-N": "142-82-5",  # n-heptane
    "VLKZOEOYAKHREP-UHFFFAOYSA-N": "110-54-3",  # n-hexane
    "BKIMMITUMNQMOS-UHFFFAOYSA-N": "111-84-2",  # n-nonane
    "TVMXDCGIABBOFY-UHFFFAOYSA-N": "111-65-9",  # n-octane
    "OFBQJSOFQDEBGM-UHFFFAOYSA-N": "109-66-0",  # n-pentane
    "GKAOGPIIYCISHV-UHFFFAOYSA-N": "7440-01-9",  # neon
    "IJGRMHOSHXDMSA-UHFFFAOYSA-N": "7727-37-9",  # nitrogen
    "GQPLMRYTRLFLPF-UHFFFAOYSA-N": "10024-97-2",  # nitrous oxide
    "MYMOFIZGZYHOMD-UHFFFAOYSA-N": "7782-44-7",  # oxygen
    "ATUOYWHBWRKTHZ-UHFFFAOYSA-N": "74-98-6",  # propane
    "QQONPFPTGQHPMA-UHFFFAOYSA-N": "115-07-1",  # propylene
    "RFCAUADVODFSLZ-UHFFFAOYSA-N": "76-15-3",  # r115
    "PXBRQCKWGAHEHS-UHFFFAOYSA-N": "75-71-8",  # r12
    "AFYPFACVUDMOHA-UHFFFAOYSA-N": "75-72-9",  # r13
    "LVGUZGTVOIAKKC-UHFFFAOYSA-N": "811-97-2",  # r134a
    "VOPWNXZWBYDODV-UHFFFAOYSA-N": "75-45-6",  # r22
    "XPDWGBQVDMORPB-UHFFFAOYSA-N": "75-46-7",  # r23
    "RWRIWBAIICGTTQ-UHFFFAOYSA-N": "75-10-5",  # r32
    "RAHZWNYVWXNFOC-UHFFFAOYSA-N": "7446-09-5",  # sulfur dioxide
    "SFZCNBIFKDRMGX-UHFFFAOYSA-N": "2551-62-4",  # sulfur hexafluoride
    "DKGAVHZHDRPRBM-UHFFFAOYSA-N": "75-65-0",  # tert-butanol
    "CXWXQJXEFPUFDZ-UHFFFAOYSA-N": "119-64-2",  # tetralin
    "YXFVVABEGXRONW-UHFFFAOYSA-N": "108-88-3",  # toluene
    "XLYOFNOQVPJJNP-UHFFFAOYSA-N": "7732-18-5",  # water
    "FHNFHKCVQCLJFQ-UHFFFAOYSA-N": "7440-63-3",  # xenon
}


def bubble_points(doi: str, names: tuple[str, str], cache: Path) -> list[Point]:
    """Bubble points, joined with the vapor composition from a companion table."""
    rows = [
        cell
        for dataset, order in tables(doi, names, cache)
        if set(dataset.phases) == {"Liquid", "Gas"}
        for cell in cells(dataset, order)
        if "x1" in cell
    ]
    vapors = [cell for cell in rows if "y1" in cell]
    points = []
    for cell in rows:
        if not {"t", "p"} <= cell.keys():
            continue
        same = (
            other["y1"]
            for other in vapors
            if abs(other["x1"] - cell["x1"]) < 1e-9
            and (abs(other.get("t", 0.0) - cell["t"]) < 1e-6
                 or abs(other.get("p", 0.0) - cell["p"]) < 1e-3 * cell["p"])
        )  # fmt: skip
        points.append(Point(doi, cell["t"], cell["p"], cell["x1"], next(same, math.nan)))
    return points


def summary(error: np.ndarray) -> str:
    error = error[np.isfinite(error)]
    return f"{100 * np.median(np.abs(error)):.1f}% | {100 * np.sqrt(np.mean(error**2)):.1f}%"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=Path("artifacts/thermoml"))
    cache = parser.parse_args().cache
    print("| Pair | Method | Points | Papers | T, K | Median | RMS | y, RMS |")
    print("| --- | --- | --- | --- | --- | --- | --- | --- |")
    for names, (method, dois) in VAPOR_LIQUID.items():
        package = package_for(names, method)
        used = [d for d in dois if d not in EXCLUDED]
        points = [point for doi in used for point in bubble_points(doi, names, cache)]
        t, p, x1, y1 = (np.array([point[i] for point in points]) for i in range(1, 5))

        def bubble(
            t: jax.Array, x1: jax.Array, package: Any = package
        ) -> tuple[jax.Array, jax.Array]:
            found = package.bubble_pressure(t, jnp.stack([x1, 1.0 - x1]))
            return found.value, found.composition[0]

        pressure, vapor = map(np.asarray, jax.jit(jax.vmap(bubble))(t, x1))
        solved = np.isfinite(pressure)
        gap = (vapor - y1)[np.isfinite(vapor - y1)]
        y_error = f"{np.sqrt(np.mean(gap**2)):.3f}" if gap.size else ""
        print(
            f"| {' / '.join(names)} | {method} | {solved.sum()} of {len(points)} "
            f"| {len({q.doi for q in points})} | {t.min():.0f}-{t.max():.0f} "
            f"| {summary(pressure / p - 1.0)} | {y_error} |"
        )

    names = ("1-butanol", "water")
    molar = [get(name).mw for name in names]
    solubilities = []
    for doi in LIQUID_LIQUID:
        for dataset, order in tables(doi, names, cache):
            if any("mixture" in phase for phase in dataset.phases) and "Gas" not in dataset.phases:
                for cell in cells(dataset, order):
                    if "w1" in cell:
                        n1, n2 = cell["w1"] / molar[0], (1.0 - cell["w1"]) / molar[1]
                        cell["x1"] = n1 / (n1 + n2)
                    if "t" in cell and "x1" in cell:
                        solubilities.append((cell["t"], cell["x1"]))
    t, x1 = np.array(solubilities).T
    aqueous = x1 < 0.15
    print(f"\n1-butanol in both liquids with water, {len(t)} points, {t.min():.0f}-{t.max():.0f} K")
    print("| Method | Aqueous: calculated, measured | Organic: calculated, measured |")
    print("| --- | --- | --- |")
    for method in ("nrtl", "uniquac", "unifac", "dortmund"):
        liquid: Any = package_for(names, method)
        ends = np.array(binodal_curve(liquid.activity, jnp.asarray(t)))
        low, high = ends.min(axis=0)[aqueous], ends.max(axis=0)[~aqueous]
        print(
            f"| {method} | {low.mean():.4f}, {x1[aqueous].mean():.4f} "
            f"| {high.mean():.3f}, {x1[~aqueous].mean():.3f} |"
        )

    fluid, mass = reference_fluid("R134a"), 1e-3 * get("r134a").mw
    boiling, dense = [], []
    for doi in REFRIGERANT:
        for dataset, order in tables(doi, ("r134a",), cache):
            for cell in cells(dataset, order):
                if set(dataset.phases) == {"Liquid", "Gas"} and {"t", "p"} == cell.keys():
                    boiling.append((cell["t"], cell["p"]))
                elif len(dataset.phases) == 1 and {"t", "p", "rho"} <= cell.keys():
                    dense.append((cell["t"], cell["p"], cell["rho"]))
    t, p = np.array(boiling).T
    error = np.asarray(jax.vmap(lambda v: saturation_pressure(fluid, v))(t)) / p - 1.0
    print(f"\nR134a vapor pressure, {len(t)} points, median and RMS: {summary(error)}")
    t, p, rho = np.array(dense).T
    # A small error in pressure decides the phase next to the boiling line.
    boundary = np.asarray(jax.vmap(lambda v: saturation_pressure(fluid, v))(t))
    single = ~(np.abs(p / boundary - 1.0) < 0.03)
    t, p, rho = t[single], p[single], rho[single]
    error = (
        np.asarray(jax.jit(jax.vmap(lambda a, b: state_tp(fluid, a, b).rho))(t, p)) * mass / rho - 1
    )
    inside = int(np.isfinite(error).sum())
    print(f"R134a density, {inside} of {len(t)} points in range, median and RMS: {summary(error)}")


if __name__ == "__main__":
    main()
