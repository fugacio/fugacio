"""Joback group-contribution estimation of pure-component constants.

When a compound is missing from the curated database, the Joback method estimates
its critical constants, boiling point, formation properties, and
ideal-gas heat-capacity polynomial from a simple count of functional groups::

    Tb = 198.2 + sum_k N_k * tb_k
    Tc = Tb / (0.584 + 0.965 * S - S**2),     S = sum_k N_k * tc_k
    Pc = (0.113 + 0.0032 * sum(atoms.values()) - sum_k N_k * pc_k)**-2   [bar]
    Vc = 17.5 + sum_k N_k * vc_k                              [cm^3/mol]
    Cp(T) = (A - 37.93) + (B + 0.210) T + (C - 3.91e-4) T**2 + (D + 2.06e-7) T**3

with ``A = sum_k N_k * a_k`` etc. The acentric factor follows from ``Tb``, ``Tc``, and
``Pc`` by the Lee-Kesler vapor-pressure equation, and the formula and molar mass
from the atoms of each group. The bundled `GROUPS` table is the public
Joback contribution set (subset covering hydrocarbons, alcohols, ethers, and
ketones). The result is returned as a `fugacio.thermo.components.Component`
so estimated species drop straight into the rest of the engine.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from fugacio.thermo.components import Component, CpIdeal
from fugacio.thermo.constants import ATM, R

#: Where the denominator of the critical temperature, ``0.584 + 0.965 S - S**2``, stops
#: rising. Beyond it, Tc/Tb would grow with the size of a molecule instead of falling to 1.
_LARGEST_TC_SUM = 0.965 / 2.0


@dataclass(frozen=True)
class JobackGroup:
    """A single Joback functional-group contribution row."""

    tc: float
    pc: float
    vc: float
    tb: float
    hform: float  # kJ/mol
    gform: float  # kJ/mol
    cpa: float
    cpb: float
    cpc: float
    cpd: float
    atoms: dict[str, int]


# Raw Joback contributions in field order:
# (tc, pc, vc, tb, hform[kJ/mol], gform[kJ/mol], cpa, cpb, cpc, cpd).
_RAW: dict[str, tuple[float, ...]] = {
    "-CH3": (0.0141, -0.0012, 65, 23.58, -76.45, -43.96, 19.5, -0.00808, 0.000153, -9.67e-08),
    "-CH2-": (0.0189, 0.0, 56, 22.88, -20.64, 8.42, -0.909, 0.095, -5.44e-05, 1.19e-08),
    ">CH-": (0.0164, 0.002, 41, 21.74, 29.89, 58.36, -23.0, 0.204, -0.000265, 1.2e-07),
    ">C<": (0.0067, 0.0043, 27, 18.25, 82.23, 116.02, -66.2, 0.427, -0.000641, 3.01e-07),
    "=CH2": (0.0113, -0.0028, 56, 18.18, -9.63, 3.77, 23.6, -0.0381, 0.000172, -1.03e-07),
    "=CH-": (0.0129, -0.0006, 46, 24.96, 37.97, 48.53, -8.0, 0.105, -9.63e-05, 3.56e-08),
    "ring-CH2-": (0.01, 0.0025, 48, 27.15, -26.8, -3.68, -6.03, 0.0854, -8e-06, -1.8e-08),
    "ring>CH-": (0.0122, 0.0004, 38, 21.78, 8.67, 40.99, -20.5, 0.162, -0.00016, 6.24e-08),
    "ringACH": (0.0082, 0.0011, 41, 26.73, 2.09, 11.3, -2.14, 0.0574, -1.64e-06, -1.59e-08),
    "ringAC": (0.0143, 0.0008, 32, 31.01, 46.43, 54.05, -8.25, 0.101, -0.000142, 6.78e-08),
    "-OH": (0.0741, 0.0112, 28, 92.88, -208.04, -189.2, 25.7, -0.0691, 0.000177, -9.88e-08),
    "-O-": (0.0168, 0.0015, 18, 22.42, -132.22, -105.0, 25.5, -0.0632, 0.000111, -5.48e-08),
    ">C=O": (0.038, 0.0031, 62, 76.75, -133.22, -120.5, 6.45, 0.067, -3.57e-05, 2.86e-09),
    "-COOH": (0.0791, 0.0077, 89, 169.09, -426.72, -387.87, 24.1, 0.0427, 8.04e-05, -6.87e-08),
}

_ATOMS: dict[str, dict[str, int]] = {
    "-CH3": {"C": 1, "H": 3},
    "-CH2-": {"C": 1, "H": 2},
    ">CH-": {"C": 1, "H": 1},
    ">C<": {"C": 1},
    "=CH2": {"C": 1, "H": 2},
    "=CH-": {"C": 1, "H": 1},
    "ring-CH2-": {"C": 1, "H": 2},
    "ring>CH-": {"C": 1, "H": 1},
    "ringACH": {"C": 1, "H": 1},
    "ringAC": {"C": 1},
    "-OH": {"O": 1, "H": 1},
    "-O-": {"O": 1},
    ">C=O": {"C": 1, "O": 1},
    "-COOH": {"C": 1, "O": 2, "H": 1},
}

#: Joback group contributions, keyed by a short group label.
GROUPS: dict[str, JobackGroup] = {
    name: JobackGroup(*row, _ATOMS[name])  # type: ignore[arg-type,call-arg]
    for name, row in _RAW.items()
}

#: Atomic masses (g/mol) in the order of a molecular formula.
_ATOMIC_MASS = {"C": 12.011, "H": 1.008, "O": 15.999}


def lee_kesler_omega(tb: float, tc: float, pc: float) -> float:
    """Acentric factor from the normal boiling point (K) and critical point (K, Pa).

    Solves the Lee-Kesler vapor-pressure equation for the acentric factor that
    gives 1 atm at ``tb`` (Poling et al., 5th ed., eq. 2-3.4).

    Args:
        tb: Normal boiling point (K).
        tc: Critical temperature (K).
        pc: Critical pressure (Pa).

    Returns:
        Acentric factor.
    """
    theta = tb / tc
    f0 = 5.92714 - 6.09648 / theta - 1.28862 * math.log(theta) + 0.169347 * theta**6
    f1 = 15.2518 - 15.6875 / theta - 13.4721 * math.log(theta) + 0.43577 * theta**6
    return (-math.log(pc / ATM) - f0) / f1


def joback_estimate(groups: dict[str, int], *, name: str = "estimated") -> Component:
    """Estimate pure-component constants from Joback groups and return a Component.

    Args:
        groups: Mapping of group label (see `GROUPS`) to occurrence count.
        name: Name to assign to the resulting component.

    Returns:
        A `Component` with its formula and molar mass, and estimated ``tc`` (K),
        ``pc`` (Pa), ``omega``, ``vc`` (m^3/mol), ``tb`` (K), formation properties
        (J/mol), and an ideal-gas ``cp_ig`` correlation.

    Raises:
        KeyError: if any group label isn't in `GROUPS`.
        ValueError: if there are no groups, a count isn't positive, or the molecule is too
            large for the method (about 25 carbon atoms).
    """
    unknown = [g for g in groups if g not in GROUPS]
    if unknown:
        raise KeyError(f"unknown Joback groups: {unknown}; choose from {sorted(GROUPS)}")
    if not groups or any(count < 1 for count in groups.values()):
        raise ValueError("give at least one group, and a positive count for each")
    atoms = {
        element: sum(count * GROUPS[g].atoms.get(element, 0) for g, count in groups.items())
        for element in _ATOMIC_MASS
    }

    def total(attr: str) -> float:
        return sum(count * getattr(GROUPS[g], attr) for g, count in groups.items())

    tb = 198.2 + total("tb")
    s_tc = total("tc")
    if s_tc > _LARGEST_TC_SUM:
        raise ValueError(
            "the molecule is too large for Joback's method, whose critical temperature stops "
            "making sense at about 25 carbon atoms; use measured constants"
        )
    tc = tb / (0.584 + 0.965 * s_tc - s_tc**2)
    pc = 1.0e5 * (0.113 + 0.0032 * sum(atoms.values()) - total("pc")) ** -2
    vc_cm3 = 17.5 + total("vc")
    hform = (68.29 + total("hform")) * 1.0e3
    gform = (53.88 + total("gform")) * 1.0e3

    # Joback's Cp(T) is a cubic in J/mol/K; store it in CpIdeal's /R basis using
    # the cubic ``e`` coefficient (so the database's d/T**2 term stays zero).
    cp = CpIdeal(
        a=(total("cpa") - 37.93) / R,
        b=(total("cpb") + 0.210) / R,
        c=(total("cpc") - 3.91e-4) / R,
        d=0.0,
        e=(total("cpd") + 2.06e-7) / R,
    )

    estimated = Component(
        name=name,
        formula="".join(f"{e}{n if n > 1 else ''}" for e, n in atoms.items() if n),
        cas=None,
        mw=sum(_ATOMIC_MASS[e] * n for e, n in atoms.items()),
        tc=tc,
        pc=pc,
        omega=lee_kesler_omega(tb, tc, pc),
        tb=tb,
        vc=vc_cm3 * 1.0e-6,
        zc=None,
        antoine=None,
        cp_ig=cp,
        hform_ig=hform,
        gform_ig=gform,
    )
    return estimated
