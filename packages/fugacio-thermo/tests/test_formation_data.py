"""Formation properties against independent tables, and against the elements' entropies.

A component's enthalpy and Gibbs energy of formation fix its entropy, because the entropies
of the elements are known: ``S = (H - G) / T + sum(n * S_element)``. An error in either one
therefore shows up as an entropy that no table has.
"""

import re

import pytest

from fugacio.thermo import get
from fugacio.thermo.constants import T_REF

#: Entropy per atom of each element in its reference state (J/mol/K), from CODATA.
ELEMENTS = {"H": 65.34, "O": 102.576, "N": 95.8045, "C": 5.74, "S": 32.054, "Cl": 111.5405}

#: Enthalpy of formation (kJ/mol) and entropy (J/mol/K) of the ideal gas at 298.15 K. The
#: enthalpies are from the Active Thermochemical Tables 1.112, or from the CRC Handbook of
#: Chemistry and Physics for a species marked with ``*``. The entropies are from the CRC
#: Handbook, or from the NIST Chemistry WebBook (``+``) or Yaws' handbook (``-``). All come
#: from the tables that the open ``chemicals`` package bundles.
PUBLISHED = {
    "hydrogen": (0.0, 130.7),
    "carbon monoxide": (-110.53, 197.7),
    "carbon dioxide": (-393.47, 213.8),
    "water": (-241.82, 188.8),
    "ammonia": (-45.56, 192.8),
    "hydrogen sulfide": (-20.60, 205.8),  # *
    "sulfur dioxide": (-296.80, 248.2),  # *
    "nitric oxide": (91.09, 210.8),
    "nitrous oxide": (82.57, 220.0),
    "hydrogen chloride": (-92.17, 186.9),
    "methane": (-74.53, 186.3),
    "ethane": (-83.78, 229.2),
    "propane": (-104.39, 270.3),
    "n-hexane": (-166.94, 388.8),  # +
    "cyclohexane": (-122.08, 298.2),  # +
    "ethylene": (52.56, 219.3),
    "propylene": (20.37, 266.7),  # -
    "isobutylene": (-17.60, 293.6),  # +
    "acetylene": (228.32, 200.9),
    "benzene": (83.18, 269.2),
    "ethylbenzene": (29.90, 360.6),  # * +
    "styrene": (147.90, 345.1),  # * +
    "methanol": (-200.70, 239.9),
    "ethanol": (-234.57, 281.6),
    "2-propanol": (-272.80, 309.2),
    "dimethyl ether": (-184.02, 266.4),
    "ethylene oxide": (-52.68, 242.5),
    "formaldehyde": (-109.16, 218.8),
    "acetaldehyde": (-165.37, 263.8),
    "acetone": (-216.07, 295.3),
    "formic acid": (-378.70, 248.7),  # * +
    "acetic acid": (-432.20, 283.5),  # *
    "methyl acetate": (-413.30, 324.4),  # *
    "ethyl acetate": (-443.60, 362.8),  # * +
}


@pytest.mark.parametrize("name", PUBLISHED)
def test_formation_properties_match_published_enthalpies_and_entropies(name: str) -> None:
    component = get(name)
    assert component.hform_ig is not None and component.gform_ig is not None
    atoms = re.findall(r"([A-Z][a-z]?)(\d*)", component.formula)
    elements = sum(ELEMENTS[element] * int(count or 1) for element, count in atoms)
    entropy = (component.hform_ig - component.gform_ig) / T_REF + elements
    enthalpy, published_entropy = PUBLISHED[name]
    # The tables themselves differ by about as much for cyclohexane and acetone.
    assert component.hform_ig / 1e3 == pytest.approx(enthalpy, abs=1.1)
    assert entropy == pytest.approx(published_entropy, abs=1.1)
