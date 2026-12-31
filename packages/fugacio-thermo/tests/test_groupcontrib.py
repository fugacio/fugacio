"""Group-contribution methods: UNIFAC activity and Joback property estimation."""

import jax.numpy as jnp
import pytest

from fugacio.thermo.components import get
from fugacio.thermo.groupcontrib import joback, modified_unifac_activity, unifac, unifac_activity


def test_unifac_pure_limit_is_unity() -> None:
    ln_gamma = unifac.unifac_activity(["ethanol", "water"], jnp.array([1.0 - 1e-9, 1e-9]), 298.15)
    assert float(jnp.exp(ln_gamma[0])) == pytest.approx(1.0, abs=1e-5)


def test_unifac_ethanol_water_is_positive_deviation() -> None:
    # Ethanol/water shows strong positive deviations (gamma > 1) over the range.
    gamma = jnp.exp(unifac.unifac_activity(["ethanol", "water"], jnp.array([0.2, 0.8]), 298.15))
    assert float(gamma[0]) > 1.5
    assert float(gamma[1]) > 1.0


def test_unifac_infinite_dilution_exceeds_midrange() -> None:
    def gamma0(x0: float, x1: float) -> float:
        ln_g = unifac.unifac_activity(["ethanol", "water"], jnp.array([x0, x1]), 298.15)
        return float(jnp.exp(ln_g[0]))

    g_dilute = gamma0(1e-6, 1.0 - 1e-6)
    g_mid = gamma0(0.5, 0.5)
    assert g_dilute > g_mid > 1.0


def test_unifac_hexane_benzene_mild_nonideality() -> None:
    gamma = jnp.exp(unifac.unifac_activity(["n-hexane", "benzene"], jnp.array([0.5, 0.5]), 298.15))
    assert 1.0 < float(gamma[0]) < 1.5
    assert 1.0 < float(gamma[1]) < 1.5


def test_unifac_unknown_component_raises() -> None:
    with pytest.raises(KeyError):
        unifac.unifac_activity(["ethanol", "argon"], jnp.array([0.5, 0.5]), 298.15)


def test_joback_acetone() -> None:
    c = joback.joback_estimate({"-CH3": 2, ">C=O": 1}, name="acetone")
    assert c.tc == pytest.approx(508.1, rel=0.03)
    assert c.pc == pytest.approx(47.0e5, rel=0.05)
    assert c.vc is not None and c.vc * 1e6 == pytest.approx(209.0, rel=0.05)
    cp = c.cp_ig
    assert cp is not None
    from fugacio.thermo.constants import R

    cp298 = R * (cp.a + cp.b * 298.15 + cp.c * 298.15**2 + cp.e * 298.15**3)
    assert cp298 == pytest.approx(75.0, rel=0.05)


def test_joback_ethanol_critical_volume() -> None:
    c = joback.joback_estimate({"-CH3": 1, "-CH2-": 1, "-OH": 1}, name="ethanol")
    assert c.vc is not None and c.vc * 1e6 == pytest.approx(167.0, rel=0.05)
    assert c.tc == pytest.approx(514.0, rel=0.05)


def test_joback_unknown_group_raises() -> None:
    with pytest.raises(KeyError):
        joback.joback_estimate({"-CH3": 1, "-NOPE-": 1})


@pytest.mark.parametrize(
    ("name", "groups"),
    [
        ("n-hexane", {"-CH3": 2, "-CH2-": 4}),
        ("acetone", {"-CH3": 2, ">C=O": 1}),
        ("toluene", {"-CH3": 1, "ringACH": 5, "ringAC": 1}),
        ("cyclohexane", {"ring-CH2-": 6}),
    ],
)
def test_joback_record_is_complete(name: str, groups: dict[str, int]) -> None:
    # The acentric factor used to be 0 and the molar mass had to be passed.
    estimated, known = joback.joback_estimate(groups), get(name)
    assert estimated.mw == pytest.approx(known.mw, abs=0.01)
    assert estimated.formula == known.formula
    assert estimated.omega == pytest.approx(known.omega, abs=0.05)


def test_lee_kesler_acentric_factor() -> None:
    c = get("n-hexane")
    assert c.tb is not None
    assert joback.lee_kesler_omega(c.tb, c.tc, c.pc) == pytest.approx(c.omega, abs=0.01)


def test_groups_without_interaction_parameters_raise() -> None:
    """A missing interaction used to count as zero, so this pair looked nearly ideal."""
    for predict in (unifac_activity, modified_unifac_activity):
        with pytest.raises(KeyError, match="interaction parameters"):
            predict(["vinyl chloride", "water"], jnp.array([0.5, 0.5]), 300.0)
        predict(["vinyl chloride", "methanol"], jnp.array([0.5, 0.5]), 300.0)


def test_group_assignments_cover_the_component_database() -> None:
    x = jnp.array([0.5, 0.5])
    # Reference: 1-octanol in water at 298 K has ln(gamma) of about 12 at infinite dilution.
    dilute = unifac_activity(["1-octanol", "water"], jnp.array([1e-8, 1.0 - 1e-8]), 298.15)
    assert float(dilute[0]) == pytest.approx(9.0, abs=3.5)
    assert float(unifac_activity(["1-octanol", "n-decane"], x, 350.0)[0]) > 0.0


def test_joback_refuses_a_molecule_beyond_its_reach() -> None:
    assert joback.joback_estimate({"-CH3": 2, "-CH2-": 18}).tc < 900.0
    with pytest.raises(ValueError, match="too large"):
        joback.joback_estimate({"-CH3": 2, "-CH2-": 30})
