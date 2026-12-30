"""Curated parameter database: lookups, orientation, and model construction."""

import math

import jax
import jax.numpy as jnp
import pytest

from fugacio.thermo import data
from fugacio.thermo._binary_params import NRTL_BINARY, NRTL_FITTED, UNIQUAC_BINARY, UNIQUAC_RQ
from fugacio.thermo.activity.models import nrtl
from fugacio.thermo.data import (
    curated_pairs,
    nrtl_from_database,
    pair_warning,
    uniquac_from_database,
)
from fugacio.thermo.lle import binary_binodal
from fugacio.thermo.provenance import database_evidence
from fugacio.thermo.vapor_pressure import vapor_pressures_for


def test_nrtl_lookup_is_orientation_aware() -> None:
    fwd = data.nrtl_params("ethanol", "water")
    rev = data.nrtl_params("water", "ethanol")
    assert fwd is not None and rev is not None
    # b_ij / b_ji swap; alpha is symmetric.
    assert fwd[0] == pytest.approx(rev[1])
    assert fwd[1] == pytest.approx(rev[0])
    assert fwd[2] == pytest.approx(rev[2])


def test_missing_pair_returns_none() -> None:
    assert data.nrtl_params("argon", "helium") is None
    assert not data.has_nrtl(["argon", "helium"])


def test_uniquac_rq_lookup() -> None:
    r, q = data.uniquac_rq(["ethanol", "water"])
    assert float(r[1]) == pytest.approx(0.92, abs=1e-3)
    assert float(q[1]) == pytest.approx(1.4, abs=1e-3)


def test_uniquac_rq_missing_raises() -> None:
    with pytest.raises(KeyError):
        data.uniquac_rq(["ethanol", "unobtanium"])


def test_nrtl_from_database_matches_manual_model() -> None:
    model = data.nrtl_from_database(["ethanol", "water"])
    b_ij, b_ji, alpha = data.nrtl_params("ethanol", "water")
    manual = nrtl(
        a=jnp.zeros((2, 2)),
        b=jnp.array([[0.0, b_ij], [b_ji, 0.0]]),
        alpha=jnp.array([[0.0, alpha], [alpha, 0.0]]),
    )
    x = jnp.array([0.4, 0.6])
    assert float(jnp.max(jnp.abs(model.ln_gamma(x, 350.0) - manual.ln_gamma(x, 350.0)))) < 1e-6


def test_a_missing_pair_is_ideal_only_on_request() -> None:
    for build, names in (
        (nrtl_from_database, ["cumene", "water"]),
        (uniquac_from_database, ["n-hexane", "water"]),
    ):
        with pytest.raises(KeyError, match="strict=False"):
            build(names)
        assert not jnp.any(build(names, strict=False).b)


def test_pr_kij_lookup_is_orientation_insensitive() -> None:
    fwd = data.pr_kij("carbon dioxide", "benzene")
    rev = data.pr_kij("benzene", "carbon dioxide")
    assert fwd is not None
    assert fwd == pytest.approx(rev)
    assert fwd == pytest.approx(0.0774, abs=1e-4)


def test_pr_kij_missing_pair_returns_none() -> None:
    assert data.pr_kij("argon", "helium") is None


def test_kij_from_database_is_symmetric_with_zero_diagonal() -> None:
    comps = ["carbon dioxide", "methane", "benzene"]
    k = data.kij_from_database(comps)
    assert k.shape == (3, 3)
    assert bool(jnp.allclose(k, k.T))
    assert float(jnp.max(jnp.abs(jnp.diag(k)))) == 0.0
    # The curated CO2/benzene coefficient lands in the matrix.
    assert float(k[0, 2]) == pytest.approx(0.0774, abs=1e-4)


def _ln_gamma_infinity(b_12: float, b_21: float, alpha: float) -> tuple[float, float]:
    """Closed-form NRTL ``ln(gamma)`` at infinite dilution and 345 K."""
    tau_12, tau_21 = b_12 / 345.0, b_21 / 345.0
    return (
        tau_21 + tau_12 * math.exp(-alpha * tau_12),
        tau_12 + tau_21 * math.exp(-alpha * tau_21),
    )


def test_every_curated_nrtl_pair_has_plausible_limiting_activities() -> None:
    """The source's triethylamine/water row gave an activity coefficient of 1e13."""
    for pair, row in data.NRTL_BINARY.items():
        assert all(-4.0 < value < 12.0 for value in _ln_gamma_infinity(*row)), pair


def test_unphysical_source_rows_are_left_out() -> None:
    assert not data.has_nrtl(["triethylamine", "water"])
    assert not data.has_nrtl(["cumene", "water"])
    assert not data.has_uniquac(["acetaldehyde", "water"])


def test_interaction_parameters_fit_the_standard_alpha_function() -> None:
    """Rows fitted with another alpha function doubled hydrogen's solubility."""
    assert all(value > 0.0 for pair, value in data.PR_KIJ.items() if "hydrogen" in pair)
    assert data.pr_kij("nitrogen", "n-octane") is None


@pytest.mark.parametrize("method", ["nrtl", "uniquac"])
def test_curated_pairs_match_their_parameters(method: str) -> None:
    pairs = {pair.components: pair for pair in curated_pairs(method=method)}
    if method == "nrtl":
        assert set(pairs) == set(NRTL_BINARY)
    else:
        assert set(pairs) == {pair for pair in UNIQUAC_BINARY if set(pair) <= set(UNIQUAC_RQ)}
    build = nrtl_from_database if method == "nrtl" else uniquac_from_database
    for components in (
        ("tert-butanol", "water"),
        ("ethyl acetate", "water"),
        ("ethanol", "isooctane"),
        ("benzene", "toluene"),
    ):
        gap = pairs[components].gap
        ends = sorted(float(x) for x in binary_binodal(build(list(components)), 298.15))
        assert ends == pytest.approx(gap, abs=1e-4) if gap else all(jnp.isnan(jnp.array(ends)))


def test_doubtful_pairs_carry_a_warning() -> None:
    pairs = {pair.components: pair for pair in curated_pairs("water")}
    assert all("water" in components for components in pairs)
    assert pairs["tert-butanol", "water"].gap_evidence == "contradicted"
    assert "single liquid" in pair_warning("water", "tert-butanol")
    assert "0.85" in pair_warning("ethyl acetate", "water")
    assert "azeotrope" in pair_warning("acetone", "water")
    assert pair_warning("ethanol", "water") == ""
    evidence = database_evidence(("water", "tert-butanol", "ethanol"), "nrtl")
    assert pair_warning("water", "tert-butanol") in evidence.assumptions
    assert not any(
        "NRTL for" in text for text in database_evidence(("ethanol", "water"), "nrtl").assumptions
    )


def test_doubtful_uniquac_pairs_carry_a_warning() -> None:
    assert "single liquid" in pair_warning("1-propanol", "water", method="uniquac")
    assert "two were measured" in pair_warning("cyclohexanol", "water", method="uniquac")
    assert "measurements show none" in pair_warning("acetic acid", "water", method="uniquac")
    assert pair_warning("2-butoxyethanol", "water", method="uniquac").count("single liquid") == 0
    evidence = database_evidence(("1-propanol", "water"), "uniquac")
    assert pair_warning("1-propanol", "water", method="uniquac") in evidence.assumptions


#: Boiling points of papers that weren't used in the fit: temperature (K) and mole fraction
#: of the first component, at one pressure (Pa). Then the parameters fitted to the other
#: papers, and ChemSep's.
HELD_OUT = {
    # 10.1016/j.fluid.2006.01.023
    ("cyclohexane", "ethanol"): (
        101_325.0,
        "347.42 0.98, 338.37 0.798, 338.08 0.558, 338.25 0.44, 338.55 0.278, 339.06 0.212, "
        "340.08 0.171, 341.46 0.118, 342.31 0.094, 344.26 0.067, 345.48 0.051, 348.47 0.028, "
        "348.56 0.022, 350.5 0.01",
        (659.8712, 472.7468, 0.4595),
        (701.387, 383.3395, 0.4376),
        1.5,
    ),
    # 10.1021/je300847v
    ("ethanol", "isooctane"): (
        101_300.0,
        "346.48 0.1406, 346.48 0.1456, 346.35 0.1698, 345.65 0.1914, 345.65 0.2058, "
        "345.65 0.2203, 345.05 0.2398, 345 0.2451, 345 0.2659, 344.95 0.2922, 344.94 0.293, "
        "344.79 0.2962, 344.57 0.6299, 344.57 0.6337, 344.62 0.7999, 344.62 0.8078, "
        "344.6 0.8161, 346.75 0.9377, 346.8 0.9412, 347.42 0.9494, 347.55 0.9544, "
        "347.65 0.9575",
        (502.8593, 556.9467, 0.4263),
        (549.0343, 755.167, 0.4738),
        1.7,
    ),
}


@pytest.mark.parametrize("pair", list(HELD_OUT))
def test_refitted_pairs_predict_papers_that_were_held_out(pair: tuple[str, str]) -> None:
    p, points, partial, published, limit = HELD_OUT[pair]
    t, x = jnp.array([[float(v) for v in point.split()] for point in points.split(", ")]).T
    curve = vapor_pressures_for(list(pair))

    def error(row: tuple[float, float, float]) -> float:
        """Root-mean-square relative error of the bubble pressure (%)."""
        b_ij, b_ji, alpha = row
        model = nrtl(
            jnp.zeros((2, 2)),
            jnp.array([[0.0, b_ij], [b_ji, 0.0]]),
            jnp.array([[0.0, alpha], [alpha, 0.0]]),
        )

        def pressure(t: jax.Array, x: jax.Array) -> jax.Array:
            z = jnp.array([x, 1.0 - x])
            return z @ jnp.exp(model.ln_gamma(z, t) + curve.ln_pressure(t))

        ratio = jax.vmap(pressure)(t, x) / p
        return 100.0 * float(jnp.sqrt(jnp.mean((ratio - 1.0) ** 2)))

    assert error(partial) < limit
    assert error(partial) < error(published)
    shipped = data.nrtl_params(*pair)
    assert shipped is not None
    assert error(shipped) < limit
    # The published parameters split a liquid that was measured to be a single one.
    model = nrtl_from_database(list(pair))
    for temperature in (288.15, 298.15, 313.15):
        assert all(math.isnan(float(end)) for end in binary_binodal(model, temperature))
    source = database_evidence(pair, "nrtl").pairs[0].source
    assert source.startswith("Fitted by Fugacio")
    assert "held out" in source


#: The liquids at 1 atm between which each paper's vapor changes from richer to poorer in the
#: first component, over all papers of the fit. Two fits miss such a range by 0.001.
MEASURED_AZEOTROPES = {
    ("1-butanol", "n-butyl acetate"): (0.699, 0.802),
    ("1-propanol", "acetonitrile"): (0.202, 0.276),
    ("2-butanol", "dimethyl carbonate"): (0.231, 0.259),
    ("2-propanol", "dimethyl carbonate"): (0.638, 0.685),
    ("2-propanol", "isooctane"): (0.608, 0.684),
    ("2-propanol", "water"): (0.572, 0.818),
    ("dimethyl carbonate", "methanol"): (0.098, 0.228),
}


@pytest.mark.parametrize("pair", list(MEASURED_AZEOTROPES))
def test_new_pairs_have_the_measured_azeotropes(pair: tuple[str, str]) -> None:
    low, high = MEASURED_AZEOTROPES[pair]
    found = {p.components: p for p in curated_pairs(pair[0])}[pair]
    assert len(found.azeotropes) == 1
    assert low - 0.002 <= found.azeotropes[0] <= high + 0.002
    assert found.azeotrope_evidence == "confirmed"
    source = database_evidence(pair, "nrtl").pairs[0].source
    assert source.startswith("Fitted by Fugacio") and "10." in source


def test_new_pairs_dont_split_a_liquid_that_mixes() -> None:
    pairs = {pair.components: pair for pair in curated_pairs()}
    new = [pair for pair, source in NRTL_FITTED.items() if "Fits without a paper" in source]
    assert len(new) == 21
    assert not any(pairs[pair].gap for pair in new)
    # The vapor over 2% to 6% cyclohexane was measured to be the same as the liquid within the
    # error, so the archive doesn't settle whether there's an azeotrope.
    assert [pair for pair in new if pair_warning(*pair)] == [("cyclohexane", "tetrahydrofuran")]


@pytest.mark.parametrize("method", ["nrtl", "pr", "unifac"])
def test_evidence_says_that_vapor_dimers_are_missing(method):
    def notes(*names):
        return " ".join(database_evidence(names, method).assumptions)

    assert "molecules of acetic acid bond" in notes("acetic acid", "water")
    assert "in the vapor" not in notes("ethanol", "water")
