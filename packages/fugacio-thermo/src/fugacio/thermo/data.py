"""Curated parameter lookups: UNIQUAC ``r``/``q`` and binary NRTL / UNIQUAC.

This is the convenience layer over the generated tables in
`fugacio.thermo._binary_params`. It turns component *names* into ready, fully
populated `NRTL` /
`UNIQUAC` model objects, handling the
pair-ordering bookkeeping (the tables are keyed by alphabetically sorted name
pairs) and assembling the ``n x n`` interaction matrices.

Pairs absent from the curated set default to athermal interaction (``b = 0``,
which gives ``gamma = 1`` for NRTL and leaves only the combinatorial part of UNIQUAC)
unless ``strict=True`` is requested, in which case a
missing pair raises. For systems with no curated parameters at all, fall back to
predictive UNIFAC (`fugacio.thermo.groupcontrib.unifac_activity`) or fit
parameters from data with `fugacio.thermo.regression`.
"""

from __future__ import annotations

from typing import NamedTuple

import jax.numpy as jnp
from jax import Array

from fugacio.thermo._binary_params import NRTL_BINARY, UNIQUAC_BINARY, UNIQUAC_RQ
from fugacio.thermo._eos_params import PR_KIJ
from fugacio.thermo._pair_screen import SCREEN, SINGLE_LIQUID, TWO_LIQUIDS
from fugacio.thermo.activity.models import NRTL, UNIQUAC
from fugacio.thermo.components import canonical_name


def nrtl_params(name_i: str, name_j: str) -> tuple[float, float, float] | None:
    """Oriented binary NRTL params ``(b_ij, b_ji, alpha_ij)`` or ``None`` if absent.

    ``tau_ij = b_ij / T``. Lookup is order-insensitive; the result is oriented so
    that ``b_ij`` is the coefficient acting on the ``i -> j`` direction.

    Args:
        name_i: First component name.
        name_j: Second component name.

    Returns:
        ``(b_ij, b_ji, alpha_ij)``, with ``b`` in K, or ``None``.
    """
    name_i, name_j = canonical_name(name_i), canonical_name(name_j)
    if (name_i, name_j) in NRTL_BINARY:
        return NRTL_BINARY[(name_i, name_j)]
    if (name_j, name_i) in NRTL_BINARY:
        b_ji, b_ij, alpha = NRTL_BINARY[(name_j, name_i)]
        return b_ij, b_ji, alpha
    return None


class CuratedPair(NamedTuple):
    """What the curated parameters of a pair predict, and whether that was measured.

    The evidence is ``"confirmed"``, ``"missing"`` (measured, but not predicted),
    ``"contradicted"`` (predicted, but measurements show otherwise), or ``"untested"``.
    That of a gap can also be ``"wrong ends"``: the liquids do split, but at least one
    composition is off by more than 0.1, or by a factor of 3 for the dilute end.

    Attributes:
        components: Names, in alphabetical order.
        azeotropes: Mole fractions of the first component at the azeotropes at 1 atm.
        gap: Mole fractions of the first component in two liquids at 298.15 K, or ``None``.
        azeotrope_evidence: Verdict on the azeotropes.
        gap_evidence: Verdict on the gap.
        warning: What's known or suspected to be wrong, or an empty string.
    """

    components: tuple[str, str]
    azeotropes: tuple[float, ...]
    gap: tuple[float, float] | None
    azeotrope_evidence: str
    gap_evidence: str
    warning: str


def _curated_pair(pair: tuple[str, str], method: str) -> CuratedPair:
    azeotropes, gap, azeotrope_evidence, gap_evidence = SCREEN[method][pair]
    first, second = pair
    notes = []
    if gap_evidence == "contradicted":
        low, high, t_low, t_high, papers = SINGLE_LIQUID[pair]
        span = f"{t_low:g} K" if t_low == t_high else f"{t_low:g} to {t_high:g} K"
        count = f"{len(papers)} papers" if len(papers) > 1 else "one paper"
        notes.append(
            f"it splits the liquid at 298 K, but {count} measured a single liquid with {low:g} "
            f"to {high:g} mole fraction {first} at {span}"
        )
    elif gap_evidence == "wrong ends" and gap is not None:
        low, high, *_ = TWO_LIQUIDS[pair]
        notes.append(
            f"its two liquids at 298 K hold {gap[0]:.2g} and {gap[1]:.2g} mole fraction {first}, "
            f"but the measured ones hold {low:.2g} and {high:.2g}"
        )
    elif gap_evidence == "missing":
        low, high, *_ = TWO_LIQUIDS[pair]
        notes.append(
            f"it gives one liquid at 298 K, but two were measured, with {low:.2g} and {high:.2g} "
            f"mole fraction {first}"
        )
    elif gap is not None and gap_evidence == "untested":
        notes.append(
            "it splits the liquid at 298 K, and no measurement in the ThermoML Archive tests that"
        )
    if azeotrope_evidence == "missing":
        notes.append("it has no azeotrope, but one was measured")
    elif azeotrope_evidence == "contradicted":
        notes.append("it has an azeotrope, but measurements show none")
    edge = [x for x in azeotropes if min(x, 1.0 - x) < 0.05]
    if edge and azeotrope_evidence == "untested":
        notes.append(
            f"it has an azeotrope at {edge[0]:g} mole fraction {first}, close to a pure "
            "component, and the ThermoML Archive has no measurement of it"
        )
    warning = f"{method.upper()} for {first}/{second}: {'; '.join(notes)}." if notes else ""
    return CuratedPair(pair, azeotropes, gap, azeotrope_evidence, gap_evidence, warning)


def curated_pairs(component: str | None = None, *, method: str = "nrtl") -> list[CuratedPair]:
    """List the pairs with curated NRTL or UNIQUAC parameters, with their known faults.

    The parameters were fitted to vapor-liquid data. Where two liquids form, and for
    azeotropes close to a pure component, they can be qualitatively wrong.
    ``scripts/screen_pairs.py`` makes this comparison with the NIST ThermoML Archive.

    Args:
        component: Name of a component that the pairs must contain. ``None`` lists all.
        method: ``"nrtl"`` or ``"uniquac"``.

    Returns:
        The pairs, in alphabetical order.

    Raises:
        KeyError: If the component isn't in the database, or there's no such method.
    """
    name = None if component is None else canonical_name(component)
    return [_curated_pair(pair, method) for pair in SCREEN[method] if name is None or name in pair]


def pair_warning(name_i: str, name_j: str, *, method: str = "nrtl") -> str:
    """What's known to be wrong with a pair's curated NRTL or UNIQUAC parameters.

    Args:
        name_i: First component name.
        name_j: Second component name.
        method: ``"nrtl"`` or ``"uniquac"``.

    Returns:
        A sentence, or an empty string if there's nothing to say about the pair.
    """
    first, second = sorted((canonical_name(name_i), canonical_name(name_j)))
    known = (first, second) in SCREEN[method]
    return _curated_pair((first, second), method).warning if known else ""


def uniquac_params(name_i: str, name_j: str) -> tuple[float, float] | None:
    """Oriented binary UNIQUAC params ``(b_ij, b_ji)`` or ``None`` if absent.

    ``tau_ij = exp(b_ij / T)``; lookup is order-insensitive (see `nrtl_params`).

    Args:
        name_i: First component name.
        name_j: Second component name.

    Returns:
        ``(b_ij, b_ji)`` in K, or ``None``.
    """
    name_i, name_j = canonical_name(name_i), canonical_name(name_j)
    if (name_i, name_j) in UNIQUAC_BINARY:
        return UNIQUAC_BINARY[(name_i, name_j)]
    if (name_j, name_i) in UNIQUAC_BINARY:
        b_ji, b_ij = UNIQUAC_BINARY[(name_j, name_i)]
        return b_ij, b_ji
    return None


def pr_kij(name_i: str, name_j: str) -> float | None:
    """Curated Peng-Robinson binary interaction coefficient ``k_ij`` or ``None``.

    Order-insensitive (``k_ij`` is symmetric for the standard one-fluid rule).

    Args:
        name_i: First component name.
        name_j: Second component name.

    Returns:
        ``k_ij``, or ``None``.
    """
    name_i, name_j = canonical_name(name_i), canonical_name(name_j)
    if (name_i, name_j) in PR_KIJ:
        return PR_KIJ[(name_i, name_j)]
    if (name_j, name_i) in PR_KIJ:
        return PR_KIJ[(name_j, name_i)]
    return None


def kij_from_database(components: list[str]) -> Array:
    """Assemble the symmetric Peng-Robinson ``k_ij`` matrix from curated pairs.

    Pairs without a curated value default to ``0`` (ideal van der Waals mixing).
    The result is an ``(n, n)`` array suitable for `fugacio.thermo.cubic_package`
    (or ``package_for(..., kij=...)`` in `fugacio.sim`).

    Args:
        components: Component names.

    Returns:
        The symmetric matrix, shape ``(n, n)``.
    """
    n = len(components)
    k = [[0.0] * n for _ in range(n)]
    for i in range(n):
        for j in range(i + 1, n):
            value = pr_kij(components[i], components[j])
            if value is not None:
                k[i][j] = k[j][i] = value
    return jnp.asarray(k)


def uniquac_rq(components: list[str]) -> tuple[Array, Array]:
    """Return the UNIQUAC ``(r, q)`` arrays for named components.

    Args:
        components: Component names.

    Returns:
        ``(r, q)``, each of shape ``(n,)``.

    Raises:
        KeyError: if any component lacks curated ``r``/``q`` data.
    """
    components = [canonical_name(c) for c in components]
    missing = [c for c in components if c not in UNIQUAC_RQ]
    if missing:
        raise KeyError(f"no UNIQUAC r/q for: {missing}")
    r = jnp.asarray([UNIQUAC_RQ[c][0] for c in components])
    q = jnp.asarray([UNIQUAC_RQ[c][1] for c in components])
    return r, q


_IDEAL_PAIRS = "fit them, use UNIFAC, or pass strict=False to assume that they don't interact"


def nrtl_from_database(
    components: list[str], *, strict: bool = True, alpha_default: float = 0.3
) -> NRTL:
    """Build an `NRTL` model for ``components`` from curated binaries.

    Args:
        components: Component names (any length ``>= 2``).
        strict: Whether to raise for a pair without curated parameters. ``False`` takes
            such a pair as ideal (``b = 0``), which can be far off.
        alpha_default: Non-randomness used for pairs without curated parameters.

    Returns:
        A fully populated `NRTL` whose ``b`` and ``alpha`` matrices are the
        curated coefficients (``a = e = 0``).

    Raises:
        KeyError: If a pair has no curated parameters and ``strict`` is true.
    """
    n = len(components)
    b = [[0.0] * n for _ in range(n)]
    alpha = [[0.0] * n for _ in range(n)]
    missing: list[tuple[str, str]] = []
    for i in range(n):
        for j in range(i + 1, n):
            params = nrtl_params(components[i], components[j])
            if params is None:
                missing.append((components[i], components[j]))
                alpha[i][j] = alpha[j][i] = alpha_default
                continue
            b_ij, b_ji, a_ij = params
            b[i][j] = b_ij
            b[j][i] = b_ji
            alpha[i][j] = alpha[j][i] = a_ij
    if strict and missing:
        raise KeyError(f"no curated NRTL parameters for pairs: {missing}; {_IDEAL_PAIRS}")
    return NRTL(
        a=jnp.zeros((n, n)),
        b=jnp.asarray(b),
        alpha=jnp.asarray(alpha),
        e=jnp.zeros((n, n)),
    )


def uniquac_from_database(components: list[str], *, strict: bool = True) -> UNIQUAC:
    """Build a `UNIQUAC` model for ``components`` from curated data.

    Uses curated ``r``/``q`` and binary ``b`` coefficients.

    Args:
        components: Component names.
        strict: Whether to raise for a pair without curated parameters. ``False`` takes
            such a pair as having no interaction (``b = 0``), which can be far off.

    Returns:
        The model.

    Raises:
        KeyError: if any component lacks ``r``/``q`` (always), or any pair lacks
            interaction parameters (when ``strict`` is true).
    """
    r, q = uniquac_rq(components)
    n = len(components)
    b = [[0.0] * n for _ in range(n)]
    missing: list[tuple[str, str]] = []
    for i in range(n):
        for j in range(i + 1, n):
            params = uniquac_params(components[i], components[j])
            if params is None:
                missing.append((components[i], components[j]))
                continue
            b_ij, b_ji = params
            b[i][j] = b_ij
            b[j][i] = b_ji
    if strict and missing:
        raise KeyError(f"no curated UNIQUAC parameters for pairs: {missing}; {_IDEAL_PAIRS}")
    return UNIQUAC(r=r, q=q, a=jnp.zeros((n, n)), b=jnp.asarray(b))


def has_nrtl(components: list[str]) -> bool:
    """Whether every binary pair in ``components`` has curated NRTL parameters.

    Args:
        components: Component names.

    Returns:
        Whether they do.
    """
    return all(
        nrtl_params(components[i], components[j]) is not None
        for i in range(len(components))
        for j in range(i + 1, len(components))
    )


def has_uniquac(components: list[str]) -> bool:
    """Whether ``components`` have curated UNIQUAC ``r``/``q`` and all pair params.

    Args:
        components: Component names.

    Returns:
        Whether they do.
    """
    if any(canonical_name(c) not in UNIQUAC_RQ for c in components):
        return False
    return all(
        uniquac_params(components[i], components[j]) is not None
        for i in range(len(components))
        for j in range(i + 1, len(components))
    )
