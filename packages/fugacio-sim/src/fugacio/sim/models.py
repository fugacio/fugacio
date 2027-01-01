"""Model bridge: turn component *names* + a method choice into a property package.

A flowsheet works in component *names*. `package_for` resolves those names to the
curated constants (reusing the cached lookup in `fugacio.sim.properties`), assembles the
activity model from the curated binary database (NRTL / UNIQUAC), predictive group
contribution (UNIFAC / modified UNIFAC), or the assumption of an ideal solution, or the
PC-SAFT and reference-fluid parameters, and returns a ready, differentiable
`fugacio.thermo.PropertyPackage` (equilibrium *and* energy) with explicit parameter
provenance. Its result is what every unit operation, the rigorous column, the phase
diagrams, and the equation-oriented engine accept through their ``model`` argument, so a
flowsheet switches from Peng-Robinson to NRTL by changing one method name, and stays
end-to-end differentiable, including with respect to the thermodynamic parameters.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, replace
from itertools import combinations
from typing import TYPE_CHECKING, Any

import jax
import jax.numpy as jnp
from jax import Array

from fugacio.sim.properties import _resolve, default_package, resolve_package
from fugacio.thermo import (
    PR,
    RK,
    SRK,
    VDW,
    CubicEOS,
    PropertyPackage,
    gamma_phi_package,
    get,
    helmholtz_package,
    henry_gases,
    henry_references,
    modified_unifac_activity,
    nrtl_from_database,
    reference_fluid,
    saft_package,
    saft_parameters_for,
    unifac_activity,
    uniquac_from_database,
    vapor_pressures_for,
)
from fugacio.thermo.henry import HENRY_WATER, SolventActivity

if TYPE_CHECKING:
    from fugacio.thermo.provenance import PackageEvidence

ArrayLike = Array | float

#: Cubic equations of state by the method name that selects them.
CUBICS: dict[str, CubicEOS] = {"pr": PR, "srk": SRK, "rk": RK, "vdw": VDW}

#: Method names accepted by `package_for`.
METHODS: tuple[str, ...] = (
    "pr",
    "srk",
    "rk",
    "vdw",
    "ideal",
    "henry",
    "nrtl",
    "uniquac",
    "unifac",
    "dortmund",
    "pcsaft",
    "iapws",
    "reference",
)


@dataclass(frozen=True)
class IdealSolution:
    """An `ActivityModel` in which every activity coefficient is 1 (Raoult's law)."""

    def ln_gamma(self, x: Array, t: ArrayLike) -> Array:
        """Log activity coefficients, all zero."""
        return jnp.zeros_like(jnp.asarray(x, dtype=float))


jax.tree_util.register_dataclass(IdealSolution, data_fields=[], meta_fields=[])


@dataclass(frozen=True)
class UnifacModel:
    """An `ActivityModel` adapter over predictive UNIFAC.

    Wraps `fugacio.thermo.unifac_activity` (classic, Hansen VLE parameters)
    or `fugacio.thermo.modified_unifac_activity` (Dortmund, T-dependent) so
    that group-contribution predictions present the same ``ln_gamma(x, T)`` API as
    the fitted activity models. Carries no fitted leaves: it is a pure predictor
    keyed by the (static) component names.
    """

    components: tuple[str, ...]
    dortmund: bool

    def ln_gamma(self, x: Array, t: ArrayLike) -> Array:
        """Log activity coefficients predicted by (modified) UNIFAC."""
        names = list(self.components)
        if self.dortmund:
            return modified_unifac_activity(names, x, t)
        return unifac_activity(names, x, t)


jax.tree_util.register_dataclass(
    UnifacModel, data_fields=[], meta_fields=["components", "dortmund"]
)


_ACTIVITY_METHODS = ("ideal", "henry", "nrtl", "uniquac", "unifac", "dortmund")
#: Methods that use the reference equation of one pure fluid.
REFERENCE_METHODS = ("iapws", "reference")
#: Options that are on unless you say otherwise if a gas dissolves in the liquid.
_GAS_CORRECTIONS = {"vapor": "eos", "phi_saturation": True, "poynting": True}
_GAMMA_PHI_OPTIONS = frozenset({"eos", "henry", "kij", "vapor", "poynting", "phi_saturation"})


def _vapor_pressure_sources(names: tuple[str, ...], gases: tuple[str, ...]) -> str:
    names = tuple(name for name in names if name not in gases)
    sources = vapor_pressures_for(names).sources
    return "; ".join(f"{name}, {source}" for name, source in zip(names, sources, strict=True))


def _dissolved_gases(components: tuple[str, ...], method: str, henry: Any) -> tuple[str, ...]:
    """Database names of the gases to treat by Henry's law, in the order of ``components``.

    Without a choice, ``"henry"`` takes every gas that has a constant.

    Raises:
        KeyError: If a gas has no constant.
        ValueError: If a gas isn't a component, or water isn't.
    """
    if henry is None:
        henry = [name for name in components if name in HENRY_WATER] if method == "henry" else ()
        if method == "henry" and not henry:
            raise ValueError(
                f"no Henry's constant for any of {', '.join(components)}; "
                f"available: {', '.join(henry_gases())}"
            )
    chosen = [henry] if isinstance(henry, str) else list(henry)
    positions = henry_references(components, chosen).gases if chosen else ()
    return tuple(components[i] for i in positions)


def _with_gases(
    evidence: PackageEvidence, names: tuple[str, ...], gases: tuple[str, ...]
) -> PackageEvidence:
    """The evidence of a liquid of solvents, extended to the gases dissolved in it."""
    from fugacio.thermo.provenance import PairEvidence

    known = {frozenset(pair.components): pair for pair in evidence.pairs}
    pairs = []
    for a, b in combinations(names, 2):
        pair = known.get(frozenset((a, b)))
        gas = a if a in gases else b
        if pair is None and "water" in (a, b):
            low, high = HENRY_WATER[gas][-2:]
            source = f"IAPWS G7-04 Henry's constant, {low:g} to {high:g} K"
            pair = PairEvidence((a, b), "curated", source)
        elif pair is None:
            pair = PairEvidence((a, b), "assumed_zero", "Henry's law without interactions")
        pairs.append(pair)
    notes = [
        f"Dissolved by Henry's law: {', '.join(gases)}. No interactions between the gases, and "
        "no reactions in the liquid."
    ]
    others = [name for name in names if name not in gases and name != "water"]
    if others:
        notes.append(f"Henry's constants are those in water, also beside {', '.join(others)}.")
    return replace(
        evidence,
        components=names,
        pairs=tuple(pairs),
        assumptions=(*evidence.assumptions, *notes),
    )


def _build(names: tuple[str, ...], key: str, options: dict[str, Any]) -> PropertyPackage:
    """The package for ``names`` by method ``key``, consuming its ``options``.

    Raises:
        TypeError: For an option the method doesn't accept.
        ValueError: For an unknown method or a multi-component reference fluid.
    """
    options = dict(options)

    def take(allowed: frozenset[str]) -> dict[str, Any]:
        unknown = sorted(set(options) - allowed)
        if unknown:
            raise TypeError(f"method {key!r} doesn't accept option(s) {unknown}")
        return options

    comps = list(names)
    tc, pc, omega, _, cp = _resolve(names)
    if key in CUBICS:
        opts = take(frozenset({"kij", "use_database_kij"}))
        return default_package(comps, eos=CUBICS[key], **opts)
    if key in _ACTIVITY_METHODS:
        extra = {"alpha_default"} if key == "nrtl" else set()
        opts = take(_GAMMA_PHI_OPTIONS | frozenset(extra))
        gases = opts.pop("henry", ())
        alpha = opts.pop("alpha_default", 0.3)
        solvents = [name for name in names if name not in gases]
        activity: Any
        if key in ("ideal", "henry") or len(solvents) == 1:
            activity = IdealSolution()
        elif key == "nrtl":
            activity = nrtl_from_database(solvents, strict=False, alpha_default=alpha)
        elif key == "uniquac":
            activity = uniquac_from_database(solvents, strict=False)
        else:
            activity = UnifacModel(components=tuple(solvents), dortmund=key == "dortmund")
        references = henry_references(names, gases) if gases else vapor_pressures_for(names)
        if gases:
            activity = SolventActivity(activity, tuple(names.index(name) for name in solvents))
        return replace(
            gamma_phi_package(activity, tc, pc, omega, cp, vapor_pressure=references, **opts),
            component_names=names,
        )
    if key == "pcsaft":
        opts = take(frozenset({"kij", "use_database_kij"}))
        params = saft_parameters_for(
            comps, kij=opts.get("kij"), use_database_kij=opts.get("use_database_kij", True)
        )
        return replace(saft_package(params, tc, pc, omega, cp), component_names=names)
    if key in REFERENCE_METHODS:
        take(frozenset())
        if len(comps) != 1:
            raise ValueError("the reference-fluid package describes exactly one pure component")
        if key == "iapws" and names != ("water",):
            raise ValueError(f"'iapws' is the equation for water; use 'reference' for {comps[0]}")
        return replace(helmholtz_package(reference_fluid(comps[0])), component_names=names)
    raise ValueError(f"unknown thermodynamic method {key!r}; choose one of {METHODS}")


def _require_parameters(evidence: PackageEvidence) -> None:
    """Raise a ``KeyError`` that names whatever ``evidence`` has no parameters for."""
    method = evidence.method
    pairs = [pair.components for pair in evidence.pairs if pair.kind == "missing"]
    gases = [name for name in evidence.components if name in HENRY_WATER]
    hint = ""
    if gases and "water" in evidence.components:
        hint = f"; for gases dissolved in water, choose 'henry' or pass henry={gases}"
    if method in ("nrtl", "uniquac") and pairs:
        raise KeyError(
            f"no curated {method.upper()} parameters for pairs: {pairs}; choose 'unifac' or "
            "'dortmund' to predict them, pass parameter_policy='allow_ideal' to neglect them, "
            f"or build a gamma_phi_package from your own{hint}"
        )
    advice = "choose another method, or build a gamma_phi_package from your own parameters"
    if evidence.missing_components:
        names = ", ".join(evidence.missing_components)
        raise KeyError(f"{method!r} has no group assignment for {names}; {advice}{hint}")
    if pairs:
        raise KeyError(
            f"{method!r} has no interaction parameters between some groups of these pairs: "
            f"{pairs}; {advice}"
        )


def _evidence(
    names: tuple[str, ...], key: str, gases: tuple[str, ...], options: dict[str, Any], allow: bool
) -> PackageEvidence:
    """Where the parameters of a method come from, for canonical component names."""
    from fugacio.thermo.provenance import database_evidence

    evidence = database_evidence(
        tuple(name for name in names if name not in gases),
        "ideal" if key == "henry" else key,
        allow_ideal=allow,
        use_database_kij=options.get("use_database_kij"),
        explicit_kij=options.get("kij") is not None,
    )
    if key in ("ideal", "henry"):
        evidence = replace(
            evidence,
            method=key,
            pairs=tuple(
                replace(p, kind="assumed_zero", source="Ideal solution") for p in evidence.pairs
            ),
            assumptions=("Ideal solution: every activity coefficient is 1.",),
        )
    if gases:
        evidence = _with_gases(evidence, names, gases)
    if key in _ACTIVITY_METHODS:
        evidence = replace(
            evidence,
            assumptions=(
                *evidence.assumptions,
                f"Vapor model: {options.get('vapor', 'ideal')}; "
                f"vapor pressures: {_vapor_pressure_sources(evidence.components, gases)}.",
                f"Poynting correction: {bool(options.get('poynting', False))}; "
                f"saturation fugacity correction: {bool(options.get('phi_saturation', False))}.",
            ),
        )
    return evidence


def package_evidence(components: Sequence[str], method: str = "pr") -> PackageEvidence:
    """Where a method's parameters for a mixture come from, and which ones are missing.

    `package_for` raises an error if a parameter is missing. This describes the same package
    without building it.

    Args:
        components: Component names.
        method: One of `METHODS`, with its default options.

    Returns:
        The evidence. A pair without parameters has the kind ``"missing"``, and
        ``missing_components`` has the components without group assignments.

    Raises:
        ValueError: For an unknown method, or ``"henry"`` without water or a gas.
        KeyError: For an unknown component.
    """
    names, key = tuple(get(c).name for c in components), method.lower()
    if key not in METHODS:
        raise ValueError(f"unknown thermodynamic method {method!r}; choose one of {METHODS}")
    options: dict[str, Any] = {}
    gases = _dissolved_gases(names, key, None) if key in _ACTIVITY_METHODS else ()
    if gases:
        options = {**_GAS_CORRECTIONS, "henry": gases}
    return _evidence(names, key, gases, options, allow=False)


def package_for(
    components: Sequence[str],
    method: str = "pr",
    *,
    parameter_policy: str = "strict",
    measured_fit: Any = None,
    **options: Any,
) -> PropertyPackage:
    """Build the property package for named ``components`` by ``method``.

    This is the constructor a flowsheet author reaches for; every unit
    operation, the rigorous column, the two-sided heat exchanger, the phase
    diagrams, and the equation-oriented engine take its result through their
    ``model`` argument.

    Args:
        components: Component names (from the curated database), or one name.
        method: One of `METHODS`:

            * ``"pr"`` / ``"srk"`` / ``"rk"`` / ``"vdw"``: phi-phi cubic package.
              Peng-Robinson and SRK take ``kij`` from the database, which has
              Peng-Robinson values for 161 pairs. The other two take it as zero. Pass
              ``kij`` for your own values, or ``use_database_kij`` to choose;
            * ``"ideal"``: Raoult's law, an ideal solution under an ideal gas, with
              measured vapor pressures. Options: as for ``"nrtl"``, without
              ``alpha_default``;
            * ``"henry"``: water with dissolved gases. Every gas with a Henry's constant in
              water (`fugacio.thermo.henry_gases`) follows Henry's law, and the rest of the
              liquid is an ideal solution. Options: as for ``"ideal"``;
            * ``"nrtl"`` / ``"uniquac"``: gamma-phi package with the curated
              binary parameters. Options: ``vapor`` (``"ideal"`` by default),
              ``poynting`` and ``phi_saturation`` (both off by default), ``eos`` and
              ``kij`` for an equation-of-state vapor, and ``alpha_default`` for NRTL.
              ``henry`` names the gases to treat by Henry's law (see `fugacio.thermo.henry`).
              With dissolved gases, ``vapor`` is ``"eos"`` and both corrections are on, unless
              you say otherwise;
            * ``"unifac"`` / ``"dortmund"``: gamma-phi package with predictive
              (modified) UNIFAC (same options, no fitted parameters);
            * ``"pcsaft"``: PC-SAFT package. The database ``kij`` values are used
              unless you pass your own or ``use_database_kij=False``;
            * ``"reference"``: the multiparameter reference equation of one pure fluid. See
              `fugacio.thermo.reference_fluid_names` for the fluids that have one;
            * ``"iapws"``: the same for water, whose equation is IAPWS-95.
        parameter_policy: ``"strict"`` (default) raises for missing NRTL/UNIQUAC
            interactions; ``"allow_ideal"`` explicitly permits zero interactions.
            Cubic zero-kij assumptions remain visible in the package evidence.
        measured_fit: A converged `fugacio.thermo.measured_regression.MeasuredFit`
            for binary NRTL. Its observed bounds travel with the package, and
            checked calculations reject extrapolation unless their acceptance
            policy explicitly permits it.
        **options: Method options as listed above.

    Returns:
        A `fugacio.thermo.PropertyPackage` with explicit provenance.

    Raises:
        ValueError: For an unknown method, an invalid policy, or an unusable fit.
        TypeError: For an option the method doesn't accept.
        KeyError: For missing curated parameters under the strict policy, or groups that
            UNIFAC has no parameters for.
    """
    from fugacio.thermo.measured_regression import MeasuredFit
    from fugacio.thermo.provenance import PackageEvidence, PairEvidence

    if parameter_policy not in ("strict", "allow_ideal"):
        raise ValueError("parameter_policy must be strict or allow_ideal")
    components = (components,) if isinstance(components, str) else components
    names = tuple(get(c).name for c in components)
    if len(set(names)) != len(names) or not names:
        raise ValueError("package needs distinct components")
    key = method.lower()
    if "strict" in options:
        raise TypeError("use parameter_policy='allow_ideal' instead of strict=False")
    allow = parameter_policy == "allow_ideal"
    if measured_fit is not None:
        if key != "nrtl" or not isinstance(measured_fit, MeasuredFit) or len(names) != 2:
            raise ValueError("measured_fit requires a binary NRTL package")
        if not measured_fit.diagnostics.converged:
            raise ValueError("unconverged or unidentifiable measured fit")
        if options:
            raise ValueError("measured fits retain the exact ideal-vapor reference used in fitting")
        activity = measured_fit.model((names[0], names[1]))
        tc, pc, omega, _, cp = _resolve(names)
        fitted = replace(
            gamma_phi_package(
                activity, tc, pc, omega, cp, vapor_pressure=vapor_pressures_for(names)
            ),
            component_names=names,
        )
        xr = measured_fit.composition_range
        if names != measured_fit.components:
            xr = (1 - xr[1], 1 - xr[0])
        evidence = PackageEvidence(
            "nrtl",
            names,
            (PairEvidence((names[0], names[1]), "measured_fit", "NIST ThermoML regression"),),
            (
                "Ideal vapor; measured vapor pressures; no Poynting or saturation-phi correction.",
                "Observed training bounds; independent qualification must be inspected separately.",
            ),
            measured_fit.sources,
            measured_fit.temperature_range,
            measured_fit.pressure_range,
            xr,
        )
        return replace(fitted, evidence=evidence)
    gases: tuple[str, ...] = ()
    if key in _ACTIVITY_METHODS:
        gases = _dissolved_gases(names, key, options.pop("henry", None))
    if gases:
        options = {**_GAS_CORRECTIONS, **options, "henry": gases}
    evidence = _evidence(names, key, gases, options, allow)
    pkg = _build(names, key, options)
    _require_parameters(evidence)
    return replace(pkg, evidence=evidence)  # type: ignore[type-var]


__all__ = [
    "METHODS",
    "IdealSolution",
    "UnifacModel",
    "package_evidence",
    "package_for",
    "resolve_package",
]
