"""Deterministic copilot tools for measured evidence and checked thermodynamics."""

from __future__ import annotations

from typing import Any

import jax.numpy as jnp

from fugacio.copilot.registry import (
    METHOD,
    ToolSpec,
    choice,
    component_list,
    distinct,
    fractions,
    mole_fractions,
    parameters,
    pressure,
    temperature,
)
from fugacio.sim import METHODS, package_for
from fugacio.thermo.acceptance import AcceptancePolicy, flash_pt_checked, require_accepted
from fugacio.thermo.experimental import corpus_manifest, grouped_split, load_corpus
from fugacio.thermo.measured_regression import fit_measured_nrtl, validate_fit
from fugacio.thermo.provenance import PackageEvidence, assess_applicability, database_evidence


def measured_corpus() -> dict[str, Any]:
    """List measured systems and exact source coverage, without claiming model qualification.

    Returns:
        The systems and their sources, as plain data.
    """
    observations = load_corpus()
    pairs = sorted({o.components for o in observations})
    return {
        "evidence": "measured",
        "observations": len(observations),
        "sources": corpus_manifest()["sources"],
        "systems": [
            {
                "components": list(pair),
                "properties": sorted({o.kind for o in observations if o.components == pair}),
                "observations": sum(o.components == pair for o in observations),
            }
            for pair in pairs
        ],
        "note": "Data availability isn't model qualification. Cloud points aren't tie lines.",
    }


def inspect_thermodynamic_evidence(
    components: list[str],
    method: str = "nrtl",
    temperature: float = 298.15,
    pressure: float = 101325.0,
) -> dict[str, Any]:
    """Inspect missing/curated/predictive interactions without fabricating a missing model.

    Args:
        components: Component names.
        method: Name of the property method.
        temperature: Temperature (K).
        pressure: Pressure (Pa).

    Returns:
        The evidence, as plain data.
    """
    evidence = database_evidence(
        tuple(distinct(components)), method, use_database_kij=method == "pcsaft"
    )
    z = jnp.ones(len(components)) / len(components)
    return {
        "parameter_evidence": evidence.to_dict(),
        "applicability": assess_applicability(evidence, temperature, pressure, z).to_dict(),
        "physical_acceptance": "not_checked",
        "empirical_qualification": "not_checked",
    }


def checked_flash(
    components: list[str],
    z: list[float],
    temperature: float,
    pressure: float,
    method: str = "pr",
    parameter_policy: str = "strict",
) -> dict[str, Any]:
    """Return a flash only after numerical, physical, and applicability criteria pass.

    Args:
        components: Component names.
        z: Mole fractions, in the order of ``components``.
        temperature: Temperature (K).
        pressure: Pressure (Pa).
        method: Name of the property method.
        parameter_policy: ``"strict"`` refuses missing parameters, and ``"allow_ideal"``
            assumes zeros.

    Returns:
        The state and its report, as plain data.
    """
    names = distinct(components)
    z_arr = fractions(names, z, "z")
    pkg = package_for(names, method, parameter_policy=parameter_policy)
    result = flash_pt_checked(pkg, temperature, pressure, z_arr, policy=AcceptancePolicy())
    require_accepted(result.report, "flash")
    r = result.value
    return {
        "vapor_fraction": float(r.beta),
        "liquid_composition": r.x.tolist(),
        "vapor_composition": r.y.tolist(),
        "physical_acceptance": result.report.to_dict(),
        "parameter_evidence": getattr(pkg, "evidence", PackageEvidence()).to_dict(),
        "empirical_qualification": "not_checked",
    }


def fit_measured_binary(components: list[str], holdout_source: str) -> dict[str, Any]:
    """Fit measured binary NRTL and validate against an explicitly held-out publication.

    Args:
        components: Component names.
        holdout_source: DOI of the publication to hold out.

    Returns:
        The fit and its validation, as plain data.
    """
    from fugacio.thermo.components import get

    names = {get(c).name for c in components}
    observations = tuple(
        o for o in load_corpus() if set(o.components) == names and o.kind != "cloud_point"
    )
    train, test = grouped_split(observations, by="source", holdout=(holdout_source,))
    fit = fit_measured_nrtl(train)
    return {"fit": fit.to_dict(), "validation": validate_fit(fit, test)}


def evidence_tool_specs() -> list[ToolSpec]:
    """Tools for inspecting sources, checking states, and fitting measured data.

    Returns:
        The tools.
    """
    components = {"components": component_list()}
    return [
        ToolSpec(
            name="measured_corpus",
            description=(
                "List the measured data that come with Fugacio and their sources. Having data "
                "for a system doesn't mean that a model was qualified against it."
            ),
            parameters=parameters({}),
            run=measured_corpus,
        ),
        ToolSpec(
            name="inspect_thermodynamic_evidence",
            description=(
                "See where a method's parameters for a mixture come from, and which pairs have "
                "none, before you choose the method."
            ),
            parameters=parameters(
                components,
                {
                    "method": choice(METHODS, "Property package (default nrtl)"),
                    "temperature": temperature("Temperature, 298.15 by default"),
                    "pressure": pressure("Pressure, 1 atm by default"),
                },
            ),
            run=inspect_thermodynamic_evidence,
        ),
        ToolSpec(
            name="checked_flash",
            description=(
                "Vapor-liquid flash that passes physical acceptance tests, with the option to "
                "treat pairs without parameters as ideal."
            ),
            parameters=parameters(
                components
                | {
                    "z": mole_fractions("Feed"),
                    "temperature": temperature(),
                    "pressure": pressure(),
                },
                {
                    "method": METHOD,
                    "parameter_policy": choice(
                        ["strict", "allow_ideal"],
                        "Whether a pair without parameters is an error (default strict)",
                    ),
                },
            ),
            run=checked_flash,
        ),
        ToolSpec(
            name="fit_measured_binary",
            description=(
                "Fit NRTL to the measured data of a binary, with one publication held out to "
                "validate the fit. measured_corpus lists the systems and sources."
            ),
            parameters=parameters(
                {
                    "components": component_list(2, 2),
                    "holdout_source": {
                        "type": "string",
                        "description": "Source to hold out, as measured_corpus names it",
                    },
                }
            ),
            run=fit_measured_binary,
        ),
    ]
