"""Explicit utility prices and screening equipment economics for process cases."""

from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp

from fugacio.sim.cases.expressions import evaluate_expression, expression_dimension
from fugacio.sim.cases.quantities import (
    AREA,
    DIMENSIONLESS,
    ENERGY_PRICE,
    LENGTH,
    MONEY,
    POWER,
    PRESSURE,
    TIME,
    VOLUME,
    YEAR_SECONDS,
    CaseValidationError,
    choice,
    dimension_name,
    expected_unit,
    integer,
    object_fields,
)
from fugacio.sim.cases.registry import UnitDefinition
from fugacio.sim.cases.schema import Parameter, identifier, resolve_value, sequence, value_spec

_SIZE_DIMENSIONS = {
    "heat_exchanger": AREA,
    "pump": POWER,
    "compressor": POWER,
    "vessel": VOLUME,
    "tray": AREA,
    "fired_heater": POWER,
}


def _no_cost_reference(value: Any, document: dict[str, Any]) -> bool:
    if not isinstance(value, dict):
        return True
    if "metric" in value:
        return _no_cost_reference(document["metrics"][value["metric"]]["expression"], document)
    if value.get("plant") in (
        "annual_cost",
        "annual_utility_cost",
        "annualized_capital",
        "installed_capital",
    ):
        return False
    return all(_no_cost_reference(v, document) for v in value.get("args", []))


def parse_economics(
    document: dict[str, Any], parameters: dict[str, Parameter]
) -> dict[str, Any] | None:
    """Compile declared utility prices, operating duration, and annualization inputs.

    Args:
        document: The case as plain data.
        parameters: Declared parameters, by name.

    Returns:
        The compiled declaration, or ``None`` if there isn't one.
    """
    if "economics" not in document:
        return None
    d = object_fields(
        document["economics"],
        "economics",
        allowed={
            "operating_time",
            "heating_price",
            "cooling_price",
            "electricity_price",
            "fixed_capital",
            "interest_rate",
            "years",
            "equipment",
        },
        required={"operating_time", "heating_price", "cooling_price", "electricity_price"},
    )
    dimensions = {
        "operating_time": TIME,
        "heating_price": ENERGY_PRICE,
        "cooling_price": ENERGY_PRICE,
        "electricity_price": ENERGY_PRICE,
        "fixed_capital": MONEY,
        "interest_rate": DIMENSIONLESS,
        "years": DIMENSIONLESS,
    }
    result = {
        k: value_spec(v, dimensions[k], parameters, "economics." + k)
        for k, v in d.items()
        if k != "equipment"
    }
    result.setdefault("fixed_capital", 0.0)
    result.setdefault("interest_rate", 0.1)
    result.setdefault("years", 10.0)
    result["equipment"] = d.get("equipment", [])
    return result


def validate_economic_values(compiled: dict[str, Any] | None, parameters: dict[str, float]) -> None:
    """Reject negative utility prices, invalid annualization, and impossible operating time.

    Args:
        compiled: The compiled declaration.
        parameters: Parameter values in SI units, by name.
    """
    if compiled is None:
        return
    values = {
        k: parameters[v] if isinstance(v, str) else float(v)
        for k, v in compiled.items()
        if k != "equipment"
    }
    hours = values["operating_time"] / 3600
    if not 0 < values["operating_time"] <= YEAR_SECONDS:
        raise CaseValidationError(
            "economics.operating_time",
            f"must be above 0 and at most one year (8766 h), not {hours:g} h",
        )
    if values["years"] <= 0:
        raise CaseValidationError("economics.years", f"must be above 0, not {values['years']:g}")
    from fugacio.sim.economics import PERCENT_RATE

    if values["interest_rate"] > 1:
        raise CaseValidationError(
            "economics.interest_rate", PERCENT_RATE.format(values["interest_rate"])
        )
    for k, value in values.items():
        if value < 0:
            raise CaseValidationError("economics." + k, "can't be negative")


def validate_economics(
    document: dict[str, Any], units: tuple[UnitDefinition, ...], parameters: dict[str, Parameter]
) -> None:
    """Validate the explicit economics declaration and dimensioned equipment sizes.

    Args:
        document: The case as plain data.
        units: The case's compiled units.
        parameters: Declared parameters, by name.
    """
    from fugacio.sim.economics import _TURTON

    compiled = parse_economics(document, parameters)
    if compiled is None:
        return
    validate_economic_values(compiled, {k: p.value for k, p in parameters.items()})
    names = set()
    for i, raw in enumerate(sequence(compiled["equipment"], "economics.equipment", maximum=1000)):
        path = f"economics.equipment[{i}]"
        d = object_fields(
            raw,
            path,
            allowed={
                "name",
                "kind",
                "size",
                "quantity",
                "pressure",
                "diameter",
                "material",
                "cepci",
            },
            required={"name", "kind", "size", "cepci"},
        )
        name = identifier(d["name"], path + ".name")
        if name in names:
            raise CaseValidationError(path, "equipment names must be unique")
        names.add(name)
        kind = choice(d["kind"], _SIZE_DIMENSIONS, path + ".kind", "kind of equipment")
        if "diameter" in d and kind != "vessel":
            raise CaseValidationError(path + ".diameter", "only a vessel takes a diameter")
        for key, dimension in (
            ("size", _SIZE_DIMENSIONS[kind]),
            ("pressure", PRESSURE),
            ("diameter", LENGTH),
        ):
            if key not in d:
                continue
            found = expression_dimension(d[key], document, units, parameters, f"{path}.{key}")
            if found != dimension:
                raise CaseValidationError(
                    f"{path}.{key}", f"{expected_unit(dimension)}, not {dimension_name(found)}"
                )
            if not _no_cost_reference(d[key], document):
                raise CaseValidationError(f"{path}.{key}", "sizing can't depend on computed costs")
        integer(d.get("quantity", 1), path + ".quantity", 1, 1000)
        materials = _TURTON[kind].materials
        choice(d.get("material", "CS"), materials, path + ".material", f"material of a {kind}")
        cepci = value_spec(d["cepci"], DIMENSIONLESS, parameters, path + ".cepci")
        if (parameters[cepci].value if isinstance(cepci, str) else cepci) <= 0:
            raise CaseValidationError(path + ".cepci", "CEPCI must be positive")


_UTILITIES = ("heating", "cooling", "electricity")


@jax.jit
def _annual_costs(use: dict[str, Any], options: dict[str, Any], capital: Any) -> dict[str, Any]:
    """Price the utilities and spread the capital over the life of the plant, in USD/s."""
    operating = options["operating_time"] / YEAR_SECONDS
    utility = sum(use[k] * options[k + "_price"] for k in _UTILITIES) * operating
    rate, years = options["interest_rate"], options["years"]
    # Stable zero-interest limit; avoid differentiating an unused 0/0 branch.
    safe_rate = jnp.where(jnp.abs(rate) < 1e-7, 1e-7, rate)
    growth = jnp.expm1(years * jnp.log1p(safe_rate))
    crf = jnp.where(
        jnp.abs(rate) < 1e-7,
        1 / years + rate * (years + 1) / (2 * years),
        safe_rate * (1 + growth) / growth,
    )
    annual_capital = capital * crf / YEAR_SECONDS
    return {
        "installed_capital": capital,
        "annual_utility_cost": utility,
        "annualized_capital": annual_capital,
        "annual_cost": utility + annual_capital,
    }


def evaluate_economics(
    evaluation: Any,
    document: dict[str, Any],
    package: Any,
    parameters: dict[str, Parameter],
) -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
    """Calculate utility and annualized screening capital costs from retained unit results.

    SI cost rates are USD/s; display with ``USD/yr``. Recovered shaft work is
    reported separately and receives no automatic electricity-sale credit.
    An item outside the range of its correlation fails the economics check. Its
    ``quantity`` counts identical items, and trays also get the factor for small sets.

    Args:
        evaluation: A solved case.
        document: The case as plain data.
        package: Property package.
        parameters: Declared parameters, by name.

    Returns:
        ``(costs, equipment)``: totals in USD or USD/s, and one record per item.
    """
    from fugacio.sim.economics import bare_module_cost, tray_quantity_factor

    compiled = parse_economics(document, parameters)
    if compiled is None:
        return {}, {}
    options = {
        k: resolve_value(v, evaluation.parameters) for k, v in compiled.items() if k != "equipment"
    }
    capital = options["fixed_capital"]
    items = {}
    valid = jnp.asarray(True)
    for raw in compiled["equipment"]:
        kind = raw["kind"]
        size = evaluate_expression(raw["size"], evaluation, document, package)
        basis = size / 1000.0 if _SIZE_DIMENSIONS[kind] == POWER else size
        pressure = (
            evaluate_expression(raw["pressure"], evaluation, document, package)
            if "pressure" in raw
            else jnp.asarray(101325.0)
        )
        cepci = resolve_value(
            value_spec(raw["cepci"], DIMENSIONLESS, parameters, "cepci"), evaluation.parameters
        )
        cost = bare_module_cost(
            kind,
            basis,
            pressure_barg=(pressure - 101325.0) / 1e5,
            material=raw.get("material", "CS"),
            diameter=evaluate_expression(raw["diameter"], evaluation, document, package)
            if "diameter" in raw
            else None,
            cepci=cepci,
        )
        quantity = raw.get("quantity", 1)
        count = quantity * (tray_quantity_factor(quantity) if kind == "tray" else 1.0)
        installed = count * cost.bare_module
        accepted = jnp.isfinite(installed) & cost.in_range & (pressure > 0) & (cepci > 0)
        valid = valid & accepted
        capital = capital + installed
        items[raw["name"]] = {
            "kind": kind,
            "size_si": size,
            "quantity": quantity,
            "purchased_usd": count * cost.purchased,
            "installed_usd": installed,
            "in_range": accepted,
            "cepci": cepci,
        }
    costs = _annual_costs({k: evaluation.plant[k] for k in _UTILITIES}, options, capital)
    return {**costs, "cost_valid": valid & jnp.isfinite(costs["annual_cost"])}, items
