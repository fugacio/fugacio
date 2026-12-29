"""Copilot tools for equipment costs, utilities, and investment figures."""

from __future__ import annotations

from typing import Any

import jax.numpy as jnp

from fugacio.copilot.registry import (
    JsonDict,
    ToolSpec,
    choice,
    number,
    numbers,
    parameters,
    positive,
)
from fugacio.sim import (
    EquipmentCost,
    annualized_capital,
    bare_module_cost,
    capital_recovery_factor,
    heat_exchanger_area,
    lmtd,
    npv,
    total_annual_cost,
    utility_cost,
)
from fugacio.sim.economics import UTILITIES

#: What each kind's size means and which sizes and pressures its cost covers.
_COVERAGE = {
    "heat_exchanger": "area of 10 to 1000 m^2, up to 140 barg",
    "pump": "shaft power of 1 to 300 kW, up to 100 barg",
    "compressor": "fluid power of 450 to 3000 kW",
    "vessel": "volume of 0.3 to 520 m^3",
    "tray": "area of one tray of 0.07 to 12.3 m^2",
    "fired_heater": "duty of 1000 to 100,000 kW, up to 200 barg",
}
MATERIAL = choice(
    ["CS", "SS", "Ni", "Ti"],
    "Carbon steel (default), stainless steel, nickel alloy, or titanium",
)
_GAUGE_PRESSURE = number("Design pressure (bar gauge, default 0)", minimum=-1)
#: The cost index that every cost in this module refers to.
_COST_BASIS = "2018 US dollars (CEPCI 603.1)"


def priced(
    kind: str, size: Any, pressure_barg: float, material: str, diameter: Any = None
) -> EquipmentCost:
    """Cost one item, refusing one that the correlation doesn't cover.

    Args:
        kind: Kind of equipment.
        size: Size, in the unit of the correlation for ``kind``.
        pressure_barg: Pressure (barg).
        material: Material of construction.
        diameter: Diameter (m), for a vessel.

    Returns:
        The cost and the factors behind it.

    Raises:
        ValueError: If the size, pressure, or material is outside the correlation.
    """
    try:
        item = bare_module_cost(
            kind, size, pressure_barg=pressure_barg, material=material, diameter=diameter
        )
    except KeyError as exc:
        raise ValueError(exc.args[0]) from None
    if not bool(item.in_range):
        raise ValueError(
            f"a {kind} of size {float(size):.4g} at {pressure_barg:.4g} barg is outside the cost "
            f"correlation, which covers an {_COVERAGE[kind]}. Divide larger equipment into "
            "parallel units within the range, and cost each one."
        )
    return item


def _equipment_cost(
    kind: str,
    size: float,
    pressure_barg: float = 0.0,
    material: str = "CS",
) -> JsonDict:
    """Turton purchased and installed (bare-module) cost of one equipment item."""
    item = priced(kind, size, pressure_barg, material)
    return {
        "kind": kind,
        "size": size,
        "material": material,
        "purchased_usd": float(item.purchased),
        "bare_module_usd": float(item.bare_module),
        "cost_basis": _COST_BASIS,
    }


def _heat_exchanger_cost(
    duty: float,
    u: float,
    dt_hot: float,
    dt_cold: float,
    pressure_barg: float = 0.0,
    material: str = "CS",
) -> JsonDict:
    """Size a heat exchanger from its duty and approaches, then cost it (Turton)."""
    area = heat_exchanger_area(duty, u, dt_hot, dt_cold)
    item = priced("heat_exchanger", area, pressure_barg, material)
    return {
        "area_m2": float(area),
        "lmtd_k": float(lmtd(dt_hot, dt_cold)),
        "purchased_usd": float(item.purchased),
        "bare_module_usd": float(item.bare_module),
        "cost_basis": _COST_BASIS,
    }


def _utility_cost(duty: float, utility: str, hours_per_year: float = 8000.0) -> JsonDict:
    """Annual cost of a heating/cooling duty for a named utility."""
    return {
        "utility": utility,
        "duty_w": abs(duty),
        "hours_per_year": hours_per_year,
        "price_usd_per_gj": UTILITIES[utility].price_per_gj,
        "annual_cost_usd": float(utility_cost(duty, utility, hours_per_year=hours_per_year)),
    }


def _annual_cost(
    capex: float,
    opex: float,
    interest_rate: float = 0.1,
    years: float = 10.0,
) -> JsonDict:
    """Annualized capital and total annual cost (TAC) for a capex/opex split."""
    return {
        "annualized_capital_usd_per_year": float(
            annualized_capital(capex, rate=interest_rate, years=years)
        ),
        "operating_cost_usd_per_year": opex,
        "total_annual_cost_usd_per_year": float(
            total_annual_cost(capex, opex, rate=interest_rate, years=years)
        ),
        "capital_recovery_factor": float(capital_recovery_factor(interest_rate, years)),
    }


def _net_present_value(cash_flows: list[float], discount_rate: float = 0.1) -> JsonDict:
    """Net present value of a yearly cash-flow stream (index 0 is now)."""
    return {
        "npv_usd": float(npv(jnp.asarray(cash_flows), rate=discount_rate)),
        "discount_rate": discount_rate,
        "years": len(cash_flows) - 1,
    }


def economics_tool_specs() -> list[ToolSpec]:
    """Tools for equipment costs, utilities, and investment figures.

    Returns:
        The tools.
    """
    rate = "a year, as a fraction (default 0.1, which is 10%)"
    coverage = "; ".join(f"{kind}: {text}" for kind, text in _COVERAGE.items())
    return [
        ToolSpec(
            name="equipment_cost",
            description=(
                "Purchased and installed (bare-module) cost of one equipment item, by "
                "Turton's method. The size and its limits depend on the kind. "
                f"{coverage}."
            ),
            parameters=parameters(
                {
                    "kind": choice(list(_COVERAGE), "Kind of equipment"),
                    "size": positive("Size in the unit that belongs to the kind"),
                },
                {"pressure_barg": _GAUGE_PRESSURE, "material": MATERIAL},
            ),
            run=_equipment_cost,
        ),
        ToolSpec(
            name="heat_exchanger_cost",
            description=(
                "Size a heat exchanger from its duty, overall coefficient, and the "
                "temperature approach at each end (log-mean difference), then cost it by "
                "Turton's method."
            ),
            parameters=parameters(
                {
                    "duty": number("Heat duty (W); the sign is ignored"),
                    "u": positive("Overall heat-transfer coefficient (W/m^2/K)"),
                    "dt_hot": positive("Temperature difference at the hot end (K)"),
                    "dt_cold": positive("Temperature difference at the cold end (K)"),
                },
                {"pressure_barg": _GAUGE_PRESSURE, "material": MATERIAL},
            ),
            run=_heat_exchanger_cost,
        ),
        ToolSpec(
            name="utility_cost",
            description="Annual cost of a heating or cooling duty from a named utility.",
            parameters=parameters(
                {
                    "duty": number("Duty (W); the sign is ignored"),
                    "utility": choice(list(UTILITIES), "Utility"),
                },
                {
                    "hours_per_year": number(
                        "Operating hours a year (default 8000)", exclusiveMinimum=0, maximum=8784
                    )
                },
            ),
            run=_utility_cost,
        ),
        ToolSpec(
            name="annual_cost",
            description=(
                "Annualized capital and total annual cost (capital recovery factor times "
                "capital, plus operating cost)."
            ),
            parameters=parameters(
                {
                    "capex": number("Installed capital ($)", minimum=0),
                    "opex": number("Operating cost ($ a year)"),
                },
                {
                    "interest_rate": number(f"Interest {rate}", minimum=0, maximum=1),
                    "years": positive("Project life (years, default 10)"),
                },
            ),
            run=_annual_cost,
        ),
        ToolSpec(
            name="net_present_value",
            description="Net present value of yearly cash flows.",
            parameters=parameters(
                {
                    "cash_flows": numbers(
                        "Cash flow of each year ($), starting now; investments are negative"
                    )
                },
                {"discount_rate": number(f"Discount rate {rate}", minimum=0, maximum=1)},
            ),
            run=_net_present_value,
        ),
    ]
