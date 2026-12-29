"""Simultaneous process equations using common physical unit kernels.

EOFlowsheet declares unit blocks, custom residual equations, and design
specifications. The shared graph validates connectivity and assembles local
Jacobians into sparse Newton and implicit derivative systems. Built-in units
retain their compiled thermodynamic solves and resolved phase inventories.
The optimization API supports nested and full-space formulations.
"""

from fugacio.sim.eo.blocks import (
    CSTR,
    PFR,
    AdiabaticFlash,
    Block,
    Column,
    ComponentSeparator,
    Compressor,
    Context,
    Decanter,
    EquilibriumReactor,
    Flash,
    Heater,
    HeatExchanger,
    Mixer,
    Pump,
    ReactiveFlash,
    Scales,
    Splitter,
    StoichiometricReactor,
    ThreePhaseFlash,
    Turbine,
    Valve,
)
from fugacio.sim.eo.flowsheet import (
    DOFReport,
    EOFlowsheet,
    EOSolution,
)
from fugacio.sim.eo.optimize import (
    Decision,
    EOOptResult,
    Objective,
    optimize_flowsheet_eo,
)

__all__ = [
    "CSTR",
    "PFR",
    "AdiabaticFlash",
    "Block",
    "Column",
    "ComponentSeparator",
    "Compressor",
    "Context",
    "DOFReport",
    "Decanter",
    "Decision",
    "EOFlowsheet",
    "EOOptResult",
    "EOSolution",
    "EquilibriumReactor",
    "Flash",
    "HeatExchanger",
    "Heater",
    "Mixer",
    "Objective",
    "Pump",
    "ReactiveFlash",
    "Scales",
    "Splitter",
    "StoichiometricReactor",
    "ThreePhaseFlash",
    "Turbine",
    "Valve",
    "optimize_flowsheet_eo",
]
