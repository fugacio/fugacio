---
description: "The process simulator: streams, units, columns, reactors, flowsheets, optimization, economics, and control. It's built on fugacio.thermo."
---

# fugacio.sim

<p class="fg-lede" markdown>The process simulator: streams, units, columns, reactors, flowsheets, optimization, economics, and control. It's built on `fugacio.thermo`.</p>

Import the public names straight from the package:

```python
from fugacio.sim import Stream, flash_drum, package_for, tear_solve
```

## Start here

| Page | Main names |
| --- | --- |
| [Streams and properties](streams.md) | `Stream`, `enthalpy_flow`, `vapor_density` |
| [Property package builders](models.md) | `package_for`, `METHODS` |

## Equipment

| Page | Main names |
| --- | --- |
| [Unit operations](units.md) | `flash_drum`, `heater`, `valve`, `pump`, `compressor`, `mix` |
| [Two-sided heat exchanger](heat_exchanger.md) | `heat_exchanger`, `HeatExchangerResult` |
| [Rigorous distillation](distillation.md) | `rigorous_column`, `ColumnFeed`, `absorber`, `stripper` |
| [Shortcut distillation and diagrams](columns.md) | `shortcut_column`, `txy_diagram`, `residue_curve_map` |
| [Reactors and reactive separations](reactors.md) | `equilibrium_reactor`, `cstr`, `pfr`, `reactive_flash` |

## Processes

| Page | Main names |
| --- | --- |
| [Flowsheets and recycles](flowsheet.md) | `Flowsheet`, `FlowsheetResult`, `tear_solve` |
| [Equation-oriented flowsheets](eo.md) | `EOFlowsheet`, `optimize_flowsheet_eo` |
| [Saved process cases](cases.md) | `ProcessCase`, `CaseRunner`, `sweep`, `sensitivities` |
| [Process acceptance](acceptance.md) | `audit_flowsheet`, `BalanceBoundary` |

## Design

| Page | Main names |
| --- | --- |
| [Optimization and design](optimization.md) | `minimize`, `argmin`, `meet_spec`, `optimize_flowsheet` |
| [Economics and sizing](economics.md) | `bare_module_cost`, `total_annual_cost`, `npv` |
| [Heat integration](integration.md) | `pinch_analysis`, `optimal_dt_min`, `synthesize_network` |
| [Steam and cooling water](utilities.md) | `steam_heating`, `cooling_water`, `steam_turbine` |

## Time and control

| Page | Main names |
| --- | --- |
| [Dynamics and control](dynamics.md) | `odeint`, `DynamicFlowsheet`, `PID`, `tune_pid` |
| [Model predictive control](mpc.md) | `linear_mpc`, `nonlinear_mpc`, `KalmanFilter`, `solve_qp` |
