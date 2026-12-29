---
tags: [units, SI, sign convention, precision, float64]
description: Units, signs, references, and numerical conventions used throughout Fugacio.
---

# Units and conventions

<p class="fg-lede" markdown>Python functions take and return SI units, on a molar basis, in double precision. This page collects those rules, along with the sign and numbering conventions that are easy to get backward.</p>

## Units

| Quantity | Unit | Notes |
| --- | --- | --- |
| Temperature | K | Always absolute |
| Pressure | Pa | Always absolute; 1 bar is `1e5`. The one exception is the design pressure of an equipment cost, `pressure_barg` |
| Molar flow | mol/s | Component flows are `stream.n`, and the total is `stream.total` |
| Molar volume | m³/mol | |
| Molar enthalpy, Gibbs energy | J/mol | |
| Molar entropy, heat capacity | J/(mol K) | |
| Duty, shaft work | W | |
| Molar mass | g/mol | The one common exception to SI, although reference fluids store it in kg/mol. Mass flows are in kg/s |
| Viscosity | Pa s | |
| Thermal conductivity | W/(m K) | |
| Diffusivity | m²/s | |
| Surface tension | N/m | |
| Money | US dollars | Annual costs are in dollars per year |

[Saved process cases](process-cases.md) are the exception. A case file names a unit next to each number, such as `{"value": 16, "unit": "bar"}`, and Fugacio converts it. See [the accepted units](case-units.md#units).

## Signs

Heat and shaft work are positive when they enter the fluid.

| Result | Sign |
| --- | --- |
| Heater duty, reboiler duty, pump and compressor work | Positive |
| Cooler duty, condenser duty, turbine work | Negative |
| Heat of reaction | Negative for an exothermic reaction |

A two-sided [heat exchanger](flowsheeting.md#two-sided-heat-exchanger) reports a single positive `duty`, the heat that moves from the hot side to the cold side. The utility functions, such as `steam_turbine` and `cooling_water`, also report positive amounts.

## Compositions and components

Compositions are mole fractions, in the same order as the component names. Overall, liquid, and vapor compositions are written \(z\), \(x\), and \(y\).

Component names are lowercase, such as `"n-butane"`, `"isobutane"`, and `"2-propanol"`. A [property package](property-packages.md) remembers its component order and rejects a stream that lists the components in another order. Use `stream.reordered(...)` to change it. The [component table](components.md) lists every name.

## Stage numbers

Column stages are numbered from the top, starting at 1. In a column with a condenser, stage 1 is the condenser, and in a column with a reboiler, the last stage is the reboiler. A 16-stage column with both therefore has 14 stages between them.

## Energy references

Enthalpy and entropy are measured from the ideal gas at 298.15 K and 100,000 Pa (`T_REF` and `P_REF`). Reference fluids are the exception: they keep the zero point of their published equation. Only differences have physical meaning, so evaluate every term of an energy balance with the same package.

For reactions, Fugacio adds standard enthalpies of formation, so a reactor's duty includes the heat of reaction.

## Precision

Phase-equilibrium iterations converge to residuals near \(10^{-10}\), which single precision can't represent. Importing any `fugacio` package therefore turns on JAX's 64-bit mode for the whole process.

If you deliberately want single precision and accept the loss of accuracy, set `FUGACIO_X64=0` in the environment before the import.

## Failed solves

| Kind of call | What a failed solve does |
| --- | --- |
| A unit operation called directly, such as `flash_drum` | Raises `ConvergenceError`, or `ValueError` for impossible inputs |
| A value-only calculation, such as `pkg.bubble_pressure` | Returns NaN |
| A checked calculation, such as `pkg.bubble_pressure_with_info` | Returns its best iterate with a report that says what went wrong |
| Anything inside `jax.jit` or another JAX transformation | Returns NaN, because compiled code can't raise |

See [the failure contract](reliability.md#the-failure-contract) for the details.
