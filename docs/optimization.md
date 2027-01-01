---
tags: [cost, CAPEX, OPEX, NPV, design specification, optimizer]
description: Optimize a process, meet design specifications, and estimate capital and operating costs, all with exact gradients.
api:
  - fugacio.sim
---

# Optimization, specifications, and economics

<p class="fg-lede" markdown>A simulator tells you what a design does. With exact gradients, it can also tell you which way to change it, what a target costs, and where the optimum lies.</p>

## Meet a design specification

A specification turns a question around. Instead of asking how much vapor a drum makes at 330 K, you ask which temperature makes 40 mol/s of vapor. A `DesignSpec` names the variable to adjust, the measurement to watch, and the target:

```python
import jax.numpy as jnp
from fugacio.sim import DesignSpec, Stream, flash_drum, solve_design

feed = Stream.from_fractions(
    ("propane", "n-butane", "n-pentane"),
    jnp.array([0.40, 0.35, 0.25]), flow=100.0, t=330.0, p=8e5,
)

def simulate(theta):
    vapor, liquid = flash_drum(feed, theta["T"], theta["P"])
    return {"vapor": vapor, "liquid": liquid}

spec = DesignSpec(
    manipulated="T", measure=lambda streams: streams["vapor"].total,
    target=40.0, lo=300.0, hi=360.0,
)
result = solve_design(simulate, {"T": 330.0, "P": 8e5}, [spec])
result.converged   # True
result.theta["T"]  # 329.57 K
```

--8<-- "figures/design-spec.html"

The search starts from the value in `theta`. If that leads nowhere, because the drum has no vapor there for example, it looks for a better start between `lo` and `hi`. When no value works, the error gives the range that the measurement covered.

The function you pass can run a whole flowsheet, recycles included. Give `solve_design` several specifications, and it solves them together, even when each one affects the others.

The answer is differentiable with respect to the parameters you hold fixed. If the pressure drifts, how far does the temperature have to move?

```python
import jax

def temperature_needed(pressure):
    theta = {"T": 330.0, "P": pressure}
    return solve_design(simulate, theta, [spec]).theta["T"]

jax.grad(temperature_needed)(8e5) * 1e5  # 5.36 K for each bar
```

The target is an ordinary input of the solve too, so you can ask what a tighter specification costs. How much hotter does the drum have to be for one more mole per second of vapor?

```python
from dataclasses import replace

def temperature_for(target):
    theta = {"T": 330.0, "P": 8e5}
    moved = replace(spec, target=target)
    return solve_design(simulate, theta, [moved]).theta["T"]

jax.grad(temperature_for)(40.0)  # 0.272 K for each mol/s
```

For a single equation without a flowsheet, `meet_spec` does the same job.

## Optimize a flowsheet

`optimize_flowsheet` searches for the best value of any parameter. Here the vapor sells for its propane, pentane in the vapor is a penalty, and heating has a cost:

```python
from fugacio.sim import optimize_flowsheet

def loss(streams, theta):
    propane, _, pentane = streams["vapor"].n
    heating = 0.02 * (theta["T"] - 300.0) ** 2
    return heating + 3.0 * pentane - 2.0 * propane

best = optimize_flowsheet(
    simulate, loss,
    theta0={"T": 330.0, "P": 8e5}, design_vars=["T"],
    bounds={"T": (300.0, 360.0)},
)
best.converged   # True
best.theta["T"]  # 330.07 K
```

The gradient comes from the converged flowsheet, so each step costs a solve and one more linear system, however many variables you optimize.

## Optimize anything else

`minimize` handles any function, with bounds and constraints. This one looks for the point closest to (3, 3) subject to \(x + y \le 4\):

```python
from fugacio.sim import minimize

result = minimize(
    lambda v, theta: (v[0] - 3) ** 2 + (v[1] - 3) ** 2,
    jnp.array([0.0, 0.0]),
    bounds=(0.0, None),
    ineq_constraints=lambda v, theta: jnp.atleast_1d(v[0] + v[1] - 4.0),
)
result.x                       # [2.0, 2.0]
result.multipliers.inequality  # [2.0]
```

The multiplier is the shadow price of the constraint: if you raise the limit from 4 to 4.01, the objective falls by about 0.02.

The method is sequential quadratic programming, whatever the constraints. It scales the variables, the objective, and the constraints itself, so you can mix pascals and mole fractions. By default, it learns the curvature from gradients. With `method="newton"`, it computes the curvature, which takes fewer iterations when second derivatives are cheap. The second derivatives of columns and flowsheets are exact as well, but they aren't cheap: for a drum with a recycle, Newton's method needed 4 iterations instead of 9, but three times as long and twice the memory, nearly all of it for compiling. Keep the default there. A failed search doesn't raise, so check `result.converged` or call `result.check()`. If your function solves units or a flowsheet, pass `jit=False`. Those are compiled already, and compiling them again inside your function can take minutes and gigabytes.

For sums of squares, such as fitting a model to data, use `least_squares`.

`argmin` returns only the best point, but you can differentiate it. That lets you put an optimization inside a larger calculation:

```python
from fugacio.sim import argmin

A = jnp.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])
b = jnp.array([1.0, 2.0, 3.0])

def ridge(x, strength):
    return jnp.sum((A @ x - b) ** 2) + strength * jnp.sum(x**2)

def solution(strength):
    return argmin(ridge, jnp.zeros(2), strength)

solution(0.5)                # [0.1577, 0.3728]
jax.jacobian(solution)(0.5)  # [0.1074, -0.0902]
```

If a bound is active at the optimum, the derivative follows the bound. [Differentiability](differentiability.md#differentiate-an-optimum) explains the method.

!!! note "Local optima"

    These methods follow gradients downhill, so they find a local optimum. If your problem may have several, start from more than one point and compare the results.

## Estimate costs

Real design decisions come down to money. These functions take you from a duty to an annual cost:

```python
from fugacio.sim import (
    bare_module_cost, heat_exchanger_area, total_annual_cost, utility_cost,
)

area = heat_exchanger_area(duty=1e6, u=500.0, dt_hot=60.0, dt_cold=40.0)
area  # 40.5 m^2

capital = bare_module_cost("heat_exchanger", area).bare_module
capital  # $96,647 installed

operating = utility_cost(1e6, "cooling_water")
operating  # $10,080 a year

total_annual_cost(capital, operating, interest_rate=0.1)  # $25,809 a year
```

| Step | Functions |
| --- | --- |
| Size equipment | `lmtd`, `heat_exchanger_area`, `column_diameter`, `column_height`, `vessel_volume` |
| Price it | `purchased_cost`, `pressure_factor`, `tray_quantity_factor`, `bare_module_cost` |
| Price utilities | `utility_cost` |
| Judge the investment | `annualized_capital`, `total_annual_cost`, `npv`, `discounted_payback` |

Every step is differentiable, so an annual cost can be the objective of an optimization:

```python
def annual_cost(area):
    capital = bare_module_cost("heat_exchanger", area).bare_module
    return total_annual_cost(capital, operating)

jax.grad(annual_cost)(area)  # $67.50 a year for each additional m^2
```

The equipment prices follow the bare-module method in Turton's *Analysis, Synthesis, and Design of Chemical Processes*, scaled by the CEPCI cost index to 2018 dollars. Pass a newer index as `cepci` to update them. Each correlation covers a range of sizes and pressures:

| Kind | Size | Range |
| --- | --- | --- |
| `"heat_exchanger"` | Area | 10 to 1,000 m², up to 140 barg |
| `"pump"` | Shaft power | 1 to 300 kW, up to 100 barg |
| `"compressor"` | Fluid power | 450 to 3,000 kW |
| `"vessel"` | Volume | 0.3 to 520 m³, up to 320 barg |
| `"tray"` | Area of one tray | 0.07 to 12.3 m² |
| `"fired_heater"` | Duty | 1,000 to 100,000 kW, up to 200 barg |

Outside its range of sizes, a price stays flat, so its gradient is zero, and `in_range` is false. A small compressor therefore looks as expensive as one of 450 kW, and an optimizer sees no reason to shrink it. The material is carbon steel unless you choose stainless steel (`"SS"`), nickel alloy (`"Ni"`), or titanium (`"Ti"`), and an alloy or a high design pressure adds to the cost. Utilities assume 8,000 operating hours a year unless you say otherwise.

An exchanger is a floating-head shell and tube, with both sides in the material you choose and the design pressure on the tube side. A higher pressure on the shell side costs more than this. `pressure_barg` is a gauge pressure, as in Turton's correlations. The result has two prices:

```python
exchanger = bare_module_cost(
    "heat_exchanger", 200.0, material="SS", pressure_barg=20.0,
)
exchanger.purchased    # $55,168, in carbon steel at low pressure
exchanger.bare_module  # $346,360, with material, pressure, and installation
```

Estimates like these are for comparing alternatives. They aren't a budget, and they can easily be off by 30%.

## Related guides

- [Equation-oriented flowsheets](equation-oriented.md#optimize) can optimize without converging the plant at every step.
- [Process cases](process-cases.md#sweeps-sensitivities-and-optimization) run reproducible studies from a file.
- [Heat integration](heat-integration.md) finds the cheapest approach temperature before you draw a network.
- [Copilot](copilot.md) lets a language model use all of these as tools.
