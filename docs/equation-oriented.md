---
tags: [EO, Newton, degrees of freedom]
description: Solve a whole flowsheet as one system of equations, with recycles, design specifications, and optimization handled together.
api:
  - fugacio.sim.eo
  - fugacio.sim
---

# Equation-oriented solving

<p class="fg-lede" markdown>Instead of working through units one at a time, write down every equation in the plant and solve them all together. Recycles and design specifications become ordinary equations.</p>

A sequential [flowsheet](flowsheeting.md) guesses a recycle and iterates. An equation-oriented (EO) flowsheet collects the equations of every unit into one system, \(F(x, \theta) = 0\), and solves it with Newton's method. Nothing has to be torn, and there's no calculation order to choose.

The method needs the Jacobian \(\partial F/\partial x\). Many simulators write it by hand or estimate it with finite differences. In Fugacio, automatic differentiation supplies it exactly.

## Solve a plant with a recycle

This is the two-stage separation from the [flowsheeting guide](flowsheeting.md#declare-a-plant). Each block names its inlet and outlet streams, and a loop is just a name that appears twice:

```python
import jax.numpy as jnp
from fugacio.sim import Stream
from fugacio.sim.eo import Compressor, EOFlowsheet, Flash, Mixer

feed = Stream.from_fractions(
    ("methane", "propane", "n-pentane"),
    jnp.array([0.5, 0.3, 0.2]), flow=100.0, t=320.0, p=20e5,
)

plant = EOFlowsheet()
plant.feed("feed", feed)
plant.add(Mixer(inlets=("feed", "recycle"), outlets=("mixed",)))
plant.add(Flash(
    inlets=("mixed",), outlets=("gas", "hp_liquid"), t=300.0, p=20e5,
))
plant.add(Flash(
    inlets=("hp_liquid",), outlets=("flash_gas", "product"), t=300.0, p="p_low",
))
plant.add(Compressor(
    inlets=("flash_gas",), outlets=("recycle",), p_out=20e5, efficiency=0.75,
))

solution = plant.solve({"p_low": 5e5})
solution["product"].total  # 26.610 mol/s
solution["recycle"].total  # 16.901 mol/s
```

Those are the same flows that the sequential solver finds, because both use the same unit models.

A setting is either a number or a name. A name, such as `"p_low"`, is looked up in the parameters you pass to `solve`. That makes it differentiable:

<!-- docs-test: skip (takes a minute to compile) -->
```python
import jax

def product_flow(p_low):
    return plant.solve({"p_low": p_low})["product"].total

jax.grad(product_flow)(5e5) * 1e5  # 1.927 mol/s for each bar
```

If it fails, `solve` raises an error that names the equation with the largest residual, and the block whose own calculation failed, if there is one. Blocks have no names of their own, so the label is the block's first outlet, as in `flash_gas:equation[3]`. With `check=False`, you get the best attempt and its `report`.

## Blocks

Each block is one of the [sequential units](flowsheeting.md#available-units), with the same setting names, the same defaults, and the same results. `inlets` and `outlets` can each be one name or a tuple of names.

| Block | Settings |
| --- | --- |
| `Mixer` | `t`, `p`; adiabatic and at the lowest inlet pressure by default |
| `Splitter` | `fractions` |
| `Heater` | One of `t_out`, `duty`, or `vapor_fraction`, and `dp` |
| `Valve` | `p_out` |
| `Pump`, `Compressor`, `Turbine` | `p_out`, `efficiency` |
| `Flash` | `t`, `p`. The outlets are vapor, then liquid |
| `AdiabaticFlash` | `p`, `duty`. The outlets are vapor, then liquid |
| `Decanter` | `t`. The liquid that's richer in the first component comes first |
| `ThreePhaseFlash` | `t`, `p`. The outlets are vapor, then the two liquids |
| `ComponentSeparator` | `split_to_top`, and the outlet conditions. The outlets are top, then bottom |
| `HeatExchanger` | One of `duty`, `t_hot_out`, `t_cold_out`, `min_approach`, or `ua`, and `zones`. Hot comes before cold in both `inlets` and `outlets` |
| `StoichiometricReactor` | `reactions`, and `extent` or `conversion` |
| `EquilibriumReactor` | `reactions` |
| `CSTR`, `PFR` | `reactions`, `rate_laws`, and `volume` |
| `ReactiveFlash` | `reactions`, `t`, `p`. The outlets are vapor, then liquid |
| `Column` | `feed_stages`, `n_stages`, `p`, `specs`. The outlets are distillate, then bottoms |

The `HeatExchanger` block treats the exchanger as a single section by default. When a stream boils or condenses, that overstates what a given `ua` can do, so raise `zones`, as in the sequential [`heat_exchanger`](flowsheeting.md#two-sided-heat-exchanger).

The reactors also take `t_out` or `duty`, and stay at the feed's temperature with neither. Their `reactions` can be the name of a parameter that holds a `ReactionSet`. You can then differentiate the plant with respect to a rate constant, or fit it:

```python
import jax
from fugacio.sim import ReactionSet
from fugacio.sim.eo import CSTR
from fugacio.thermo import PowerLaw, Reaction

names = ("n-butane", "isobutane")
isomerization = Reaction.parse("n-butane = isobutane", names)

reactor = EOFlowsheet()
reactor.feed("feed", Stream.from_fractions(
    names, jnp.array([1.0, 0.0]), flow=10.0, t=400.0, p=5e5,
))
reactor.add(CSTR("feed", "product", reactions="kinetics", volume=2.0))

def isobutane(k):
    law = PowerLaw(a=k, ea=jnp.asarray(0.0), orders=jnp.array([1.0, 0.0]))
    kinetics = ReactionSet.from_reactions(isomerization, law)
    return reactor.solve({"kinetics": kinetics})["product"].n[1]

isobutane(jnp.asarray(0.05))  # 6.150 mol/s
jax.grad(isobutane)(jnp.asarray(0.05))  # 47.29
```

`EOFlowsheet()` uses Peng-Robinson. For another method, pass a [property package](property-packages.md):

```python
from fugacio.sim import package_for
from fugacio.sim.eo import Column, HeatExchanger

components = ("benzene", "toluene")
cold = Stream.from_fractions(
    components, jnp.array([0.5, 0.5]), flow=100.0, t=320.0, p=1.2e5,
)
hot = Stream.from_fractions(
    components, jnp.array([0.1, 0.9]), flow=60.0, t=420.0, p=1.2e5,
)

train = EOFlowsheet(model=package_for(components, "srk"))
train.feed("cold", cold)
train.feed("hot", hot)
train.add(HeatExchanger(
    inlets=("hot", "cold"), outlets=("hot_out", "warm"), t_cold_out=360.0,
))
train.add(Column(
    inlets=("warm",), outlets=("distillate", "bottoms"),
    feed_stages=(6,), n_stages=12, p=1.013e5,
    specs=(("reflux_ratio", "reflux"), ("distillate_rate", 50.0)),
))
solution = train.solve({"reflux": 2.5})
solution["distillate"].z  # benzene, toluene
```

A `Column` holds a complete [rigorous column](distillation.md). Its stages are solved inside the block, so they don't add unknowns to the plant. Each specification is a pair of a kind and a value. The kinds are `reflux_ratio`, `reflux_rate`, `boilup_ratio`, `distillate_rate`, `bottoms_rate`, `condenser_duty`, and `reboiler_duty`. To reach a purity, free one of those values with a [design specification](#design-specifications). A pressure profile takes `p_top` and `p_bottom` instead of `p`. The block has no side draws.

## Design specifications

In EO form, a specification is one more equation and one more unknown. `spec` frees a parameter and adds the condition that determines it:

```python
from fugacio.sim.eo import Heater

preheat = EOFlowsheet()
preheat.feed("feed", feed)
preheat.add(Heater(inlets=("feed",), outlets=("hot",), duty="duty"))
preheat.spec("duty", lambda s: s["hot"].t, target=360.0, init=1e5)

solution = preheat.solve({})
solution["hot"].t               # 360.0 K
solution.specs["duty"] / 1e3    # 713.5 kW
```

Several specifications converge together with the plant, without a loop around it.

## Count equations and unknowns

A flowsheet needs as many equations as unknowns. `solve` checks this first and explains any mismatch. You can check it yourself too:

```python
count = plant.degrees_of_freedom()
count.n_unknowns          # 48
count.n_equations         # 48
count.degrees_of_freedom  # 0
```

If the count is positive, the plant needs another specification. If it's negative, it has too many. Each stream except a feed has \(2C + 2\) unknowns for \(C\) components: the total and vapor flow of each component, the temperature, and the pressure.

Equal counts don't guarantee a solution, because two of the equations might say the same thing. `plant.diagnose(...)` examines the Jacobian at a given state and reports its rank, any empty equations, and any variables that nothing determines.

## Optimize

`optimize_flowsheet_eo` minimizes a function of the solved streams. Each decision has a starting value and two bounds. This drum should keep as much propane as it can in the liquid, but dissolved methane costs four times as much to remove as propane is worth:

```python
from fugacio.sim.eo import optimize_flowsheet_eo

drum = EOFlowsheet()
drum.feed("feed", feed)
drum.add(Flash(inlets=("feed",), outlets=("gas", "liquid"), t="t", p=20e5))

def cost(s):
    methane, propane, _ = s["liquid"].n
    return 4.0 * methane - propane

best = optimize_flowsheet_eo(drum, cost, {"t": (310.0, 260.0, 340.0)})
best.converged      # True
best.decision["t"]  # 295.6 K
```

It offers two methods that reach the same optimum:

- **Nested** (the default) converges the flowsheet for every trial. It takes longer, but it's more robust.
- **Simultaneous** (`simultaneous=True`) treats the flowsheet equations as constraints, and approaches feasibility and optimality together. The plant is converged only at the end.

## What keeps the solve stable

**Scaling.** Flows, temperatures, and pressures differ by orders of magnitude, so each unknown and equation is divided by a typical size. `Scales` holds those sizes, and you can supply your own.

**Missing phases.** A subcooled liquid has no vapor, so the equations of an absent phase would be meaningless. Fugacio sets that phase's flow to zero and differentiates only the phases that exist.

**Reuse.** The flowsheet's structure compiles once. Later solves reuse it, even with new operating values or new model constants, and they start from the last solution. [Process runtime](process-runtime.md) describes the sparse solver underneath.

If a solve doesn't converge, see [When a solve fails](reliability.md#when-a-solve-fails).
