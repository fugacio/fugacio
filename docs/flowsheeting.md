---
tags: [recycle, tear stream, heat exchanger, compressor, pump, valve]
description: Connect units into a flowsheet with automatic recycle handling, two-sided heat exchangers, and heat integration around a column.
api:
  - fugacio.sim
---

# Flowsheets and recycles

<p class="fg-lede" markdown>Name your streams, declare your units in any order, and solve. Fugacio finds the recycles, decides where to break them, and converges them for you.</p>

## Declare a plant

This plant separates a gas from a liquid in two stages. The second stage releases dissolved gas, which a compressor returns to the feed:

--8<-- "figures/pfd-recycle.html"

A unit is a function of its inlet streams and a set of shared parameters, `th`. It can return one stream, several streams, or a unit result such as the one from `compressor`:

```python
import jax.numpy as jnp
from fugacio.sim import Flowsheet, Stream, compressor, flash_drum, mix

feed = Stream.from_fractions(
    ("methane", "propane", "n-pentane"),
    jnp.array([0.5, 0.3, 0.2]), flow=100.0, t=320.0, p=20e5,
)

plant = Flowsheet()
plant.feed("feed", feed)
plant.unit(
    "mixer", lambda feed, recycle, th: mix([feed, recycle]),
    inputs=("feed", "recycle"), outputs=("mixed",),
)
plant.unit(
    "hp_drum", lambda s, th: flash_drum(s, 300.0, 20e5),
    inputs=("mixed",), outputs=("gas", "hp_liquid"),
)
plant.unit(
    "lp_drum", lambda s, th: flash_drum(s, 300.0, th["p_low"]),
    inputs=("hp_liquid",), outputs=("flash_gas", "product"),
)
plant.unit(
    "compressor", lambda s, th: compressor(s, 20e5, efficiency=0.75),
    inputs=("flash_gas",), outputs=("recycle",),
)

streams = plant.solve({"p_low": 5e5})
streams["product"].total  # 26.610 mol/s
streams["recycle"].total  # 16.901 mol/s
```

`solve` checks everything and raises an error if anything failed. For the heat, work, and reports as well as the streams, call `solve_with_info`:

```python
result = plant.solve_with_info({"p_low": 5e5})
result.converged                        # True
result.units["compressor"].work / 1000  # 74.7 kW
```

Each unit also has `.heat`, in watts and positive into the fluid. A function that returns only streams, such as `flash_drum`, can't report its heat, so it counts as zero. To get the duty of a drum, use `flash_drum_with_info` in the `lambda` instead. The flowsheet checks its report.

`solve_with_info` doesn't raise an error when a unit fails. `result.converged` is then false, the report `unit:` with the unit's name says what went wrong, and the units after it aren't run.

[Reliability](reliability.md#accept-a-flowsheet-calculation) explains the reports, and the physical audit that you get with `Flowsheet(model=pkg)`.

!!! warning "Give each unit its package"

    `Flowsheet(model=pkg)` only chooses the package that audits the solved streams. To calculate with it, pass it to each unit too, as in `flash_drum(s, 300.0, 20e5, model=pkg)`. A unit without a `model` uses Peng-Robinson. An `EOFlowsheet` is different: its `model` applies to every block.

### Available units

| To | Use |
| --- | --- |
| Combine or divide streams | `mix`, `splitter` |
| Heat, cool, or exchange heat | `heater`, [`heat_exchanger`](#two-sided-heat-exchanger) |
| Change the pressure | `valve`, `pump`, `compressor`, `turbine` |
| Separate vapor and liquid at a set temperature | `flash_drum` |
| Separate them adiabatically, or at a set duty | `adiabatic_flash` |
| Separate two liquids, with or without vapor | `three_phase_flash`, `decanter` |
| Split by component, without modeling how | `component_separator` |
| Distill, absorb, or strip | [`rigorous_column`, `absorber`, `stripper`](distillation.md) |
| React | [`stoichiometric_reactor`, `equilibrium_reactor`, `cstr`, `pfr`](reactions.md) |

The [API reference](api/sim/units.md) lists every argument.

## How recycles are solved

A recycle is circular: the mixer needs the compressor's outlet, and the compressor needs the mixer's. Fugacio *tears* the loop at one stream. It guesses that stream, works around the loop, compares the result with the guess, and repeats until they agree.

`partition` shows the plan:

```python
block = plant.partition()[0]
block.units  # ('mixer', 'hp_drum', 'lp_drum', 'compressor')
block.tears  # ('recycle',)
```

Units that depend on each other form a block, and the blocks run in order. Within a block, Fugacio looks for a small set of tears that breaks every loop. It prefers streams that flow backward in the order you declared the units, because that's usually the recycle you'd choose yourself.

The first guess comes from one pass around the loop with an empty recycle. To choose the tear or the guess yourself, call `plant.tear("recycle", guess)`. That helps when an empty recycle is a poor place to start.

### Tear methods

`solve` accepts a `method` for the recycles:

| Method | How it works | When to use it |
| --- | --- | --- |
| `"broyden"` (default) | Learns the loop's sensitivity from each step | Most loops, including strongly coupled ones |
| `"wegstein"` | Extrapolates each component by itself | Loops that already converge by plain substitution |
| `"newton"` | Computes the loop's exact Jacobian at every step | A small tear in a difficult loop |

`strategy="simultaneous"` solves all the connections at once with sparse Newton steps, instead of following the tears. The answer is the same. [Process runtime](process-runtime.md) describes both strategies.

## Two-sided heat exchanger

`heat_exchanger` connects a hot stream and a cold one. Each side can use its own property package, so real steam can heat a hydrocarbon:

```python
from fugacio.sim import heat_exchanger, package_for

steam = Stream.from_fractions(
    ("water",), jnp.ones(1), flow=25.0, t=430.0, p=3e5,
)
cold = Stream.from_fractions(
    ("propane", "n-butane", "n-pentane"),
    jnp.array([0.40, 0.35, 0.25]), flow=20.0, t=300.0, p=16e5,
)
exchanger = heat_exchanger(
    steam, cold, t_cold_out=370.0, zones=6,
    model_hot=package_for(("water",), "iapws"),
)
exchanger.duty / 1e3        # 424.4 kW
exchanger.ua / 1e3          # 7.589 kW/K
exchanger.min_approach      # 41.1 K
exchanger.hot_out.t         # 406.67 K, where the steam condenses
```

Give it exactly one of these:

| Specification | What you're solving for |
| --- | --- |
| `duty`, `t_hot_out`, or `t_cold_out` | The size of the exchanger |
| `min_approach` | The most heat you can recover at a given approach |
| `ua`, or `area` with `u` | What an existing exchanger delivers |

Always set `zones` when a stream boils or condenses. The exchanger is divided into that many sections of equal duty, each with its own temperature difference. With a single section, the example above would report a \(UA\) of 5.23 kW/K, which is a third too small to do the job. Raise `zones` until the \(UA\) stops changing: here it levels off at 7.90 kW/K, with 20 zones or more.

A request that would break the second law, such as heating the cold stream above the hot inlet, raises an error. With `check=False`, you get the most heat that's feasible instead, and the result's `report` is marked infeasible.

## Recover heat around a column

Units compose freely, so a recycle can go around a rigorous column. This depropanizer preheats its feed with its own bottoms:

--8<-- "figures/pfd-depropanizer.html"

```python
from fugacio.sim import ColumnFeed, purity, recovery, rigorous_column

raw = Stream.from_fractions(
    ("propane", "n-butane", "n-pentane"),
    jnp.array([0.40, 0.35, 0.25]), flow=100.0, t=300.0, p=16e5,
)
specs = [
    recovery("propane", "distillate", 0.98),
    purity("propane", "distillate", 0.95),
]

def economizer(cold, hot, th):
    result = heat_exchanger(hot, cold, min_approach=th["approach"])
    return result.cold_out, result.hot_out

def depropanizer(s, th):
    return rigorous_column([ColumnFeed(s, 8)], n_stages=16, p=16e5, specs=specs)

train = Flowsheet()
train.feed("feed", raw)
train.unit(
    "economizer", economizer,
    inputs=("feed", "bottoms"), outputs=("preheated", "bottoms_cooled"),
)
train.unit(
    "column", depropanizer,
    inputs=("preheated",), outputs=("distillate", "bottoms"),
)

streams = train.solve({"approach": 15.0})
streams["preheated"].t         # 351.8 K
streams["distillate"].z[0]     # 0.95 propane
```

The economizer cuts the reboiler duty from 2.84 MW to 2.40 MW, a saving of 15%:

```python
depropanizer(raw, None).reboiler_duty / 1e6                   # 2.836 MW
depropanizer(streams["preheated"], None).reboiler_duty / 1e6  # 2.402 MW
```

The whole loop is differentiable, so you can ask how the duty responds to the approach temperature or to the purity. That gradient passes through the exchanger, the column, and the closed recycle.

## Speed

A unit compiles the first time it runs, and the compiled code is reused in every later recycle iteration, solve, and optimization step. The first solve is therefore much slower than the rest, and the first gradient is slower again. [Performance](performance.md#compile-once-kernels) explains what triggers compilation and how to keep the compiled code between runs.

## Sequential or equation-oriented?

By default, `Flowsheet` works through the units in order. An [equation-oriented](equation-oriented.md) flowsheet solves every equation at once instead. Both use the same unit models and reach the same answer, although a few options, such as an exchanger's `zones`, exist only for `Flowsheet`.

Start with `Flowsheet`. It accepts any Python function as a unit, and it copes better with a poor initial guess. Choose the equation-oriented form for a plant with many recycles or design specifications, or to optimize a process without converging it at every step.
