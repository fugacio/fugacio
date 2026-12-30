---
tags: [tutorial, getting started]
description: Go from a single flash drum to a converged recycle and a saved, audited process case in about ten minutes.
---

# Quickstart

<p class="fg-lede" markdown>In about ten minutes, you'll separate a mixture, differentiate the result, solve for an operating condition, and close a recycle loop. Then you'll save a process as a file that anyone can rerun.</p>

You need Python 3.11 or later and Fugacio:

```bash
pip install fugacio
```

Paste the blocks below into one script or notebook, in order. The comment beside a line shows its value. Python doesn't display it in a script, so wrap the line in `print(...)` to see it. The first call to each new function takes a few seconds, because JAX compiles it.

## Separate a mixture

A `Stream` holds component flows, a temperature, and a pressure. Everything is in SI units: kelvins, pascals, and moles per second.

```python
import jax
import jax.numpy as jnp
from fugacio.sim import Stream, flash_drum

feed = Stream.from_fractions(
    ("methane", "propane", "n-pentane"),
    jnp.array([0.5, 0.3, 0.2]),  # mole fractions
    flow=100.0,                  # mol/s
    t=320.0,                     # K
    p=20e5,                      # Pa
)
vapor, liquid = flash_drum(feed, 320.0, 20e5)

vapor.total   # 76.574 mol/s
vapor.z       # [0.632, 0.294, 0.074]
liquid.total  # 23.426 mol/s
liquid.z      # [0.069, 0.319, 0.612]
```

The drum splits the feed into two streams in phase equilibrium. Methane leaves mostly in the vapor, and pentane mostly in the liquid.

## Take a derivative

How much of the propane ends up in the liquid, and how does that change if the drum runs warmer? Write the question as a function, and let `jax.grad` answer the second half:

```python
def propane_recovery(t):
    vapor, liquid = flash_drum(feed, t, 20e5)
    return liquid.n[1] / feed.n[1]

propane_recovery(280.0)            # 0.6590
jax.grad(propane_recovery)(280.0)  # -0.00946 per K
```

A stream's `n` holds the flow of each component. Python counts from 0, so `n[1]` is propane. At 280 K, each extra kelvin loses about 0.9% of the propane to the vapor. That's the exact derivative of the converged equilibrium, not a finite difference, and it costs about as much as one more solve. [Differentiability](differentiability.md) explains why.

## Solve for a condition

Turn the question around: how cold must the drum be to recover 90% of the propane? `meet_spec` adjusts one variable until a result reaches its target.

```python
from fugacio.sim import meet_spec

def recovery(t, p):
    vapor, liquid = flash_drum(feed, t, p)
    return liquid.n[1] / feed.n[1]

def required_temperature(p):
    return meet_spec(
        recovery, target=0.90, u0=280.0, theta=p, lo=230.0, hi=320.0
    )

required_temperature(20e5)                  # 244.14 K
jax.grad(required_temperature)(20e5) * 1e5  # 1.28 K per bar
```

Here, `u0` is the first guess, and `lo` and `hi` bound the search. `theta` carries anything else the function needs, which is the pressure.

The answer is differentiable too. Raising the pressure by 1 bar lets the drum run about 1.3 K warmer for the same recovery, which is the number you need to weigh compression against refrigeration.

## Choose a property package

Those calculations used the Peng-Robinson equation of state, the default, with interaction parameters fitted to pairs of these hydrocarbons. It suits hydrocarbons and light gases, but not most mixtures of polar molecules. Here is the bubble point of 10% ethanol in water at atmospheric pressure, with three methods:

```python
from fugacio.sim import package_for

x = jnp.array([0.1, 0.9])
for method in ("nrtl", "unifac", "pr"):
    pkg = package_for(("ethanol", "water"), method)
    t, y = pkg.bubble_temperature(101325.0, x)
    print(f"{method:7} {t:.1f} K, {y[0]:.0%} ethanol in the vapor")
```

```text
nrtl    359.7 K, 44% ethanol in the vapor
unifac  358.9 K, 45% ethanol in the vapor
pr      328.1 K, 86% ethanol in the vapor
```

NRTL uses parameters fitted to this pair, and UNIFAC predicts nearly the same answer from the molecules' structure. Peng-Robinson has no fitted parameter for this pair, and it's wrong by 32 K. Any unit operation that needs properties takes a method name or a package through its `model` argument:

```python
from fugacio.sim import heater

beer = Stream.from_fractions(
    ("ethanol", "water"), x, flow=100.0, t=300.0, p=101325.0
)
heater(beer, t_out=350.0, model="nrtl").duty  # 385,500 W
```

[Property packages](property-packages.md) helps you choose one.

## Close a recycle loop

Dropping the pressure on a liquid releases dissolved gas that still contains valuable product. Plants compress that gas and send it back to the feed:

--8<-- "figures/pfd-recycle.html"

Declare each unit as a function of its inlet streams and a dictionary of parameters. Order doesn't matter, because `Flowsheet` finds the loop and decides how to solve it.

```python
from fugacio.sim import Flowsheet, compressor, mix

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

result = plant.solve_with_info({"p_low": 5e5})
result.converged                        # True
result.streams["product"].total         # 26.610 mol/s
result.streams["recycle"].total         # 16.901 mol/s
result.units["compressor"].work / 1000  # 74.7 kW
```

Each `lambda` is a small function. Its last argument, `th`, is the dictionary of parameters.

`solve_with_info` returns every stream, the heat and work of every unit, and a report on every solve. `plant.solve(...)` returns just the streams, and it raises an error if anything failed.

You can differentiate a converged plant in the same way as a single drum. The first gradient through a recycle can take a minute or more to compile, so read [Performance](performance.md) before you optimize one.

## Save and share a process

A [process case](process-cases.md) holds a complete process in one JSON file, with its units of measure, bounds, and economics. Export an example, and solve it. Type these commands in a terminal, not in Python:

```bash
fugacio example heater heater.json
```

```bash
fugacio run heater.json
```

Each run gets an ID and a set of checks, and the report shows what passed:

| Metric | Value | Unit |
| --- | ---: | --- |
| `annual_cost` | 469.16912 | USD/yr |
| `duty` | 2.0363243 | kW |
| `product_temperature` | 350 | K |

## Where to go next

- [Core concepts](concepts.md) explains the handful of ideas behind the interface.
- [Coming from Aspen Plus](coming-from-aspen.md) finds the function for each block you know.
- [Distillation](distillation.md) and [Flowsheets and recycles](flowsheeting.md) build larger processes.
- [Optimization and economics](optimization.md) puts the derivatives to work.
- [Guides](guides.md) lists everything else by task.
