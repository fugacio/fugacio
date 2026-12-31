---
tags: [number of stages, side draw, column, tray, stage, reflux, condenser, reboiler, absorber, stripper]
description: Solve rigorous distillation columns, absorbers, and strippers with energy balances on every stage and specifications imposed directly.
api:
  - fugacio.sim
---

# Rigorous distillation

<p class="fg-lede" markdown>`rigorous_column` solves every balance on every stage at once, together with your product specifications. Ask for a purity, and you get the reflux and duties that deliver it.</p>

## Solve a column

This column splits an equimolar benzene and toluene feed. The feed enters on stage 6 of 12, and the specifications fix the reflux ratio and the benzene recovery:

```python
import jax.numpy as jnp
from fugacio.sim import (
    ColumnFeed, Stream, recovery, reflux_ratio, rigorous_column,
)

feed = Stream.from_fractions(
    ("benzene", "toluene"), jnp.array([0.5, 0.5]),
    flow=100.0, t=365.0, p=1.013e5,
)
column = rigorous_column(
    [ColumnFeed(feed, stage=6)],
    n_stages=12,
    p=1.013e5,
    specs=[reflux_ratio(2.5), recovery("benzene", "distillate", 0.99)],
)

column.distillate.z          # [0.8793, 0.1207] benzene, toluene
column.bottoms.z             # [0.0114, 0.9886]
column.reboiler_duty / 1e6   # 6.183 MW
column.condenser_duty / 1e6  # -6.123 MW
```

Stages count from the top. Stage 1 is the condenser, and the last stage is the reboiler.

--8<-- "figures/column-profile.html"

The result holds the profiles behind this figure: `column.t`, `column.liquid_flow`, `column.vapor_flow`, and the composition of each phase on each stage. The flows aren't constant, because every stage has its own energy balance.

This feed is a liquid just below its boiling point. The column works out the state of a feed from its temperature and pressure. For a feed that's exactly at its boiling point, where a rounding error could change the phase, name the phase:

```python
from fugacio.sim import package_for

boiling = package_for(feed.components).bubble_temperature(feed.p, feed.z)
boiling.value  # 365.22 K
saturated = Stream.from_fractions(
    feed.components, feed.z, flow=100.0, t=boiling.value, p=feed.p,
    phase="liquid",
)
```

## Estimate the number of stages

`shortcut_column` gives a first estimate from the split you want, with the Fenske, Underwood, and Gilliland correlations. Suppose that 99% of each component should leave in its own product:

```python
from fugacio.sim import package_for, relative_volatility, shortcut_column

top = jnp.array([0.99, 0.01]) * feed.n
alpha = relative_volatility(
    package_for(feed.components), feed.t, feed.p, feed.z, ref=1,
)
estimate = shortcut_column(
    feed.z, top, feed.n - top, alpha, q=1.0, lk=0, hk=1,
)
estimate.n_min       # 10.4 stages, with all the liquid returned
estimate.r_min       # 1.36, with infinitely many stages
estimate.r           # 1.77, which is 1.3 times the minimum
estimate.n_stages    # 22.1
estimate.feed_stage  # 11.1 stages above the feed
```

`relative_volatility` compares each component with the one at position `ref`, which is toluene here. `lk` and `hk` are the positions of the light and heavy key components, the two that you want to separate. Other components can have a volatility between theirs. `q` is 1 for a feed of saturated liquid. The count includes the reboiler but not the condenser, so round it and add one for `rigorous_column`. To place the feed, round `feed_stage` and add two: one for the condenser, and one because the feed enters on the next stage down.

`alpha` here is the volatility at the feed. In a column with a wide range of temperatures, the geometric mean of the values at the top and the bottom is more accurate.

The number of stages is infinite at the minimum reflux, and NaN below it.

The estimate is close. With 23 stages and the feed on stage 13, the rigorous column needs a reflux ratio of 1.83 for the same split.

## Choose specifications

A condenser and a reboiler each leave one thing free, so a column with both needs exactly two specifications, and a column with only one of them needs one. Choose from these:

| Specification | What it fixes |
| --- | --- |
| `reflux_ratio(r)` | Reflux flow divided by distillate flow |
| `reflux_rate(flow)` | Reflux flow |
| `boilup_ratio(v)` | Vapor from the reboiler divided by bottoms flow |
| `distillate_rate(flow)`, `bottoms_rate(flow)` | A product flow |
| `purity(i, product, x)` | Mole fraction of component `i` in a product |
| `recovery(i, product, f)` | Share of component `i` in the feed that leaves in a product |
| `component_flow(i, product, flow)` | Flow of component `i` in a product |
| `stage_temperature(j, t)` | Temperature of stage `j` |
| `condenser_duty(q)`, `reboiler_duty(q)` | A duty in watts, negative for heat removed |

To set a purity that leaves out a solvent, fix the flow of the impurity instead. For acetone with 0.5% methanol, not counting the water, that's `component_flow("methanol", "distillate", acetone * 0.005 / 0.995)`, along with a recovery of acetone.

The products are `"distillate"`, `"bottoms"`, and `"draw:0"` for the first side draw. Give a component by its name, or by its position in the stream, counting from 0.

Some pairs can't work, such as a purity that the column can't reach at any reflux or two flows that don't add up. The solve then fails, and the error tells you what the closest column makes. Avoid setting both duties. The energy balance nearly fixes one from the other, so a small error in either one leaves no solution. Set one duty with a reflux ratio or a product rate instead.

A purity usually costs no more to solve than a reflux ratio, because both are simply equations in the same system. That also makes them differentiable. What does another point of purity cost in energy?

```python
import jax
from fugacio.sim import distillate_rate, purity

def reboiler_duty(target):
    column = rigorous_column(
        [ColumnFeed(feed, stage=6)], n_stages=12, p=1.013e5,
        specs=[distillate_rate(50.0), purity("benzene", "distillate", target)],
    )
    return column.reboiler_duty

reboiler_duty(0.95) / 1e6            # 4.98 MW
jax.grad(reboiler_duty)(0.95) / 1e8  # 0.547 MW for each percentage point
```

At 95%, each extra point costs about 11% more energy, and the price climbs quickly: 96% takes 5.67 MW, and 98% takes 10.0 MW.

## Build a more complex column

A column can have several feeds, side draws, and intermediate heaters or coolers, along with a pressure profile and a stage efficiency:

```python
from fugacio.sim import SideDraw, StageDuty, bottoms_rate, package_for

components = ("propane", "n-butane", "n-pentane")
light = Stream.from_fractions(
    components, jnp.array([0.6, 0.3, 0.1]), flow=60.0, t=300.0, p=10e5,
)
heavy = Stream.from_fractions(
    components, jnp.array([0.1, 0.4, 0.5]), flow=40.0, t=350.0, p=10e5,
)

column = rigorous_column(
    [ColumnFeed(light, stage=5), ColumnFeed(heavy, stage=10)],
    n_stages=16,
    p_top=9.0e5, p_bottom=9.3e5,
    side_draws=[SideDraw(stage=8, phase="liquid", rate=14.0)],
    stage_duties=[StageDuty(stage=12, duty=50e3)],
    efficiency=0.8,
    specs=[reflux_ratio(3.0), bottoms_rate(50.0)],
    model=package_for(components, "srk"),
)
column.distillate.z[0]       # 0.9766 propane
column.side_draws[0].z[1]    # 0.5772 n-butane
```

- The pressure changes linearly from `p_top` to `p_bottom`.
- A side draw has a set `rate` in mol/s. To let it follow the traffic in the column, give a `ratio` instead, which compares the draw with the flow that continues past the stage. Here, 151.5 mol/s of liquid leaves stage 8 and 137.5 continues, so `ratio=0.1018` gives the same draw. To draw off a share `f` of the liquid, pass `f / (1 - f)`.
- A stage duty is in watts, and positive means heat added.
- The efficiency is a Murphree vapor efficiency.

Each stage holds one vapor and one liquid. If a liquid would split in two, as with water and butanol, the column gives a warning that names the stages.

With `condenser="partial"`, the distillate leaves as vapor in equilibrium with the reflux. With `condenser=None` or `reboiler=None`, that end becomes an ordinary stage.

## Absorbers and strippers

An absorber has neither a condenser nor a reboiler, so it needs no specifications. Gas enters at the bottom and liquid at the top:

```python
from fugacio.sim import absorber

components = ("methane", "propane", "n-decane")
gas = Stream.from_fractions(
    components, jnp.array([0.9, 0.1, 0.0]), flow=100.0, t=300.0, p=20e5,
)
oil = Stream.from_fractions(
    components, jnp.array([0.0, 0.0, 1.0]), flow=60.0, t=300.0, p=20e5,
)
result = absorber(gas=gas, liquid=oil, n_stages=6, p=20e5)

result.distillate.n  # [83.59, 0.759, 0.0237] mol/s of treated gas
result.bottoms.n     # [6.41, 9.24, 59.98] mol/s of rich oil
```

The oil takes up 92% of the propane, and 7% of the methane comes with it.

To absorb a gas in water, use the `"henry"` method, which knows [how much of it dissolves](property-packages.md#gases-dissolved-in-water). This scrubber upgrades biogas to nearly pure methane:

```python
components = ("methane", "carbon dioxide", "water")
biogas = Stream.from_fractions(
    components, jnp.array([0.6, 0.4, 0.0]), flow=10.0, t=293.15, p=10e5,
)
water = Stream.from_fractions(
    components, jnp.array([0.0, 0.0, 1.0]), flow=1500.0, t=288.15, p=10e5,
)
result = absorber(
    gas=biogas, liquid=water, n_stages=8, p=10e5, model="henry",
)
result.distillate.z                       # [0.987, 0.0108, 0.0019]
1 - result.distillate.n[0] / biogas.n[0]  # 0.0462
```

The water also carries off 4.6% of the methane. With Peng-Robinson, the default, the product would still hold 39% CO2, because that equation hardly lets any gas dissolve in water.

`stripper` is the same column with the opposite purpose: its gas carries something out of the liquid. Here, live steam strips acetone from water:

```python
from fugacio.sim import stripper

components = ("acetone", "water")
waste = Stream.from_fractions(
    components, jnp.array([0.05, 0.95]), flow=100.0, t=350.0, p=101325.0,
)
steam = Stream.from_fractions(
    components, jnp.array([0.0, 1.0]), flow=20.0, t=374.0, p=101325.0,
)
result = stripper(
    gas=steam, liquid=waste, n_stages=4, p=101325.0, model="nrtl",
)
result.bottoms.z[0]     # 1.54e-05, so 15 ppm of acetone is left
result.distillate.z[0]  # 0.2497
```

A reboiler can make the stripping vapor instead. Leave out the condenser, feed the top stage, and give one specification, such as the boilup ratio. This column stabilizes a condensate by boiling its light components out:

```python
from fugacio.sim import ColumnFeed, boilup_ratio, rigorous_column

condensate = Stream.from_fractions(
    ("methane", "propane", "n-decane"),
    jnp.array([0.09, 0.23, 0.68]),
    flow=100.0, t=320.0, p=10e5,
)
result = rigorous_column(
    [ColumnFeed(condensate, stage=1)],
    n_stages=10,
    p=10e5,
    condenser=None,
    specs=[boilup_ratio(2.0)],
)
result.bottoms.z[1]   # 0.01235, so 1.2% of propane is left
result.reboiler_duty  # 6.673e+06 W
```

Such a column has a smallest boilup ratio. If the feed is colder than its boiling point, it condenses the first of the vapor, and below that ratio nothing leaves the top. The error then gives the smallest ratio that the column can have.

## Use a column in a flowsheet

A [flowsheet](flowsheeting.md) unit can return a column result directly. The outlets are the distillate, the bottoms, and any side draws, in that order, and the flowsheet keeps the column's duties and report. In an [equation-oriented](equation-oriented.md) flowsheet, use the `Column` block.

## How it's solved

The method is due to Naphtali and Sandholm. The unknowns are the liquid and vapor flow of every component on every stage, every stage temperature, and the condenser and reboiler duties. The equations are the material balances, the phase equilibrium, and the energy balances, plus your specifications. Newton's method solves them together to a scaled residual of \(10^{-9}\).

Newton's method needs a good starting point, and a column with tight purities is far from any guess. So the solver works its way there:

1. It estimates the product flows from your specifications, and a starting profile from a few bubble-point sweeps. A column without a condenser and a reboiler starts at the temperature that its feeds would reach if you mixed them, because a hot stripping gas hardly warms the liquid it meets.
2. It starts up a column with those product flows and a set reflux ratio. A real column settles into its steady state from almost any starting point, and the solver follows it there with implicit time steps that quickly grow into Newton steps.
3. It moves from that column to your specifications: at once if it can, or in stages if it can't. A purity or a stage temperature doesn't always change steadily with the product rate, though. If the stages stop short of your specification, and the other one sets the reflux ratio or a product rate, the solver searches from column to column until two of them have the target between them. A reboiled stripper with a set boilup ratio or duty searches for the product rate that gives it instead. A reacting column starts with only as much volume as its first profile can bear, and the volume grows along the way.

A reactive column can have several steady states at the same specifications, as real ones do. The solver returns the one that it reaches from a column with little reaction. If that branch of solutions ends before the full volume, the reaction takes off, as in a real column. The solver then starts from feeds that have already reacted, which make a hot column, and turns them into the real feeds. An exothermic reaction boils its liquid, so a small reflux ratio can leave more vapor than the condenser takes. No column meets such specifications, and the error gives the closest reflux ratio that works. To look for other steady states, start from the `warm_start()` of a different column, such as one with a larger volume.

Two more choices keep each step cheap and stable:

- The flows are solved as logarithms, so they stay positive, and a component can fall by many orders of magnitude from one end of the column to the other. Purities and recoveries are also compared on a logarithmic scale, so 99.99% is no harder than 90%.
- Each stage touches only its neighbors, so the Jacobian is a narrow band of blocks. The default `linear_solver="block"` uses that structure, checks its own result, and falls back to a dense solve if needed. [Performance](performance.md) has timings.

If a solve fails, `rigorous_column` raises an error that names the stage and the equation with the largest residual. With `check=False`, you get the best attempt and its `report`. [Reliability](reliability.md#when-a-solve-fails) suggests what to try next.
