---
tags: [pinch, utility, heat exchanger network]
description: Find the minimum utilities for a set of streams, choose the approach temperature, and design a heat exchanger network that achieves both.
api:
  - fugacio.sim
---

# Heat integration

<p class="fg-lede" markdown>Hot streams need cooling, and cold streams need heating. Pinch analysis tells you how much they can do for each other before you draw a single exchanger.</p>

## Describe the streams

Pinch analysis needs only a few numbers for each stream: where it starts, where it has to end, and its heat capacity flow in W/K. This page uses one small problem with two hot streams and two cold ones:

```python
from fugacio.sim import make_heat_stream

streams = [
    make_heat_stream(20.0, 135.0, cp=2.0, name="C1"),
    make_heat_stream(170.0, 60.0, cp=3.0, name="H1"),
    make_heat_stream(80.0, 140.0, cp=4.0, name="C2"),
    make_heat_stream(150.0, 30.0, cp=1.5, name="H2"),
]
```

Give each stream its own name, so that you can find it in the network. Streams without one become `S1`, `S2`, and so on. A stream that cools down is hot, and one that warms up is cold. Temperatures here are in degrees Celsius. Any scale works for the energy targets, because they depend only on differences.

To take a stream from a flowsheet instead, use `heat_stream`. It works out the heat capacity flow from the change in enthalpy. Pass the property package of your flowsheet as `model`, or it uses Peng-Robinson:

```python
import jax.numpy as jnp
from fugacio.sim import Stream, heat_stream

product = Stream.from_fractions(
    ("n-hexane",), jnp.ones(1), flow=10.0, t=380.0, p=5e5,
)
heat_stream(product, t_target=300.0, name="H3").cp  # 2074 W/K
```

## Find the targets

Exchangers need a temperature difference to work. Choose the smallest one you'll accept, `dt_min`, and `pinch_analysis` finds the least heating and cooling that any network could need:

```python
from fugacio.sim import pinch_analysis

targets = pinch_analysis(streams, dt_min=10.0)
targets.hot_utility            # 20.0 W
targets.cold_utility           # 60.0 W
targets.heat_recovery          # 450.0 W
targets.hot_pinch_temperature  # 90.0 degrees C
```

--8<-- "figures/pinch.html"

The curves come closest at the *pinch*. It divides the problem in two: above it, the process only needs heat, and below it, the process only needs cooling. That gives three rules for a network that reaches the targets:

- Don't move heat across the pinch.
- Don't cool with a utility above it.
- Don't heat with a utility below it.

`composite_curves` returns the two curves in the figure. `grand_composite_curve` returns the net heat flow at each temperature, which shows where a cheaper utility, such as low-pressure steam, would do. Some problems have no pinch, because they need only heating or only cooling. `has_pinch` tells you, and the pinch temperatures are then NaN. The utilities of such a *threshold problem* don't depend on the approach until it's large enough for a pinch to appear. That's often the best approach to choose, because a smaller one takes more area and saves nothing.

The targets are differentiable. How much more steam does each extra degree of approach cost?

```python
import jax
from fugacio.sim import minimum_utilities

jax.grad(lambda dt: minimum_utilities(streams, dt)[0])(10.0)  # 4.5 W/K
```

## Choose the approach temperature

A small approach saves energy but needs large exchangers. A large one does the opposite. *Supertargeting* estimates the total annual cost for each approach before any network exists:

```python
from fugacio.sim import total_annual_cost_target

cost = total_annual_cost_target(streams, dt_min=10.0)
cost.area               # 0.0999 m^2
cost.units              # 7 exchangers, heaters, and coolers
cost.total_annual_cost  # $117.55 a year
```

`optimal_dt_min` searches for the cheapest approach, and `supertarget` returns the whole cost curve:

```python
from fugacio.sim import optimal_dt_min

best = optimal_dt_min(streams, bounds=(1.0, 40.0))
best.dt_min             # 5.56 K
best.total_annual_cost  # $104.25 a year
```

--8<-- "figures/supertarget.html"

The curve jumps because the number of exchangers is a whole number. `optimal_dt_min` therefore scans a grid first and refines the best point, instead of following the gradient. Plot the curve before you trust an optimum near a jump, because a small change in the streams can move it.

The area target assumes that heat flows straight down between the curves, and it uses the film coefficient `h` of each stream. Set those coefficients in `make_heat_stream` if you want a meaningful cost. The default is 500 W/(m²·K).

The costs here are tiny because the example's streams are. By default, heating comes from high-pressure steam and cooling from cooling water, for 8,000 hours a year. Each unit costs \(1200 A^{0.6}\) dollars for an area \(A\) in square meters, spread over 10 years at 10% interest. Every one of these is an argument. To use your own price, pass a `Utility` as `hot_utility` or `cold_utility`.

The price doesn't depend on whether a utility can do the job, so check that it's hot or cold enough:

```python
from fugacio.sim import utility_temperatures

limits = utility_temperatures(streams, dt_min=10.0)
limits.hot   # 103.3 degrees C
limits.cold  # 56.0 degrees C
```

These are the mildest temperatures that work. The hot utility can be colder than the hottest stream, because the streams above 103.3 °C heat each other. `UTILITIES` lists the `temperature` of each utility in kelvins. High-pressure steam, for example, condenses at 526 K.

By default, each utility stays at one temperature, just far enough from the streams to work. Give the real ones for a better area, as one temperature or as a pair of inlet and outlet temperatures:

```python
from fugacio.sim import area_target

area_target(
    streams, 10.0,
    hot_utility_t=180.0, cold_utility_t=(15.0, 25.0),
)  # 0.1012 m^2
```

## Design the network

`synthesize_network` tries to build a network that reaches the targets, using the pinch design method:

```python
from fugacio.sim import synthesize_network

network = synthesize_network(streams, dt_min=10.0)
network.feasible      # True
network.achieves_mer  # True: it reaches the minimum utilities
network.n_units       # 6

for e in network.exchangers:
    print(f"{e.kind:8} {e.hot} -> {e.cold}  {e.duty:5.0f} W")
```

```text
process  H1 -> C2    240 W
process  H2 -> C1     90 W
process  H1 -> C1     90 W
process  H2 -> C1     30 W
heater   HU -> C1     20 W
cooler   H2 -> CU     60 W
```

This network needs six units, one fewer than the target of seven. Above the pinch, H1 has exactly the 240 W that C2 needs, so one match finishes both streams. The target can't foresee a coincidence like that.

The method starts at the pinch, where temperatures are tightest, and works outward on each side. Each match runs until it finishes a stream or closes the approach to `dt_min`. Fugacio tries different orders of matches, keeps the one that needs the least extra utility, and then adds heaters and coolers for whatever is left.

### Split a stream

Some problems can't reach the targets unless a stream splits into parallel branches. Here, neither cold stream can take the heat of H on its own without closing the approach:

```python
from fugacio.sim import make_heat_stream

tight = [
    make_heat_stream(400.0, 300.0, 10.0, name="H"),
    make_heat_stream(290.0, 420.0, 6.0, name="C1"),
    make_heat_stream(290.0, 420.0, 6.0, name="C2"),
]
whole = synthesize_network(tight, dt_min=10.0, split=False)
whole.achieves_mer    # False
whole.hot_utility     # 1560.0 W

branched = synthesize_network(tight, dt_min=10.0)
branched.achieves_mer  # True
branched.hot_utility   # 560.0 W
[e.hot_fraction for e in branched.exchangers if e.hot == "H"]
# [0.4, 0.6]: the share of H in each branch
```

Fugacio splits streams only if the search without splits misses the target. It then looks for the network with the fewest units, with branches that leave at the same temperature. The result always respects the streams and the minimum approach. If you turn splits off, or if a very large problem has no answer within the search's limits, `achieves_mer` is false, and `hot_utility` shows how far the network is from the target.

### Check a network of your own

`verify_network` judges any network, whoever designed it. It follows each stream from its supply to its target, and checks the balance and the approach of every exchanger. For a split stream, give each branch its `hot_fraction` or `cold_fraction`. `problems` says what's wrong. This one cools H1 with C1 and forgets everything else:

```python
from fugacio.sim import Exchanger, HeatExchangerNetwork, verify_network

unit = Exchanger(
    "process", hot="H1", cold="C1", duty=230.0, area=0.05,
    t_hot_in=170.0, t_hot_out=93.3, t_cold_in=20.0, t_cold_out=135.0,
)
sketch = verify_network(HeatExchangerNetwork([unit], dt_min=10.0), streams)
sketch.feasible     # False
sketch.problems[0]  # "H1 ends at 93.3 instead of its target of 60"
```

## From targets to a flowsheet

A target assumes a constant heat capacity for each stream. Once you know which streams to match, model the exchangers rigorously with [`heat_exchanger`](flowsheeting.md#two-sided-heat-exchanger), which follows boiling and condensing. The [economizer example](flowsheeting.md#recover-heat-around-a-column) shows one inside a recycle.
