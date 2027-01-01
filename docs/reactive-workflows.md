---
tags: [reactive distillation, reactive flash]
description: Share one set of reactions and kinetics between reactors, reactive flashes, columns, and saved process cases.
api:
  - fugacio.thermo
  - fugacio.sim
  - fugacio.sim.cases
---

# Reactive workflows

<p class="fg-lede" markdown>Define the chemistry once, as a reaction set. The same set then works in a reactor, a flash drum, a distillation column, or a saved case.</p>

If you're new to reactions in Fugacio, start with [Reactions and reactors](reactions.md).

## Define a reaction set

This set turns n-butane into isobutane in the vapor phase:

```python
import jax.numpy as jnp
from fugacio.sim import ReactionSet, ReferenceRate, Stream, reaction_reactor
from fugacio.thermo import Reaction

components = ("n-butane", "isobutane")
isomerization = Reaction(components, jnp.array([-1.0, 1.0]))

rate = ReferenceRate(
    k_forward=jnp.asarray(1.0), ea_forward=jnp.asarray(20_000.0),
    forward_orders=jnp.array([1.0, 0.0]),
    k_reverse=jnp.asarray(0.0), ea_reverse=jnp.asarray(0.0),
    reverse_orders=jnp.array([0.0, 1.0]),
    reference_temperature=jnp.asarray(400.0), detailed_balance=True,
)
kinetics = ReactionSet.from_reactions(
    isomerization, [rate], phase="vapor", rate_basis="activity",
    names=["isomerize"],
)
```

`from_reactions` checks that every element balances, that no reaction is a combination of the others, and that the rate coefficients have the right shape.

## Run a reactor

```python
feed = Stream.from_fractions(components, [0.7, 0.3], 10.0, 400.0, 1e6)

result = reaction_reactor(feed, kinetics, kind="cstr", volume=1.0, t_out=400.0)
result.extent    # [2.169] mol/s
result.outlet.z  # [0.4831, 0.5169]
result.duty      # -19937 W, the heat to remove
```

`reaction_reactor` is the function behind `equilibrium_reactor`, `cstr`, and `pfr`, which you choose with `kind`. A few details to know:

- Give either `t_out` or `duty`. If you leave out both, the reactor holds the inlet temperature.
- A positive `dp` is a pressure loss.
- A failed solve raises `ConvergenceError`. Use `check=False` to get the failed result back, and [read its report](reliability.md#read-a-solve-report).
- The contents must stay in the phase that the set declares. If they'd split, use a flash or a column.

The result also holds the balance errors and the profiles of composition, temperature, pressure, and rate. A stirred tank has two points, the inlet and the outlet. A plug-flow reactor has `2 * steps + 1` of them, packed where the profile is steep, and it solves the tube twice, at two step sizes, to estimate its own error. If that error is too large, increase `steps`.

## Choose rate units

The inputs to a rate law decide the units of its coefficients:

| `rate_basis` | Each input is | Coefficient units |
| --- | --- | --- |
| `"activity"` | Fugacity divided by 1 bar | mol/(m³ s) |
| `"normalized_concentration"` | Concentration divided by a reference that you choose | mol/(m³ s) |
| `"concentration"` | Concentration in mol/m³ | Depends on the reaction orders |

The first two are for `ReferenceRate`. The third is for `PowerLaw`, `MassActionReversible`, and `LHHW`, and it's available only in Python. Saved cases accept only the first two, so a coefficient's units are never in doubt.

### Keep the reverse rate consistent

With `detailed_balance=True`, the reverse rate is computed from the equilibrium constant, so the reaction stops at true equilibrium. It works with both bases of `ReferenceRate`, and needs reaction orders equal to the stoichiometric coefficients.

If you supply your own reverse coefficient instead, nothing ties it to thermodynamics. That's fine for an empirical fit inside its range, but don't extrapolate it.

### What an activity means here

The reference is the ideal gas at 1 bar:

\[
\ln a_i = \ln z_i + \ln \varphi_i + \ln \frac{P}{1\ \text{bar}}, \qquad
\ln K_r = -\frac{\Delta G_r(T)}{R T}
\]

For a liquid, this isn't the familiar \(x_i \gamma_i\), because it includes the fugacity of the pure liquid. Keep that in mind if you bring in coefficients from a paper.

The energy balance adds each component's heat of formation. [Reference fluids](reference-fluids.md) measure energy from a different zero, so they can't be used for reactions.

## React and separate together

`reactive_flash` solves chemical and phase equilibrium together in one drum. It takes one reaction, several, or a `ReactionSet`, and its pressure can't be higher than the feed's.

For a column, pass the reaction set and the reacting volumes to `rigorous_column`, or use its shortcut, `reactive_column`. A single volume applies to every stage except the two ends. To make a reboiler or a condenser react, give one volume per stage, from top to bottom. The [column solver](distillation.md) needs no assumption of constant flow, so reactions that change the number of moles are fine.

## Save a reactive process

A [saved case](process-cases.md) can hold reaction sets too. The `reactive-recycle` example sends unreacted butane back to a stirred reactor:

--8<-- "figures/pfd-reactive.html"

```bash
fugacio example reactive-recycle reactive-recycle.json
```

```bash
fugacio run reactive-recycle.json
```

A second example, `reactive-separation`, carries out the same reaction in the liquid on the stages of a six-stage column. Both use made-up kinetics, so they show the method and not the performance of a real catalyst.

Here the reactor volume is swept in Python:

```python
from fugacio.sim.cases import CaseRunner, sweep
from fugacio.sim.cases.examples import example_case

runner = CaseRunner(example_case("reactive-recycle"))
volumes = [{"value": v, "unit": "m3"} for v in (0.25, 0.5, 1.0, 2.0)]
study = sweep(runner, {"volume": volumes})

results = [run.to_dict()["metrics"] for run in study.runs]
[round(m["product_isobutane"]["value"], 2) for m in results]
# [4.38, 5.28, 6.3, 7.14]
```

Each doubling of the volume adds 0.8 to 1.0 mol/s of product. Whether that pays is a question for [an optimization with costs](process-cases.md#sweeps-sensitivities-and-optimization).

### Write the reactions in JSON

Define the sets under `reaction_sets`, and name one in each unit's `reaction_set` setting:

```json
{
  "isomerization": {
    "phase": "vapor",
    "rate_basis": "activity",
    "reactions": [{
      "name": "isomerize",
      "nu": [-1, 1],
      "rate": {
        "k_forward": {"value": 1, "unit": "mol/(m3 s)"},
        "ea_forward": {"value": 20000, "unit": "J/mol"},
        "reference_temperature": {"value": 400, "unit": "K"},
        "detailed_balance": true
      }
    }]
  }
}
```

The rate fields match `ReferenceRate`. An equilibrium reactor doesn't need rates, but every kinetic unit does. [Case units and settings](case-units.md) lists the settings of each unit.

You can use the results of a reaction as metrics:

| To measure | Expression |
| --- | --- |
| The extent of a reaction | `{"unit": "reactor", "property": "extent", "reaction": "isomerize"}` |
| How fast a component forms | `{"unit": "reactor", "property": "generation", "component": "isobutane"}` |
| The rate at one stage or step | `{"unit": "column", "profile": "reaction_rates", "stage": 3, "reaction": "isomerize"}` |

Stages count from 1. In a plug-flow reactor, `stage` is a point along the tube, from 1 to `2 * steps + 1`.

A run stores its kinetics as evidence, and it says plainly that they haven't been compared with measurements. An accepted run means that the balances close, not that the catalyst works.
