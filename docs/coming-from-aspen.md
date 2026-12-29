---
tags: [Aspen Plus, HYSYS, RadFrac, HeatX, Flash2, RStoic, DSTWU, stream table, mass flow, sensitivity]
description: Find the Fugacio function for each Aspen Plus block and property method, and see what works differently.
api:
  - fugacio.sim
---

# Coming from Aspen Plus

<p class="fg-lede" markdown>If you know Aspen Plus, you already know the engineering. This page translates the blocks and property methods, and points out what would otherwise surprise you.</p>

## Blocks

| Aspen Plus | Fugacio |
| --- | --- |
| Mixer, FSplit | `mix`, `splitter` |
| Heater | `heater`, with `t_out`, `duty`, or `vapor_fraction` |
| HeatX | [`heat_exchanger`](flowsheeting.md#two-sided-heat-exchanger) |
| Flash2 | `flash_drum` at a temperature, or `adiabatic_flash` at a duty |
| Flash3, Decanter | `three_phase_flash`, `decanter` |
| Sep | `component_separator` |
| DSTWU | `shortcut_column` |
| RadFrac | [`rigorous_column`](distillation.md), `absorber`, `stripper` |
| RStoic | [`stoichiometric_reactor`](reactions.md#reactors) |
| REquil | `equilibrium_reactor` |
| RCSTR, RPlug, RBatch | `cstr`, `pfr`, `batch_reactor` |
| Pump, Compr, Valve | `pump`, `compressor` or `turbine`, `valve` |

Flowsheeting tools have counterparts too:

| Aspen Plus | Fugacio |
| --- | --- |
| Tear stream, convergence block | Automatic. [Change the method](flowsheeting.md#tear-methods) or the tear if you need to |
| Design Spec | [`solve_design`](optimization.md#meet-a-design-specification) |
| Sensitivity | A Python loop, or a [`sweep`](process-cases.md#sweeps-sensitivities-and-optimization) of a saved case |
| Optimization, with constraints | [`optimize_flowsheet`, `minimize`](optimization.md#optimize-a-flowsheet) |
| Calculator | Any Python code |
| Data regression | [`fit_nrtl_binary`, `fit_measured_nrtl`](qualification.md) |
| Aspen Energy Analyzer | [`pinch_analysis`, `synthesize_network`](heat-integration.md) |
| Equation-oriented mode | [`EOFlowsheet`](equation-oriented.md) |

Fugacio has no electrolytes, solids, petroleum assays, or multistream exchangers. `three_phase_flash` and `decanter` need an activity model, and those don't cover light gases. So there's no three-phase flash for natural gas, condensate, and water.

## Property methods

| Aspen Plus | `package_for` |
| --- | --- |
| PENG-ROB | `"pr"` |
| RK-SOAVE | `"srk"` |
| IDEAL | `"ideal"` |
| NRTL, UNIQUAC | `"nrtl"`, `"uniquac"` |
| NRTL-RK | `"nrtl"` with `vapor="eos"` and `eos=RK`, from `fugacio.thermo` |
| UNIFAC, UNIF-DMD | `"unifac"`, `"dortmund"` |
| PC-SAFT | `"pcsaft"` |
| IAPWS-95 | `"iapws"` |

The equations match in kind, not in every parameter, so expect small differences. [Property packages](property-packages.md) helps you choose.

## What works differently

- **There's one set of cubic binary parameters.** Peng-Robinson and SRK share \(k_{ij}\) values that were fitted for Peng-Robinson, for 161 pairs. Any other pair gets zero, without an error. Pass `kij` to use your own.
- **Every unit takes its own package.** There's no global property method. Pass each unit a method, as in `model="nrtl"`, or it uses Peng-Robinson.
- **Units are SI, and flows are molar.** Pressure is absolute, in pascals. A [saved case](process-cases.md) accepts bar, °C, kmol/h, and [others](case-units.md#units).
- **Enthalpy starts from the ideal gas, not the elements.** Duties agree, but stream enthalpies don't. Reactors add the heats of formation themselves.
- **A side draw is a rate or a ratio.** `SideDraw(8, rate=5.0)` withdraws 5 mol/s from stage 8. With `ratio=0.25`, the draw is a quarter of the flow that goes on to the next stage, so it withdraws 20% of the liquid or vapor.
- **A failed block stops you.** Aspen Plus finishes with errors and leaves numbers in the results. Fugacio raises an error, or returns NaN.

Some things are the same: stage 1 is the condenser, and heat added to the process is positive.

## Everyday tasks

### Enter a feed in mass units

Divide the mass flow of each component by its molar mass:

```python
import jax.numpy as jnp
from fugacio.sim import Stream, flash_drum, package_for
from fugacio.thermo import get

components = ("propane", "n-butane", "n-pentane")
kg_per_hour = jnp.array([4000.0, 5000.0, 3000.0])
molar_mass = jnp.array([get(name).mw for name in components])  # g/mol

feed = Stream(
    n=kg_per_hour / 3.6 / molar_mass,  # mol/s
    t=jnp.asarray(330.0), p=jnp.asarray(8e5), components=components,
)
feed.total  # 60.64 mol/s
```

### Print a stream table

```python
from fugacio.sim import mass_flow

pkg = package_for(components)
vapor, liquid = flash_drum(feed, 330.0, 8e5, model=pkg)

streams = {"feed": feed, "vapor": vapor, "liquid": liquid}
print(f"{'':10}" + "".join(f"{name:>10}" for name in streams))
rows = {
    "T, °C": lambda s: s.t - 273.15,
    "P, bar": lambda s: s.p / 1e5,
    "kmol/h": lambda s: s.total * 3.6,
    "kg/h": lambda s: mass_flow(s) * 3600,
}
for i, name in enumerate(components):
    rows[name] = lambda s, i=i: s.z[i]
for label, value in rows.items():
    cells = [f"{value(s):10.3f}" for s in streams.values()]
    print(f"{label:10}" + "".join(cells))
```

```text
                feed     vapor    liquid
T, °C         56.850    56.850    56.850
P, bar         8.000     8.000     8.000
kmol/h       218.318   118.361    99.957
kg/h       12000.000  6130.310  5869.690
propane        0.416     0.550     0.257
n-butane       0.394     0.352     0.444
n-pentane      0.190     0.099     0.299
```

A [saved case](process-cases.md) writes this table for you, in its report.

### Run a sensitivity table

```python
for t in (320.0, 325.0, 330.0, 335.0):
    vapor, _ = flash_drum(feed, t, 8e5, model=pkg)
    print(f"{t:.0f} K  {vapor.total / feed.total:.1%} vapor")
```

```text
320 K  10.8% vapor
325 K  33.3% vapor
330 K  54.2% vapor
335 K  74.3% vapor
```

If you only need the slope at one point, `jax.grad` returns it exactly, without a table:

```python
import jax

def vapor_share(t):
    return flash_drum(feed, t, 8e5, model=pkg)[0].total / feed.total

jax.grad(vapor_share)(330.0)  # 0.0408 per K
```

## The JAX you need

- Write `import jax.numpy as jnp`, and use `jnp` where you'd use NumPy.
- `jax.grad(f)` returns a function that computes the derivative of `f`, for an `f` that returns one number.
- The first call compiles and takes seconds, or minutes for a gradient through a plant. Later calls take milliseconds.

[Core concepts](concepts.md#everything-is-a-jax-program) has the rest.
