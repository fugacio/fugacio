---
description: The five ideas behind Fugacio's interface, from streams and property packages to solve reports.
---

# Core concepts

<p class="fg-lede" markdown>Fugacio has many functions but few ideas. Once you know what a stream, a property package, a unit, a flowsheet, and a solve report are, the rest of the library reads the same way. The [glossary](glossary.md) defines the engineering terms.</p>

## Three packages, one direction

--8<-- "figures/stack.html"

You can use `fugacio.thermo` alone as a property library, or `fugacio.sim` without the copilot. Import public names from the package root, as in `from fugacio.sim import flash_drum`.

## Streams carry the state

A `Stream` is a set of component flows with a temperature and a pressure. It's immutable: a unit takes streams and returns new ones.

```python
import jax.numpy as jnp
from fugacio.sim import Stream, enthalpy_flow

feed = Stream.from_fractions(
    ("propane", "n-butane"), jnp.array([0.6, 0.4]), flow=50.0, t=310.0, p=10e5
)
feed.n               # component flows, mol/s
feed.total           # 50.0
feed.z               # mole fractions
enthalpy_flow(feed)  # W
```

A stream also remembers how much of it is vapor when a unit has worked that out. That matters for pure fluids, since boiling water at 100 °C can be any mixture of liquid and steam. See [phase state](reliability.md#keep-a-streams-phase-state).

## Property packages answer two questions

A process calculation asks how a mixture splits into phases, and how much energy it holds. A **property package** answers both with one consistent model:

```python
from fugacio.sim import package_for

pkg = package_for(("ethanol", "water"), "nrtl")
x = jnp.array([0.4, 0.6])

pkg.flash_pt(355.0, 101325.0, x).beta             # vapor fraction
pkg.enthalpy(350.0, 101325.0, x, phase="liquid")  # J/mol
```

Pass a package, or just the name of a method, as `model=` to any unit that needs properties. If you don't, the unit uses Peng-Robinson, which suits hydrocarbons and light gases. [Property packages](property-packages.md) compares the methods.

## Units are functions

A unit operation is a function from streams and settings to a result. There's no hidden state, so a unit gives the same answer every time.

Units with one obvious answer return streams: `flash_drum`, `valve`, and `mix`. Others return a result that names each part, such as `heater(...).outlet` and `heater(...).duty`. Because units are functions, you can compose them, put them in a loop, or hand them to `jax.grad`.

## Flowsheets find the order

A `Flowsheet` connects units by stream name. When a stream loops back, the flowsheet picks a stream to guess, called the tear, and corrects the guess until the loop closes. Parameters go in one dictionary, so the converged plant is a function of its design variables.

There are [two ways to solve it](equation-oriented.md): one unit at a time, or all the equations together. Both use the same units and reach the same answer.

## Every solve has a report

An iterative calculation can fail, and Fugacio is built to tell you when it does. Each equation solver checks its own residual, and the result reaches you in one of three ways:

- **Call a unit directly**, and it raises an error that names the cause.
- **Ask for a value**, such as `pkg.bubble_pressure(...)`, and a failure is NaN.
- **Ask for a value with its report**, such as `pkg.bubble_pressure_with_info(...)`, and you get the best attempt with a status that explains it.

Convergence is only the first question. Fugacio keeps three claims apart:

| Claim | Question | Where to look |
| --- | --- | --- |
| Converged | Did the equations close? | [Solve reports](reliability.md#read-a-solve-report) |
| Accepted | Is the state stable, balanced, and within limits? | [Physical audits](reliability.md#accept-a-flowsheet-calculation) |
| Qualified | Does the model match independent measurements? | [Measured qualification](qualification.md) |

## Everything is a JAX program

Streams and property packages are JAX pytrees, so `jax.grad`, `jax.jit`, and `jax.vmap` work on functions that use them. Three habits help:

- **Use `jax.numpy` arrays** for anything you want to differentiate.
- **Expect the first call to be slow.** JAX compiles once per structure, and later calls with new numbers reuse the result.
- **Differentiate solved problems, not solvers.** You never need to unroll an iteration by hand. See [Differentiability](differentiability.md).
