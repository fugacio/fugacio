---
description: How Fugacio represents a process, solves it sequentially or simultaneously, and assembles sparse derivatives.
api:
  - fugacio.sim
  - fugacio.sim.numerics
---

# Process runtime

<p class="fg-lede" markdown>Flowsheets, saved cases, the command line, and the copilot all run on the same engine. This page explains what it does, for readers who want to extend it or get the most speed out of it.</p>

You don't need any of this to use Fugacio. Start with [Flowsheets and recycles](flowsheeting.md).

## A process is a graph

`ProcessGraph` holds units connected by named streams. It checks that every stream has one source and that every input exists. It then finds the groups of units that depend on each other and picks the streams to tear.

`CompiledGraph` adds the numerical layout: which components each stream carries, and which unit outputs depend on which inputs. It holds no operating point. Feeds, parameters, and property packages all remain inputs, so changing them doesn't trigger a recompile.

Each stream between units has \(2C + 2\) numbers for \(C\) components: the total and vapor flow of each component, the temperature, and the pressure. The vapor flows matter because a boiling pure fluid isn't defined by its temperature and pressure alone.

The equations say that each stream equals what its unit produces:

\[
x_{\text{out}} - \mathrm{unit}(x_{\text{in}}, p) = 0
\]

Whatever happens inside a unit stays inside it. A column solves its own stages and contributes only its outlet streams.

## Two ways to solve it

```python
import jax.numpy as jnp
from fugacio.sim import Flowsheet, Stream, flash_drum, heater

feed = Stream.from_fractions(
    ("methane", "propane"), jnp.array([0.6, 0.4]), flow=100.0, t=300.0, p=20e5,
)
fs = Flowsheet()
fs.feed("feed", feed)
fs.unit(
    "cooler", lambda s, th: heater(s, t_out=th["t"]),
    inputs=("feed",), outputs=("cold",),
)
fs.unit(
    "drum", lambda s, th: flash_drum(s, th["t"], 20e5),
    inputs=("cold",), outputs=("gas", "liquid"),
)

fs.solve({"t": 250.0}, strategy="sequential")["liquid"].total    # 36.97 mol/s
fs.solve({"t": 250.0}, strategy="simultaneous")["liquid"].total  # 36.97 mol/s
```

**Sequential**, the default, runs the units in order and iterates on each group that contains a recycle. It uses Anderson acceleration unless you choose [another](flowsheeting.md#tear-methods).

**Simultaneous** starts from one pass through the units. It then applies Newton's method to all the connections at once, and shortens any step that doesn't reduce the error.

Both satisfy the same equations and have the same derivatives. In a saved case, they're called `sequential` and `eo`.

An ordinary solve iterates in Python and calls the compiled code of each unit. That way, a recycle iteration never compiles the whole plant as one program. If you wrap the solve in `jax.jit`, JAX does compile it as a whole, which can take a long time for a plant with columns.

## Derivatives

At the solution, Fugacio linearizes each unit once, around its inlet streams. Those small blocks form a large sparse matrix \(A\), and every derivative of the plant comes from a linear system in it:

\[
A\,dx = -\frac{\partial F}{\partial p}\,dp
\]

Reverse mode solves the transposed system. The iterations that led to the solution play no part, and neither does the starting guess.

Because the work is done unit by unit, a larger plant doesn't make each column's derivative more expensive. A study can keep the linearization and reuse it for many directions.

## The sparse solver

Sparse systems are factorized on the CPU by SuperLU, through SciPy, even if the rest of your calculation runs on an accelerator.

- **Every solution is checked.** If the system is singular or the answer is inaccurate, the result is NaN. There's no silent fallback to another solver.
- **Factorizations are reused.** The last eight are kept, up to 64 MiB. A new right-hand side or a transposed solve reuses them, and any change to the matrix makes a new one. `clear_factor_cache` in `fugacio.sim.numerics` releases them.
- **A dense solver is there for comparison.** Choose it with `SolverOptions(plant_solver="dense")` in a case, `--plant-solver dense` on the command line, or `linear_solver="dense"` on an `EOFlowsheet`.

## Design specifications in saved cases

A design specification in a [case](process-cases.md) adds one unknown and one equation to the same system. The plant and its specifications converge together, so there's no outer loop that solves the whole plant for each guess. Each adjusted variable stays within its bounds. If a target can't be reached inside them, the specification is reported as failed, and the best state is kept for you to inspect.

## Evidence

Every saved run records its solve reports and the structure of its graph under `checks.numerical.process_graph`. `fugacio diagnose CASE` adds the calculation order and describes each column, without solving anything.

A structural check can prove that a problem is badly posed. It can't prove that it's well posed, because two equations may still turn out to say the same thing at the solution. The run's [acceptance checks](process-cases.md) decide whether to trust the answer.

## Write your own equations

`ResidualGraph` accepts blocks of equations that you define. Each block lists the unknowns it uses, the number of equations it adds, and a function that evaluates them. In total, there must be as many equations as unknowns.

List every unknown that a block can *ever* depend on. If a derivative happens to be zero at one operating point, that doesn't mean it's zero everywhere. A custom block in an `EOFlowsheet` is assumed to depend on everything unless it says otherwise.
