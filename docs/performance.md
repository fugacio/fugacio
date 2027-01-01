---
tags: [compile, JIT, slow, cache, speed, GPU]
description: What Fugacio compiles and when, how to reuse compiled code, and how the structured solvers keep large columns and plants fast.
api:
  - fugacio.sim.cases
---

# Performance

<p class="fg-lede" markdown>Most of the time you spend waiting is compilation, not arithmetic. This page shows how to compile once, how to keep the result, and which solver options matter for large problems.</p>

The structured solvers described here solve the same equations as their dense references, so a faster option never changes what counts as converged or accepted. For measured timings and memory use, see [Benchmarks](benchmarks.md).

## Compile-once kernels

JAX compiles a program the first time it sees a new structure. Fugacio arranges its calculations so that each structure compiles once:

| Kernel | Compiled once per | Reused when these change |
| --- | --- | --- |
| Unit operation | Package structure and kind of specification | Temperatures, pressures, duties, efficiencies, split fractions, and model parameters |
| Property-package solve, such as `flash_pt` | Method and static options | State and model parameters |
| Function that you call directly, such as `flash_lle`, `equilibrium`, or `solve_qp` | Array shapes, the kind of model, and options such as `tol` | States, compositions, matrices, and model parameters |
| Rigorous column | Stage count, components, condenser and reboiler types, kinds of specification, and the stages of feeds, side draws, and duties | Feed streams and specification values |
| Saved-case unit | Fixed settings of the unit | Bound parameter values, names, and the case itself |

A gradient compiles two more programs for each kernel, the first time you ask for it. They're the same ones whichever inputs you vary, so a second gradient with respect to something else is quick. The parameters of a property package are the exception: the first gradient with respect to one of them compiles its own.

An activity model of your own has to be a JAX pytree to be compiled. The functions accept any other model too, but they compile their loops again on every call.

A new structure compiles again. For example, a heater on `duty` is a different program from a heater on `t_out`, and so is a package with another component. Adding a unit or a tear to a `Flowsheet` rebuilds its graph but keeps the compiled units.

### Keep compiled code on disk

A new Python process starts with nothing compiled. To reuse programs across processes, notebooks, and command-line runs, turn on the persistent cache before the first calculation:

```python
from fugacio.sim import enable_compilation_cache

enable_compilation_cache()  # returns the directory
```

The cache goes in your user cache directory, unless you pass another one. The [command line](cli.md) uses the same cache on its own. Move the command line's cache with `--jax-cache DIR`, or with the environment variable `FUGACIO_JAX_CACHE`, which covers every command. Either one can also be `off`.

The cache is keyed by the JAX version, the backend, and the exact program, so it can't return a stale result. It stores every program and grows over time, and you can delete it whenever you like. XLA may log a long message about machine features for each program that it reads back. The message is harmless on the machine that wrote the cache, and setting `TF_CPP_MIN_LOG_LEVEL=3` before you start Python hides it. Pass `min_compile_time_s` to store only the slow ones. A warm cache saves time, but each compilation that still happens needs as much memory as before.

### Habits that avoid recompiling

- **Pass numbers as arguments.** A value captured in a new lambda looks like a new program to `jax.jit`.
- **Don't wrap a whole plant in `jax.jit`.** That fuses every unit into one large program. Fugacio already compiles the pieces, so call `Flowsheet.solve` or a [case study](process-cases.md) directly.
- **Keep the structure fixed in a loop.** Sweep operating values where you can. Each new stage count, feed stage, or component list compiles a new column.
- **Compile a tight loop.** An eager gradient of a single unit takes about 40 ms once it's compiled, and most of that is JAX's bookkeeping. If you need thousands of them, put `jax.jit` around the gradient.
- **Reuse the objects.** One `Flowsheet` or `CaseRunner` keeps its caches for as long as it lives.

## Run several studies at once

JAX's dense linear algebra comes from OpenBLAS, through SciPy. It starts more threads for matrices with a few dozen rows. If all cores are already busy, the threads wait for each other, and a solve that takes microseconds can take milliseconds. Before you start several processes on one machine, limit each of them to one thread:

```bash
export OPENBLAS_NUM_THREADS=1
```

Columns and sparse flowsheets rarely need it, because they work with small blocks. Predictive controllers and dense optimizations benefit most.

## Choose solver options

The defaults suit almost every case. Saved cases take their options through `SolverOptions`, which each run records:

```python
from fugacio.sim.cases import CaseRunner, SolverOptions
from fugacio.sim.cases.examples import example_case

runner = CaseRunner(
    example_case("depropanizer"),
    options=SolverOptions(
        recycle_method="anderson",
        column_solver="block",
        plant_solver="sparse",
    ),
)
structure = runner.diagnose_structure()
```

| Option | Default | Alternative | Use the alternative to |
| --- | --- | --- | --- |
| `column_solver` (`linear_solver` in `rigorous_column`) | `"block"` | `"dense"` | Cross-check a column |
| `plant_solver` (`linear_solver` in `EOFlowsheet`) | `"sparse"` | `"dense"` | Cross-check a small process |
| `recycle_method` | `"anderson"` | `"wegstein"`, `"newton"` | Handle an [unusual recycle](flowsheeting.md#tear-methods) |

`fugacio diagnose CASE` reports the size and sparsity of the systems that a case will solve, without solving them.

## Rigorous columns

In a column with \(C\) components, each stage has \(b = 2C + 1\) unknowns, and its equations involve only that stage and its neighbors. The condenser and reboiler specifications add a border of at most \(k = 2\) unknowns. The block solver uses this structure in two ways:

- **Assembly.** Stages that don't interact are differentiated together, so the Jacobian needs at most \(3b + k\) forward directions and \(k\) reverse directions, however many stages there are.
- **Elimination.** Orthogonal elimination goes through the stages once, so time and storage grow linearly with their number. It's as stable as a dense QR factorization, even in a tall column that makes nearly pure products.

| Column | Unknowns | Forward directions | Reverse directions |
| --- | ---: | ---: | ---: |
| 3 components, 16 stages | 114 | 23 | 2 |
| 3 components, 64 stages | 450 | 23 | 2 |

Every linear solve is checked against the original matrix, by its backward error and by its residual relative to each right-hand side. If a solve fails either check, its result is nonfinite, and the column reports a failure.

`result.solver_info()` describes the strategy and the direction counts.

## Whole flowsheets

A process Jacobian is sparse, because each unit depends only on its own inlets. Fugacio differentiates each unit once, assembles the small blocks, and factors the result with SciPy's SuperLU on the CPU. Factors are cached and reused for repeated right-hand sides and for the transposed system that reverse mode needs. [Process runtime](process-runtime.md) has the details.

A column's internal stages stay inside its own solver and don't enlarge the process matrix.

## Derivative studies

A sensitivity study or an optimization linearizes the plant once at each operating point, then applies that linearization in as many directions as it needs. With `derivative_mode="auto"`, it goes forward unless there are more than eight inputs for each output, because a backward pass through a plant takes several times as long as a forward one. Here, 24 inputs and one output take a single direction:

```python
from fugacio.sim.cases import sensitivities
from fugacio.sim.cases.examples import heater_bank_case

bank = CaseRunner(heater_bank_case(24))
study = sensitivities(bank, list(bank.parameters), ["duty"])

study.accepted                              # True
study.artifact["derivatives"]["directions"]  # 1
```

`derivative_batch_size` sets how many directions run at once. The default of 1 needs the least memory.

For your own numerical functions, `linearize` exposes the same reusable object:

```python
import jax.numpy as jnp
from fugacio.thermo.sensitivity import linearize

local = linearize(lambda x: jnp.sum(jnp.sin(x)), jnp.array([0.2, 0.5]))
local.value                          # 0.678
local.jvp(jnp.array([1.0, 0.0]))     # 0.980
local.vjp(jnp.array(1.0))            # [0.980, 0.878]
local.jacobian(mode="reverse")       # [0.980, 0.878]
```

The object belongs to one point and keeps the intermediate results for it. Delete it when you move on, to free that memory.

## Limit memory use

Compiling the derivative of a large plant can take several gigabytes. The [reference equations](reference-fluids.md) for steam and other pure fluids are longer than a cubic, so their gradients take longer to compile too. The first gradient through one `turbine` with `"iapws"` takes about 30 seconds and 1.5 GB, and through a steam cycle with reheat about 50 seconds and 2 GB. `steam_turbine` takes about 10 seconds. To optimize a single variable, a search without gradients, such as SciPy's `minimize_scalar`, avoids the cost.

If a study runs out of memory:

1. Keep `derivative_batch_size` at 1.
2. Pass `release_caches=True` to `sensitivities` or `optimize`. It clears JAX's in-memory caches between the baseline, the derivatives, and the final audit. Later phases may compile again, unless the persistent cache is on.
3. On Linux, set these variables before Python starts. They make the C library return freed compiler memory to the operating system:

    ```bash
    export MALLOC_ARENA_MAX=2
    export MALLOC_MMAP_THRESHOLD_=131072
    export MALLOC_TRIM_THRESHOLD_=131072
    ```

None of these changes the equations or the acceptance checks. The single largest compilation still sets the floor. The [benchmarks](benchmarks.md) give an idea of where that is.

JAX keeps every kernel it compiles until the process ends. A column with a new number of stages, set of components, or kind of specification adds about 300 MB. Columns, flowsheets, and optimizers release the old kernels if the process gets close to the number of memory maps that Linux allows, because XLA would otherwise stop the program. Anything you use again then compiles again, or loads from the [cache on disk](#keep-compiled-code-on-disk). A plant with several columns can need more maps than the default limit of 65,530, and then it compiles again at each design point. If a long study doesn't get faster after its second point, raise the limit with `sudo sysctl vm.max_map_count=262144`. To free the memory earlier, call `jax.clear_caches()`.

## Profile a case

`profile` measures a run and its derivatives, and saves the result as its own artifact:

```python
from fugacio.sim.cases import CaseWorkspace, profile

observed = profile(
    CaseRunner(example_case("heater")),
    parameters=["temperature"],
    metrics=["duty"],
    warm_repeats=2,
    workspace=CaseWorkspace(".fugacio-cases"),
)
```

It records first and repeated runs, linearizations, and Jacobian applications, along with the solver options and the environment. Results are synchronized before each timer stops. Peak memory is the high-water mark of the whole process, including compiled programs, so it isn't an allocation count for one phase.

From the command line, use `fugacio profile CASE REQUEST`. To time a study as it runs, pass a `PerformanceRecorder` to `sensitivities` or `optimize` as `recorder`.
