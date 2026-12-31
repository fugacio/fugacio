---
tags: [NaN, convergence, residual, error, SolveReport]
description: What Fugacio does when a solve fails, how to read a solve report, and how to accept a result before you rely on it.
api:
  - fugacio.sim
  - fugacio.thermo
  - fugacio.thermo.implicit
  - fugacio.thermo.diagnostics
---

# Reliability

<p class="fg-lede" markdown>An iteration that stops isn't the same as an iteration that converged. Fugacio checks solutions independently, so that a failed solve doesn't pass for an answer.</p>

## The failure contract

Almost every equilibrium calculation comes in two forms:

- **The plain form** returns the value, or NaN if the solve failed.
- **The checked form**, whose name ends in `_with_info`, returns its best attempt with a `SolveReport`. If the solve failed, the derivatives are NaN, so an optimizer can't act on them by mistake.

```python
import jax
import jax.numpy as jnp
from fugacio.sim import package_for

pkg = package_for(("methane",))
x = jnp.array([1.0])

pkg.bubble_pressure(330.0, x).value  # nan

solved = pkg.bubble_pressure_with_info(330.0, x)
solved.report.to_dict()["status"]    # "trivial"
```

Methane can't boil at 330 K, because that's far above its critical temperature of 190.6 K. The iteration did settle, but on two identical phases, and the report calls that `"trivial"`.

A failed solve doesn't prove that no answer exists, though. If a bubble- or dew-point iteration collapses, the solver searches for the edge of the two-phase region and tries again from there. That search covers a finite grid, so very close to a mixture's critical point, or to the highest pressure at which the liquid boils, it can still miss an answer. A [flash](phase-equilibrium.md) at a few pressures settles the question.

Unit operations go one step further, because a failed unit in a flowsheet needs attention right away:

- **Called normally**, a unit raises an error that names the cause. You get a `ConvergenceError` for a failed solve and a `ValueError` for a request that breaks an operating limit.
- **Inside compiled code**, such as `jax.jit` or an optimizer, nothing can raise. The outlets are NaN, and the unit's `report` records why.

<!-- docs-test: raises ValueError -->
```python
from fugacio.sim import Stream, valve

feed = Stream.from_fractions(
    ("methane", "propane"), jnp.array([0.9, 0.1]), flow=10.0, t=300.0, p=20e5,
)
valve(feed, 30e5)
# ValueError: valve: a unit without shaft work can't raise pressure
```

```python
jax.jit(lambda p: valve(feed, p).t)(30e5)  # nan
```

The operating limits are the ones you'd expect. A valve, mixer, drum, or turbine can't raise the pressure, and a pump or compressor can't lower it. A column feed needs at least the pressure of its stage. A pump can't take in vapor, and split fractions must lie between 0 and 1 and add up to 1.

Some results are right as far as they go, but come with a caveat, such as a liquid that would split again, a time step that's too long, or a temperature of 25 K that was probably meant in °C. Those give a warning, and every warning from Fugacio is a `FugacioWarning`. To treat them all as errors, call `warnings.simplefilter("error", FugacioWarning)`.

Columns, reactors, and heat exchangers follow the same contract. Where a unit accepts `check=False`, it returns its best attempt for you to diagnose, so look at its `report` before you use the numbers.

## Read a solve report

```python
from fugacio.thermo import newton_system_with_info, require_converged

result = newton_system_with_info(
    lambda x, target: x**2 - target,
    jnp.array([4.0]),
    jnp.array([1.0]),
    lower=jnp.array([0.0]),
)
result.value  # [2.0]

report = result.report.to_dict()
report["status"]      # "converged"
report["iterations"]  # 5
```

A report also holds the largest scaled residual, the size of the last step, and the index of the worst equation. `require_converged` raises a readable error if the solve failed. The status is one of these:

| Status | Code | Meaning |
| --- | --- | --- |
| `CONVERGED` | 0 | The residual passed an independent check |
| `MAX_ITERATIONS` | 1 | The iteration limit came first |
| `NONFINITE` | 2 | A NaN or an infinity appeared |
| `SINGULAR` | 3 | A linear system had no unique solution |
| `STALLED` | 4 | The residual stopped decreasing |
| `INVALID_INPUT` | 5 | The request breaks an operating limit or isn't valid |
| `INFEASIBLE` | 6 | No physical state meets the request |
| `OUT_OF_DOMAIN` | 7 | The request makes sense, but lies outside the model |
| `TRIVIAL` | 8 | Two phases that should differ became identical |

To apply the same rules to your own calculation, use `nan_unless_converged(value, report)`. To accept a solution on a condition of your own, use `gate_derivative(value, valid)`, which keeps the value and makes its derivative NaN unless `valid` is true. Pass it the inputs of your calculation as well, as `gate_derivative(value, valid, inputs)`. Without them, a `jnp.where` inside the calculation can turn the NaN back into a zero in reverse mode.

### Root finders

You can build on the same solvers:

| Problem | Solver |
| --- | --- |
| Several equations, with optional bounds | `newton_system_with_info` |
| One equation, with a sign change on a known interval | `bracketed_root_with_info` |
| One equation that rises through zero, undefined over part of the interval | `scanned_root_with_info`, which first scans `points` values |

Bounds guide the search. They don't replace an equation. A bracketed solve fails if the ends have the same sign, or if the sign changes at a pole instead of a root.

## Test for phases you didn't ask for

A vapor-liquid flash considers one vapor and one liquid. If a mixture really forms two liquids, the flash can converge perfectly to the wrong answer. A [stability test](phase-equilibrium.md#test-phase-stability) finds these cases, and several parts of Fugacio run one for you:

- `flash_drum` warns when an outlet is unstable. It also warns when its vapor is really a second liquid, which can happen with an equation of state above the bubble pressure. `flash_drum_checked`, from `fugacio.sim.acceptance`, audits both outlets, and its `check()` raises an error.
- `rigorous_column` warns when the liquid on a stage would split, and names the stages. Its equations allow only one liquid, so don't trust the result there.
- `flash_lle` and `decanter` test a liquid before they split it, and test the product too, so three liquids give an error instead of a wrong pair. `decanter` also warns if a product would boil.
- `flash_pt_checked` from `fugacio.thermo.acceptance`, `audit_stream` from `fugacio.sim.acceptance`, and flowsheet audits reject an unstable state and explain why.

## Keep a stream's phase state

Temperature and pressure don't fully describe a pure fluid that's boiling, because its vapor fraction can be anything. A `Stream` therefore carries its vapor flows, `vapor_n`, as well as its total flows. Units pass that information on, so wet steam stays wet:

```python
from fugacio.sim import splitter

steam = package_for(("water",), "iapws")
wet = Stream.from_ph(("water",), jnp.ones(1), 2.0, 1e5, 25_000.0, model=steam)
wet.vapor_n / wet.n    # [0.4298]

first, second = splitter(wet, jnp.array([0.3, 0.7]))
first.vapor_n / first.n  # [0.4298]
```

Create a stream from enthalpy with `Stream.from_ph` or from entropy with `Stream.from_ps`. For a saturated stream, `Stream.from_fractions(..., phase="liquid")` or `phase="vapor"` picks the side.

For the same reason, you can't heat a pure fluid *to* its boiling point and expect one answer. `heater(feed, t_out=...)` raises an error at exactly the saturation temperature. Give it a `vapor_fraction` or a `duty` instead.

A stream doesn't remember which package made it, so use the same package throughout an energy balance. A package built by name rejects a stream whose components are in another order, and `stream.reordered(components)` fixes the order. A package built from raw arrays can't check that, so keep its order aligned yourself.

## Accept a flowsheet calculation

`Flowsheet.solve` raises an error if anything failed. `solve_with_info` returns the whole picture instead:

<!-- docs-test: only
from fugacio.sim import Flowsheet, flash_drum
fs = Flowsheet(model=package_for(("methane", "propane")))
fs.feed("feed", feed)
fs.unit("drum", lambda s, th: flash_drum(s, th["T"], 20e5), inputs=("feed",), outputs=("gas", "liquid"))
parameters = {"T": 250.0}
-->
```python
result = fs.solve_with_info(parameters)
result.converged  # True: every unit and recycle converged
result.accepted   # True: every stream also passed its physical audit

for name, report in result.reports.items():
    print(name, report.to_dict()["status"])

result.check()    # raises an error if anything above failed
```

A unit that fails has NaN outlets in `result`, and its report is listed under `unit:` and its name, before the recycle that it stopped. In a recycle, one failed trial isn't the end. The solver backs away from it and tries a shorter step.

The physical audit runs when the flowsheet has a package: `Flowsheet(model=pkg)`. That package is only for the audit, so pass `model=pkg` to each unit too. It checks each solved stream for equilibrium, stability, and the range of the model's parameters. `result.audits` holds the details. The audit runs once, after the recycles converge, so it doesn't slow them down.

An [equation-oriented](equation-oriented.md) solve reports in the same way, and its errors name the block equation or design specification that failed.

Early in a recycle, a heat exchanger may be asked for more than the second law allows. With `check=False`, it returns the best it can do, with its `report` marked infeasible, so the recycle can continue. The flowsheet's `check()` still raises an error if the last pass is infeasible.

## When a solve fails

Work through these in order:

1. **Read the report.** The status and the worst equation often name the problem. `INFEASIBLE` or `OUT_OF_DOMAIN` means that no amount of iteration will help. If a heater, valve, mixer, or machine doesn't converge for a mixture that forms two liquids, the outlet may hold a vapor and both liquids, which the energy balance of a vapor and one liquid can't reach. Test the feed with `pkg.stability`.
2. **Give it a better start.** Pass `guess=previous.streams` to a flowsheet, or `guess=column.warm_start()` to a column. An equation-oriented flowsheet reuses its last solution automatically.
3. **Move there gradually.** If one set of conditions works and another doesn't, `solve_path` steps from the first to the second, and shortens its steps when one fails:

    ```python
    path = fs.solve_path({"T": 250.0}, {"T": 230.0})
    path.check()
    endpoint = path.value
    ```

    To differentiate the result, solve once more at the end point with the accepted state as the guess. The path itself isn't differentiable.

4. **Check the specification.** `EOFlowsheet.degrees_of_freedom()` counts equations and unknowns. `EOFlowsheet.diagnose(...)` reports the rank of the Jacobian, any empty equations, and any variables that nothing determines. If the rank is below the number of unknowns, some equations conflict or repeat.

`continuation_solve` applies the same gradual approach to a solver of your own. A [column](distillation.md#how-its-solved) already does this by itself.

## When a derivative doesn't exist

A small residual proves that the solution is right. It doesn't prove that the solution changes smoothly. The derivative is undefined where a phase appears or disappears, where a constraint starts or stops being active, and where two solutions merge. [Differentiability](differentiability.md) explains how Fugacio handles each case.

A small gradient doesn't prove that an optimum is the best one, either. Start an optimization from several points if you suspect more than one.

## Plant-level tests

The test suite solves complete processes and checks their overall material and energy balances from the outside:

| Process | What the tests check |
| --- | --- |
| Hydrodealkylation of toluene with a hydrogen recycle | Carbon and hydrogen balances, heat of reaction, furnace and cooler duties, and benzene recovery |
| Depropanizer with feed preheat | Product specifications, energy balances, and sensitivities against finite differences |
| Ethanol and water column with an economizer | NRTL inside a recycle, heat recovery, and the energy balance of the whole train |
| Steam that condenses and boils again | Vapor quality through every unit, on Peng-Robinson and IAPWS-95 |

```bash
cd packages/fugacio-sim
uv run pytest tests/test_plants.py tests/test_utility_reliability.py
```

CI runs them on every pull request. The first run takes several minutes, because the solvers have to compile.
