---
tags: [JSON, sweep, sensitivity, workspace, report]
description: Save a whole process in one JSON file, then run, sweep, differentiate, optimize, and replay it with a full record of every result.
api:
  - fugacio.sim.cases
  - fugacio.sim
---

# Saved process cases

<p class="fg-lede" markdown>A case holds a complete process in one readable file. Anyone can run it, and every result comes with a record of how it was made and what was checked.</p>

Use a case when a calculation has to be shared, repeated, or defended. For quick work in Python, a [flowsheet](flowsheeting.md) is simpler. Both run on the same engine.

## Run a case

Fugacio comes with several example cases. This one lets down a rich natural gas from 90 bar to 25 bar and collects the liquid that condenses:

--8<-- "figures/pfd-jt.html"

```bash
fugacio example jt-separator jt-separator.json
```

```bash
fugacio run jt-separator.json
```

The report lists every check, then the metrics, a table of the streams, and the heat and work of each unit. The same run in Python:

```python
from fugacio.sim.cases import CaseRunner, CaseWorkspace, ProcessCase
from fugacio.sim.cases.examples import example_case

example_case("jt-separator").save("jt-separator.json")

case = ProcessCase.load("jt-separator.json")
runner = CaseRunner(case)
baseline = runner.run(check=True)

metrics = baseline.to_dict()["metrics"]
metrics["separator_temperature"]["value"]  # 262.61 K
metrics["butane_recovery"]["value"]        # 51.01 %
```

`run(check=True)` raises `CaseAcceptanceError` if any check fails, and the error carries the complete run. Without `check=True`, a failed run is returned for you to look at.

To change a parameter for one run, pass it in, or use `--set "letdown_pressure=20 bar"` on the command line. The case itself never changes. A parameter that a [specification](#specifications) adjusts can't be set this way:

```python
deeper = runner.run({"letdown_pressure": {"value": 20, "unit": "bar"}})
```

### Keep the results

A workspace is a folder that stores cases, runs, and studies. The command line uses `.fugacio-cases` unless you pass `--workspace`:

```python
workspace = CaseWorkspace(".fugacio-cases")
workspace.save_run(baseline)
baseline.run_id  # a hash of the run's contents
```

Use the ID to work with a stored result:

| Command | What it does |
| --- | --- |
| `fugacio inspect ID` | Checks that the file is intact, then prints its report |
| `fugacio compare BASELINE_ID CANDIDATE_ID` | Shows what changed between two runs |
| `fugacio replay RUN_ID` | Solves the case again with its recorded settings, and saves the new run |

To check that a replay matches the original, compare the two runs. See [Command line](cli.md) for every option, and for the exit codes to use in a script.

## Write a case

The best way to start is to export an example and change it. A case has these parts:

| Field | Contents |
| --- | --- |
| `schema_version`, `name`, `description` | What the case is |
| `components` | Component names, in the order used everywhere else |
| `property_package` | The [method](property-packages.md) and its options |
| `parameters` | Named values that you can vary, with bounds |
| `feeds` | Flow, composition, pressure, and temperature or enthalpy |
| `units` | The unit operations and their settings |
| `metrics` | The results you care about |
| `specifications` | Targets to meet by adjusting a parameter |
| `reaction_sets` | Reactions and kinetics, for [reactive processes](reactive-workflows.md) |
| `economics` | Prices, operating hours, and capital assumptions |

This is a complete case, which flashes a feed at a pressure that you can vary:

```json
{
  "schema_version": 1,
  "name": "drum",
  "components": ["propane", "n-pentane"],
  "property_package": {"method": "pr"},
  "parameters": {
    "pressure": {"value": 5, "unit": "bar", "lower": 3, "upper": 9}
  },
  "feeds": {
    "feed": {
      "flow": {"value": 100, "unit": "kmol/h"},
      "z": [0.5, 0.5],
      "pressure": {"value": 10, "unit": "bar"},
      "temperature": {"value": 60, "unit": "degC"}
    }
  },
  "units": [
    {
      "name": "drum",
      "kind": "flash",
      "inlets": ["feed"],
      "outlets": ["vapor", "liquid"],
      "settings": {
        "p": {"parameter": "pressure"},
        "duty": {"value": 0, "unit": "W"}
      }
    }
  ],
  "metrics": {
    "vapor_flow": {
      "expression": {"stream": "vapor", "property": "flow"},
      "unit": "kmol/h"
    }
  }
}
```

Every quantity with a dimension states its unit, and a setting can refer to a parameter by name. `z` holds the mole fractions of the feed, in the order of `components`. The bounds of a parameter are in its own unit.

[Case units and settings](case-units.md) lists every kind of unit, its settings, and the accepted units of measure.

The file is data, not code. Fugacio rejects unknown fields, duplicate keys, values that aren't finite, and anything executable. `fugacio validate CASE` checks a file without solving it.

Each stream has one source and at most one destination, so use a splitter to send a stream two ways. Recycles are fine.

A case has one property package, and each of its streams has at most one liquid phase. For a [decanter](phase-equilibrium.md), a different package on each side of an exchanger, or a unit of your own, write a [flowsheet](flowsheeting.md) in Python.

### Metrics

A metric is an expression with a display unit. It can refer to a stream, a unit, a column stage, a parameter, or another metric:

```json
{
  "reboiler_duty": {
    "expression": {"unit": "column", "property": "reboiler_duty"},
    "unit": "MW"
  },
  "purity": {
    "expression": {
      "stream": "distillate",
      "property": "mole_fraction",
      "component": "propane"
    },
    "unit": "%"
  }
}
```

These are the results to choose from:

| Part | Expression | Results |
| --- | --- | --- |
| Stream | `{"stream": NAME, "property": ...}` | `temperature`, `pressure`, `flow`, `mass_flow`, `vapor_fraction`, `enthalpy_flow`, `molar_enthalpy`, and with a `component`, `mole_fraction` and `component_flow` |
| Any unit | `{"unit": NAME, "property": ...}` | `heat`, `work` |
| Column | The same | `condenser_duty`, `reboiler_duty`, `reflux_ratio`, `boilup_ratio` |
| Heat exchanger | The same | `duty`, `ua`, `area`, `lmtd`, `min_approach`, `approach_hot_end`, `approach_cold_end` |
| Compressor, turbine | The same | `ideal_work` |
| Column stage | `{"unit": NAME, "profile": ..., "stage": 1}` | `t`, `p`, `liquid_flow`, `vapor_flow`, and with a `component`, `x`, `y`, and `k` |
| Plant | `{"plant": ...}` | `heat`, `work`, `heating`, `cooling`, `electricity`, `recovered_power`, and with `economics`, `annual_cost`, `annual_utility_cost`, `annualized_capital`, and `installed_capital` |

A temperature that you calculate from other quantities, such as a duty over a UA, is a difference, so give it a unit such as `delta_K`.

Stage 1 is the condenser, so `{"unit": "column", "profile": "t", "stage": 1}` is its temperature. Reactors have [a few more](reactive-workflows.md).

Expressions can also use arithmetic: `add`, `subtract`, `multiply`, `divide`, `negate`, `abs`, `square`, `min`, and `max`. Dimensions are checked, so you can't add a pressure to a flow.

### Specifications

A specification adjusts one bounded parameter until one metric reaches its target:

```json
{
  "name": "target_duty",
  "parameter": "temperature",
  "metric": "duty",
  "target": {"value": 2.5, "unit": "kW"},
  "tolerance": {"value": 0.001, "unit": "W"}
}
```

Several specifications are solved together with the plant. If a target can't be met within the bounds, the run fails and says so.

## Sweeps, sensitivities, and optimization

A study runs a case many times and records every run. Sweep a parameter to see its effect:

```python
from fugacio.sim.cases import optimize, sensitivities, sweep

pressures = [{"value": bar, "unit": "bar"} for bar in (15, 20, 25, 40)]
study = sweep(runner, {"letdown_pressure": pressures}, workspace=workspace)

results = [run.to_dict()["metrics"] for run in study.runs]
[round(m["butane_recovery"]["value"], 1) for m in results]
# [52.3, 53.2, 52.6, 46.3]
```

--8<-- "figures/jt-sweep.html"

The recovery peaks near 20 bar. Below that, the gas gets colder, but the lower pressure keeps more butane in the vapor.

`sensitivities` computes exact derivatives and then checks each one against two independent runs. `optimize` searches for the best parameters within their bounds, subject to constraints. This one uses the small heater example:

```python
heater = CaseRunner(example_case("heater"))

slopes = sensitivities(heater, ["temperature"], ["duty"], workspace=workspace)
slopes.accepted  # True

design = optimize(
    heater,
    ["temperature"],
    "annual_cost",
    constraints=[{
        "metric": "product_temperature",
        "lower": {"value": 360, "unit": "K"},
        "tolerance": {"value": 1e-5, "unit": "delta_K"},
    }],
    workspace=workspace,
)
design.accepted  # True
```

From the command line, put the same arguments in a JSON file. The command prints each design or point as it finishes, and then tables of the results, which `study.markdown()` returns in Python. To follow a study in Python, pass `progress=print`.

```bash
fugacio sweep jt-separator.json sweep-request.json
```

```json
{
  "grid": {
    "letdown_pressure": [
      {"value": 15, "unit": "bar"},
      {"value": 25, "unit": "bar"}
    ]
  }
}
```

The repository has [requests for every kind of study](https://github.com/fugacio/fugacio/tree/main/examples/process-cases).

A study is accepted only on evidence:

- **A sweep** keeps its failed points and marks them. It never drops them.
- **A sensitivity** must agree with its two check runs. It's rejected at a bound, or if a stream changes phase between the two runs.
- **An optimum** must satisfy its constraints when it's solved again from a cold start, and the final process must pass every check. The optimizer's own claim of success isn't enough. The result is a local optimum. Each constraint under `feasibility`, and each entry of `active_bounds`, has a shadow price: how fast the best objective changes as you move that limit. The optimizer also keeps every unit within its pressure limits, such as a separator that can't be above the pressure of its feed, and the result names the ones that hold the design back.

## What a run checks

| Check | What it covers |
| --- | --- |
| Numerical | Every solve converged, and each unit reproduces its outlets |
| Physical | Material and energy balances, elements, phase equilibrium, and stability |
| Operating limits | Valves lower the pressure, pumps get liquid, and so on |
| Bounds and specifications | Parameters stay in range, and targets are met |
| Metrics | Every metric has a finite value |
| Economics | Equipment sizes lie within the range of the cost correlations |

A run also records where each parameter came from and which ranges are known. Passing these checks means the calculation is sound. It doesn't mean that the property model matches your mixture, which is a question for [measured qualification](qualification.md).

Some units imply equipment that isn't modeled. An isothermal flash, for example, needs heat from somewhere. The report states that heat, so that you can decide how to supply it.

### Costs

Heating and cooling are added up separately, so a condenser never cancels out a reboiler. Recovered shaft power is reported, but it earns no credit. The prices in the examples are illustrative, so replace them with your own before you use a cost.

### Reproducibility

A run file holds the exact case, the solved parameters, the solver options, the acceptance policy, and the versions of the software. Its ID is a hash of its contents, which reveals any later change. It isn't a signature, so it can't prove who made the file. A replay on another machine or JAX version can differ in the last few digits.

## Solver options

```python
from fugacio.sim.cases import SolverOptions

simultaneous = CaseRunner(case, options=SolverOptions(backend="eo"))
```

The default backend, `sequential`, works through the units and iterates on the recycles. The `eo` backend solves all the connections together. They reach the same answer, and neither one silently falls back to the other. [Process runtime](process-runtime.md) explains the difference.

The command line keeps its compiled solvers in your user cache directory, so only the first run of a new kind of case waits for them. To keep them elsewhere, set a folder once, or set `off` to keep none:

```bash
export FUGACIO_JAX_CACHE="$PWD/.jax_cache"
```

For a large plant on a machine with little memory, pass `release_caches=True` to `sensitivities` or `optimize`. It clears compiled code between the phases of the study. [Performance](performance.md) has more advice.

## Example cases

| Name | Process |
| --- | --- |
| `heater` | One heater with a utility cost, the smallest useful case |
| `measured-heater` | Ethanol and water, using a fit that's checked against measurements from 307 K to 335 K when it loads |
| `jt-separator` | A Joule-Thomson valve and a separator for natural gas |
| `recycle` | A mixer, a heater, and a splitter that returns part of the product |
| `depropanizer` | A 16-stage column with heat recovery and economics |
| `ethanol-train` | An ethanol and water column with heat recovery, on NRTL |
| `heater-bank` | 24 heaters, for measuring speed |
| `reaction` | Hydrodealkylation of toluene at a specified conversion |
| `reactive-recycle` | A stirred reactor, a separator, and a recycle |
| `reactive-separation` | A column with reactions on its stages |

`fugacio example NAME FILE` exports any of them.

## Accountable copilot

`run_design_agent` lets a language model build, run, and study cases. It can finish only by submitting a run that passed its checks, and the reported numbers come from that run instead of the model's own text. See [Get an accountable design](copilot.md#get-an-accountable-design).
