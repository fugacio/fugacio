---
api: false
description: The fugacio command line, for solving, studying, comparing, and replaying saved process cases.
---

# Command line

<p class="fg-lede" markdown>The `fugacio` command solves and studies [saved process cases](process-cases.md). It comes with `fugacio-sim`, so any installation that can simulate a process has it.</p>

## A first run

```bash
fugacio example heater heater.json
```

```bash
fugacio run heater.json --report report.md --jax-cache .jax_cache
```

The first command writes a built-in case. The second solves it, checks it, saves the run in `.fugacio-cases`, prints the result as JSON, and writes a report you can read. Each command starts a new process, so `--jax-cache` saves most of the compile time from the second run on.

From a clone of the repository, put `uv run` in front of each command.

## Exit status

| Status | Meaning |
| ---: | --- |
| 0 | The command succeeded, and a run or study passed its checks |
| 1 | The input was invalid, or the command couldn't finish |
| 2 | The run or study finished but failed its checks; it's still saved. A mistyped command also returns 2 |

After `run`, `replay`, or a study, a script can therefore treat status 0 as an accepted result. `compare` and `inspect --report` return 0 even for a run that failed its checks.

## Study requests

`sweep`, `optimize`, `sensitivities`, and `profile` read their arguments from a JSON file. `profile` takes the same request as `sensitivities`, or an empty one, `{}`, to time only the run.

=== "Sweep"

    ```json
    {
      "grid": {
        "temperature": [
          {"value": 340, "unit": "K"},
          {"value": 360, "unit": "K"}
        ]
      }
    }
    ```

=== "Optimize"

    ```json
    {
      "variables": ["temperature"],
      "objective": "annual_cost",
      "constraints": [
        {
          "metric": "product_temperature",
          "lower": {"value": 360, "unit": "K"},
          "tolerance": {"value": 1e-5, "unit": "delta_K"}
        }
      ]
    }
    ```

=== "Sensitivities"

    ```json
    {
      "parameters": ["temperature"],
      "metrics": ["duty"]
    }
    ```

These work with the `heater` example. [Process cases](process-cases.md#sweeps-sensitivities-and-optimization) explains what each study does and checks.

## Commands

`CASE` is a case file, and `REQUEST` is a JSON file that holds a study's arguments.

<!-- generated: cli -->
