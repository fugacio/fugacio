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
fugacio run heater.json
```

The first command writes a built-in case. The second solves it, checks it, saves the run in `.fugacio-cases`, and prints a report. Compiling the solvers takes most of a first run. Later commands reuse them from your user cache directory, which you can move with `--jax-cache` or turn off with `--jax-cache off`.

Commands that solve or read a result print its report. Add `--json` to print the complete record instead, for a script, or write files with `--report report.md` and `--output run.json`. `registry` and `diagnose` always print JSON. With `--json`, an error is JSON too.

From a clone of the repository, put `uv run` in front of each command.

## Exit status

| Status | Meaning |
| ---: | --- |
| 0 | The command succeeded, and a run or study passed its checks |
| 1 | The command or a file was invalid, or the command couldn't finish |
| 2 | The run or study finished but failed its checks; it's still saved |

After `run`, `replay`, or a study, a script can therefore treat status 0 as an accepted result. `compare` returns 0 even for a run that failed its checks.

## Study requests

`sweep`, `optimize`, `sensitivities`, and `profile` read their arguments from a JSON file. `profile` takes `parameters` and `metrics` like `sensitivities`, or an empty request, `{}`, to time only the run.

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
