---
description: Recorded run times and memory use for Fugacio's columns and plant studies, with the conditions behind each number.
---

# Benchmarks

<p class="fg-lede" markdown>These are records of particular runs on particular machines, not promises. Every row comes from a fresh process with an empty compilation cache, and every run had to pass its physical and derivative checks to count.</p>

The raw records for version 0.10, including the failed attempts, are in the repository's [`benchmarks` directory](https://github.com/fugacio/fugacio/tree/main/benchmarks). Here, 1 GB is \(10^9\) bytes, and peak memory is the largest resident size of the process.

## Current results

Recorded in September 2026 on Linux, with four CPUs and JAX 0.10.1, under a hard limit of 8 GB.

| Study | Total time, s | Peak memory, GB | Evidence |
| --- | ---: | ---: | --- |
| Depropanizer with heat recovery, 16 stages: optimize annual cost | 367.8 | 4.795 | Six optimizer iterations, and a final cold-start audit |
| Ethanol-water NRTL train, 12 stages: sensitivities | 1,096.2 | 7.920 | Seven audited runs and six finite-difference checks |

Compilation dominates both. In the depropanizer study, the first linearization of the plant took 229.4 s, the second took 9.5 s, and the rest took about 3.1 s each. In the ethanol train, compiling the first linearization took 712.0 s and applying it took 66.1 s. The largest relative error against finite differences was \(9.1 \times 10^{-6}\).

The ethanol train barely fits. On a hosted CI runner, the same study first exceeded the limit, at 8.067 GB. Fixing the C library's memory thresholds barely helped there: CI still reached 8.030 GB, although a local run finished at 7.883 GB. The study passed on CI once heat exchangers stopped differentiating values that only their reports used. Expect a larger plant to need more memory than this.

## Columns

Recorded on September 9, 2026, on Linux, with four CPUs and JAX 0.10.1. Another study was running on the same machine, so compare these times only loosely.

| Workload | Total time, s | Peak memory, GB | Evidence |
| --- | ---: | ---: | --- |
| Binary column, 32 stages, block solver | 114.8 | 1.392 | Balances and finite differences |
| Binary column, 32 stages, dense solver | 94.5 | 1.109 | Balances and finite differences |
| Binary column, 64 stages, block solver | 110.7 | 1.408 | Balances and finite differences |
| Binary column, 64 stages, dense solver | 96.1 | 1.142 | Balances and finite differences |
| 24 heaters, one derivative of total duty | 43.5 | 0.861 | Audited runs and repeated derivatives |

The two solvers agree at 32 stages. The block solver uses the same 17 forward and two reverse directions at 64 stages as at 32, so its cost to compile stays flat while the column doubles.

Once compiled, a derivative of the 32-stage column took 14 to 15 ms with the block solver and 25 to 26 ms with the dense one. At 64 stages, it took 105 to 106 ms with the block solver and 405 to 473 ms with the dense one. But the dense solver compiles faster, so it won overall at both sizes. Choose it for a column that you solve once, and the block solver for one that you solve many times.

## What changed over time

Fugacio 0.9 made every solve report its own failure, which enlarged the compiled programs. The shared process graph in 0.10 won it back and more.

| Study | 0.9 | 0.10 |
| --- | --- | --- |
| Depropanizer optimization | 639 s at 8.043 GB | 367.8 s at 4.795 GB |
| Ethanol train sensitivities | Didn't fit in 16 GB | 1,096.2 s at 7.920 GB |

These runs used different machines, so compare them only roughly. The figures for 0.9 come from that release's documentation and have no raw record.

In the depropanizer optimization, the modeled annual cost fell by 7.9% and the reboiler duty by 10.6%, with purity held at 95% and recovery at 98%. Those numbers describe the example's assumed prices and correlations. They aren't measured savings.

## Run them yourself

The benchmark script runs one scenario in a fresh process, samples its memory every 0.2 s, and stops it if it exceeds a limit. It then writes a report, a log, and any saved runs to an empty directory that you choose.

Set the memory variables first on Linux:

```bash
export MALLOC_ARENA_MAX=2
export MALLOC_MMAP_THRESHOLD_=131072
export MALLOC_TRIM_THRESHOLD_=131072
```

=== "Column"

    ```bash
    uv run python scripts/benchmark_process.py \
      --scenario column --stages 32 --column-solver block \
      --output artifacts/performance/column32-block
    ```

=== "Many variables"

    ```bash
    uv run python scripts/benchmark_process.py \
      --scenario heater-bank --variables 24 \
      --output artifacts/performance/many-variable
    ```

=== "Depropanizer"

    ```bash
    uv run python scripts/benchmark_process.py \
      --scenario depropanizer --study optimization \
      --max-rss-gb 8 --timeout-seconds 3000 \
      --output artifacts/performance/depropanizer-optimization
    ```

=== "Ethanol train"

    ```bash
    uv run python scripts/benchmark_process.py \
      --scenario ethanol-train --stages 12 --study sensitivities \
      --max-rss-gb 8 --timeout-seconds 3000 \
      --output artifacts/performance/ethanol-train
    ```

To measure a warm start, add `--cache warm --cache-dir PATH`, with the cache from an earlier run and a new output directory. Reports record the revision, whether the tree had uncommitted changes, and a digest of the source, so work from a stable checkout and keep other work off the machine.

CI runs these scenarios on pull requests that touch the solvers. Columns and heaters must stay under 7 GB, and both plant studies must stay under 8 GB.
