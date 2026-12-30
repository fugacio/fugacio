---
description: Recorded run times and memory use for Fugacio's columns and plant studies, with the conditions behind each number.
---

# Benchmarks

<p class="fg-lede" markdown>These are records of particular runs on particular machines, not promises. Every row comes from a fresh process with an empty compilation cache, and every run had to pass its physical and derivative checks to count.</p>

The raw records, including the failed attempts of earlier versions, are in the repository's [`benchmarks` directory](https://github.com/fugacio/fugacio/tree/main/benchmarks). Here, 1 GB is \(10^9\) bytes, and peak memory is the largest resident size of the process.

All the current results come from one revision, on December 29, 2026. The studies ran one after another in a cloud Linux machine with four CPUs and JAX 0.10.1.

## Plants

| Study | Time, s | Memory, GB | Evidence |
| --- | ---: | ---: | --- |
| Depropanizer with heat recovery, 16 stages: optimize annual cost | 265.5 | 4.102 | Four optimizer iterations, and a final cold-start audit |
| Ethanol-water NRTL train, 12 stages: sensitivities | 182.0 | 3.043 | Seven audited runs and six finite-difference checks |
| 24 heaters, one derivative of total duty | 49.2 | 1.139 | Audited runs and repeated derivatives |

Compilation dominates all three. In the depropanizer study, the first linearization of the plant took 152.1 s and the second took 19.2 s. After that, each new design point took 2 to 4 s. In the ethanol train, the only linearization took 114.0 s. The largest relative error against finite differences was \(7.0 \times 10^{-7}\).

## Columns

| Workload | Time, s | Memory, GB | One derivative once compiled, ms |
| --- | ---: | ---: | ---: |
| 32 stages, block solver | 93.9 | 1.953 | 12 |
| 32 stages, dense solver | 89.1 | 1.666 | 14 |
| 64 stages, block solver | 104.0 | 1.752 | 23 to 24 |
| 64 stages, dense solver | 92.2 | 1.626 | 86 to 106 |

Every column is binary, and passed checks of its balances and finite differences. The time covers everything from starting Python to the last check.

The block solver uses the same 17 forward and two reverse directions at 64 stages as at 32, so its cost to compile hardly grows, and its derivative takes about twice as long for twice the stages. The dense one takes about seven times as long. But the dense solver compiles a little faster, so it's the better choice for a column of this size that you solve just once.

## What changed over time

| Study | 0.9 | 0.10 | Now |
| --- | --- | --- | --- |
| Depropanizer optimization | 639 s at 8.043 GB | 367.8 s at 4.795 GB | 265.5 s at 4.102 GB |
| Ethanol train sensitivities | Didn't fit in 16 GB | 1,096.2 s at 7.920 GB | 182.0 s at 3.043 GB |

These runs used different machines, so compare them only roughly. The figures for 0.9 come from that release's documentation and have no raw record. The optimizer changed too, and now needs fewer steps for the depropanizer.

In the depropanizer optimization, the modeled annual cost fell by 7.8% and the reboiler duty by 10.5%, with purity held at 95% and recovery at 98%. Those numbers describe the example's assumed prices and correlations. They aren't measured savings.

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
