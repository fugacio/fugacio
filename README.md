# Fugacio

**An open-source process simulator that tells you how every result depends on every input.**

[Documentation](https://fugacio.com/) · [Quickstart](https://fugacio.com/quickstart/) ·
[Coming from Aspen Plus](https://fugacio.com/coming-from-aspen/) ·
[API reference](https://fugacio.com/api/)

Fugacio solves flash drums, distillation columns, recycles, reactors, and controllers
in Python. It's written in [JAX](https://github.com/jax-ml/jax), so any result comes with
exact derivatives. This depropanizer meets a purity and a recovery, and then answers a
question that usually takes a case study: what does more purity cost?

```bash
pip install fugacio
```

```python
import jax
import jax.numpy as jnp
from fugacio.sim import ColumnFeed, Stream, purity, recovery, rigorous_column

feed = Stream.from_fractions(
    ("propane", "n-butane", "n-pentane"),
    jnp.array([0.40, 0.35, 0.25]),
    flow=100.0,  # mol/s
    t=350.0,     # K
    p=16e5,      # Pa
)

def depropanizer(target):
    return rigorous_column(
        [ColumnFeed(feed, stage=8)],
        n_stages=16,
        p=16e5,
        specs=[
            purity("propane", "distillate", target),
            recovery("propane", "distillate", 0.98),
        ],
    )

column = depropanizer(0.95)
column.reflux_ratio         # 2.897
column.reboiler_duty / 1e6  # 2.417 MW

# The extra reboiler duty for each additional 1% of purity
slope = jax.grad(lambda target: depropanizer(target).reboiler_duty)(0.95)
slope * 0.01 / 1e3          # 68.5 kW
```

The first run takes about a minute, because JAX compiles the column and its derivative.
After that, a new purity or feed takes a fraction of a second. To keep the compiled code for
the next run, call `fugacio.sim.enable_compilation_cache()` first.

## What it does

| Area | What's included |
| --- | --- |
| [Thermodynamics](https://fugacio.com/property-packages/) | Peng-Robinson, SRK, NRTL, UNIQUAC, UNIFAC, PC-SAFT, Henry's law for gases in water, and reference equations such as IAPWS-95 steam, for 444 components |
| [Phase equilibrium](https://fugacio.com/phase-equilibrium/) | Vapor-liquid, liquid-liquid, and three-phase flashes, azeotropes, stability tests, and residue curves |
| [Flowsheets](https://fugacio.com/flowsheeting/) | Unit operations with energy balances, automatic recycles, and [equation-oriented](https://fugacio.com/equation-oriented/) solving |
| [Distillation](https://fugacio.com/distillation/) and [reactors](https://fugacio.com/reactions/) | Rigorous columns, absorbers, and strippers, reactive columns, and equilibrium and kinetic reactors |
| [Design](https://fugacio.com/optimization/) | Specifications, constrained optimization, equipment costs, and [heat integration](https://fugacio.com/heat-integration/) |
| [Dynamics and control](https://fugacio.com/dynamics/) | Dynamic units, PID tuning, and [model predictive control](https://fugacio.com/advanced-control/) |
| [AI copilot](https://fugacio.com/copilot/) | Engine tools for a language model, which can submit a design only from a run that passed its checks |

A failed solve is never passed off as an answer. A unit operation raises an error, a plain
calculation returns NaN, and a checked one returns a report. See
[Reliability](https://fugacio.com/reliability/).

## Save a process as a file

A case holds a whole process in one JSON file, with units of measure. Run it from a
terminal, with no Python:

```bash
fugacio example depropanizer
fugacio run depropanizer.json
fugacio run depropanizer.json --set "pressure=15 bar" --csv streams.csv
```

Each run prints a report with the checks, metrics, streams, and duties, and is saved.
`fugacio sweep`, `optimize`, and `compare` work on the same file. The first run takes about
a minute to compile. The solvers then stay in your user cache directory, so later commands
take up to about fifteen seconds.
[Saved process cases](https://fugacio.com/process-cases/) covers the format.

## Limits

Fugacio is pre-alpha software, and interfaces still change between minor releases.

- **Few models have been checked against measurements.** The bundled data cover 20 binary
  systems. NRTL parameters exist for only some of them, and two property cases have passed:
  see [Measured qualification](https://fugacio.com/qualification/). Check a model against
  data for your own system before you rely on it.
- **Interaction parameters don't cover every pair.** Peng-Robinson and SRK have them for 161
  pairs and take the rest as zero, and a run's report names those. NRTL and UNIQUAC raise an
  error for a pair without parameters.
- **Not included:** electrolytes, solids such as ice and hydrates, petroleum assays, and
  multistream exchangers.
- **Compilation is slow.** The first gradient through a plant with a column takes more than
  a minute and a few gigabytes. [Performance](https://fugacio.com/performance/) explains how
  to keep it down.
- **Costs are screening estimates**, easily 30% off.

What backs the numbers: tests of balances, thermodynamic identities, and gradients, along
with comparisons against [CoolProp](https://github.com/CoolProp/CoolProp),
[chemicals](https://github.com/CalebBell/chemicals),
[thermo](https://github.com/CalebBell/thermo),
[Clapeyron.jl](https://github.com/ClapeyronThermo/Clapeyron.jl),
[Cantera](https://github.com/Cantera/cantera), and measurements from the
[NIST ThermoML Archive](https://www.nist.gov/mml/acmd/trc/thermoml/thermoml-archive).

## Packages

`pip install fugacio` installs all three. Each one depends only on those above it.

| Package | Import | Use it for |
| --- | --- | --- |
| [`fugacio-thermo`](packages/fugacio-thermo/) | `fugacio.thermo` | Properties, phase equilibrium, reactions, and regression |
| [`fugacio-sim`](packages/fugacio-sim/) | `fugacio.sim` | Units, flowsheets, design, dynamics, and control |
| [`fugacio-copilot`](packages/fugacio-copilot/) | `fugacio.copilot` | The AI design copilot |

## Contribute

You need [uv](https://docs.astral.sh/uv/) and [just](https://github.com/casey/just):

```bash
git clone https://github.com/fugacio/fugacio.git
cd fugacio
uv sync --locked --all-packages
just check
```

The [contributing guide](https://fugacio.com/contributing/) covers the tests, the
reference comparisons, and the documentation. On an Intel Mac, `uv.lock` resolves JAX
0.4.38, the last release with wheels for it, on Python 3.11 through 3.13.

Releases are automatic: a merge to `main` with a `feat`, `fix`, or `perf` commit publishes
every package.

## License

[Apache License 2.0](LICENSE)
