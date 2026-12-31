---
description: Set up a development environment, run Fugacio's checks, and write documentation that stays correct.
---

# Contributing

<p class="fg-lede" markdown>Bug reports, corrections, and new models are all welcome. This page gets you from a clone to a pull request that passes CI.</p>

## Report a problem

[Open an issue](https://github.com/fugacio/fugacio/issues) with the smallest script that shows the problem, the result you expected, and the source of that expectation, such as a paper, another simulator, or a hand calculation. Include the versions of Fugacio, JAX, and Python.

## Set up

You need [uv](https://docs.astral.sh/uv/) and [just](https://github.com/casey/just):

```bash
git clone https://github.com/fugacio/fugacio.git
cd fugacio
uv sync --locked --all-packages
```

Run `just` with no arguments to list every task.

| Task | Command |
| --- | --- |
| Format, and fix what can be fixed | `just fmt` |
| Lint, and check formatting | `just lint` |
| Check types | `just types` |
| Check the package boundaries | `just imports` |
| Run the tests, except the whole-plant cases | `just test-fast` |
| Run all tests that need no external reference code | `just test` |
| Compare against other open-source codes | `just oracles` |
| Rebuild the measured qualification | `just qualify` |
| Run the main checks: lint, types, boundaries, tests, and qualification | `just check` |

## Find your way around

The repository is one [uv workspace](https://github.com/fugacio/fugacio/blob/main/pyproject.toml) with four packages:

| Directory | Contents |
| --- | --- |
| `packages/fugacio-thermo` | Properties, phase equilibrium, reactions, and regression |
| `packages/fugacio-sim` | Streams, units, flowsheets, cases, design, and control |
| `packages/fugacio-copilot` | Tools, agent loops, and model providers |
| `packages/fugacio` | An empty package that installs the other three |
| `docs` | This site |
| `examples` | Saved process cases and the data behind them |
| `benchmarks` | Recorded performance and qualification results |
| `scripts` | Data generators, benchmarks, and documentation tools |

`thermo` never imports `sim`, and `sim` never imports `copilot`. CI enforces this.

## What a change needs

- **A physical check.** New models come with tests of the laws they must obey, such as a closed balance, equal fugacities, or the Gibbs-Duhem relation. A comparison with published data or another code is better still.
- **A derivative check.** Compare the gradient of anything new with a finite difference.
- **A report.** An iterative calculation returns a `SolveReport`, and its value-only form returns NaN on failure. See [the failure contract](reliability.md#the-failure-contract).
- **A docstring.** Public functions use Google-style docstrings with units for every argument. They become the [API reference](api/index.md).

## Commit messages

Commits and pull request titles follow [Conventional Commits](https://www.conventionalcommits.org/), with a lowercase subject and no final period:

```text
feat(thermo): add the Mathias-Copeman alpha function
```

Releases are automatic. When a merge to `main` includes a `feat`, `fix`, or `perf` commit, the release workflow picks the next version, updates the [changelog](changelog.md), and publishes every package to PyPI. CI rehearses that release on every pull request.

## Intel Macs

`uv.lock` resolves JAX 0.4.38 on Intel Macs, the last release with wheels for them, and current JAX everywhere else. CI runs the whole test suite on the locked JAX, and a small part of it on the oldest version that the packages allow and on the newest one, which a new installation gets. A change that relies on a newer JAX function can therefore pass CI and still fail on an Intel Mac. The `required-environments` setting in `pyproject.toml` keeps this fork in the lock. Once no one develops on an Intel Mac, delete that setting and run `uv lock`.

## Work on the documentation

Preview the site with live reload:

```bash
just docs-serve
```

Guides live in `docs`. The API reference comes from docstrings, and a hook generates the reference tables from the code, so edit those at their source. These commands keep the rest honest:

| Command | What it does |
| --- | --- |
| `just docs-build` | Builds the site as CI does, and fails on any broken link. It needs Cairo and Pango for the social cards. |
| `just docs-test` | Runs the Python examples in every page and in the README. Add a page name to run only that page. |
| `just docs-figures` | Redraws the figures from engine results. Add a name to redraw only that figure. |
| `just docs-figures-check` | Measures the text of every figure at three screen widths, and fails if a label is too small, leaves its figure, or touches another. |

The writing follows the *Chicago Manual of Style*, with straight quotation marks, contractions, and no em dashes. Prefer a runnable example to a description, and show the numbers it returns.
