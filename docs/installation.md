---
tags: [pip, uv, API key, Windows, macOS, Linux]
description: Install Fugacio from PyPI or from source, add the language model extras, and check that it works.
---

# Installation

<p class="fg-lede" markdown>Fugacio needs Python 3.11 or later. It runs on Linux, macOS, and Windows wherever JAX does, and a laptop CPU is enough for everything in these docs.</p>

## Install from PyPI

=== "pip"

    ```bash
    pip install fugacio
    ```

=== "uv"

    ```bash
    uv add fugacio
    ```

This installs the three packages that make up Fugacio, along with JAX. If you only need part of the stack, install one package, and its dependencies follow:

| Distribution | Import | Use it for |
| --- | --- | --- |
| `fugacio-thermo` | `fugacio.thermo` | Properties, phase equilibrium, reactions, and regression |
| `fugacio-sim` | `fugacio.sim` | Everything above, plus streams, units, flowsheets, design, and control |
| `fugacio-copilot` | `fugacio.copilot` | Everything above, plus the AI design copilot |
| `fugacio` | None of its own | All three together |

The packages share a version number and are released together, so keep them on the same version.

## Add a language model

The [copilot](copilot.md) calls OpenAI or Anthropic through their own Python libraries, which are optional:

```bash
pip install "fugacio-copilot[anthropic]"  # or [openai], or [llm] for both
```

Set `ANTHROPIC_API_KEY` or `OPENAI_API_KEY` in your environment. Nothing else in Fugacio needs a network connection.

## Check the installation

```python
from fugacio.sim import package_for

water = package_for(("water",), "iapws")
print(water.bubble_temperature(101325.0, [1.0]).value)  # 373.124 K
```

If that prints about 373.12, you're ready for the [quickstart](quickstart.md).

The first call to any function takes a few seconds because JAX compiles it. Later calls with new numbers are fast. To keep compiled code between Python sessions, turn on the [compilation cache](performance.md#compile-once-kernels).

## Install from source

To work on Fugacio itself, or to run the examples that read files from the repository, clone it and use [uv](https://docs.astral.sh/uv/):

```bash
git clone https://github.com/fugacio/fugacio.git
cd fugacio
uv sync --locked --all-packages
```

Then run any script or command inside the environment with `uv run`. The [contributing guide](contributing.md) covers the test suite and the development tasks.

## Platform notes

**Double precision.** Importing Fugacio turns on JAX's 64-bit mode, because phase-equilibrium solves need it. This affects your whole process, including other JAX code. See [precision](conventions.md#precision).

**Accelerators.** Fugacio works with whichever JAX backend you install, but its sparse process solver runs on the CPU. Most flowsheets run fastest there.

**Intel Macs.** JAX 0.4.38 is the last release with wheels for Intel Macs, and it supports Python 3.11 through 3.13. Use one of those versions.
