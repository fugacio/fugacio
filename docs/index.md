---
title: Differentiable process simulation
description: Open, differentiable thermodynamics and process simulation in JAX, with an AI design copilot that's accountable to the engine.
template: home.html
hide:
  - navigation
  - toc
  - footer
---

<div class="fg-hero" markdown>
<div markdown>

# Differentiate the whole plant

<p class="fg-lede" markdown>Fugacio is an open-source process simulator written in JAX. It solves phase equilibrium, distillation columns, recycles, and controllers, and it returns exact derivatives of the results with respect to the inputs.</p>

```bash
pip install fugacio
```

[Get started](quickstart.md){ .md-button .md-button--primary }
[Browse the guides](guides.md){ .md-button }

</div>
<div data-sweep markdown>

--8<-- "figures/flash-sweep.html"

<input class="fg-slider" type="range" min="0" value="90" aria-label="Drum temperature">
<dl class="fg-readout">
<div><dt>Drum temperature</dt><dd data-out="t">320 K</dd></div>
<div><dt>Vapor flow</dt><dd data-out="v">74.7 mol/s</dd></div>
<div><dt>Derivative</dt><dd data-out="dv">0.580 mol/(s K)</dd></div>
</dl>

</div>
</div>

<div class="fg-band" markdown>
<div class="fg-split" markdown>
<div markdown>

## The derivative comes with the answer

The curve above is a methane, propane, and *n*-pentane feed flashing at 20 bar. Its slope is computed by `jax.grad`, through the converged phase equilibrium, in one call.

Fugacio differentiates the solution itself, using the implicit function theorem, instead of every iteration that led to it. The same rule carries gradients through columns, recycle loops, optimizers, and controllers. [Read how it works](differentiability.md).

</div>
<div markdown>

```python
import jax
import jax.numpy as jnp
from fugacio.sim import Stream, flash_drum

feed = Stream.from_fractions(
    ("methane", "propane", "n-pentane"),
    jnp.array([0.5, 0.3, 0.2]),
    flow=100.0, t=320.0, p=20e5,
)

def vapor_flow(t):
    vapor, liquid = flash_drum(feed, t, 20e5)
    return vapor.total

vapor_flow(320.0)            # 74.742 mol/s
jax.grad(vapor_flow)(320.0)  # 0.5798 mol/(s K)
```

</div>
</div>
</div>

<div class="fg-band" markdown>

## What you can build

Every chart on this site plots results calculated by the engine.

<div class="fg-gallery" markdown>
<div markdown>

--8<-- "figures/txy.html"

### Phase equilibrium

Cubic equations of state, activity models, PC-SAFT, and reference fluids share [one interface](property-packages.md) for splits and energy. Find [azeotropes, second liquids, and stable phases](phase-equilibrium.md).

</div>
<div markdown>

--8<-- "figures/column-profile.html"

### Columns and flowsheets

Solve [rigorous distillation columns](distillation.md) with energy balances on every stage, then connect units into [flowsheets](flowsheeting.md) whose recycles are found and converged for you.

</div>
<div markdown>

--8<-- "figures/pinch.html"

### Design and heat integration

[Optimize](optimization.md) a process against its annual cost, meet design specifications, and find the [minimum utilities](heat-integration.md) for a set of streams.

</div>
<div markdown>

--8<-- "figures/mpc-step.html"

### Dynamics and control

Simulate a process [through time](dynamics.md), tune its PID loops by gradient, or replace them with [model predictive control](advanced-control.md).

</div>
</div>
</div>

<div class="fg-band" markdown>
<div class="fg-split" markdown>
<div markdown>

## A failed solve shouldn't look like an answer

A simulator that prints a plausible number after a failed iteration is worse than one that prints nothing. Fugacio checks the residual of every solve independently. If it fails, a unit operation raises an error that names the cause, a value-only call returns NaN, and a checked call returns the full report.

Convergence, physical acceptance, and agreement with experiments are three separate claims here, and each has its own evidence.

[Reliability](reliability.md){ .md-button }
[Measured qualification](qualification.md){ .md-button }

</div>
<div markdown>

<!-- docs-test: raises ValueError -->
```python
from fugacio.sim import valve

valve(feed, p_out=30e5)
# ValueError: valve: a unit without shaft work
# can't raise pressure (outlet above inlet)
```

```python
from fugacio.sim import package_for

# Methane is above its critical temperature.
pkg = package_for(("methane",))
x = jnp.array([1.0])

pkg.bubble_pressure(330.0, x).value  # nan
pkg.bubble_pressure_with_info(330.0, x).report
# status "trivial": the two phases became identical
```

</div>
</div>
</div>

<div class="fg-band" markdown>
<div class="fg-split" markdown>
<div markdown>

## An AI copilot that has to show its work

The [design copilot](copilot.md) gives a language model <!-- generated: copilot-tool-count --> engine tools, from a flash to a full design study. A design counts as finished only when it points to a saved run that passed its checks, and the final report is written from that run's recorded numbers, not from the model's prose.

Bring OpenAI, Anthropic, or your own provider.

</div>
<div markdown>

--8<-- "figures/stack.html"

</div>
</div>
</div>

<div class="fg-band" markdown>

## Where the project stands

Fugacio is pre-alpha software: interfaces still change between minor releases. It has <!-- generated: component-count --> components with critical constants, but only a few systems have been [checked against measurements](qualification.md) so far. Check a model against data for your own system before you rely on it.

[Install Fugacio](installation.md){ .md-button .md-button--primary }
[Contribute](contributing.md){ .md-button }

</div>
