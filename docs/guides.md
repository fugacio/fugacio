---
description: Find the Fugacio guide for your task, from phase equilibrium to model predictive control.
---

# Guides

<p class="fg-lede" markdown>Each guide solves real problems with code you can run. Start from the task you have, or read a section from top to bottom. The [glossary](glossary.md) defines the terms they use, and [Coming from Aspen Plus](coming-from-aspen.md) translates its blocks and property methods.</p>

## Thermodynamics

| If you want to | Read |
| --- | --- |
| Choose a model, and get equilibrium and energy from it | [Property packages](property-packages.md) |
| Find azeotropes, second liquids, and stable phases | [Phase equilibrium](phase-equilibrium.md) |
| Model associating or asymmetric molecules | [PC-SAFT](molecular-saft.md) |
| Get steam-table accuracy for water and other pure fluids | [Reference fluids and steam](reference-fluids.md) |
| Calculate density, viscosity, conductivity, and diffusivity | [Physical properties](physical-properties.md) |

## Process simulation

| If you want to | Read |
| --- | --- |
| Connect units and converge recycles | [Flowsheets and recycles](flowsheeting.md) |
| Solve a whole plant as one system | [Equation-oriented solving](equation-oriented.md) |
| Design a distillation column, absorber, or stripper | [Distillation](distillation.md) |
| Model equilibrium or kinetic reactors | [Reactions and reactors](reactions.md) |
| Combine reaction and separation in one unit | [Reactive workflows](reactive-workflows.md) |

## Design

| If you want to | Read |
| --- | --- |
| Meet a specification or minimize cost | [Optimization and economics](optimization.md) |
| Recover heat and target utilities | [Heat integration](heat-integration.md) |
| Save, share, sweep, and compare processes | [Saved process cases](process-cases.md) |
| Let a language model run the engine | [AI design copilot](copilot.md) |

## Dynamics and control

| If you want to | Read |
| --- | --- |
| Simulate a process over time and tune PID loops | [Dynamics and PID control](dynamics.md) |
| Control a process with constraints and estimate its state | [Model predictive control](advanced-control.md) |

## How it works

These pages explain the machinery. You don't need them to get started, but read [Reliability](reliability.md) before you trust a result.

| Page | What it explains |
| --- | --- |
| [Differentiability](differentiability.md) | How a converged solution gets an exact derivative, and when it doesn't have one |
| [Reliability](reliability.md) | What happens when a solve fails, and how to accept one that didn't |
| [Measured qualification](qualification.md) | How models are tested against published measurements |
| [Process runtime](process-runtime.md) | The graph and sparse solver under every flowsheet |
| [Performance](performance.md) | What compiles, when, and how to avoid paying for it twice |
| [Benchmarks](benchmarks.md) | Recorded timings and memory use, with the conditions they were measured under |
