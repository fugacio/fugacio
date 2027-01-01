---
tags: [gradient, derivative, implicit function theorem, autodiff]
description: How Fugacio differentiates converged solutions with the implicit function theorem, and when a derivative doesn't exist.
api:
  - fugacio.thermo.implicit
  - fugacio.sim.optimize
---

# Differentiability

<p class="fg-lede" markdown>A flash, a column, and a recycle all end in an iteration. Fugacio differentiates the answer, not the iteration, so a derivative is exact and doesn't depend on how the solver got there.</p>

## The idea

Almost every process calculation finds a state \(x\) that satisfies some equations for given inputs \(\theta\):

\[
F(x, \theta) = 0
\]

You could differentiate the solver that finds \(x\), step by step. That costs memory for every iteration, and it gives the derivative of an approximation. The implicit function theorem gives a better way. At a solution, a small change in \(\theta\) must move \(x\) so that \(F\) stays zero:

\[
\frac{\partial F}{\partial x}\,\frac{dx}{d\theta} = -\frac{\partial F}{\partial \theta}
\]

That's one linear system at the converged point. It doesn't matter whether the solver took 5 iterations or 500, or where it started. Fugacio attaches this rule to every solver, and JAX combines the rules by the chain rule, so nested solves work without any extra effort from you.

## Differentiate anything

A derivative can be with respect to an operating condition, a feed, or a model parameter. A property package is a JAX pytree, so you can even differentiate with respect to all of its parameters at once:

```python
import jax
import jax.numpy as jnp
from fugacio.sim import package_for

pkg = package_for(("propane", "n-butane"))
x = jnp.array([0.5, 0.5])

def bubble_pressure(package):
    return package.bubble_pressure(320.0, x).value

slopes = jax.grad(bubble_pressure)(pkg)
slopes.tc  # [-13390, -5292] Pa per K of critical temperature
slopes.pc  # [0.158, 0.085] Pa per Pa of critical pressure
```

One reverse pass answers every question of the form "how much does this uncertain constant matter?" An error of 1 K in propane's critical temperature shifts this bubble pressure by about 13 kPa. The same mechanism drives [parameter regression](phase-equilibrium.md#fit-parameters-to-data), where the derivatives steer a fit to measured data.

## Differentiate an optimum

An optimizer is another solver, so its answer has a derivative too. `argmin` returns the minimizer of a function and differentiates it through the optimality conditions:

```python
from fugacio.sim import argmin

# The best x for a given price: minimize x^2 + price / x.
def cost(x, price):
    return x[0] ** 2 + price / x[0]

def best(price):
    return argmin(cost, jnp.array([1.0]), price)[0]

best(2.0)            # 1.0
jax.grad(best)(2.0)  # 0.1667
```

The exact answer is \((p/2)^{1/3}\), whose slope at \(p = 2\) is 1/6. If a constraint is active at the optimum, the derivative follows the constraint. That's how a controller can be [tuned by gradient](advanced-control.md) even though every control move is itself an optimization.

## Forward or reverse

JAX can push derivatives forward from inputs or pull them back from outputs. The cost depends on the shape of your question:

| You have | Use | Cost |
| --- | --- | --- |
| Many inputs and one result, such as a cost | `jax.grad` | About one extra solve, however many inputs there are |
| One or two inputs and many results, such as a profile | `jax.jvp` or `jax.jacfwd` | About one extra solve per input |
| Many of both | `jax.jacrev` or `jax.jacfwd` | Pick the smaller side |

In a plant or a column, a reverse pass costs several times as much as a forward one, so go forward for a handful of inputs. [Case studies](process-cases.md#sweeps-sensitivities-and-optimization) choose for you, and they reuse one linearization for every direction.

## When there's no derivative

An exact derivative is only as good as the point it's taken at. Watch for these cases.

**The solve failed.** A failed solve has no derivative, so Fugacio returns NaN instead of a number that looks usable. This stops an optimizer from walking off on bad information.

**A phase appears or disappears.** At a bubble or dew point, the vapor fraction has a kink: its slope is different on each side. Fugacio gives you the slope of the side you're on.

```python
def vapor_fraction(p):
    return pkg.flash_pt(320.0, p, x).beta

jax.grad(vapor_fraction)(8e5) * 1e5   # -0.386 per bar, in the two-phase region
jax.grad(vapor_fraction)(12e5) * 1e5  # 0.0, all liquid
```

An optimizer that starts where the drum is all liquid sees a slope of zero and can't tell which way to move. Start it inside the two-phase region, or set bounds that keep it there.

**A round number sits on a corner.** A valve that's exactly shut, a cost at the end of its range, and two streams at the same temperature all have a different slope on each side. You get the slope of one side, never the average of both. At a limit, it's the side inside the range:

```python
from fugacio.sim import bare_module_cost

def cost(area):
    return bare_module_cost("heat_exchanger", area).bare_module

jax.grad(cost)(1000.0)  # $743 for each m^2, just inside the range
jax.grad(cost)(1001.0)  # 0.0, because the cost stays flat outside it
```

**A constraint switches on or off.** The derivative of an optimum jumps when the set of active constraints changes.

**A component is absent.** Most derivatives with respect to its flow are exact, so you can ask what adding some of it would do. There are two exceptions, where the true slope is infinite:

- The entropy of a mixture contains \(x \ln x\). Fugacio leaves out the infinite part, so the entropy, the Gibbs energy, and an isentropic flash report a finite slope that isn't the real one.
- A reaction order below 1 makes the rate rise infinitely fast from zero. The reported slope is 0.

If you need one of those, start from a trace of the component, such as a mole fraction of 1e-6. Derivatives with respect to the components that are present aren't affected.

**A stream is empty.** It has no composition, so units assume equal amounts of every component, and derivatives with respect to its flows are rough. All the others are exact.

**A correlation reaches the critical point.** The heat of vaporization and the surface tension fall to zero there with an infinite slope. At the critical temperature and above, Fugacio reports the value and slope of the far side: zero.

**The solution isn't unique.** A pure fluid at its boiling point can have any vapor fraction at the same temperature and pressure. Specify enthalpy or vapor fraction instead. [Reliability](reliability.md#keep-a-streams-phase-state) explains how.

## Check a derivative

If a derivative surprises you, compare it with a centered difference:

```python
step = 100.0  # Pa
exact = jax.grad(vapor_fraction)(8e5)
change = vapor_fraction(8e5 + step) - vapor_fraction(8e5 - step)
estimate = change / (2 * step)
abs(estimate / exact - 1)  # below 1e-6
```

Fugacio's test suite makes this comparison for every solver, and a [sensitivity study](process-cases.md#sweeps-sensitivities-and-optimization) repeats it for your own case before it reports a result.

## Add your own solver

To give a custom equation the same behavior, write its residual and call `newton_system_with_info`. The initial guess doesn't affect the derivative, and a failed solve is gated automatically:

```python
from fugacio.thermo import newton_system_with_info

def square_root(a):
    solved = newton_system_with_info(
        lambda x, a: x**2 - a, a, jnp.array([1.0]), lower=jnp.array([0.0])
    )
    return solved.value[0]

square_root(4.0)            # 2.0
jax.grad(square_root)(4.0)  # 0.25
```

`fixed_point_with_info` does the same for \(x = g(x, \theta)\), and `bracketed_root_with_info` for a scalar root inside known bounds. The [solver reference](api/thermo/solvers.md) covers their options.

These solvers can be differentiated twice as well. If you have a solver that isn't written in this form, pass its detached answer to `implicit_solution` rather than writing a `jax.custom_jvp` that returns it. JAX drops such a rule inside a loop when you ask for a second derivative in reverse mode, and it treats the answer as a constant from then on:

```python
from fugacio.thermo.implicit import implicit_solution

def square_root(a):
    root = jax.lax.stop_gradient(jnp.sqrt(a))  # any solver
    return implicit_solution(lambda x, a: x**2 - a, root, a, jnp.asarray(True))

def total(a):
    add = lambda carry, share: (carry + square_root(share * a), None)
    return jax.lax.scan(add, 0.0, jnp.array([0.25, 0.75]))[0]

jax.grad(jax.grad(total))(4.0)  # -0.0427
```
