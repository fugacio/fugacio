---
tags: [PID, controller, tuning, ODE, transient]
description: Simulate processes through time, tune PID controllers, fit models to step data, and optimize trajectories with gradients.
api:
  - fugacio.sim
  - fugacio.sim.control
  - fugacio.sim.dynamics
---

# Dynamics and PID control

<p class="fg-lede" markdown>A steady-state model tells you where a plant settles. A dynamic model tells you how it gets there, how long that takes, and whether the controller overshoots on the way.</p>

## Control a heated tank

This tank holds 200 mol of water. Cold water flows in at 5 mol/s, and a controller adjusts the heater to reach 330 K:

```python
import jax.numpy as jnp
from fugacio.sim import Stream, package_for, pi
from fugacio.sim.dynamics import DynamicFlowsheet, ThermalMass

feed = Stream(
    n=jnp.array([5.0]), t=jnp.asarray(290.0), p=jnp.asarray(101325.0),
    components=("water",),
)
tank = ThermalMass(
    name="tank", components=("water",), holdup=200.0,
    ua=20.0, t_ambient=290.0, t0=300.0, model=package_for(("water",), "iapws"),
)

plant = DynamicFlowsheet()
plant.feed("feed", feed)
plant.add(tank, inputs=["feed"])
plant.control(
    pi(kc=300.0, tau_i=120.0, u_min=0.0, u_max=5e4),
    measurement=("tank", "temperature"), setpoint=330.0,
    actuator=("tank", "duty"),
)

result = plant.simulate(ts=jnp.linspace(0.0, 6000.0, 601))
temperature = result.measurement("tank", "temperature")
temperature[60]                         # 327.68 K after 10 minutes
temperature[-1]                         # 330.00 K at the end
result.controls["tank.duty"][-1] / 1e3  # 15.86 kW
```

A controller's gain has the units of its actuator over those of its measurement, so `kc` is in W/K here. `tau_i` is in seconds.

At steady state, 15.06 kW heats the water, exactly as in a [heater](flowsheeting.md) with the same `model`, and 0.80 kW escapes to the surroundings. Without a `model`, the tank uses Peng-Robinson, as every other unit does.

A dynamic unit stores material or energy, and that inventory changes with time. Units can be added in any order, and they can form a recycle. The loop needs at least one unit whose outlet flow doesn't depend on its inlet, such as a `LevelTank`. A loop of only `MixingTank` and `ThermalMass` units, which pass their inlet flow straight through, raises an error.

| Unit | What it stores | Use it for |
| --- | --- | --- |
| `LevelTank` | Moles of each component | Liquid level and composition, and overflow if you give it a `height` |
| `MixingTank` | Composition | A tank with constant holdup |
| `ThermalMass` | Temperature | A heated or cooled tank of liquid or gas |
| `DynamicCSTR` | Concentrations and temperature | A reactor that can run away |
| `GasReceiver` | Moles of gas | Pressure in a surge drum |
| `DynamicFlash` | Moles of liquid | Composition in a separator |

A feed can be constant or a function of time.

A controller can read only what follows from a unit's contents, such as its level, temperature, pressure, or composition. Flows and heat release are recorded in the results, but they can't drive a controller. A valve that nothing drives stays shut. A misspelled unit, measurement, or actuator raises an error that lists the valid names.

A few settings matter more than their defaults suggest:

- **A tank's temperature.** Only `ThermalMass` and `DynamicCSTR` have an energy balance. Every other unit stays at its own `t`, which is 298.15 K unless you set it, and its outlets leave at that temperature whatever the inlet's is.
- **The direction of a controller.** A controller raises its output when the measurement is too low. If the output drains the tank, as a valve on its outlet does, pass `direction="direct"` to turn that around.
- **The starting output.** A controller starts from an output of 0. To start from a steady state instead, pass its value to `control` as `u0`.

`ThermalMass` holds a liquid unless you pass `phase="vapor"`. Its contents never boil or condense, so keep them on one side of the boiling point.

## Tune a controller

There are two ways to choose the gains. The classic way is to fit a simple model to a step test, and then apply a published rule. `fit_fopdt` finds the gain, time constant, and dead time from the data. It assumes a step of size 1, so pass the real size as `u_step`:

```python
from fugacio.sim import fit_fopdt, fopdt_step
from fugacio.sim.control import imc_tuning

t = jnp.linspace(0.0, 40.0, 81)
measured = fopdt_step(t, 2.0, 5.0, 1.5)  # stands in for your plant data

model = fit_fopdt(t, measured)
model.gain       # 2.0
model.tau        # 5.0 s
model.dead_time  # 1.5 s

controller = imc_tuning(model, controller="PI", tau_c=2.0)
controller.kc     # 0.714
controller.tau_i  # 5.0 s
```

The other rules are `ziegler_nichols`, `cohen_coon`, and `amigo`. They trade speed for safety in different ways:

--8<-- "figures/pid-step.html"

Ziegler-Nichols is quick but overshoots by 35%. AMIGO is slow but tolerates a poor model.

The second way uses the gradient. Because the whole simulation is differentiable, `tune_pid` can improve the gains directly. Here the dead time is a chain of six short lags:

```python
from fugacio.sim import iae, odeint, tune_pid

ts = jnp.linspace(0.0, 30.0, 151)
lags = 6

def response(gains):
    pid = pi(kc=gains["kc"], tau_i=gains["tau_i"])

    def rhs(t, s, theta):
        u = pid.output(s["pid"], 1.0, s["lags"][-1])
        inflow = jnp.concatenate([s["y"][None], s["lags"][:-1]])
        return {
            "y": (2.0 * u - s["y"]) / 5.0,
            "lags": (inflow - s["lags"]) * lags / 1.5,
            "pid": pid.derivative(s["pid"], 1.0, s["lags"][-1]),
        }

    rest = {
        "y": jnp.asarray(0.0),
        "lags": jnp.zeros(lags),
        "pid": pid.init_state(0.0),
    }
    return odeint(rhs, rest, ts, substeps=4)["lags"][:, -1]

start = {"kc": 0.714, "tau_i": 5.0}
tuned = tune_pid(
    response, start, setpoint=1.0, ts=ts,
    bounds=({"kc": 0.05, "tau_i": 0.5}, {"kc": 20.0, "tau_i": 50.0}),
)
tuned.x["kc"]                         # 1.16
iae(ts, response(start), 1.0)         # 3.60
iae(ts, response(tuned.x), 1.0)       # 3.08
tuned.at_bound["kc"]                  # 0.0, between its bounds
```

The tuned loop has 14% less accumulated error, but its overshoot rises from 1% to 13%. A controller does exactly what its objective asks, so choose the objective with care. You can minimize the absolute error (`"iae"`), the squared error (`"ise"`), or the time-weighted error (`"itae"`), which punishes a slow finish.

!!! note "Check the result, not only the flag"

    `converged` can be false for a perfectly good result, as it is here. The absolute error has a kink wherever the response crosses the setpoint, so the gradient doesn't settle at zero, and the search ends where it can't improve any further. Compare the error before and after, and look at the response.

    The opposite happens too: a run can converge with a gain on its bound. Then you chose that gain, not the objective. `at_bound` shows it, with -1 for the lower bound and 1 for the upper one. A tank without dead time always asks for the highest gain you allow, so limit it to what your valve and your measurement noise can take.

Each iteration simulates the response several times, so tune with a quick model. Tuning the heated tank above takes about ten times as long with `"iapws"` as with Peng-Robinson, and the gains differ by less than 1%.

`step_info` summarizes any response: overshoot, rise time, settling time, and error. The settling time is NaN if the record ends before the response settles.

After a setpoint change, the response has settled once it stays within 2% of the step. After a disturbance, it starts at its setpoint, and there's no step. `step_info` then uses 2% of the largest deviation, which it reports as `peak_deviation`, and the overshoot and the rise time are NaN. To compare two controllers under the same disturbance, pass the same `size` to both. Otherwise, the one that holds the variable closer also has to meet a narrower band:

```python
from fugacio.sim import step_info

t = jnp.linspace(0.0, 60.0, 601)
level = 2.0 + 0.3 * (t / 5.0) * jnp.exp(1.0 - t / 5.0)  # an upset that dies out

upset = step_info(t, level, 2.0)
upset.peak_deviation  # 0.30 m
upset.settling_time   # 34.2 s

same_band = step_info(t, level, 2.0, size=1.0)
same_band.settling_time  # 27.0 s, to within 0.02 m
```

### What the PID does

`PID` works the way an industrial controller does. The derivative acts on a filtered measurement, so a setpoint change doesn't cause a derivative kick. The proportional term still jumps with the setpoint, and a `beta` below 1 softens that. When the output hits a limit, the integral stops winding up. The gains are ordinary differentiable values, and the controller's memory is part of the simulation's state.

## Integrate your own equations

Any function of the form `f(t, y, theta)` will do. The state can be an array or a dictionary:

```python
import jax
from fugacio.sim import integrate, odeint

def oscillator(t, y, theta):
    frequency, damping = theta
    position, velocity = y
    return jnp.array([
        velocity,
        -frequency**2 * position - 2 * damping * frequency * velocity,
    ])

start = jnp.array([1.0, 0.0])
ts = jnp.linspace(0.0, 20.0, 401)

path = odeint(oscillator, start, ts, (1.5, 0.2))  # every point in ts
path.shape                                        # (401, 2)

end = integrate(oscillator, start, 0.0, 20.0, (1.5, 0.2), rtol=1e-8, atol=1e-10)
end.y  # [-0.001536, 0.003415]
```

| Feature | `odeint` | `integrate` |
| --- | --- | --- |
| Returns | The whole trajectory | The final state |
| Step size | Fixed; set it with `ts` and `substeps` | Adapts to meet `rtol` and `atol` |
| Methods | Euler, RK4, Dormand-Prince, implicit Euler, trapezoidal, TR-BDF2 | Dormand-Prince |
| Gradient | Forward and reverse mode | Reverse mode only |
| Best for | Control loops, plots, and stiff systems | Accurate end points |

If `integrate` runs out of steps, or the solution blows up before the end, `end.y` is NaN, `end.converged` is false, and `end.report` says why.

### Choose a step that's short enough

The default method, `"rk4"`, needs a step shorter than about 2.8 times the fastest time constant of your system. Beyond that, the path blows up, or it settles smoothly at a state that isn't steady. A well-controlled loop is faster than the plant alone, so it needs shorter steps too. A `StepSizeWarning` tells you when a step is too long.

Either raise `substeps`, or choose an implicit method, which stays stable at any step. That's the better choice for a stiff system, which has both very fast and very slow parts:

| Method | Error | With steps much longer than the fastest time constant |
| --- | --- | --- |
| `"tr_bdf2"` | Falls with the square of the step | Settles at once |
| `"implicit_euler"` | Falls with the step | Settles at once |
| `"trapezoidal"` | Falls with the square of the step | Rings |

This tank passes 20 mol/s and holds only 20 mol, so its time constant is one second. Steps of 2.85 seconds are too long for RK4:

```python
plant = DynamicFlowsheet()
plant.feed("feed", Stream(
    n=jnp.array([10.0, 10.0]), t=jnp.asarray(300.0), p=jnp.asarray(1e5),
    components=("benzene", "toluene"),
))
plant.add(ThermalMass(
    name="tank", components=("benzene", "toluene"),
    holdup=20.0, t0=300.0, duty_setpoint=8e4,
), inputs=["feed"])

def final_temperature(**options):
    path = plant.simulate(2.85 * jnp.arange(200), **options)
    return path.measurement("tank", "temperature")[-1]

final_temperature(substeps=1)                    # 309.6 K, with a warning
final_temperature(substeps=4)                    # 329.1 K
final_temperature(method="tr_bdf2", substeps=1)  # 329.1 K
```

An implicit method takes several times as long to compile, because it solves equations at every step. Each step checks its own convergence, and one that fails makes the rest of the path NaN.

## Analyze a linear model

`linearize` turns any model into a linear one around an operating point, with exact derivatives:

```python
from fugacio.sim.control import dc_gain, linearize, poles, second_order_ss

a, b, c, _ = second_order_ss(gain=3.0, wn=2.0, zeta=0.4)
linear = linearize(
    lambda x, u, theta: a @ x + b @ jnp.atleast_1d(u),
    jnp.zeros(2), jnp.zeros(1),
    output=lambda x, u, theta: c @ x,
)
poles(linear)    # -0.8 + 1.83j and -0.8 - 1.83j: stable, but it oscillates
dc_gain(linear)  # [[3.0]]
```

From there, `is_stable`, `bode`, `controllability`, and `observability` answer the usual questions. `is_stable` and `dc_gain` expect a continuous model, so call them before you convert it to discrete time. A linear model is also what [model predictive control](advanced-control.md) needs.

## Fit and optimize trajectories

`estimate_dynamics` adjusts a model's parameters until its simulation matches measurements. This one recovers a decay rate:

```python
from fugacio.sim.dynamics import estimate_dynamics

t = jnp.linspace(0.0, 6.0, 60)
data = jnp.exp(-0.7 * t)

fit = estimate_dynamics(
    lambda t, y, theta: -theta["k"] * y, jnp.asarray(1.0), t, data,
    {"k": jnp.asarray(0.2)},
)
fit.theta["k"]  # 0.7
```

`optimal_control` goes the other way. It finds the sequence of inputs that gives the best trajectory. This batch turns A into B, but B decomposes into C, faster when it's hot. Which temperature profile makes the most B in one hour?

```python
from fugacio.sim.dynamics import optimal_control

def batch(t, y, temperature, theta):
    a, b = y
    k1 = 4000.0 * jnp.exp(-2500.0 / temperature[0])
    k2 = 6.2e5 * jnp.exp(-5000.0 / temperature[0])
    return jnp.array([-k1 * a**2, k1 * a**2 - k2 * b])

best = optimal_control(
    batch, jnp.array([1.0, 0.0]), jnp.linspace(0.0, 1.0, 21),
    u_init=jnp.full((20, 1), 340.0),
    stage_cost=lambda t, y, u, theta: 0.0,
    terminal_cost=lambda y, theta: -y[1],
    bounds=(298.0, 398.0),
)
best.result.converged    # True
best.trajectory[-1, 1]   # 0.6105
best.u[jnp.array([0, 10, 19]), 0]  # [372, 331, 327] K
```

The published optimum is 0.6108. The batch starts hot, to make B quickly, and cools as there's more of it to lose.
