---
tags: [MPC, NMPC, LQR, Kalman filter, state estimation]
description: Model predictive control, state estimation, and optimal control, with exact gradients through every controller.
api:
  - fugacio.sim
---

# Model predictive control

<p class="fg-lede" markdown>A PID loop reacts to the error it sees. A predictive controller looks ahead, plans around its limits, and handles several interacting variables at once.</p>

At every sample, model predictive control (MPC) solves a small optimization problem. It predicts the next few steps, finds the best sequence of inputs that respects the limits, and applies the first one. At the next sample, it measures and plans again.

## Build a controller

You need a linear model of the plant and two weights: `q` for tracking error and `r` for control effort. This plant is a mass on a frictionless track, with its position as the output and a force as the input. A `StateSpace` holds the matrices of the model. The next state is `a @ x + b @ u`, and the output is `c @ x + d @ u`:

```python
import jax.numpy as jnp
from fugacio.sim import (
    StateSpace, constant_setpoint, linear_feedback, linear_mpc,
    simulate_closed_loop,
)

dt = 0.1
plant = StateSpace(
    a=jnp.array([[1.0, dt], [0.0, 1.0]]),
    b=jnp.array([[0.5 * dt**2], [dt]]),
    c=jnp.array([[1.0, 0.0]]),
    d=jnp.zeros((1, 1)),
)
mpc = linear_mpc(
    plant, q=10.0, r=0.1, horizon=20, u_min=-1.0, u_max=1.0, du_max=0.3,
)

controller, memory = linear_feedback(mpc, jnp.zeros(2))
loop = simulate_closed_loop(
    lambda x, u: plant.a @ x + plant.b @ u,
    controller, jnp.zeros(2), memory,
    constant_setpoint(1.0, 60),
    measure=lambda x: plant.c @ x,
)
loop.outputs[-1]  # [1.0]
```

--8<-- "figures/mpc-step.html"

A PID controller can't look ahead to its limits, so it can't plan when to start braking. This one can, because the limits are part of its problem.

To run the controller yourself, call `mpc.init_state` once and `mpc.step` at every sample, with the state, the measurement, and the setpoint:

```python
state = mpc.init_state(jnp.zeros(2))
u, state = mpc.step(state, jnp.array([0.0]), jnp.array([1.0]))
u  # [0.3], the most that the rate limit allows
```

What the controller does by default:

- **Input limits are hard.** The plan stays within `u_min`, `u_max`, and `du_max`, unless they conflict. That happens when the last input is so far outside its range that the rate limit can't bring it back in one step. Limits on the output are soft, so they never leave the problem without a solution.
- **It removes steady offset.** It estimates a constant disturbance from the difference between the measurement and its prediction, so a load change or an imperfect model doesn't leave a permanent error. For a stable plant, the disturbance acts on the outputs. For a plant that integrates, such as the mass above, it acts on the inputs, because a constant shift of the output would look just like a different position. Pass `disturbance="input"` or `"output"` to choose for yourself.
- **It accounts for what comes after the horizon.** The cost of the final state comes from the infinite-horizon solution, which helps to keep a short horizon stable.

Here's the same controller with a steady push that it doesn't know about:

```python
controller, memory = linear_feedback(mpc, jnp.zeros(2))
pushed = simulate_closed_loop(
    lambda x, u: plant.a @ x + plant.b @ (u + 0.3),
    controller, jnp.zeros(2), memory,
    constant_setpoint(1.0, 200),
    measure=lambda x: plant.c @ x,
)
pushed.outputs[-1]  # [1.0]
```

If the limits contradict each other, `mpc.step` raises an error, or gives NaN in compiled code. `mpc.solve` returns the best attempt, with a `report` that says whether it's optimal.

The model can't have a direct path from input to output, so `d` must be zero. If your model is continuous, pass `discretize=True` and `dt`, or convert it with `c2d`. To get a linear model from a nonlinear one, use [`linearize`](dynamics.md#analyze-a-linear-model).

## Estimate what you can't measure

A controller needs the full state of the plant, but you usually measure only part of it. An estimator fills in the rest by combining a model with the measurements:

| Estimator | Use it when |
| --- | --- |
| `KalmanFilter` | The model is linear |
| `ExtendedKalmanFilter` | The model is mildly nonlinear |
| `UnscentedKalmanFilter` | The model is strongly nonlinear |
| `moving_horizon_estimate` | You want to refit a window of recent data at once |

`moving_horizon_estimate` also accepts `state_bounds`, which every state in the window respects. Use them for quantities that can't be negative, such as concentrations.

The three filters hold a `GaussianState`, which is a mean and a covariance. This filter tracks a pendulum from its angle alone and estimates its speed:

```python
from fugacio.sim import ExtendedKalmanFilter, GaussianState

def pendulum_step(x, u):
    angle, speed = x
    return jnp.array([
        angle + 0.05 * speed,
        speed - 0.05 * (9.81 * jnp.sin(angle) - u[0]),
    ])

ekf = ExtendedKalmanFilter(
    f=pendulum_step, h=lambda x: x[:1],
    q=1e-4 * jnp.eye(2), r=jnp.array([[1e-2]]),
)
belief = GaussianState(mean=jnp.array([0.3, 0.0]), cov=0.1 * jnp.eye(2))
belief = ekf.step(belief, jnp.array([0.0]), jnp.array([0.32]))
belief.mean  # [0.3182, -0.1525]
```

`step` takes the belief, the input, and the new measurement. It predicts and then corrects, and `filter` processes a whole sequence. The extended filter takes its derivatives from automatic differentiation, so you write only the model.

## Control a nonlinear plant

A linear model holds near one operating point. `nonlinear_mpc` plans with the real equations instead:

```python
from fugacio.sim import discretize, nonlinear_mpc, quadratic_tracking

def pendulum(t, x, u, theta):
    angle, speed = x
    return jnp.array([speed, -9.81 * jnp.sin(angle) + u[0]])

stage, terminal = quadratic_tracking(
    q=jnp.array([10.0, 1.0]), r=jnp.array([0.1])
)
nmpc = nonlinear_mpc(
    discretize(pendulum, dt=0.05), stage_cost=stage, terminal_cost=terminal,
    horizon=25, n_input=1, u_min=-5.0, u_max=5.0,
)

upright = {"r": jnp.array([jnp.pi, 0.0])}
u, plan = nmpc.step(jnp.array([3.0, 0.0]), jnp.zeros(1), theta=upright)
u  # [3.016]
```

Pass `plan` to the next step as the starting guess. If you set a rate limit with `du_max`, the second argument, which is the last input, is what it's measured from. For *economic* MPC, replace the tracking cost with energy use or product value.

## Tune by gradient

The whole loop is differentiable, including the optimization inside the controller. `tune_mpc` uses that to improve the weights by following the gradient of a closed-loop cost:

```python
from fugacio.sim import closed_loop_cost, tune_mpc

lag = StateSpace(
    a=jnp.array([[0.9]]), b=jnp.array([[0.1]]),
    c=jnp.array([[1.0]]), d=jnp.zeros((1, 1)),
)

def simulate(log_r):
    mpc = linear_mpc(lag, q=1.0, r=jnp.exp(log_r[0]), horizon=15)
    controller, memory = linear_feedback(mpc, jnp.zeros(1))
    return simulate_closed_loop(
        lambda x, u: lag.a @ x + lag.b @ u,
        controller, jnp.zeros(1), memory,
        constant_setpoint(1.0, 40),
        measure=lambda x: lag.c @ x,
    )

def performance(loop):
    return closed_loop_cost(loop, move_weight=0.05)

tuned = tune_mpc(simulate, jnp.zeros(1), performance=performance)
performance(simulate(jnp.zeros(1)))  # 2.883 before
tuned.fun                            # 0.598 after
jnp.exp(tuned.x[0])                  # 0.0247, the effort weight it found
```

Give the cost something to push back against speed, as `move_weight` does here. Without it, the best controller is the most violent one.

## The building blocks

### Optimal feedback

`dlqr` and `lqr` compute the best constant gain for a linear plant without limits, in discrete and continuous time. `kalman_gain` solves the matching estimation problem:

```python
import jax
from fugacio.sim import dlqr, kalman_gain

q = jnp.diag(jnp.array([1.0, 0.0]))
gain, cost_to_go = dlqr(plant.a, plant.b, q, jnp.array([[0.1]]))
gain  # [[2.789, 2.362]], so u = -2.789 position - 2.362 speed

filter_gain, covariance = kalman_gain(
    plant.a, plant.c, 1e-3 * jnp.eye(2), jnp.array([[1e-2]])
)
```

Both solve a Riccati equation, `dare` or `care`, and both are differentiable. The result is NaN if no gain can stabilize the plant. You can therefore design a plant and its controller together.

### Quadratic programs

`solve_qp` is the solver inside linear MPC. It minimizes \(\tfrac{1}{2}x^{\mathsf T} P x + q^{\mathsf T} x\) subject to equalities, inequalities, and bounds, and you can use it for anything:

```python
from fugacio.sim import solve_qp

def best(limit):
    return solve_qp(
        jnp.diag(jnp.array([2.0, 2.0])), jnp.array([-2.0, -5.0]),
        g_ineq=jnp.array([[1.0, 1.0]]), h_ineq=jnp.array([limit]),
        lb=jnp.zeros(2),
    ).x

best(3.0)                # [0.75, 2.25]
jax.jacobian(best)(3.0)  # [0.5, 0.5]: extra room is shared equally
```

The solver scales the problem first, so your units don't matter. It then checks the full optimality conditions, and `converged` is true only if they hold. The `report` tells an infeasible problem from one that ran out of iterations.

The derivative comes from the optimality conditions at the solution, not from the iterations.
