"""Copilot tools for the time-domain dynamics and control layer.

These expose `fugacio.sim.control` and `fugacio.sim.dynamics` to the LLM
design agent as deterministic, JSON-in/JSON-out calculations: identify a first-
order-plus-dead-time (FOPDT) model from step data, turn it into PID gains by a
named tuning rule, simulate the resulting closed loop, and compare tuning rules on
their closed-loop performance.

The closed-loop simulator takes steps that resolve the fastest time constant of the
loop and represents the transport delay as an integer-sample shift buffer carried
through a `jax.lax.scan`, so dead time is handled honestly rather than by a
Pade approximation. The controller is the library `PID`.
"""

from __future__ import annotations

import math
from itertools import pairwise
from typing import Any

import jax
import jax.numpy as jnp

from fugacio.copilot.registry import (
    JsonDict,
    ToolSpec,
    choice,
    finite,
    integer,
    number,
    numbers,
    parameters,
    positive,
)
from fugacio.sim import (
    PID,
    FOPDTModel,
    PIDState,
    amigo,
    cohen_coon,
    fit_fopdt,
    imc_tuning,
    step_info,
    ziegler_nichols,
)

_RULES = {
    "imc": imc_tuning,
    "ziegler_nichols": ziegler_nichols,
    "cohen_coon": cohen_coon,
    "amigo": amigo,
}


def _build_pid(
    model: FOPDTModel,
    rule: str,
    controller: str,
    tau_c: float | None,
    output_min: float | None,
    output_max: float | None,
) -> PID:
    """Construct a `PID` from an FOPDT model by a named tuning rule."""
    if tau_c is not None and rule != "imc":
        raise ValueError("only the imc rule uses tau_c")
    limits = _limits(output_min, output_max)
    if rule == "imc":
        return imc_tuning(model, tau_c=tau_c, controller=controller, **limits)
    if float(model.dead_time) == 0.0:
        raise ValueError(f"the {rule} rule needs a dead time above zero; use imc instead")
    return _RULES[rule](model, controller=controller, **limits)


def _process(gain: float, tau: float, dead_time: float) -> FOPDTModel:
    """The process model of a tool call."""
    if gain == 0.0:
        raise ValueError("gain can't be zero, because the input would have no effect")
    return FOPDTModel(
        gain=jnp.asarray(gain), tau=jnp.asarray(tau), dead_time=jnp.asarray(dead_time)
    )


def _limits(output_min: float | None, output_max: float | None) -> JsonDict:
    """Output limits as keyword arguments of a `PID`."""
    if output_min is not None and output_max is not None and output_min >= output_max:
        raise ValueError("output_min must be below output_max")
    if (output_min or 0.0) > 0.0 or (0.0 if output_max is None else output_max) < 0.0:
        raise ValueError(
            "the process starts at rest with an output of zero, so output_min can't be above "
            "zero or output_max below it"
        )
    given = {"u_min": output_min, "u_max": output_max}
    return {key: value for key, value in given.items() if value is not None}


def _default_horizon(model: FOPDTModel) -> float:
    """A settling-capturing simulation horizon for an FOPDT loop."""
    tau = float(model.tau)
    lag = float(model.dead_time)
    return max(12.0 * (tau + lag), 10.0 * tau, 1.0)


#: Steps in the fastest time constant of the loop, and the most steps in a simulation.
_STEPS_PER_TIME_CONSTANT = 40
_MAX_STEPS = 400_000


def _time_step(model: FOPDTModel, pid: PID, t_final: float) -> tuple[float, int]:
    """Step (s) that resolves the loop, and the number of steps in the dead time.

    Raises:
        ValueError: If the horizon would take too many steps.
    """
    tau, lag = float(model.tau), float(model.dead_time)
    tau_i, tau_d = float(jnp.asarray(pid.tau_i)), float(jnp.asarray(pid.tau_d))
    # Proportional action alone speeds the process up by this factor.
    closed = tau / (1.0 + abs(float(model.gain) * float(jnp.asarray(pid.kc))))
    # The simulation solves the derivative filter exactly, so a coarser step will do for it.
    times = [closed, tau_i, 4.0 * tau_d / pid.n_filter, lag]
    dt = min(time for time in times if time > 0.0) / _STEPS_PER_TIME_CONSTANT
    delay = math.ceil(lag / dt - 1e-9)
    dt = lag / delay if delay else dt
    if t_final / dt > _MAX_STEPS:
        raise ValueError(
            f"a simulation of {t_final:g} s would need steps of {dt:.2g} s to follow this loop; "
            f"choose a horizon below {_MAX_STEPS * dt:.3g} s or slower settings"
        )
    return dt, delay


def _simulate_closed_loop(
    model: FOPDTModel, pid: PID, setpoint: float, t_final: float
) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Servo (setpoint-step) response of an FOPDT plant under ``pid``.

    Returns ``(t, y, u)`` on a uniform grid that resolves the fastest part of the loop. The
    plant starts at rest and the setpoint steps to ``setpoint`` at ``t = 0``. The input is
    constant over each step, for which the plant and the derivative filter are solved
    exactly, and the dead time is a whole number of steps.
    """
    dt, delay = _time_step(model, pid, t_final)
    n_steps = math.ceil(t_final / dt)
    plant_step = -jnp.expm1(-dt / model.tau)
    sp = jnp.asarray(float(setpoint))

    def step(carry: tuple[jnp.ndarray, PIDState, jnp.ndarray], n: jnp.ndarray) -> tuple[Any, Any]:
        y, cs, queue = carry
        u = pid.output(cs, sp, y)
        queue = jnp.concatenate([queue, u[None]])
        rate = pid.derivative(cs, sp, y)
        filter_time = jnp.maximum(jnp.asarray(pid.tau_d) / pid.n_filter, 1e-30)
        filtered = -jnp.expm1(-dt / filter_time) * filter_time
        cs = PIDState(i=cs.i + dt * rate.i, x_d=cs.x_d + filtered * rate.x_d)
        # What reaches the plant during this step left the controller between two samples.
        # The first one starts at a jump, so there's nothing before it to average with.
        delayed = jnp.where(n >= delay, 0.5 * (queue[0] + queue[min(delay, 1)]), queue[0])
        return (y + plant_step * (model.gain * delayed - y), cs, queue[1:]), (y, u)

    start = (jnp.asarray(0.0), pid.init_state(0.0, 0.0), jnp.zeros(delay))
    _, (ys, us) = jax.lax.scan(step, start, jnp.arange(n_steps + 1))
    return dt * jnp.arange(n_steps + 1), ys, us


def response_metrics(
    t: jnp.ndarray, y: jnp.ndarray, setpoint: float, *, scale: float | None = None
) -> JsonDict:
    """Step metrics of one response, with null for a time or ratio that doesn't exist.

    Args:
        t: Times (s).
        y: Response at each time.
        setpoint: Setpoint.
        scale: Size of the change that the 2% settling band refers to. The default is
            the distance from the first sample to the setpoint.

    Returns:
        The metrics. ``settled`` says whether the response stays within 2% of the step
        around the setpoint by the end of the record.
    """
    if not bool(jnp.all(jnp.isfinite(y))):
        raise ValueError(
            "the closed loop is unstable: its response grows without limit; "
            "check the sign of the controller gain and make the gain smaller"
        )
    info = step_info(t, y, setpoint)
    step = abs(setpoint - float(y[0]))
    settling_time = finite(info.settling_time)
    settled = abs(float(y[-1]) - setpoint) <= 0.02 * (scale or step)
    if step == 0.0:  # there's no step to rise along or overshoot
        return {
            "settled": settled,
            "overshoot_fraction": None,
            "rise_time_s": None,
            "settling_time_s": None,
            "peak_time_s": None,
            "steady_state_error": float(info.steady_state_error),
            "iae": float(info.iae),
        }
    settled = settled and settling_time is not None and settling_time < float(t[-1])
    return {
        "settled": settled,
        "overshoot_fraction": finite(info.overshoot),
        "rise_time_s": finite(info.rise_time),
        "settling_time_s": settling_time if settled else None,
        "peak_time_s": float(info.peak_time),
        "steady_state_error": float(info.steady_state_error),
        "iae": float(info.iae),
    }


def unsettled_note(metrics: JsonDict, setpoint: float, name: str = "The response") -> str:
    """A sentence that explains a response that didn't settle.

    Args:
        metrics: The response's metrics.
        setpoint: The setpoint.
        name: Name of the response, to begin the sentence.

    Returns:
        The sentence.
    """
    final = setpoint - metrics["steady_state_error"]
    return (
        f"{name} didn't settle within 2% of the step by the end of the simulation. It ends "
        f"at {final:.4g} against a setpoint of {setpoint:.4g}."
    )


def _loop_result(t: jnp.ndarray, y: jnp.ndarray, setpoint: float) -> JsonDict:
    """Metrics of a PID loop, with a note if it didn't settle."""
    metrics = response_metrics(t, y, setpoint)
    if not metrics["settled"]:
        metrics["note"] = unsettled_note(metrics, setpoint) + (
            " Check for a saturated output, a loop without integral action, or gains that "
            "are too high or too low."
        )
    return metrics


def _thin(values: jnp.ndarray, points: int) -> list[float]:
    n = values.shape[0]
    idx = jnp.linspace(0, n - 1, min(int(points), n)).round().astype(int)
    return [float(values[i]) for i in idx]


def _identify_fopdt(
    time: list[float],
    response: list[float],
    input_step: float = 1.0,
) -> JsonDict:
    """Fit an FOPDT model ``K e^{-Ls}/(tau s + 1)`` to a measured step response."""
    if len(time) != len(response):
        raise ValueError(
            f"time has {len(time)} entries and response has {len(response)}; give one of each "
            "for every sample"
        )
    if any(b <= a for a, b in pairwise(time)) or time[0] < 0.0:
        raise ValueError("time must increase from zero or later")
    if input_step == 0.0 or max(response) == min(response):
        raise ValueError("an input step of zero or a constant response identifies nothing")
    t = jnp.asarray(time, dtype=float)
    y = jnp.asarray(response, dtype=float)
    model = fit_fopdt(t, y, float(input_step))
    pred = y[0] + _fopdt_curve(t, model, float(input_step))
    ss_res = float(jnp.sum((y - pred) ** 2))
    ss_tot = float(jnp.sum((y - jnp.mean(y)) ** 2))
    return {
        "gain": float(model.gain),
        "tau_s": float(model.tau),
        "dead_time_s": float(model.dead_time),
        "input_step": float(input_step),
        "r_squared": 1.0 - ss_res / ss_tot if ss_tot > 0.0 else 1.0,
    }


def _fopdt_curve(t: jnp.ndarray, model: FOPDTModel, u: float) -> jnp.ndarray:
    from fugacio.sim import fopdt_step

    return fopdt_step(t, model.gain, model.tau, model.dead_time, u=u)


def _tune_pid(
    gain: float,
    tau: float,
    dead_time: float,
    rule: str = "imc",
    controller: str = "PI",
    tau_c: float | None = None,
    setpoint: float = 1.0,
    output_min: float | None = None,
    output_max: float | None = None,
) -> JsonDict:
    """Tune a PID for an FOPDT model by a named rule and report closed-loop quality."""
    model = _process(gain, tau, dead_time)
    pid = _build_pid(model, rule, controller, tau_c, output_min, output_max)
    t_final = _default_horizon(model)
    t, y, _u = _simulate_closed_loop(model, pid, float(setpoint), t_final)
    return {
        "rule": rule,
        "controller": controller,
        "kc": float(jnp.asarray(pid.kc)),
        "tau_i_s": float(jnp.asarray(pid.tau_i)),
        "tau_d_s": float(jnp.asarray(pid.tau_d)),
        "closed_loop": _loop_result(t, y, float(setpoint)),
    }


def _closed_loop_response(
    gain: float,
    tau: float,
    dead_time: float,
    kc: float,
    tau_i: float | None = None,
    tau_d: float = 0.0,
    setpoint: float = 1.0,
    t_final: float | None = None,
    points: int = 41,
    output_min: float | None = None,
    output_max: float | None = None,
) -> JsonDict:
    """Simulate the FOPDT + PID servo response for explicit gains; return the trajectory."""
    model = _process(gain, tau, dead_time)
    limits = _limits(output_min, output_max)
    pid = PID(
        kc=jnp.asarray(float(kc)),
        tau_i=jnp.inf if tau_i is None else jnp.asarray(float(tau_i)),
        tau_d=jnp.asarray(float(tau_d)),
        **limits,
    )
    horizon = _default_horizon(model) if t_final is None else float(t_final)
    t, y, u = _simulate_closed_loop(model, pid, float(setpoint), horizon)
    return {
        "setpoint": float(setpoint),
        "time_s": _thin(t, points),
        "response": _thin(y, points),
        "control": _thin(u, points),
        "metrics": _loop_result(t, y, float(setpoint)),
    }


def _recommend_pid_tuning(
    gain: float,
    tau: float,
    dead_time: float,
    controller: str = "PI",
    setpoint: float = 1.0,
    output_min: float | None = None,
    output_max: float | None = None,
) -> JsonDict:
    """Compare PID tuning rules on the same FOPDT loop and recommend the lowest-IAE one."""
    model = _process(gain, tau, dead_time)
    t_final = _default_horizon(model)
    candidate_rules = ["imc", "ziegler_nichols", "cohen_coon", "amigo"]
    candidates: list[JsonDict] = []
    skipped: list[JsonDict] = []
    for rule in candidate_rules:
        try:
            pid = _build_pid(model, rule, controller, None, output_min, output_max)
            t, y, _u = _simulate_closed_loop(model, pid, float(setpoint), t_final)
            metrics = response_metrics(t, y, float(setpoint))
        except ValueError as exc:
            skipped.append({"rule": rule, "reason": str(exc)})
            continue
        candidates.append(
            {
                "rule": rule,
                "kc": float(jnp.asarray(pid.kc)),
                "tau_i_s": float(jnp.asarray(pid.tau_i)),
                "tau_d_s": float(jnp.asarray(pid.tau_d)),
                "iae": metrics["iae"],
                "overshoot_fraction": metrics["overshoot_fraction"],
                "settled": metrics["settled"],
                "settling_time_s": metrics["settling_time_s"],
            }
        )
    settled = [c for c in candidates if c["settled"]]
    result: JsonDict = {
        "controller": controller,
        "candidates": candidates,
        "recommended_rule": min(settled, key=lambda c: c["iae"])["rule"] if settled else None,
    }
    if skipped:
        result["skipped"] = skipped
    if not settled:
        result["note"] = (
            "No rule brings this loop to its setpoint, so none is recommended. Check that "
            "gain * output reaches the setpoint within output_min and output_max."
        )
    return result


def dynamics_tool_specs() -> list[ToolSpec]:
    """Tools for process identification and PID control.

    Returns:
        The tools.
    """
    process = {
        "gain": number("Steady-state gain K, output change per input change; not zero"),
        "tau": positive("Time constant (s)"),
        "dead_time": number("Dead time L (s)", minimum=0),
    }
    loop = {
        "setpoint": number("Setpoint after the step, from 0 (default 1)"),
        "output_min": number("Lowest controller output"),
        "output_max": number("Highest controller output"),
    }
    controller = {"controller": choice(["PI", "PID"], "Controller type (default PI)")}
    return [
        ToolSpec(
            name="identify_fopdt",
            description=(
                "Fit a first-order-plus-dead-time model, K exp(-L s)/(tau s + 1), to the "
                "measured response to an input step at time zero; returns gain, time "
                "constant, dead time, and R^2."
            ),
            parameters=parameters(
                {
                    "time": numbers("Increasing times (s), with the input step at 0", low=4),
                    "response": numbers("Measured output at each time", low=4),
                },
                {"input_step": number("Size of the input step, not zero (default 1)")},
            ),
            run=_identify_fopdt,
        ),
        ToolSpec(
            name="tune_pid",
            description=(
                "Tune a PI or PID controller for a first-order-plus-dead-time process by a "
                "named rule, then simulate a setpoint step and report overshoot, rise and "
                "settling time, and the integral of the absolute error (IAE). The settling "
                "time is null if the loop never settles."
            ),
            parameters=parameters(
                process,
                {
                    "rule": choice(list(_RULES), "Tuning rule (default imc)"),
                    **controller,
                    "tau_c": positive("Desired closed-loop time constant (s), imc only"),
                    **loop,
                },
            ),
            run=_tune_pid,
        ),
        ToolSpec(
            name="closed_loop_response",
            description=(
                "Simulate a setpoint step of a first-order-plus-dead-time process under a PID "
                "controller with the gains you give; returns the trajectories and the step "
                "metrics."
            ),
            parameters=parameters(
                process | {"kc": number("Proportional gain, with the sign of the process gain")},
                {
                    "tau_i": positive("Integral time (s); without it, there's no integral action"),
                    "tau_d": number("Derivative time (s, default 0)", minimum=0),
                    "t_final": positive("Length of the simulation (s)"),
                    "points": integer("Samples to return (default 41)", 2, 201),
                    **loop,
                },
            ),
            run=_closed_loop_response,
        ),
        ToolSpec(
            name="recommend_pid_tuning",
            description=(
                "Compare the standard tuning rules on the same process and recommend the one "
                "that settles with the lowest integral of the absolute error; returns the "
                "gains and performance of each."
            ),
            parameters=parameters(process, controller | loop),
            run=_recommend_pid_tuning,
        ),
    ]


__all__ = ["dynamics_tool_specs", "response_metrics", "unsettled_note"]
