"""Human-readable (Markdown) summaries of simulation and design results.

The copilot returns numbers; these helpers turn them into the tables and
summaries an engineer expects (a stream table, an optimization summary, an
equipment cost breakdown, and a rendered agent transcript) so a language model
(or a notebook) can present results cleanly. Apart from
`summarize_bubble_point`, everything here formats results that are already computed.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Any

import jax.numpy as jnp

from fugacio.sim import Stream, package_for

if TYPE_CHECKING:  # avoid any import-order coupling at runtime
    from fugacio.copilot.agent import AgentResult
    from fugacio.copilot.design_agent import DesignAgentResult
    from fugacio.sim import EquipmentCost


def summarize_bubble_point(
    components: Sequence[str], x: Sequence[float], temperature: float, *, method: str = "pr"
) -> str:
    """Return a one-line summary of a liquid's bubble point at a temperature (K).

    Args:
        components: Component names.
        x: Mole fractions of the liquid.
        temperature: Temperature (K).
        method: Property method that `fugacio.sim.package_for` accepts.

    Returns:
        The summary.
    """
    package = package_for(components, method)
    pressure, y = package.bubble_pressure(temperature, jnp.asarray(x, dtype=float))
    vapor = ", ".join(f"{c} {float(v):.4f}" for c, v in zip(components, y, strict=True))
    return (
        f"At {temperature:g} K, the bubble-point pressure is {float(pressure):.4g} Pa, "
        f"and the first vapor is {vapor} (mole fractions)."
    )


def stream_table(streams: Mapping[str, Stream], *, digits: int = 4) -> str:
    """Render a Markdown stream table: per-stream T, P, total flow, and mole fractions.

    Args:
        streams: Named streams (e.g., the output of a flowsheet solve). Each can have its
            own components; a dash marks one that a stream doesn't list.
        digits: Decimal places for the mole fractions.

    Returns:
        A Markdown table with one column per stream.
    """
    if not streams:
        return "_(no streams)_"
    names = list(streams)
    components = dict.fromkeys(c for s in streams.values() for c in s.components)

    header = "| Property | " + " | ".join(names) + " |"
    sep = "| --- | " + " | ".join(["---"] * len(names)) + " |"
    rows = [header, sep]

    rows.append("| T (K) | " + " | ".join(f"{float(streams[n].t):.2f}" for n in names) + " |")
    rows.append("| P (Pa) | " + " | ".join(f"{float(streams[n].p):.4g}" for n in names) + " |")
    rows.append(
        "| Flow (mol/s) | " + " | ".join(f"{float(streams[n].total):.4g}" for n in names) + " |"
    )
    fractions = {
        n: dict(zip(s.components, (float(v) for v in s.z), strict=True)) for n, s in streams.items()
    }
    for comp in components:
        cells = " | ".join(_cell(fractions[n].get(comp), f".{digits}f") for n in names)
        rows.append(f"| x[{comp}] | {cells} |")
    return "\n".join(rows)


def summarize_optimization(result: Any, *, title: str = "Optimization") -> str:
    """Summarize an `OptimizeResult` or `FlowsheetOptResult` as Markdown.

    Reads the common fields by duck typing, so it accepts either the raw optimizer
    result (``fun``) or a flowsheet optimization result (``objective``).

    Args:
        result: The optimization result.
        title: Heading of the summary.

    Returns:
        The summary, in Markdown.
    """
    objective = getattr(result, "objective", None)
    if objective is None:
        objective = getattr(result, "fun", None)
    converged = bool(getattr(result, "converged", False))
    n_iter = getattr(result, "n_iter", None)
    lines = [f"### {title}", ""]
    lines.append(f"- Converged: **{converged}**")
    if objective is not None:
        lines.append(f"- Objective: **{float(objective):.6g}**")
    if n_iter is not None:
        lines.append(f"- Iterations: {int(n_iter)}")
    theta = getattr(result, "theta", None)
    if isinstance(theta, Mapping):
        lines.append("- Variables:")
        for key, value in theta.items():
            lines.append(f"  - `{key}` = {float(value):.6g}")
    return "\n".join(lines)


def summarize_economics(
    items: Sequence[EquipmentCost],
    *,
    operating_cost: float = 0.0,
    interest_rate: float = 0.1,
    years: float = 10.0,
) -> str:
    """Render an equipment cost breakdown and the resulting total annual cost.

    Args:
        items: Costed equipment (from `fugacio.sim.bare_module_cost`).
        operating_cost: Annual operating (utility) cost ($/yr).
        interest_rate: Annual interest rate for the capital-recovery factor.
        years: Project life (years).

    Returns:
        A Markdown report: a per-item cost table plus annualized capital, OPEX,
        and total annual cost.
    """
    from fugacio.sim import annualized_capital, total_annual_cost
    from fugacio.sim.economics import COST_COVERAGE

    lines = [
        "### Economics",
        "",
        "| Equipment | Size | Installed cost ($) |",
        "| --- | --- | --- |",
    ]
    capex = 0.0
    for it in items:
        capex += float(it.bare_module)
        mark = "" if bool(it.in_range) else " (out of range)"
        lines.append(f"| {it.kind} | {float(it.size):.4g} | {float(it.bare_module):,.0f}{mark} |")
    lines.append(f"| **Total CAPEX** |  | **{capex:,.0f}** |")
    ann_cap = float(annualized_capital(capex, interest_rate=interest_rate, years=years))
    tac = float(total_annual_cost(capex, operating_cost, interest_rate=interest_rate, years=years))
    lines += [
        "",
        f"- Annualized capital: **{ann_cap:,.0f}** $/yr "
        f"(i = {100 * interest_rate:g}%, n = {years:g} yr)",
        f"- Operating cost: **{operating_cost:,.0f}** $/yr",
        f"- **Total annual cost: {tac:,.0f} $/yr**",
    ]
    if outside := sorted({it.kind for it in items if not bool(it.in_range)}):
        lines += [
            "",
            "The price of an item out of range means little. The correlations cover:",
            "",
            *(f"- {kind}: {COST_COVERAGE[kind]}" for kind in outside),
        ]
    return "\n".join(lines)


def summarize_pid_tuning(recommendation: Mapping[str, Any]) -> str:
    """Render a `recommend_pid_tuning` result as a Markdown comparison table.

    Accepts the dict returned by the ``recommend_pid_tuning`` copilot tool (a list
    of candidate rules with their gains and closed-loop metrics) and renders the
    comparison plus the recommended rule.

    Args:
        recommendation: Result of the tool.

    Returns:
        The summary, in Markdown.
    """
    candidates = list(recommendation.get("candidates", []))
    controller = recommendation.get("controller", "PI")
    recommended = recommendation.get("recommended_rule")
    lines = [
        f"### PID tuning comparison ({controller})",
        "",
        "| Rule | kc | tau_i (s) | tau_d (s) | IAE | Overshoot | Settling (s) |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for c in candidates:
        star = " *" if c.get("rule") == recommended else ""
        lines.append(
            f"| {c['rule']}{star} | {float(c['kc']):.4g} | {float(c['tau_i_s']):.4g} | "
            f"{float(c['tau_d_s']):.4g} | {float(c['iae']):.4g} | "
            f"{_cell(c['overshoot_fraction'], '.1%')} | {_cell(c['settling_time_s'], '.4g')} |"
        )
    if recommended is not None:
        lines += ["", f"**Recommended:** `{recommended}` (lowest closed-loop IAE)."]
    elif recommendation.get("note"):
        lines += ["", f"**No recommendation.** {recommendation['note']}"]
    return "\n".join(lines)


def summarize_heat_integration(targets: Mapping[str, Any]) -> str:
    """Render heat-integration targets as a Markdown summary.

    Accepts the dict returned by the ``heat_integration_targets`` copilot tool
    (minimum utilities, pinch, recovery, area/unit/cost targets) and lays it out
    as a compact engineer-facing report.

    Args:
        targets: The energy targets.

    Returns:
        The summary, in Markdown.
    """
    pinch = targets.get("pinch", {})
    lines = [
        f"### Heat integration (dt_min = {float(targets.get('dt_min_k', 0.0)):g} K)",
        "",
        "| Target | Value |",
        "| --- | --- |",
        f"| Hot utility | {float(targets.get('hot_utility_w', 0.0)):,.0f} W |",
        f"| Cold utility | {float(targets.get('cold_utility_w', 0.0)):,.0f} W |",
        f"| Heat recovery | {float(targets.get('heat_recovery_w', 0.0)):,.0f} W |",
    ]
    if "area_target_m2" in targets:
        lines.append(f"| Area target | {float(targets['area_target_m2']):,.1f} m^2 |")
    if "minimum_units" in targets:
        lines.append(f"| Minimum units | {int(targets['minimum_units'])} |")
    if targets.get("total_annual_cost_usd_yr") is not None:
        lines.append(
            f"| Total annual cost | {float(targets['total_annual_cost_usd_yr']):,.0f} $/yr |"
        )
    if pinch.get("exists"):
        lines += [
            "",
            f"**Pinch:** {float(pinch['hot_temperature_k']):g} K (hot) / "
            f"{float(pinch['cold_temperature_k']):g} K (cold).",
        ]
    else:
        lines += ["", "**Threshold problem** (no pinch): a single utility suffices."]
    return "\n".join(lines)


def summarize_lqr_design(design: Mapping[str, Any]) -> str:
    """Render an `lqr_design` result (gain, poles, stability) as Markdown.

    Accepts the dict returned by the ``lqr_design`` copilot tool.

    Args:
        design: Result of the tool.

    Returns:
        The summary, in Markdown.
    """
    continuous = bool(design.get("continuous", False))
    gain = design.get("gain", [])
    poles = design.get("pole_real_parts" if continuous else "pole_magnitudes", [])
    kind = "continuous" if continuous else "discrete"
    lines = [
        f"### LQR design ({kind})",
        "",
        "- Feedback law: **u = -K x**",
        "- Gain K:",
    ]
    for row in gain:
        lines.append("  - [" + ", ".join(f"{float(v):.4g}" for v in row) + "]")
    pole_word = "Re(eig)" if continuous else "|eig|"
    lines.append(
        f"- Closed-loop poles ({pole_word}): " + ", ".join(f"{float(v):.4g}" for v in poles)
    )
    lines.append(f"- Stable: **{bool(design.get('stable', False))}**")
    return "\n".join(lines)


def summarize_mpc_simulation(result: Mapping[str, Any]) -> str:
    """Render a `simulate_mpc` result as a Markdown step-response report.

    Accepts the dict returned by the ``simulate_mpc`` copilot tool (per-output step
    metrics, setpoint, and final value) and lays it out as an engineer-facing table.

    Args:
        result: The result to describe.

    Returns:
        The summary, in Markdown.
    """
    setpoint = list(result.get("setpoint", []))
    final = list(result.get("final_output", []))
    metrics = list(result.get("metrics", []))
    lines = [
        "### MPC closed-loop response",
        "",
        "| Output | Setpoint | Final | Offset | Overshoot | Settling (s) | IAE |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for i, m in enumerate(metrics):
        sp = float(setpoint[i]) if i < len(setpoint) else float("nan")
        fv = float(final[i]) if i < len(final) else float("nan")
        offset = fv - sp
        lines.append(
            f"| y[{m.get('output', i)}] | {sp:.4g} | {fv:.4g} | {offset:+.2e} | "
            f"{_cell(m.get('overshoot_fraction'), '.1%')} | "
            f"{_cell(m.get('settling_time_s'), '.4g')} | "
            f"{_cell(m.get('iae'), '.4g')} |"
        )
    largest = max((abs(float(m["steady_state_error"])) for m in metrics), default=0.0)
    if not result.get("settled", False):
        lines += ["", f"**Not settled.** {result.get('note', '')}".rstrip()]
    elif largest <= 1e-3 * max((abs(float(v)) for v in setpoint), default=0.0):
        lines += ["", "Every output reaches its setpoint within 0.1%."]
    else:
        lines += ["", f"The loop settles, but with an offset of up to {largest:.2g}."]
        limits = result.get("active_input_limits")
        if limits:
            lines[-1] += f" At the end, {' and '.join(limits)}."
    return "\n".join(lines)


def summarize_transcript(result: AgentResult | DesignAgentResult, *, max_chars: int = 200) -> str:
    """Render an agent run (its tool calls, events, and final answer) as a Markdown report.

    Tool calls render with their arguments and clipped results. Entries without
    a ``"tool"`` key, such as the design agent's ``unverified_text`` events,
    render with their event name, whether the text was accepted, and the clipped
    content.

    Args:
        result: A `run_agent` / `run_llm_agent` or `run_design_agent` result.
        max_chars: Characters kept from each tool result or event content.

    Returns:
        The Markdown report.
    """
    lines = ["### Copilot run", ""]
    for i, entry in enumerate(result.transcript, start=1):
        if "tool" in entry:
            args = ", ".join(f"{k}={v!r}" for k, v in entry.get("arguments", {}).items())
            lines.append(
                f"{i}. **{entry['tool']}**({args}) -> `{_clip(entry.get('result'), max_chars)}`"
            )
            continue
        event = str(entry.get("event", "event"))
        if "accepted" in entry:
            event += " (accepted)" if entry["accepted"] else " (not accepted)"
        lines.append(f"{i}. _{event}_: `{_clip(entry.get('content', ''), max_chars)}`")
    lines += ["", f"**Answer:** {result.answer}"]
    return "\n".join(lines)


def _cell(value: float | None, spec: str) -> str:
    """A number for a table, or a dash if there isn't one."""
    return "-" if value is None else format(float(value), spec)


def _clip(value: Any, max_chars: int) -> str:
    """``str(value)``, cut to ``max_chars`` characters with a trailing ellipsis."""
    text = str(value)
    return text[:max_chars] + "..." if len(text) > max_chars else text
