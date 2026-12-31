"""Markdown report rendering.

Checks the stream table, optimization summary, economics breakdown, and agent
transcript renderers produce well-formed Markdown containing the key numbers.
"""

import jax.numpy as jnp

from fugacio.copilot import (
    AgentResult,
    stream_table,
    summarize_economics,
    summarize_optimization,
    summarize_transcript,
)
from fugacio.sim import Stream, bare_module_cost
from fugacio.sim.design import FlowsheetOptResult
from fugacio.thermo.diagnostics import residual_report


def test_stream_table_has_components_and_columns() -> None:
    s1 = Stream.from_fractions(("a", "b"), jnp.array([0.6, 0.4]), 100.0, 320.0, 1e5)
    s2 = Stream.from_fractions(("a", "b"), jnp.array([0.9, 0.1]), 40.0, 300.0, 1e5)
    table = stream_table({"feed": s1, "product": s2})
    assert "| feed | product |" in table
    assert "x[a]" in table and "x[b]" in table
    assert "Flow (mol/s)" in table


def test_stream_table_empty() -> None:
    assert "no streams" in stream_table({})


def test_summarize_optimization_flowsheet_result() -> None:
    res = FlowsheetOptResult(
        theta={"reflux": jnp.asarray(1.8)},
        streams={},
        objective=jnp.asarray(123456.0),
        report=residual_report(jnp.zeros(1), iterations=12),
    )
    md = summarize_optimization(res, title="Column design")
    assert "Column design" in md
    assert "123456" in md.replace(",", "")
    assert "reflux" in md
    assert "Converged: **True**" in md and "Iterations: 12" in md


def test_summarize_economics_table_and_tac() -> None:
    items = [
        bare_module_cost("heat_exchanger", 100.0),
        bare_module_cost("pump", 20.0),
    ]
    md = summarize_economics(items, operating_cost=2.0e5)
    assert "Total CAPEX" in md
    assert "Total annual cost" in md
    assert "out of range" not in md
    huge = summarize_economics([bare_module_cost("heat_exchanger", 5e4)], interest_rate=0.075)
    assert "(out of range)" in huge and "area of 10 to 1000 m^2" in huge
    assert "i = 7.5%" in huge


def test_summarize_transcript_lists_calls_and_answer() -> None:
    result = AgentResult(
        answer="The bubble pressure is 9.5 bar.",
        transcript=[
            {"tool": "bubble_pressure", "arguments": {"temperature": 300.0}, "result": {"p": 9.5e5}}
        ],
    )
    md = summarize_transcript(result)
    assert "bubble_pressure" in md
    assert "The bubble pressure is 9.5 bar." in md


def test_stream_table_matches_fractions_by_component_name() -> None:
    def stream(components: tuple[str, ...], z: list[float]) -> Stream:
        return Stream.from_fractions(components, jnp.array(z), 1.0, 300.0, 1e5)

    table = stream_table(
        {
            "a": stream(("methane", "propane"), [0.9, 0.1]),
            "b": stream(("propane", "methane"), [0.3, 0.7]),
            "c": stream(("water",), [1.0]),
        },
        digits=1,
    )
    assert "| x[methane] | 0.9 | 0.7 | - |" in table
    assert "| x[propane] | 0.1 | 0.3 | - |" in table
    assert "| x[water] | - | - | 1.0 |" in table
