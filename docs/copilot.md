---
tags: [LLM, AI, agent, OpenAI, Anthropic, API key]
description: Connect a language model to Fugacio's engine, and get designs that are backed by saved, audited runs.
---

# AI design copilot

<p class="fg-lede" markdown>The copilot lets a language model plan a calculation while the engine does the arithmetic. Every number in a submitted design comes from a recorded run that passed its checks.</p>

There are three ways to use it, from the least to the most autonomous:

| Entry point | Who decides what to run | What you get back |
| --- | --- | --- |
| `call_tool` | Your code | One JSON result |
| `run_llm_agent` | The model | A written answer, with a transcript of every tool call |
| `run_design_agent` | The model | A report written from an accepted run, or a clear statement that there isn't one |

## Set up a provider

Install the library for your model provider, and set its API key in your environment as `ANTHROPIC_API_KEY` or `OPENAI_API_KEY`:

```bash
pip install "fugacio-copilot[llm]"
```

`AnthropicProvider` and `OpenAIProvider` implement the same small interface, so you can swap one for the other or write your own. `LLMProvider` has a single method, `chat`. Each provider has a default model. To choose another, pass its name as `model`.

## Ask a question

`run_llm_agent` gives the model [the full set of engine tools](copilot-tools.md) and loops until it answers:

<!-- docs-test: skip (needs an API key) -->
```python
from fugacio.copilot import run_llm_agent
from fugacio.copilot.llm import AnthropicProvider

result = run_llm_agent(
    "Size and cost a cooler that removes 1 MW with cooling water.",
    AnthropicProvider(),
)
result.answer       # the model's summary
result.transcript   # each tool call, with its arguments and result
result.stop_reason  # "answer", "budget", "refusal", or "max_tokens"
```

The answer is the model's own text, so check it against the transcript. When a tool call fails, the model sees the error and can correct its arguments. Most engine tools raise on a failed solve. `solve_case` returns the failed run instead, marked `accepted: false`, and `saft_density` returns a density even when [the phase it was asked for](https://github.com/fugacio/fugacio/issues/52) doesn't exist.

If the model declines or runs out of tokens, the loop stops, and `stop_reason` tells you which. Replies are capped at 16,000 tokens by default. Change that with `max_tokens`.

## Get an accountable design

For engineering work, use `run_design_agent`. The model works on a [process case](process-cases.md) in a workspace on disk: it creates or loads a case, runs it, studies it, and revises it. It can finish in only one way, by calling `submit_design` with the ID of a run and the names of recorded metrics.

<!-- docs-test: skip (needs an API key) -->
```python
from fugacio.copilot import run_design_agent
from fugacio.copilot.llm import AnthropicProvider
from fugacio.sim.cases import CaseWorkspace

result = run_design_agent(
    "Build a heater case, and minimize annual utility cost while "
    "delivering at least 360 K.",
    AnthropicProvider(),
    workspace=CaseWorkspace(".fugacio-cases"),
)
print(result.answer)
```

The rules that make the result accountable are enforced by code, not by the prompt:

- **The run must be current.** Editing the case invalidates a pending submission, and a run loaded from disk must be recomputed in the session.
- **The run must be accepted.** A failed solve, balance, or limit can't be submitted.
- **The metrics must be computed.** The model names metrics and doesn't supply values. A metric that only repeats an input is rejected.
- **The report is generated.** Fugacio writes `result.answer` from the recorded run. Any other text the model produces stays in the transcript, marked as unverified.

The model has 12 turns and 40 tool calls, which you can change with `max_steps` and `max_calls`. If it uses them up, the result says that no design was submitted.

## Call tools yourself

Every tool is a plain function from JSON to JSON, with or without a model:

```python
from fugacio.copilot import call_tool

result = call_tool("flash_drum", {
    "components": ["methane", "propane", "n-pentane"],
    "z": [0.5, 0.3, 0.2],
    "flow": 100.0,
    "temperature": 320.0,
    "pressure": 20e5,
})
result["vapor_fraction"]                   # 0.7474
result["physical_acceptance"]["accepted"]  # True
result["empirical_qualification"]          # "not_checked"
```

To use the tools in your own agent, pass `tool_schemas()` to any API that supports function calling, and send each request to `call_tool`.

## Design a controller

The copilot also covers dynamics, control, and heat integration. This call compares tuning rules for a process with a gain of 2, a time constant of 5, and a dead time of 1.5:

```python
from fugacio.copilot import summarize_pid_tuning

tuning = call_tool("recommend_pid_tuning", {
    "gain": 2.0, "tau": 5.0, "dead_time": 1.5, "controller": "PI",
})
print(summarize_pid_tuning(tuning))
```

Functions such as `summarize_pid_tuning`, `summarize_heat_integration`, and `summarize_mpc_simulation` turn a tool's result into Markdown. The [reporting reference](api/copilot/report.md) lists them all.

When you report on a predictive controller, trust the Offset column of the table. The sentence below it [always says that the offset is zero](https://github.com/fugacio/fugacio/issues/50), even when an input limit keeps the plant from its setpoint.

## Test without a model

`MockProvider` plays a script in place of a model, so you can test an agent without an API key or a network. The script is a list of replies or a function that reads the conversation:

```python
import json
import tempfile

from fugacio.copilot import MockProvider, run_design_agent
from fugacio.copilot.llm import ChatResponse, ToolCall
from fugacio.sim.cases import CaseWorkspace

def script(messages):
    turn = sum(m.role == "assistant" for m in messages)
    last = json.loads(messages[-1].content) if turn else {}
    tool, arguments = [
        ("case_example", lambda: {"name": "heater"}),
        ("create_case", lambda: {"case": last["case"]}),
        ("run_case", lambda: {
            "case_id": last["case_id"],
            "overrides": {"temperature": {"value": 360, "unit": "K"}},
        }),
        ("submit_design", lambda: {
            "run_id": last["artifact_id"], "metrics": ["duty", "annual_cost"],
        }),
    ][turn]
    return ChatResponse(tool_calls=(ToolCall(str(turn), tool, arguments()),))

result = run_design_agent(
    "Heat the feed to 360 K.",
    MockProvider(script),
    workspace=CaseWorkspace(tempfile.mkdtemp()),
)
result.stop_reason  # "submitted"
print(result.answer)
```

This prints the full engineering report for the run, including a duty of 2.47 kW and an annual cost of about $570.

## Provider details

Most people can skip this section.

- **Sampling.** A provider's `chat` method sends a `temperature` only if you pass one, because recent reasoning models reject it. The agent loops never send one.
- **Paused turns.** If a provider pauses a long turn, the loop resends the conversation so that the model can continue.
- **Anthropic.** The provider replays thinking blocks verbatim, as the API requires. It also asks Anthropic to rerun a declined request on a fallback model. Pass `fallbacks=None` on platforms that don't support this.
- **Your own registry.** Build a dictionary of `ToolSpec` objects, and pass it to `run_llm_agent` as `registry`. Start from `default_registry()` to extend the built-in tools.

The API reference covers the [tool registry](api/copilot/tools.md), [agent loops](api/copilot/agent.md), and [providers](api/copilot/providers.md).
