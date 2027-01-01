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
result.stop_reason  # "answer", "budget", or why the model stopped early
```

The answer is the model's own text, so check it against the transcript. When a tool call fails, the model sees the error and can correct its arguments. Engine tools raise on a failed solve, except for `solve_case`, which returns the failed run marked `accepted: false`.

If the model stops early, for example because it declines (`"refusal"`) or runs out of tokens (`"max_tokens"`), its reply is never used as the answer, and `stop_reason` tells you why. Replies are capped at 16,000 tokens by default. Change that with `max_tokens`.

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
result["vapor_fraction"]                   # 0.7657
result["physical_acceptance"]["accepted"]  # True
result["empirical_qualification"]          # "not_checked"
```

To use the tools in your own agent, pass `tool_schemas()` to any API that supports function calling, and send each request to `call_tool`.

`call_tool` checks the arguments before the engine sees them, and the error says how to correct the call. A model that reads it usually gets the next call right:

<!-- docs-test: raises ValueError -->
```python
call_tool("flash_drum", {
    "components": ["methane", "propane"],
    "z": [0.5, 0.6],
    "flow": 100.0,
    "temperature": 320.0,
    "pressure": 20e5,
})
# ValueError: z must be mole fractions from 0 to 1 that add up
# to 1; these add up to 1.1
```

If Fugacio warns about a result, `call_tool` adds the text under `warnings`, so the model hears about it too.

A number in the wrong unit can still describe a real state, so `call_tool` doesn't refuse it. If a pressure is below 1000 Pa or above 10,000 bar, or a temperature is low enough to freeze every component, the result has a `check_units` entry that says so, such as when a model sends `1.013` for 1.013 bar. In the same way, `absorber` adds a `check_method` entry if a gas has to dissolve in water and the method isn't `henry`. For a CO2 scrubber, Peng-Robinson can report 3% absorbed when Henry's law gives 83%.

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

A loop that never settles isn't an error, because it's what you most need to see. The `settling_time_s` of its result is null, `settled` is false, and `note` says why, such as an input at its limit.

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

This prints the full engineering report for the run, including a duty of 2.46 kW and an annual cost of about $567.

## Provider details

Most people can skip this section.

- **Sampling.** A provider's `chat` method sends a `temperature` only if you pass one, because recent reasoning models reject it. The agent loops never send one.
- **Paused turns.** If a provider pauses a long turn, the loop resends the conversation so that the model can continue.
- **Anthropic.** The provider sends each earlier reply back block for block, thinking included, as the API requires. It also asks Anthropic to rerun a declined request on a fallback model. Pass `fallbacks=None` on platforms that don't support this.
- **Your own registry.** Build a dictionary of `ToolSpec` objects, and pass it to `run_llm_agent` as `registry`. Calls to your tools are checked against their schemas too. Start from `default_registry()` to extend the built-in tools.

The API reference covers the [tool registry](api/copilot/tools.md), [agent loops](api/copilot/agent.md), and [providers](api/copilot/providers.md).
