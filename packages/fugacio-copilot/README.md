# fugacio-copilot

Chemical-engineering design copilot/agent for the
[Fugacio](https://github.com/fugacio/fugacio) stack. It sits on top of
`fugacio.sim` and turns natural-language design goals into engineering
calculations: flowsheets, equipment sizing, and costs.

The bridge between a language model and the differentiable engine is a **tool
registry**, deterministic, JSON-in/JSON-out functions exposed with the same
function-calling schemas OpenAI/Anthropic expect:

The tools cover properties and phase equilibrium, unit operations, distillation,
reactions, economics, heat integration, control, measured evidence, and saved process
cases. The [tool list](https://fugacio.com/copilot-tools/) has them all, with their
arguments. Each call is checked against the tool's schema first, and an error says how
to correct it.

A model-agnostic **agent loop** (`run_agent`) plans, acts, and answers; the planner
is injected, so the loop is fully testable with a scripted planner while a real
LLM drops in behind the optional `llm` extra.

```python
from fugacio.copilot import call_tool, run_agent, tool_schemas

# Call an engine-backed tool directly (JSON in / JSON out):
call_tool("saturation_pressure", {"component": "propane", "temperature": 300.0})

# Or drive the agent loop with your own planner (an LLM in production):
def planner(goal, tools, transcript):
    if not transcript:
        return {"tool": "flash_drum", "arguments": {
            "components": ["methane", "propane", "n-pentane"],
            "z": [0.5, 0.3, 0.2], "flow": 100.0,
            "temperature": 320.0, "pressure": 20e5,
        }}
    vf = transcript[-1]["result"]["vapor_fraction"]
    return {"final_answer": f"vapor fraction = {vf:.3f}"}

run_agent("Flash this feed", planner).answer  # 'vapor fraction = 0.747'
```

`tool_schemas()` returns the schemas to hand an LLM. LLM-backed planning lives
behind the optional `llm` extra:

```bash
pip install "fugacio-copilot[llm]"
```

`run_llm_agent` drives a real model through the same registry with a
provider from `fugacio.copilot.llm`: `AnthropicProvider` (Claude Opus 5,
`claude-opus-5`, by default), `OpenAIProvider` (`gpt-5-mini` by default), or the
deterministic `MockProvider` for tests. The providers send a sampling
`temperature` only when you pass one and cap each reply at 16,000 tokens by
default. A failed tool call returns to the model as an error it can correct;
a refused reply, or one that stops early, ends the run with that `stop_reason`
rather than an answer. Engine tools raise on a failed or out-of-domain solve, so
the model never receives an unconverged number. `solve_case` returns a failed run
instead, marked `accepted: false`.

```python
from fugacio.copilot import run_llm_agent
from fugacio.copilot.llm import AnthropicProvider

result = run_llm_agent("Flash this feed at 320 K and 20 bar.", AnthropicProvider())
result.answer, result.stop_reason
```

Part of the `fugacio` namespace; installs independently:
`pip install fugacio-copilot`.
