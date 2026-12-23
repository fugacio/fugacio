---
description: "The layer between the engine and a language model: tools, agent loops, providers, and reports. It's built on fugacio.sim."
---

# fugacio.copilot

<p class="fg-lede" markdown>The layer between the engine and a language model: tools, agent loops, providers, and reports. It's built on `fugacio.sim`.</p>

Import the public names straight from the package:

```python
from fugacio.copilot import call_tool, run_design_agent, run_llm_agent
```

| Page | Main names |
| --- | --- |
| [Tool registry](tools.md) | `call_tool`, `tool_schemas`, `default_registry`, `ToolSpec` |
| [Agent loops](agent.md) | `run_design_agent`, `run_llm_agent`, `AgentResult` |
| [Model providers](providers.md) | `AnthropicProvider`, `OpenAIProvider`, `MockProvider` |
| [Reports](report.md) | `stream_table`, `summarize_economics`, `summarize_optimization` |

The [AI design copilot](../../copilot.md) guide shows how they fit together.
