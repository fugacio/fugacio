---
api: false
search:
  boost: 0.5
description: The engine tools that the Fugacio copilot offers a language model, with their arguments.
---

# Copilot tools

<p class="fg-lede" markdown>The [design copilot](copilot.md) exposes <!-- generated: copilot-tool-count --> tools to a language model. Each takes JSON, runs a deterministic calculation, and returns JSON.</p>

You can call any of them yourself:

```python
from fugacio.copilot import call_tool

call_tool("saturation_pressure", {"component": "propane", "temperature": 300.0})
```

A question mark after an argument means it's optional. `tool_schemas()` returns the complete JSON schema of every tool, including types and allowed values. During a design study, `run_design_agent` replaces the four process-case tools with a larger set that works on a [saved workspace](process-cases.md#accountable-copilot).

<!-- generated: copilot-tools -->
