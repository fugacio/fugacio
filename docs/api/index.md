---
description: Every public class and function in Fugacio's three packages, generated from the source code.
---

# API reference

<p class="fg-lede" markdown>Every public class and function, generated from the source code. To learn how to use them, start with the [guides](../guides.md).</p>

| Package | What it does | Depends on |
| --- | --- | --- |
| [`fugacio.thermo`](thermo/index.md) | Properties, phase equilibrium, reactions, and data fitting | Nothing else in Fugacio |
| [`fugacio.sim`](sim/index.md) | Units, flowsheets, optimization, economics, and control | `fugacio.thermo` |
| [`fugacio.copilot`](copilot/index.md) | Tools and agent loops for language models | `fugacio.sim` |

## How to read it

- **Import from the package.** Most names are available directly, as in `from fugacio.sim import flash_drum`, even though the reference files them under the module that defines them.
- **Quantities are in SI units.** See [Units and conventions](../conventions.md).
- **Arguments accept plain numbers.** `ArrayLike` means a number, a NumPy array, or a JAX array. Results are JAX arrays.
- **A name that ends in `_with_info`** returns a report with its result. The version without it returns only the value, which is NaN if the solve failed. See [Reliability](../reliability.md).
- **A name that starts with an underscore** is private. It can change at any time, so it isn't listed here.

Press ++slash++ to search for a name from any page.
