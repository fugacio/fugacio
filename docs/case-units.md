---
api: false
search:
  boost: 0.5
description: Every unit kind a saved process case can use, with its settings, ports, and accepted units of measure.
---

# Case units and settings

<p class="fg-lede" markdown>A [saved process case](process-cases.md) is a JSON file. This page lists what can go in it: the units of measure for each quantity, and the settings of each kind of unit operation. It's generated from the same registry that validates your file.</p>

`fugacio registry` prints the unit kinds and their settings as JSON.

## Units

Write a dimensional number as `{"value": 16, "unit": "bar"}`. A bare number is allowed only for a dimensionless quantity.

<!-- generated: case-quantities -->

Use a temperature difference unit for an interval, such as an approach temperature or a tolerance. The distinction matters: `{"value": 10, "unit": "degC"}` is a temperature of 283.15 K, and `{"value": 10, "unit": "delta_degC"}` is an interval of 10 K.

## Unit kinds

Limits are in the SI unit shown, whatever unit your file uses. Any number can also be a parameter of the case, written as `{"parameter": "reflux"}`.

<!-- generated: case-units -->

## Column specifications

A column needs one specification for its condenser and one for its reboiler. Each has a `kind` and a `value`:

```json
{
  "kind": "mole_fraction",
  "component": "propane",
  "product": "distillate",
  "value": 0.95
}
```

| Kind | Value | Also needs |
| --- | --- | --- |
| `reflux_ratio`, `boilup_ratio` | A number | |
| `reflux_rate`, `distillate_rate`, `bottoms_rate` | A molar flow | |
| `condenser_duty`, `reboiler_duty` | A power | |
| `mole_fraction`, `recovery` | A fraction | `component` and `product` |
| `component_flow` | A molar flow | `component` and `product` |
| `stage_temperature` | A temperature | `stage` |

`product` is `"distillate"` or `"bottoms"`. [Distillation](distillation.md#choose-specifications) explains what each one fixes. In Python, `mole_fraction` is called `purity`.

## Side draws and stage duties

A side draw takes liquid or vapor from a stage, and needs its own outlet after the distillate and the bottoms. Its `fraction` is [the ratio of the draw to the flow that continues](distillation.md#build-a-more-complex-column) past the stage. A stage duty adds heat to a stage, or removes it if it's negative:

```json
{
  "side_draws": [{"stage": 5, "phase": "liquid", "fraction": 0.1}],
  "stage_duties": [{"stage": 8, "duty": {"value": -50, "unit": "kW"}}]
}
```
