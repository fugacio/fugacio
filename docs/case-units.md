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

Write a dimensional number as `{"value": 16, "unit": "bar"}`. A bare number is allowed only for a dimensionless quantity, or for the `lower` and `upper` bounds of a parameter, which take the parameter's own unit.

<!-- generated: case-quantities -->

Use a temperature difference unit for an interval, such as an approach temperature or a tolerance. The distinction matters: `{"value": 10, "unit": "degC"}` is a temperature of 283.15 K, and `{"value": 10, "unit": "delta_degC"}` is an interval of 10 K.

## Unit kinds

Limits are in the SI unit shown, whatever unit your file uses. Any of these numbers can also be a parameter of the case, written as `{"parameter": "reflux"}`. Counts and positions, such as `n_stages` and `feed_stages`, can't, because they change the equations. To compare them, run a copy of the case for each.

<!-- generated: case-units -->

## Column specifications

A column needs one specification for its condenser and one for its reboiler. Without one of them (`"condenser": null` or `"reboiler": null`), it needs one less. Each has a `kind` and a `value`:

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

`product` is `"distillate"`, `"bottoms"`, or the outlet stream of a side draw. [Distillation](distillation.md#choose-specifications) explains what each one fixes. In Python, `mole_fraction` is called `purity`.

## Side draws and stage duties

A side draw takes liquid or vapor from a stage, and needs its own outlet after the distillate and the bottoms. Give either its `rate`, a molar flow, or its `ratio`, which [compares the draw with the flow that continues](distillation.md#build-a-more-complex-column) past the stage. A stage duty adds heat to a stage, or removes it if it's negative:

```json
{
  "side_draws": [{"stage": 5, "phase": "liquid", "ratio": 0.1}],
  "stage_duties": [{"stage": 8, "duty": {"value": -50, "unit": "kW"}}]
}
```

## Equipment costs

Each item under `economics.equipment` has a `name`, a `kind`, a `size`, and the plant cost index of its year as `cepci`. A size can be a number or an [expression](process-cases.md#metrics), such as the area that an exchanger needs:

```json
{
  "name": "economizer",
  "kind": "heat_exchanger",
  "size": {"unit": "economizer", "property": "area"},
  "pressure": {"value": 16, "unit": "bar"},
  "material": "SS",
  "cepci": 800
}
```

| Kind | Size | Materials |
| --- | --- | --- |
| `heat_exchanger` | Area | `CS`, `SS`, `Ni`, `Ti` |
| `vessel` | Volume | `CS`, `SS`, `Ni`, `Ti` |
| `tray` | Area of one tray | `CS`, `SS`, `Ni` |
| `pump` | Shaft power | `CS`, `SS`, `Ni` |
| `compressor` | Fluid power | `CS`, `SS`, `Ni` |
| `fired_heater` | Duty | `CS`, `SS` |

The rest is optional. `pressure` is absolute and starts at 1 atm, `material` starts at `CS`, and `quantity` counts identical items, such as the trays of a column. A vessel also takes a `diameter`. The size and the pressure must lie in the [range of the correlation](optimization.md), or the run fails its economics check.
