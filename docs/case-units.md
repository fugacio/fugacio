---
api: false
search:
  boost: 0.5
description: Every unit kind a saved process case can use, with its settings, ports, and accepted units of measure.
---

# Case units and settings

<p class="fg-lede" markdown>A [saved process case](process-cases.md) is a JSON file. This page lists what can go in it: the units of measure for each quantity, and the settings of each kind of unit operation. It's generated from the same registry that validates your file.</p>

`fugacio registry` prints the same information as JSON.

## Units

Write a dimensional number as `{"value": 16, "unit": "bar"}`. A bare number is allowed only for a dimensionless quantity.

<!-- generated: case-quantities -->

Use a temperature difference unit for an interval, such as an approach temperature or a tolerance. Zero is the only place where the distinction is easy to miss: `{"value": 0, "unit": "degC"}` is 273.15 K, and `{"value": 0, "unit": "delta_degC"}` is no difference at all.

## Unit kinds

Limits are in the SI unit shown, whatever unit your file uses.

<!-- generated: case-units -->
