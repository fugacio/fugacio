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

Limits are in the SI unit shown, whatever unit your file uses.

<!-- generated: case-units -->
