---
description: The components in Fugacio's database, with their critical constants, and the pure fluids with reference equations of state.
---

# Components

<p class="fg-lede" markdown>Fugacio ships with <!-- generated: component-count --> components, each with the constants that a cubic equation of state needs, and with reference-quality equations of state for a smaller set of pure fluids.</p>

## Look up a component

Read a record and its constants in Python:

```python
from fugacio.thermo import get

propane = get("propane")
propane.tc, propane.pc, propane.omega  # K, Pa, and dimensionless
propane.cp_ig                          # ideal-gas heat capacity, or None
```

Names aren't case sensitive. Not every record is complete. Heat capacities, vapor-pressure coefficients, and formation properties are missing for some components, and a calculation that needs a missing value raises an error instead of guessing. [Physical properties](physical-properties.md) explains how to estimate missing values with group contribution.

## Component database

<!-- generated: components -->

Tc and Pc are the critical temperature and pressure, ω is the acentric factor, and Tb is the normal boiling point.

## Reference fluids

These pure fluids have multiparameter Helmholtz-energy equations of state, which reproduce measurements far more closely than a cubic equation. [Reference fluids and steam](reference-fluids.md) shows how to use them. The table gives the range of each published equation.

<!-- generated: reference-fluids -->

The last column is the key of the source publication.
