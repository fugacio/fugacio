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

Names aren't case sensitive, and common synonyms work too. So does a formula that stands for one substance:

```python
get("CO2").name            # "carbon dioxide"
get("CH3OH").name          # "methanol"
get("isopropanol").name    # "2-propanol"
get("butane").name         # "n-butane"
```

A formula with isomers, such as `"C4H10"`, raises an error that lists the components with that formula. A misspelled name raises one that suggests the closest matches. The parameter tables and `Reaction.parse` accept the same spellings.

Not every record is complete. Heat capacities, Antoine coefficients, and formation properties are missing for some components, and a calculation that needs a missing value raises an error instead of guessing. To estimate missing values from the groups in a molecule, use [`joback_estimate`](api/thermo/activity.md).

`vapor_pressures_for` returns vapor-pressure curves for a list of components. Most are fitted to published correlations, and the rest are estimated from the critical constants and the boiling point. [Phase equilibrium](phase-equilibrium.md#how-the-gamma-phi-method-works) explains how activity models use them.

## Component database

<!-- generated: components -->

Tc and Pc are the critical temperature and pressure, ω is the acentric factor, and Tb is the normal boiling point.

## Reference fluids

These pure fluids have multiparameter Helmholtz-energy equations of state, which reproduce measurements far more closely than a cubic equation. [Reference fluids and steam](reference-fluids.md) shows how to use them. The table gives the range of each published equation.

<!-- generated: reference-fluids -->

The last column is the key of the source publication.
