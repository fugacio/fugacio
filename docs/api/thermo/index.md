---
description: "The property engine: components, phase equilibrium, energy, transport, reactions, and data fitting. It depends on nothing else in Fugacio."
---

# fugacio.thermo

<p class="fg-lede" markdown>The property engine: components, phase equilibrium, energy, transport, reactions, and data fitting. It depends on nothing else in Fugacio.</p>

Import the public names straight from the package:

```python
from fugacio.thermo import PR, flash_pt, reference_fluid, saturation_state
```

## Start here

| Page | Main names |
| --- | --- |
| [Components and data](data.md) | `Component`, `get`, `component_arrays`, `DATABASE` |
| [Property packages](packages.md) | `PropertyPackage`, `cubic_package`, `gamma_phi_package` |

## Models

| Page | Main names |
| --- | --- |
| [Equations of state](eos.md) | `PR`, `SRK`, `RK`, `VDW` |
| [Activity and group contribution](activity.md) | `NRTL`, `UNIQUAC`, `Wilson`, `unifac_activity`, `joback_estimate` |
| [PC-SAFT](saft.md) | `SAFTPackage`, `saft_package` |
| [Reference fluids](helmholtz.md) | `reference_fluid`, `saturation_state`, `state_ph`, `water_viscosity` |

## Calculations

| Page | Main names |
| --- | --- |
| [Phase equilibrium](equilibrium.md) | `flash_pt`, `bubble_pressure_eos`, `tpd_search` |
| [Liquid-liquid and three-phase equilibrium](lle.md) | `flash_lle`, `flash_vlle`, `heterogeneous_azeotrope` |
| [Energy and property models](energy.md) | `cp_ig`, `residual_properties`, `heat_of_vaporization` |
| [Transport and volumetric properties](transport.md) | `gas_viscosities`, `liquid_density`, `surface_tensions` |
| [Reactions and kinetics](reactions.md) | `Reaction`, `reaction_properties`, `ReferenceRate`, `PowerLaw` |

## Data and checks

| Page | Main names |
| --- | --- |
| [Regression and measured data](regression.md) | `levenberg_marquardt`, `fit_nrtl_binary`, `read_thermoml` |
| [Physical acceptance and provenance](acceptance.md) | `flash_pt_checked`, `PhysicalReport` |
| [Solvers and diagnostics](solvers.md) | `SolveReport`, `SolveStatus`, `ConvergenceError` |
