---
tags: [density, viscosity, thermal conductivity, diffusivity, surface tension]
description: Densities, viscosities, conductivities, diffusivities, and surface tension for equipment sizing, plus the bundled parameter bank.
api:
  - fugacio.thermo
---

# Physical and transport properties

<p class="fg-lede" markdown>Phase equilibrium tells you what a separator does. Densities, viscosities, and surface tension tell you how big it has to be.</p>

## Properties of a stream

The functions in `fugacio.sim` take a `Stream` and evaluate it at its own temperature, pressure, and composition:

```python
import jax.numpy as jnp
from fugacio.sim import (
    Stream, column_diameter_for, flash_drum,
    liquid_density, liquid_viscosity, surface_tension, vapor_density,
)

feed = Stream.from_fractions(
    ("propane", "n-butane", "n-pentane"),
    jnp.array([0.5, 0.3, 0.2]), flow=100.0, t=320.0, p=8e5,
)
vapor, liquid = flash_drum(feed, 320.0, 8e5)

vapor_density(vapor)      # 17.24 kg/m^3
liquid_density(liquid)    # 528.1 kg/m^3
liquid_viscosity(liquid)  # 0.0001148 Pa*s
surface_tension(liquid)   # 0.008357 N/m
```

`column_diameter_for` combines the flows and densities into a Souders-Brown diameter for a drum or a column. It assumes a capacity factor of 0.07 m/s and a design at 80% of flooding, which you can change with `k_drum` and `flooding`:

```python
column_diameter_for(vapor, liquid)  # 0.619 m
```

Like everything else, the diameter is differentiable with respect to the feed, through both the flash and the correlations.

`vapor_density` uses the vapor branch of a [property package](property-packages.md), which is Peng-Robinson unless you pass `model=`. The liquid and transport properties use the correlations below. `vapor_viscosity`, `liquid_thermal_conductivity`, `vapor_thermal_conductivity`, `mass_flow`, `liquid_volumetric_flow`, and `vapor_volumetric_flow` take a stream too.

### Dissolved gases

The liquid correlations describe each component as a saturated liquid, and none exists above a component's critical temperature. A pure-component function returns NaN there. In a mixture, a dissolved gas counts as its own liquid at a lower temperature: 0.9 times its critical temperature, or the same fraction of it that the mixture has reached, whichever is higher.

```python
gassy = Stream.from_fractions(
    ("methane", "propane", "n-pentane"),
    jnp.array([0.5, 0.3, 0.2]), flow=100.0, t=320.0, p=20e5,
)
vapor, liquid = flash_drum(gassy, 320.0, 20e5)

liquid.z                            # [0.0688, 0.3189, 0.6122]
liquid_density(liquid)              # 547.5 kg/m^3
column_diameter_for(vapor, liquid)  # 0.664 m
```

The GERG-2008 equation, a reference for natural gas, gives 543.5 kg/m³ for this liquid. Expect errors of 1% to 5% with a small amount of dissolved gas, and more as the mixture comes close to its own critical temperature. Above that temperature there's no liquid, and the results are NaN. The viscosity, conductivity, and surface tension of a gassy liquid follow the same rule, but treat them as rough estimates.

## Properties by component name

The functions in `fugacio.thermo` take component names. Most use a fitted curve if the database has one, and otherwise an estimate. The liquid properties are NaN at or above a component's critical temperature:

```python
import jax
import jax.numpy as jnp
from fugacio.thermo import (
    gas_diffusivity, heat_of_vaporization, liquid_heat_capacity,
    liquid_mixture_viscosity, liquid_mixture_surface_tension,
)

heat_of_vaporization(["water", "ethanol"], 298.15)  # [43869, 42542] J/mol
liquid_heat_capacity(["water", "ethanol"], 298.15)  # [75.4, 112.3] J/(mol K)

x = jnp.array([0.5, 0.5])
liquid_mixture_viscosity(["benzene", "toluene"], 298.15, x)  # 0.000577 Pa*s
liquid_mixture_surface_tension(["benzene", "toluene"], 298.15, x)  # 0.02804 N/m
gas_diffusivity("ethanol", "nitrogen", 313.15, 101325.0)     # 1.373e-05 m^2/s

# How fast does water's heat of vaporization fall as it warms?
slope = jax.grad(lambda t: heat_of_vaporization(["water"], t)[0])
slope(298.15)  # -35.9 J/(mol K)
```

### Methods

| Property | Function | Fitted | Estimated |
| --- | --- | --- | --- |
| Heat of vaporization | `heat_of_vaporization` | DIPPR 106 | Pitzer |
| Liquid heat capacity | `liquid_heat_capacity` | DIPPR 100 | Rowlinson-Bondi |
| Liquid volume | `liquid_molar_volumes` | DIPPR 105 | COSTALD, then Rackett |
| Surface tension | `surface_tensions` | Mulero-Cachadiña | Brock-Bird |
| Gas viscosity | `gas_viscosities` | DIPPR 102 | Chung |
| Gas thermal conductivity | `gas_thermal_conductivities` | DIPPR 102 | Chung |
| Liquid viscosity | `liquid_viscosities` | DIPPR 101 | Letsou-Stiel |
| Liquid thermal conductivity | `liquid_thermal_conductivities` | DIPPR 100 | Sato-Riedel |

Mixtures use these rules:

| Property | Function | Rule |
| --- | --- | --- |
| Liquid volume | `liquid_mixture_volume` | Ideal mixing, or COSTALD on request |
| Gas viscosity | `gas_mixture_viscosity` | Wilke |
| Gas thermal conductivity | `gas_mixture_thermal_conductivity` | Wassiljewa with Mason-Saxena |
| Liquid viscosity | `liquid_mixture_viscosity` | Grunberg-Nissan |
| Liquid thermal conductivity | `liquid_mixture_thermal_conductivity` | DIPPR 9H |
| Surface tension | `liquid_mixture_surface_tension` | Winterfeld-Scriven-Davis |

For diffusion, `gas_diffusivity` uses the Fuller method, and `liquid_diffusivity` uses Wilke-Chang at infinite dilution.

Every method is also a function of its own, such as `costald_volume` or `chung_viscosity_gas`, and so are the DIPPR equations (`dippr100`, `dippr101`, `dippr102`, `dippr105`, and `dippr106`). `watson_hvap` moves a known heat of vaporization to another temperature. `translated_molar_volume` applies the Péneloux shift, which corrects the liquid volume of a cubic equation of state.

Most of the methods follow Poling, Prausnitz, and O'Connell, *The Properties of Gases and Liquids*, fifth edition.

## The ThermoML parameter bank

`ParameterBank` stores fitted NRTL parameters with a record of the data behind them. Fugacio includes a small bank to learn from, fitted to five sample data sets. It's separate from the parameters that `package_for` uses:

```python
from fugacio.thermo import ParameterBank

bank = ParameterBank.load_bundled()
entry = bank.get("ethanol", "water")
entry.b12       # 330.0 K
entry.b21       # 600.0 K
entry.evidence  # "synthetic"
```

The order of the names doesn't matter. `get` swaps the parameters to match the order you ask for, and `bank.nrtl(...)` returns a model that's ready to use.

!!! warning "Read the evidence field"

    The bundled samples use the ThermoML format, but their numbers were generated by a model, so every entry is marked `"synthetic"`. They show the workflow and test the fitting code. They aren't evidence about the real mixtures. For real measurements, see [Measured qualification](qualification.md).

`fit_vle_dataset` fits one data set, `fit_bundled_samples` rebuilds the bank, and `scripts/gen_parameter_bank.py` writes it to JSON.

## How it's checked

- **Unit tests** compare each correlation with values from the literature, check that every mixture rule returns the pure-component value at its limits, and test the gradients.
- **Independent libraries** check the results in [`just oracles`](contributing.md#set-up): [CoolProp](https://github.com/CoolProp/CoolProp) for the property values, and [`chemicals`](https://github.com/CalebBell/chemicals) for each correlation with identical inputs.
