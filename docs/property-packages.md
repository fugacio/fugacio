---
tags: [kij, interaction parameters, flash, equation of state, activity coefficient, Peng-Robinson, SRK, NRTL, UNIQUAC, UNIFAC]
description: One interface for cubic equations of state, activity models, PC-SAFT, and reference fluids, and how to choose between them.
api:
  - fugacio.sim
  - fugacio.thermo
---

# Property packages

<p class="fg-lede" markdown>Most wrong answers from a simulator start with the wrong thermodynamic model. A property package puts that choice in one object, so you can change it in one place.</p>

A package answers two questions about a mixture: how it splits into phases, and how much energy it holds. Every unit operation, column, and reactor in Fugacio takes one through its `model` argument.

## Choose a method

`package_for` builds a package from component names and a method:

```python
from fugacio.sim import package_for

package_for(("propane", "n-butane"))            # Peng-Robinson, the default
package_for(("ethanol", "water"), "nrtl")
package_for(("acetone", "chloroform"), "unifac")
package_for(("methanol", "n-hexane"), "pcsaft")
package_for(("water",), "iapws")
```

| Mixture | Method | Why |
| --- | --- | --- |
| Hydrocarbons and light gases | `"pr"`, `"srk"` | Accurate at pressure, and valid above the critical point |
| Polar liquids at low pressure | `"nrtl"`, `"uniquac"` | Fitted to the pair, so azeotropes and splits come out right |
| Similar liquids at low pressure | `"ideal"` | Raoult's law, with measured vapor pressures |
| Polar liquids with no data | `"unifac"`, `"dortmund"` | Predicts from molecular structure |
| Hydrogen bonding with gases or at pressure | `"pcsaft"` | Models association directly |
| One pure fluid, such as steam | `"iapws"` | Reference accuracy, for any [reference fluid](reference-fluids.md) |

`"rk"` and `"vdw"` select the Redlich-Kwong and van der Waals equations, which are mainly useful for teaching.

The choice can matter more than anything else in a model. This heater warms a dilute ethanol feed to 350 K:

```python
import jax.numpy as jnp
from fugacio.sim import Stream, heater

nrtl = package_for(("ethanol", "water"), "nrtl")
feed = Stream.from_fractions(
    ("ethanol", "water"), jnp.array([0.1, 0.9]), flow=100.0, t=300.0, p=1.5e5,
)
heater(feed, t_out=350.0, model=nrtl).duty / 1e3  # 385.5 kW
heater(feed, t_out=350.0).duty / 1e3              # 780.0 kW
```

NRTL keeps the feed liquid, as it should. Peng-Robinson with no fitted interaction boils part of it, which doubles the duty.

To use a method with its default options, you can also pass its name. `heater(feed, t_out=350.0, model="nrtl")` gives the same result. Build a package if you want to set options, or to call its methods yourself.

### Options and missing data

Fugacio has interaction parameters for 161 pairs. Peng-Robinson and SRK use them unless you turn them off, and every other \(k_{ij}\) is zero:

```python
pair = ("carbon dioxide", "propane")
half = jnp.array([0.5, 0.5])
with_kij = package_for(pair)
without = package_for(pair, use_database_kij=False)

with_kij.bubble_pressure(260.0, half).value / 1e5  # 17.9 bar
without.bubble_pressure(260.0, half).value / 1e5   # 12.6 bar
```

They were fitted with Peng-Robinson, but they suit SRK almost as well: [the comparison with measurements](qualification.md#the-interaction-parameters-of-the-cubic-equations) covers both.

!!! warning "Gases dissolved in water"

    A cubic equation with one \(k_{ij}\) can't describe both a water-rich liquid and the phase beside it. The database's value for CO2 and water suits the gas: the calculated water content of the gas is within about 13% of measurements. The calculated solubility of CO2 in the water is about 16 times too low, and with a \(k_{ij}\) of zero, it's still 5 times too low. To calculate the solubility, pass a \(k_{ij}\) near -0.12 for Peng-Robinson or -0.13 for SRK. The gas then holds about 1.5 times too much water.

To use your own values, pass `kij`. Each method has options like these, such as `poynting=True` for an activity model. [`package_for`](api/sim/models.md) lists them all. An option the method doesn't accept raises an error.

NRTL and UNIQUAC need parameters for every pair of components. If one is missing, `package_for` raises an error instead of assuming an ideal mixture:

<!-- docs-test: raises KeyError -->
```python
package_for(("acetone", "n-hexane"), "nrtl")
# KeyError: no curated NRTL parameters for pairs: [('acetone', 'n-hexane')]; ...
```

UNIFAC covers most pairs, but the published tables lack some molecules and some interactions between groups. A mixture that needs one of them raises an error too.

To leave out the missing NRTL or UNIQUAC interactions, pass `parameter_policy="allow_ideal"`. With NRTL, those pairs then behave ideally. UNIQUAC still counts the difference in size between the molecules, so for a truly ideal mixture choose `"ideal"`.

A cubic package doesn't raise an error, because zero is a common choice for \(k_{ij}\). To see which pairs have a fitted value, look at the package's `evidence`, which records the source of every parameter:

```python
[(pair.components, pair.kind) for pair in with_kij.evidence.pairs]
# [(('carbon dioxide', 'propane'), 'curated')]
```

Without a fitted value, the kind is `"assumed_zero"`.

To build a package from your own constants and parameters, use `cubic_package`, `gamma_phi_package`, `saft_package`, or `helmholtz_package` from `fugacio.thermo`.

## One interface

Every package has the same methods, whichever model is behind them:

| Task | Methods |
| --- | --- |
| Split a mixture | `flash_pt`, `flash_ph`, `flash_ps`, `flash_tv` |
| Find a phase boundary | `bubble_pressure`, `bubble_temperature`, `dew_pressure`, `dew_temperature` |
| Describe one phase | `enthalpy`, `entropy`, `volume`, `gibbs`, `heat_capacity`, `ln_phi` |
| Describe a whole mixture | `mixture_enthalpy`, `mixture_entropy`, `mixture_volume` |
| Test for another phase | `stability` |

```python
x = jnp.array([0.4, 0.6])
h = nrtl.enthalpy(350.0, 1.013e5, x, phase="liquid")  # J/mol

# Add 20 kJ/mol to that liquid at constant pressure.
result = nrtl.flash_ph(1.013e5, h + 20_000.0, x, t_min=300.0, t_max=450.0)
result.t     # 355.19 K
result.beta  # 0.484 vapor
```

Every flash and saturation method except `flash_tv` also has a checked form that ends in `_with_info`, which returns a report with the value. If a solve fails, the plain form returns NaN. The [failure contract](reliability.md#the-failure-contract) covers both.

`flash_ph` and `flash_ps` search between `t_min` and `t_max`, which are 50 K and 1,500 K by default. An activity model is defined only below its components' critical temperatures, so give it a narrower range, as above. `flash_tv` can't solve for a boiling pure fluid, because its volume jumps at the saturation pressure.

!!! note "Component order"

    A package remembers its component names in order. It rejects a stream whose components differ or come in a different order. Use `stream.reordered(...)` to match them up.

## Energy references

Enthalpy and entropy are measured from an ideal gas at 298.15 K and 100 kPa. Reference fluids are the exception, because they keep the reference state of their published equation. Only differences have physical meaning, so don't mix the two in one energy balance. Steam on one side of a heat exchanger and a cubic package on the other is fine, because each side has its own balance.

## Heat of mixing

An activity-coefficient package needs no separate heat-of-mixing model. The excess enthalpy follows from the temperature derivative of the activity coefficients:

\[
h^{\mathrm{E}} = -R T^2 \sum_i x_i \,\frac{\partial \ln\gamma_i}{\partial T}
\]

Automatic differentiation supplies the derivative, so the heat of mixing is always consistent with the phase equilibrium. You can also ask for it directly:

```python
from fugacio.thermo import excess_enthalpy

excess_enthalpy(nrtl.activity, jnp.array([0.3, 0.7]), 320.0)  # 613.2 J/mol
```

The sign and size depend on how well the parameters capture temperature. A model fitted only to vapor-liquid data can get them wrong.

## Check a package's consistency

A package's fugacities and enthalpies describe the same Gibbs energy, so one can check the other. Two functions in `fugacio.thermo.consistency` return a relative error that should be zero:

- `gibbs_helmholtz_residual` compares the enthalpy of one phase with the temperature derivative of its Gibbs energy.
- `fugacity_enthalpy_residual` compares the enthalpy difference between the phases with the temperature derivative of the fugacity coefficients.

Every built-in package satisfies both to about 1 part in 10¹⁰. An activity-coefficient package does so with any combination of its options, because the enthalpy and entropy of its liquid are derivatives of the same reference fugacity.

Consistent isn't the same as accurate. With an ideal vapor, the heat of vaporization is 1.5% to 6% too high at 1 atm for water, methanol, ethanol, acetone, benzene, and toluene. It's about 60% too high for acetic acid, whose vapor forms dimers that no option here describes. For the others, three options add the vapor's nonideality and bring the error down to between 0.5% and 4%. They also help the liquid's heat capacity. This is the enthalpy that liquid ethanol and water gain from 300 K to 350 K, in kJ/mol:

| Liquid | Default | With the options | Reference equation |
| --- | --- | --- | --- |
| Ethanol | 5.58 | 6.23 | 6.15 |
| Water | 3.65 | 3.78 | 3.77 |

The first call takes about 2.5 times as long with them, and azeotropes at 1 atm hardly change, so they're off by default. Turn them on when heat duties matter:

```python
from fugacio.thermo.consistency import fugacity_enthalpy_residual

corrected = package_for(
    ("ethanol", "water"), "nrtl",
    vapor="eos", poynting=True, phi_saturation=True,
)
float(fugacity_enthalpy_residual(corrected, 350.0, 1.013e5, x)) < 1e-9  # True
```

Don't use `phi_saturation` without `vapor="eos"`. The correction would then apply to the liquid but not to the vapor, and the phase split would get worse instead of better.

## Speed

Package methods compile once and then reuse the compiled code for new states and new parameter values. An activity model that JAX can't treat as a pytree runs without compilation, which is much slower. See [Performance](performance.md).
