---
tags: [kij, interaction parameters, flash, equation of state, activity coefficient, Peng-Robinson, SRK, NRTL, UNIQUAC, UNIFAC, "Henry's law", solubility, dissolved gas]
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
package_for(("propane",), "reference")
```

| Mixture | Method | Why |
| --- | --- | --- |
| Hydrocarbons and light gases | `"pr"`, `"srk"` | Accurate at pressure, and valid above the critical point |
| Polar liquids at low pressure | `"nrtl"`, `"uniquac"` | Fitted to vapor-liquid data for the pair, so azeotropes come out well. For two liquids, [compare with UNIFAC](phase-equilibrium.md#extract-with-a-solvent) |
| Similar liquids at low pressure | `"ideal"` | Raoult's law, with measured vapor pressures |
| Gases dissolved in water, as in a scrubber | `"henry"` | [Henry's law](#gases-dissolved-in-water), with measured constants for 14 gases |
| Polar liquids with no data | `"unifac"`, `"dortmund"` | Predicts from molecular structure |
| Hydrogen bonding with gases or at pressure | `"pcsaft"` | Models association directly |
| One pure fluid, such as steam or a refrigerant | `"reference"`, or `"iapws"` for water | The most accurate, for any [reference fluid](reference-fluids.md) |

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
heater(feed, t_out=350.0).duty / 1e3              # 784.4 kW
```

NRTL keeps the feed liquid, as it should. Peng-Robinson, the default, has no fitted parameter for this pair. It boils part of the feed, which doubles the duty.

To use a method with its default options, you can also pass its name. `heater(feed, t_out=350.0, model="nrtl")` gives the same result. Build a package if you want to set options, or to call its methods yourself.

### Options and missing data

A cubic equation needs one correction for each pair of components, the interaction parameter \(k_{ij}\). Fugacio has fitted values for 161 pairs, mostly hydrocarbons, carbon dioxide, nitrogen, and hydrogen sulfide with each other. `"pr"` and `"srk"` use them by default. They were fitted with Peng-Robinson, and SRK is similar enough to share them. The difference can be large:

```python
pair = ("carbon dioxide", "propane")
half = jnp.array([0.5, 0.5])
fitted = package_for(pair)
zero = package_for(pair, use_database_kij=False)

fitted.bubble_pressure(260.0, half).value / 1e5  # 17.9 bar
zero.bubble_pressure(260.0, half).value / 1e5    # 12.6 bar
```

A pair without a fitted value gets zero, and nothing warns you, because zero is reasonable for similar molecules. It isn't for ethanol and water, as the heater above shows. So look at the package's `evidence`, which records the source of every parameter:

```python
gas = package_for(("methane", "carbon dioxide", "water"))
for pair in gas.evidence.pairs:
    print(pair.components, pair.kind)
```

```text
('methane', 'carbon dioxide') curated
('methane', 'water') assumed_zero
('carbon dioxide', 'water') curated
```

Here, `"curated"` means a fitted value from the database, and `"assumed_zero"` means that there's none. `"rk"` and `"vdw"` start from zero for every pair.

[A comparison with measurements](qualification.md#the-interaction-parameters-of-the-cubic-equations) shows how well the fitted values work, for Peng-Robinson and for SRK.

!!! warning "Water beside a gas"

    A cubic equation with one \(k_{ij}\) can't describe both a water-rich liquid and the phase beside it. The database's value for CO2 and water suits the gas: the calculated water content of the gas is within about 13% of measurements. The calculated solubility of CO2 in the water is about 16 times too low, and with a \(k_{ij}\) of zero, it's still 5 times too low. If the solubility matters, use [Henry's law](#gases-dissolved-in-water).

To use your own values, pass a matrix as `kij`. Each method has options like these, such as `poynting=True` for an activity model. [`package_for`](api/sim/models.md) lists them all. An option the method doesn't accept raises an error.

NRTL and UNIQUAC need parameters for every pair of components. If one is missing, `package_for` raises an error instead of assuming an ideal mixture:

<!-- docs-test: raises KeyError -->
```python
package_for(("acetone", "n-hexane"), "nrtl")
# KeyError: no curated NRTL parameters for pairs: [('acetone', 'n-hexane')]; ...
```

UNIFAC covers most pairs, but the published tables lack some molecules and some interactions between groups. A mixture that needs one of them raises an error too.

To leave out the missing NRTL or UNIQUAC interactions, pass `parameter_policy="allow_ideal"`. With NRTL, those pairs then behave ideally. UNIQUAC still counts the difference in size between the molecules, so for a truly ideal mixture choose `"ideal"`.

Some components have no ideal-gas heat capacity in the database, such as MIBK, glycerol, and styrene. Their packages still give phase equilibrium and volumes, so a decanter or a flash works. Anything that needs an enthalpy or entropy, such as a heater or a duty, raises an error that names the component.

To build a package from your own constants and parameters, use `cubic_package`, `gamma_phi_package`, `saft_package`, or `helmholtz_package` from `fugacio.thermo`.

### Gases dissolved in water

A gas above its critical temperature has no vapor pressure, so an activity model can't describe it. In water, use Henry's law instead. The `"henry"` method applies it to every gas with a measured constant: argon, CO, CO2, ethane, helium, hydrogen, H2S, krypton, methane, neon, nitrogen, oxygen, SF6, and xenon.

```python
state = (298.15, 1e5, jnp.array([0.5, 0.5]))
pair = ("carbon dioxide", "water")
package_for(pair, "henry").flash_pt(*state).x[0]  # 5.80e-04
package_for(pair, "pr").flash_pt(*state).x[0]     # 1.85e-05
```

The measured value is about 5.9e-04. The constants come from the [IAPWS guideline G7-04](https://iapws.org/relguide/HenGuide.html), and the heat that a gas gives off as it dissolves follows from how they change with temperature. `henry_constant("CO2", 298.15)` from `fugacio.thermo` returns one of them. A [water scrubber](distillation.md#absorbers-and-strippers) shows the method at work.

If the water contains other liquids, choose an activity model for them and name the gases:

```python
wine = package_for(
    ("ethanol", "water", "carbon dioxide"), "nrtl", henry=["carbon dioxide"],
)
```

With dissolved gases, the vapor follows Peng-Robinson, and the pressure corrects the constants. For an ideal vapor and no corrections, pass `vapor="ideal"`, `phi_saturation=False`, and `poynting=False`. That's about as accurate below 10 bar.

The method has these limits:

- **The constants are for pure water.** A solvent mixed into the water, such as ethanol, can dissolve much more gas, and salt makes it dissolve less. Neither is included.
- **Nothing reacts.** An amine or caustic solution takes up far more CO2 and H2S than the method predicts.
- **The liquid is mostly water.** Don't use it for gases in an organic liquid. Peng-Robinson or PC-SAFT suits those. The phase diagrams, which cover every composition, don't accept the method either.

[A comparison with 457 measurements](qualification.md#gases-dissolved-in-water) shows how accurate it is.

### Check a pair before a separation

The 320 curated NRTL pairs and 234 UNIQUAC pairs were fitted to boiling data, so their boiling points and vapor compositions are usually good. Two things can be qualitatively wrong: where the liquid splits, and an azeotrope close to a pure component. `curated_pairs` lists every pair with what it predicts, and it says whether measurements in the [NIST ThermoML Archive](qualification.md#the-measured-data) agree:

```python
from fugacio.thermo import curated_pairs

pairs = {p.components: p for p in curated_pairs("water", method="nrtl")}
pair = pairs["tert-butanol", "water"]
pair.gap           # (0.0229, 0.2875)
pair.gap_evidence  # 'contradicted'
```

Tert-butanol and water mix in any proportion, but the parameters say that they split. This is the verdict on all pairs:

| At 298 K, the parameters give | NRTL | UNIQUAC |
| --- | --- | --- |
| Two liquids, and the measured compositions are close | 4 | 9 |
| Two liquids, but a measured composition is off by more than 0.1, or by a factor of 3 | 18 | 14 |
| Two liquids where a single one was measured | 11 | 17 |
| Two liquids, and no measurement in the archive tests that | 16 | 23 |
| One liquid, as measured where the other model or older parameters split it | 9 | 3 |
| One liquid where two were measured | 0 | 1 |
| One liquid, and the archive has no two-liquid measurement | 262 | 165 |

| At 1 atm, the parameters give | NRTL | UNIQUAC |
| --- | --- | --- |
| What was measured: an azeotrope, or none | 59 | 46 |
| No azeotrope, but one was measured, possibly at another pressure | 1 | 2 |
| An azeotrope, but measurements show none | 0 | 1 |
| An azeotrope or none, and the archive has too few measurements to tell | 260 | 183 |

The two models often disagree about the same pair. For example, UNIQUAC splits 1-propanol/water and acetonitrile/water, which mix in any proportion at 298 K, and the NRTL table has neither pair. New UNIQUAC parameters wouldn't help: with only two per pair, the ones that keep these liquids whole miss the measured boiling pressures by up to twice as much. Two more UNIQUAC pairs, formamide/methanol and n-methylformamide/water, can't be used, because a component has no \(r\) and \(q\).

A package with a doubtful pair says so in `evidence.assumptions`, and so does the report of a run that uses it. If a decanter or a split column depends on one of them, compare with the other model and with UNIFAC, and fit parameters to measured solubilities.

Most of the parameters come from ChemSep. NRTL for 21 pairs that it lacks, such as 2-propanol/water and dimethyl carbonate/methanol, is [Fugacio's own fit](qualification.md#the-nrtl-pairs-that-chemsep-lacks) to boiling points in the archive. So is NRTL for cyclohexane/ethanol and ethanol/isooctane because ChemSep's parameters split liquids that were measured to be single ones. For these two, the new parameters predict the papers that were left out of the fit within 1.5% and 1.6% in pressure. For ChemSep's, it's 2.4% and 1.7%. The package's evidence names the papers:

```python
from fugacio.sim import package_for

package_for(("ethanol", "isooctane"), "nrtl").evidence.pairs[0].source
# 'Fitted by Fugacio to 87 boiling points in the NIST ThermoML Archive, ...'
```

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

`flash_ph` and `flash_ps` search between `t_min` and `t_max`, which are 50 K and 1,500 K by default. An activity model is defined only below its components' critical temperatures, so give it a narrower range, as above. `flash_tv` can't solve for a boiling pure fluid, because its volume jumps at the saturation pressure. It can't solve for the liquid of an activity model either, because that liquid has the same volume at any pressure.

!!! note "Component order"

    A package remembers its component names in order. It rejects a stream whose components differ or come in a different order. Use `stream.reordered(...)` to match them up.

## Energy references

Reference fluids measure enthalpy and entropy from a different [zero point](conventions.md#energy-references) than the other packages do, so don't mix the two in one energy balance. Steam on one side of a heat exchanger and a cubic package on the other is fine, because each side has its own balance.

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

Consistent isn't the same as accurate. With an ideal vapor, the heat of vaporization is 1.5% to 6% too high at 1 atm for water, methanol, ethanol, acetone, benzene, and toluene. It's about 60% too high for acetic acid, whose vapor forms dimers that no option here describes, so the duties of a column with a carboxylic acid are much too high. The evidence of such a package says so. For the others, three options add the vapor's nonideality and bring the error down to between 0.5% and 4%. They also help the liquid's heat capacity. This is the enthalpy that liquid ethanol and water gain from 300 K to 350 K, in kJ/mol:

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

A cubic equation has no vapor of a mixture that's far above its dew pressure, only a liquid, which the activity model describes already. There, the vapor keeps the fugacity coefficients from the highest pressure at which the equation still has one, so it can't be mistaken for the stable phase.

## Speed

Package methods compile once and then reuse the compiled code for new states and new parameter values. An activity model that JAX can't treat as a pytree runs without compilation, which is much slower. See [Performance](performance.md).
