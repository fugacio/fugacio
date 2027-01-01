---
tags: [flash, VLE, LLE, VLLE, azeotrope, bubble point, dew point, stability, residue curve]
description: Azeotropes, liquid-liquid splits, phase stability, and residue curves with activity-coefficient models.
api:
  - fugacio.thermo
  - fugacio.sim
---

# Phase equilibrium

<p class="fg-lede" markdown>Alcohols, water, ketones, and acids don't mix ideally. They form azeotropes and split into two liquids, and a cubic equation of state often gets both wrong. Use an activity-coefficient model for them.</p>

## An azeotrope in two lines

`package_for` builds a complete package from component names. With `"nrtl"` it finds the azeotrope that limits ethanol distillation:

```python
from fugacio.sim import azeotrope_temperature, package_for

pkg = package_for(("ethanol", "water"), "nrtl")
azeotrope = azeotrope_temperature(pkg, 101325.0)
azeotrope.x1  # 0.881 mole fraction of ethanol
azeotrope.t   # 351.22 K
```

The measured azeotrope has 0.894 ethanol and boils at 351.3 K.

--8<-- "figures/txy.html"

`txy_diagram` and `pxy_diagram` return the curves behind a plot like this one, for any binary package. If the light component is above its critical point, the curves end where the liquid and the vapor become the same, and the rest of each array is NaN.

An azeotrope can also have two liquids. With an activity model, these functions check whether the liquid splits, and boil both liquids together if it does:

```python
wet = package_for(("water", "1-butanol"), "nrtl")
azeotrope = azeotrope_temperature(wet, 101325.0)
azeotrope.heterogeneous  # True
azeotrope.x1  # 0.763 mole fraction of water, in both liquids together
azeotrope.t   # 366.11 K
```

A pair can have two azeotropes. You get the one with less of the first component, and you can pass `x_lo` to look beyond it.

## How the gamma-phi method works

At equilibrium, each component has the same fugacity in both phases. The gamma-phi method writes that fugacity differently on each side:

\[
x_i\,\gamma_i(T, x)\,f_i^{\,\mathrm{L}}(T, P) = y_i\,\phi_i(T, P, y)\,P
\]

The activity coefficient \(\gamma_i\) carries the liquid's nonideality. The reference fugacity \(f_i^{\,\mathrm{L}}\) is that of the pure liquid: its vapor pressure, corrected for vapor nonideality and for pressure. The fugacity coefficient \(\phi_i\) describes the vapor.

By default, the vapor is an ideal gas and both corrections are off, which gives the familiar modified Raoult's law. Turn them on together with `vapor="eos"`, `phi_saturation=True`, and `poynting=True` when the pressure is more than a few bar.

The vapor pressure comes from published measurements, because an activity model only adds the effect of mixing to it. `vapor_pressures_for` returns the curves, with the source and the temperature range of each one:

```python
from fugacio.thermo import vapor_pressures_for

curves = vapor_pressures_for(["ethanol", "water"])
curves.pressure(351.44)  # [101332, 44185] Pa
curves.sources[1]  # "Perry DIPPR 101, 273.16 to 647.1 K"
```

Each curve is a Wagner equation that ends at the critical point. Below its range it continues as a straight line in \(\ln P\) against \(1/T\). A component without fitted data gets the Ambrose-Walton estimate, scaled through its normal boiling point if that's known, and `sources` says so.

`GammaPhiPackage` holds all three parts behind the same interface as every other [property package](property-packages.md), so a flash drum or a column accepts it unchanged.

!!! warning "Not for light gases, except in water"

    The reference is a pure saturated liquid, which exists only below a component's critical temperature. If any component in the mixture is above it, the state is outside the package's domain. A flash or saturation call returns NaN, and its checked form reports `OUT_OF_DOMAIN`. The single-phase methods, such as `enthalpy`, `volume`, and `ln_phi`, don't check. They extrapolate, so don't trust them there. An energy balance whose answer would be that hot, such as a heater with too much duty, reports `OUT_OF_DOMAIN` too. For gases dissolved in water, add [Henry's law](property-packages.md#gases-dissolved-in-water). For other mixtures with light gases, use a cubic package or PC-SAFT.

The liquid also has the same volume, enthalpy, and entropy at any pressure. `pump` computes its work from the volume, so it's right for these liquids. `compressor` and `turbine` take their work from the enthalpy, and raise an error instead of returning zero.

## Choose an activity model

| Model | `package_for` name | Parameters come from |
| --- | --- | --- |
| Ideal solution | `"ideal"` | None. This is Raoult's law |
| NRTL | `"nrtl"` | Curated binary pairs |
| UNIQUAC | `"uniquac"` | Curated binary pairs |
| Henry's law for gases in water | `"henry"` | IAPWS, for 14 gases |
| UNIFAC | `"unifac"` | Molecular structure |
| Modified UNIFAC (Dortmund) | `"dortmund"` | Molecular structure |

Prefer NRTL or UNIQUAC when the parameters were fitted to data for your pair. If a pair has no curated parameters, `package_for` raises an error instead of assuming an ideal mixture. UNIFAC needs no fitted pairs, so it's the one to use for screening. It raises an error if its tables have no interaction parameters for two of the groups in the mixture. The curated parameters come from the open ChemSep database, without the rows that contradict both UNIFAC models. `has_nrtl` and `has_uniquac` tell you whether it covers your components, and `nrtl_from_database` and `uniquac_from_database` return the parameters themselves.

You can also bring your own parameters. The lower-level functions take an activity model, the pure-component constants, and the vapor pressures:

```python
import jax.numpy as jnp
from fugacio.thermo import (
    bubble_pressure_gamma, component_arrays, nrtl, vapor_pressures_for,
)

constants = component_arrays(["ethanol", "water"])
curves = vapor_pressures_for(["ethanol", "water"])
model = nrtl(  # b in K, so the interaction energies are b / T
    a=jnp.zeros((2, 2)),
    b=jnp.array([[0.0, 670.0], [310.0, 0.0]]),
    alpha=jnp.array([[0.0, 0.3], [0.3, 0.0]]),
)
bubble = bubble_pressure_gamma(
    model, 350.0, jnp.array([0.3, 0.7]),
    constants["tc"], constants["pc"], constants["omega"],
    vapor_pressure=curves,
)
bubble.value        # 117398 Pa
bubble.composition  # [0.7087, 0.2913]
```

Without `vapor_pressure`, these functions estimate the curves from the critical constants, and warn you. The estimate can be 10% off for an alcohol, so pass the measured ones when you know the components.

To use the model in a unit or a column, wrap it in a package:

```python
from fugacio.thermo import gamma_phi_package, get, ideal_gas_coeffs

heat_capacity = ideal_gas_coeffs([get("ethanol"), get("water")])
own = gamma_phi_package(
    model, constants["tc"], constants["pc"], constants["omega"],
    heat_capacity, vapor_pressure=curves,
)
own.bubble_pressure(350.0, jnp.array([0.3, 0.7])).value  # 117398 Pa
```

Margules, van Laar, and Wilson models are available this way too.

## Liquid-liquid equilibrium

Components that dislike each other enough separate into two liquids. `flash_lle` finds the split:

```python
import jax.numpy as jnp
from fugacio.thermo import flash_lle, nrtl

model = nrtl(
    a=jnp.zeros((2, 2)),
    b=jnp.array([[0.0, 1200.0], [1300.0, 0.0]]),
    alpha=jnp.array([[0.0, 0.2], [0.2, 0.0]]),
)
split = flash_lle(model, 298.15, jnp.array([0.5, 0.5]))
split.x_i   # [0.9969, 0.0031]
split.x_ii  # [0.0022, 0.9978]
split.psi   # 0.4996 of the feed is in the second liquid
```

The solver tests stability first. A stable feed comes back as one phase with `psi` equal to 0, and an unstable feed starts from its most negative trial phase. Then it tests the two liquids. If they would split again, or if the iteration failed, it lowers the Gibbs energy from the new trial phase until they're stable. A feed that really forms three liquids gives NaN, and `flash_lle_with_info` reports `INFEASIBLE`.

| To find | Use |
| --- | --- |
| One tie line | `tie_line` |
| The miscibility boundary of a pair, wherever the gap lies | `binodal_curve`, `binary_binodal` |
| Vapor and two liquids together | `flash_vlle`, or `flash_vlle_package_with_info` for an equation of state |
| The outlet streams of a drum or a decanter | `three_phase_flash`, `decanter` |
| The boiling point of two liquids | `azeotrope_temperature`, or `heterogeneous_azeotrope` for a bare activity model |

A decanter splits a stream the same way. It returns two streams, starting with the one that's richer in the first component:

```python
from fugacio.sim import Stream, decanter, package_for

components = ("water", "1-butanol")
wet = package_for(components, "nrtl")
overhead = Stream.from_fractions(
    components, jnp.array([0.75, 0.25]), flow=10.0, t=310.0, p=101325.0,
)
aqueous, organic = decanter(overhead, model=wet)
aqueous.z      # [0.9930, 0.0070]
organic.z      # [0.5944, 0.4056]
organic.total  # 6.096 mol/s
```

`decanter_with_info` and `three_phase_flash_with_info` also return the duty and a report. They don't raise an error if the split fails, so look at the report before you use the products. The decanter doesn't make any vapor, so it warns you if a product would boil at the feed's pressure.

Natural gas often leaves both condensate and water, and an activity model can't describe methane above its critical temperature. Give these units an equation of state instead, which is also what they use by default:

```python
from fugacio.sim import three_phase_flash

gas = Stream.from_fractions(
    ("methane", "ethane", "propane", "n-butane", "water"),
    jnp.array([0.85, 0.07, 0.05, 0.025, 0.005]),
    flow=100.0, t=313.0, p=70e5,
)
vapor, condensate, water = three_phase_flash(gas, 258.0, 69e5)
condensate.total  # 4.58 mol/s
water.total       # 0.483 mol/s
```

If the feed doesn't have three phases at these conditions, the flash raises an error that names the unit to use. The amounts of condensate and free water are sound, but the traces are rough: water in the gas can be off by a factor of two, because Peng-Robinson has no fitted parameters for water with hydrocarbons. Fugacio doesn't check for ice or hydrates, either of which can form here.

If the feed is a single liquid, a decanter returns it as the first stream and leaves the second one empty.

### Extract with a solvent

A countercurrent extractor is a cascade of mixers and decanters. Here, toluene takes acetone out of water in three stages, held at 25 °C. The solvent enters at the end where the water leaves:

```python
from fugacio.sim import Flowsheet, mix

names = ("water", "acetone", "toluene")
liquids = package_for(names, "dortmund")
extractor = Flowsheet(model=liquids)

def liquid(z, flow):
    return Stream.from_fractions(
        names, jnp.array(z), flow=flow, t=298.15, p=101325.0,
    )

def stage(water_in, solvent_in, _):
    mixed = mix([water_in, solvent_in], t=298.15, model=liquids)
    return decanter(mixed, model=liquids)

extractor.feed("water_0", liquid([0.95, 0.05, 0.0], 100.0))
extractor.feed("solvent_3", liquid([0.0, 0.0, 1.0], 30.0))
for i in (1, 2, 3):
    extractor.unit(
        f"stage_{i}", stage,
        inputs=(f"water_{i - 1}", f"solvent_{i}"),
        outputs=(f"water_{i}", f"solvent_{i - 1}"),
    )

streams = extractor.solve()
streams["solvent_0"].n[1] / 5.0  # 0.889 of the acetone
```

Fugacio finds the recycles itself. A single stage with the same solvent recovers 61%.

The method matters more here than anywhere else. The parameters of NRTL and UNIQUAC were fitted to vapor-liquid data, which say little about two liquids. For ethyl acetate and water at 25 °C, the curated NRTL parameters predict no split at all, and `decanter` returns one liquid without a warning. UNIFAC gives two, with 1.3% ethyl acetate in the water. So compare at least two methods, and check the solubilities against measurements.

## Test phase stability

A vapor-liquid flash looks for one vapor and one liquid, from several starting points, and returns the split with the lowest Gibbs energy, or one phase if that's lower. If the mixture really forms two liquids and a vapor, the answer is the best that two phases can do, but it isn't the equilibrium. A tangent-plane stability test catches that. It asks whether a small amount of some other phase would lower the Gibbs energy:

```python
import jax.numpy as jnp
from fugacio.sim import package_for

pkg = package_for(("water", "n-hexane"))
result = pkg.stability(300.0, 101325.0, jnp.array([0.5, 0.5]))
result.stable  # False
result.tpd     # -2.3997
result.trial   # [1.0, 0.0], so nearly pure water wants to separate
```

A negative `tpd` proves that the mixture is unstable. The opposite isn't proof, because the search starts from a finite number of trial phases. Trust a `stable` result only if `converged` is also true.

Every package has this method. `liquid_stability` runs the same test on a bare activity model. `flash_drum` and `reactive_flash` also check their outlets and warn when one is unstable, and `flash_pt_checked` rejects the state.

## Residue curves

A residue curve follows the liquid left behind as a mixture slowly boils away. A set of them shows which products a ternary column can reach:

```python
import jax.numpy as jnp
from fugacio.sim import package_for, residue_curve

model = package_for(("acetone", "methanol", "water"), "nrtl")
curve = residue_curve(model, jnp.array([0.4, 0.4, 0.2]), 101325.0)
curve.x[-1]  # [0.0, 0.0, 1.0], pure water
```

--8<-- "figures/residue-map.html"

`residue_curve_map` traces a family of curves in one call. With an activity model, a curve can pass through a region of two liquids.

## Fit parameters to data

When you have measurements, fit the model to them. `fit_nrtl_binary` and `fit_uniquac_binary` adjust a binary model to bubble pressures. For anything else, combine `levenberg_marquardt` with a residual function such as `bubble_pressure_residuals`, `activity_residuals`, or `lle_residuals`. The derivatives are exact, so the fit needs no finite-difference steps.

`read_thermoml` reads measurements in the [NIST ThermoML](https://www.nist.gov/mml/acmd/trc/thermoml/thermoml-archive) format. With no data at all, `predict_nrtl_from_unifac` and `predict_uniquac_from_unifac` fit a model to UNIFAC predictions.

These eight points come from the NRTL model [above](#choose-an-activity-model), whose parameters are 670 K and 310 K:

```python
from fugacio.thermo import fit_nrtl_binary

names = ["ethanol", "water"]
x1 = jnp.array([0.05, 0.1, 0.2, 0.35, 0.5, 0.65, 0.8, 0.9])
x = jnp.stack([x1, 1.0 - x1], axis=1)
t = jnp.full(8, 350.0)
p = 1e3 * jnp.array(
    [68.47, 87.01, 108.26, 119.48, 121.07, 120.58, 120.39, 117.36]
)

fitted, _ = fit_nrtl_binary(names, t, x, p)
fitted.b[0, 1], fitted.b[1, 0]  # (669.95, 310.04) K
```

A fit absorbs any error in the vapor pressures of the pure components. With values estimated from the critical constants, the same points give 735 K and 335 K. So the fits take the measured curves of `vapor_pressures_for`, and warn if a component has none or your data lie below its range. To use your own values, pass them as `vapor_pressure`.

For standard errors, and to fit vapor compositions and heats of mixing with stated uncertainties, use [`fit_measured_nrtl`](qualification.md#fit-your-own-measurements).

A close fit isn't evidence that the model predicts. [Measured qualification](qualification.md) shows how to test a fit on data it hasn't seen.

## How it's checked

[`just oracles`](contributing.md#set-up) compares the activity models with the [`thermo`](https://github.com/CalebBell/thermo) library. Both sides get identical parameters, so a difference points to the implementation and not to the data.
