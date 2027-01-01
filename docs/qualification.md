---
tags: [validation, experimental data, accuracy]
description: How Fugacio tests its thermodynamics against published measurements, and how to test your own fit on data it hasn't seen.
api:
  - fugacio.thermo.measured_regression
  - fugacio.thermo.experimental
  - fugacio.thermo.acceptance
  - fugacio.sim
---

# Measured qualification

<p class="fg-lede" markdown>A converged solve can still describe a mixture that doesn't exist. Qualification asks the harder question: does the model agree with measurements it never saw?</p>

Fugacio keeps three claims apart, because each needs different evidence:

| Claim | Evidence |
| --- | --- |
| The equations are solved | A small residual, checked independently |
| The state is physically possible | Balances, equal fugacities, and phase stability |
| The model matches reality | Published measurements that weren't used in the fit |

## Test a fit on unseen data

The package includes measurements of ethanol and water from several publications. This example fits NRTL to a 2011 paper and predicts the results of a 2012 paper:

```python
from fugacio.thermo import fit_measured_nrtl, load_corpus, validate_fit
from fugacio.thermo.experimental import grouped_split

pair = {"ethanol", "water"}
data = tuple(o for o in load_corpus() if set(o.components) == pair)
train, test = grouped_split(
    data, by="source", holdout=("10.1016/j.fluid.2012.12.014",)
)
len(train), len(test)  # (45, 72)

fit = fit_measured_nrtl(train)
validation = validate_fit(fit, test)
validation["accepted"]                            # False
validation["metrics"]["pressure_relative_rmse"]  # 0.0510; the limit is 0.05
validation["metrics"]["vapor_fraction_rmse"]     # 0.0393; the limit is 0.05
```

--8<-- "figures/holdout.html"

This is a demanding test. The fit saw pressures of 13 to 33 kPa and temperatures up to 335 K. Every held-out point lies above both, up to 988 kPa and 424 K. The fit describes its own data to within 1% and still misses the pressure limit here, by a small margin.

Don't read much into how small the margin is. Data over 28 K barely determine how the activity coefficients change with temperature: leave out a third of the temperatures, and the refit has an error of 3.5% on the same paper. Fugacio's curated NRTL parameters for this pair pass with 1.9%, so use those outside the fitted range.

`grouped_split` can also hold out temperatures or individual data sets, and it always keeps points from one measurement together. Holding out a whole publication is the strongest choice, because it also tests for errors specific to one laboratory.

### Test the range you'll use

A process between 307 K and 335 K doesn't need that extrapolation. Hold out temperatures inside the range instead. This function leaves out the middle third of the 2011 temperatures and refits:

```python
from fugacio.thermo.qualification import qualify_ethanol_water_interpolation

inner_fit, inner = qualify_ethanol_water_interpolation()
inner["accepted"]                           # True
inner["metrics"]["pressure_relative_rmse"]  # 0.0088
inner["temperature_range_k"]                # [313.71, 320.52] K
```

That qualifies the fit for interpolation from 307 K to 335 K and for nothing else. The `measured-heater` [example case](process-cases.md#example-cases) uses this fit and carries this test.

### What the fit does

`fit_measured_nrtl` fits four coefficients, \(\tau_{ij} = a_{ij} + b_{ij}/T\), and keeps \(\alpha\) fixed. It can use vapor-liquid and excess-enthalpy data together.

Each residual is divided by the source's standard uncertainty if it gives one, and otherwise by a stated default: 2% in pressure, 0.02 in vapor composition, or 100 J/mol in excess enthalpy. None of the bundled sources gives one, so they all use the defaults. The measured temperature and liquid composition are treated as exact.

The diagnostics report whether the optimizer finished, how well the data determine the parameters, and the standard errors. A fit fails if the data can't determine all four coefficients, which is always the case for vapor-liquid data at a single temperature unless you [leave out the constant term](#fit-your-own-measurements). The standard errors describe the fit, not the error of the model.

## Fit your own measurements

`tabulated_observations` turns a table into the same kind of data. It takes one column per quantity, or a single number for all rows:

```python
from fugacio.thermo import tabulated_observations

x1 = [0.05, 0.1, 0.2, 0.35, 0.5, 0.65, 0.8, 0.9]
p_kpa = [68.6, 86.7, 108.5, 119.3, 121.4, 120.3, 120.6, 117.1]
table = tabulated_observations(
    ("ethanol", "water"), 350.0, x1,
    pressure=[1e3 * p for p in p_kpa],
    pressure_uncertainty=300.0,
    source="my still, March",
)

own = fit_measured_nrtl(table, constant_term=False)
own.diagnostics.converged    # True
own.coefficients()["b12"]    # (669.5, 5.2) K, the value and its standard error
own.coefficients()["b21"]    # (310.2, 3.3) K
```

Data at one temperature can't tell \(a_{ij}\) from \(b_{ij}\), so `constant_term=False` leaves \(a_{ij}\) out. With several temperatures, or heats of mixing, drop that argument to fit all four coefficients.

Add `y` for vapor mole fractions. For heats of mixing, make a second table with `excess_enthalpy` instead of `pressure`, and fit the sum of the two. Everything else on this page works with your own data too, including `grouped_split` by temperature or source and `validate_fit`.

## Use the fit in a process

Save the fit and load it later. `package_for` builds a package that remembers where its parameters came from:

```python
from fugacio.sim import package_for
from fugacio.thermo import MeasuredFit

fit.save("ethanol-water-fit.json")
fit = MeasuredFit.load("ethanol-water-fit.json")

pkg = package_for(fit.components, "nrtl", measured_fit=fit)
pkg.evidence.temperature_range  # (307.44, 335.16) K
pkg.evidence.pressure_range     # (13150, 32860) Pa
```

The evidence also names the source, the assumptions behind the regression, and the kind of each parameter: curated, predicted, fitted to measurements, supplied by you, or assumed to be zero. If you replace the parameters in a package, update its evidence too, because Fugacio can't tell that they've changed.

## Check a state physically

`flash_pt_checked` solves a flash and then audits the answer. It checks the balances, the fugacities, the stability of each phase, and whether the state lies within the parameters' evidence:

```python
import jax.numpy as jnp
from fugacio.thermo.acceptance import flash_pt_checked, require_accepted

z = jnp.array([0.5, 0.5])

result = flash_pt_checked(pkg, 330.0, 20_000.0, z)
require_accepted(result.report)  # raises PhysicalAcceptanceError on failure

outside = flash_pt_checked(pkg, 350.0, 101_325.0, z)
outside.report.failures()
# ["outside the parameters' evidence (extrapolation)"]
```

A rejected result keeps its values, so you can look at them, but its derivatives are NaN. To allow extrapolation, pass `AcceptancePolicy(allow_extrapolation=True)`. The report still records it.

!!! note "Stability isn't proof"

    The stability search starts from a finite number of trial phases. If it finds a better phase, the state is certainly unstable. If it finds none, that's good evidence, but it isn't a proof.

The same checks exist for whole processes, in `fugacio.sim.acceptance`:

| To check | Use |
| --- | --- |
| A unit's outlets | `flash_drum_checked`, `heater_checked`, `valve_checked` |
| One stream | `audit_stream` |
| Material and energy around a boundary | `audit_balance` |
| A whole flowsheet | `audit_flowsheet`, or `Flowsheet(model=pkg)` for its streams |

`audit_flowsheet` needs a `BalanceBoundary` for each region it checks, because streams alone don't tell it how much heat and work crossed the boundary. If you name the units inside a boundary, it takes their heat and work from the solved result.

## The measured data

The corpus holds 447 conditions for 20 binary systems, from seven files in the [NIST ThermoML Archive](https://www.nist.gov/mml/acmd/trc/thermoml/thermoml-archive):

| Kind of measurement | Conditions |
| --- | --- |
| Vapor-liquid equilibrium | 283 |
| Excess enthalpy | 104 |
| Cloud point | 60 |

The original files ship with the package, along with their DOIs, citations, and checksums, so nothing is downloaded at run time. The parser is strict. It identifies components by their registered identifiers, not by name, and it raises an error for any unit or quantity it doesn't recognize. The manifest lists every table and row that was left out, with the reason.

Uncertainties are kept as the source reported them. If a paper doesn't say how to convert its uncertainty to a standard one, the value stays unknown.

These records remain under the archive's own terms, not Fugacio's license. They're separate from the [parameter bank](physical-properties.md#the-thermoml-parameter-bank), whose samples are synthetic.

## Ten systems outside the package's data

The corpus above helped to shape the package, so it isn't a fresh test. This comparison is. The ten systems, and a method for each one, were picked before looking at any result. (Two of the first choices had no suitable table in the archive, so n-heptane with toluene and n-hexane with ethanol took their places.) It uses every table of those systems that a search of the archive returned, apart from three papers with evident mistakes. For the eight pairs of vapor and liquid, it calculates the bubble pressure at the measured temperature and liquid composition:

| Pair | Method | Points | Papers | Temperature, K | Median error | RMS error | RMS error in y |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Acetone, methanol | NRTL | 179 | 8 | 323-338 | 0.4% | 0.9% | 0.004 |
| Methanol, water | NRTL | 215 | 12 | 296-397 | 1.2% | 3.3% | 0.017 |
| 2-propanol, water | UNIQUAC | 297 | 17 | 352-584 | 1.3% | 4.7% | 0.021 |
| Ethyl acetate, ethanol | NRTL | 155 | 8 | 323-353 | 0.4% | 1.5% | 0.008 |
| Ethanol, benzene | NRTL | 21 | 1 | 341-353 | 1.6% | 1.8% | 0.006 |
| n-hexane, ethanol | NRTL | 19 | 1 | 332-351 | 6.9% | 9.0% | 0.091 |
| n-heptane, toluene | Peng-Robinson | 40 | 2 | 313-363 | 0.6% | 1.1% | 0.010 |
| Methane, CO2 | Peng-Robinson | 8 | 1 | 233-263 | 0.5% | 0.5% | |

What the table doesn't show:

- **The comparison changed a default.** Peng-Robinson used to take every `kij` as zero, which gives an RMS error of 14.6% for methane and CO2 instead of 0.5%. For methanol and water, it's 60% instead of 5.6%. Peng-Robinson and SRK now use the database's parameters.
- **The paper on n-hexane and ethanol is doubtful.** All four activity models miss it in the same way, and its vapor is implausibly rich in the dilute component. One paper can't settle it.
- **Sixteen points for 2-propanol and water have no result**, because they're above a component's critical temperature.
- **Three papers are left out.** One gives a pressure above that of both pure components by a factor of about two, one gives pressures slightly above both, and one labels methane and CO2 the wrong way round.

1-butanol and water split into two liquids. These are the average mole fractions of butanol in 76 measurements from 24 papers, between 288 and 366 K:

| Method | Water-rich liquid (measured: 0.0185) | Butanol-rich liquid (measured: 0.466) |
| --- | --- | --- |
| NRTL | 0.0081 | 0.405 |
| UNIQUAC | 0.0122 | 0.598 |
| UNIFAC | 0.0225 | 0.474 |
| Modified UNIFAC (Dortmund) | 0.0287 | 0.622 |

None of them is accurate for both liquids, so treat a decanter's solubilities as rough. If the losses matter, fit parameters to measured solubilities.

The reference equation for R134a has a median error of 0.2% and an RMS error of 0.5% for 276 vapor pressures, and a median error below 0.1% and an RMS error of 0.5% for 249 liquid and gas densities. The other 29 densities are at 80 MPa, above the equation's published limit of 70 MPa, so it gives no result.

To repeat the comparison, which downloads the papers' files and prints these tables, run:

```bash
uv run python scripts/compare_archive.py
```

## The NRTL pairs that ChemSep lacks

ChemSep has no NRTL parameters for many common pairs, such as 2-propanol/water. Fugacio fits them to the archive's boiling points wherever there are enough. The rules were set before any fit was made. A pair needs 30 points from three independent papers. Then each paper is predicted by a fit without it, and the median errors over the papers have to stay below 5% in pressure and 0.03 in the vapor's mole fraction. The fitted liquid may split only where a split was measured.

Of 5,047 pairs of common liquids without parameters, 40 have enough measurements, and 21 of those pass. They use 2,263 points from 89 papers, and the last two columns are the errors for papers that were held out:

| Pair | Points | Papers | Temperature, K | Error in pressure | Error in y |
| --- | --- | --- | --- | --- | --- |
| 1-butanol, n-butyl acetate | 63 | 3 | 390-413 | 1.6% | 0.007 |
| 1-pentanol, isooctane | 59 | 3 | 313-370 | 3.6% | 0.008 |
| 1-propanol, acetonitrile | 58 | 3 | 353-366 | 1.7% | 0.017 |
| 2-butanol, dimethyl carbonate | 111 | 3 | 336-371 | 2.4% | 0.008 |
| 2-butanol, n-hexane | 180 | 3 | 303-343 | 2.0% | 0.013 |
| 2-propanol, dimethyl carbonate | 116 | 3 | 328-362 | 2.3% | 0.005 |
| 2-propanol, isooctane | 119 | 4 | 330-361 | 3.6% | 0.022 |
| 2-propanol, methanol | 111 | 3 | 322-355 | 4.3% | 0.022 |
| 2-propanol, water | 229 | 15 | 352-416 | 3.6% | 0.021 |
| Acetic acid, water | 110 | 7 | 333-443 | 1.7% | 0.025 |
| Benzene, cyclohexane | 128 | 3 | 323-403 | 2.4% | 0.012 |
| Benzene, diisopropyl ether | 35 | 5 | 313-313 | 0.1% | |
| Cyclohexane, cyclohexanone | 36 | 3 | 355-484 | 3.3% | 0.025 |
| Cyclohexane, n-heptane | 42 | 5 | 298-370 | 0.9% | 0.010 |
| Cyclohexane, tetrahydrofuran | 44 | 3 | 303-351 | 1.4% | 0.008 |
| Cyclohexane, toluene | 36 | 4 | 303-382 | 2.2% | 0.011 |
| Dimethyl carbonate, ethanol | 143 | 4 | 325-362 | 3.6% | 0.019 |
| Dimethyl carbonate, methanol | 342 | 13 | 311-411 | 1.9% | 0.010 |
| Ethylene glycol, water | 137 | 4 | 333-463 | 2.9% | 0.005 |
| Monoethanolamine, water | 124 | 3 | 313-373 | 2.3% | 0.001 |
| N-heptane, toluene | 40 | 3 | 313-423 | 2.7% | 0.011 |

The pairs that failed have no NRTL parameters, so `package_for` raises an error for them, and UNIFAC is the alternative. Among them are 1-propanol/water and acetonitrile/water, whose vapor is off by 0.035, and glycerol/water, whose pressure is off by 13.5%. Six pairs, such as triethylene glycol/water, failed because Fugacio only has an estimated vapor pressure for one component.

A pair is only as good as its measurements. Most of these were made near 1 atm, and none of the fits saw a pressure above 5 bar. The fit for acetic acid and water makes up for the dimers in the vapor, so it holds for compositions, but [not for heat duties](property-packages.md#check-a-packages-consistency). The evidence of a package lists the papers.

`scripts/fit_new_pairs.py` repeats the search and all fits. It also says why each rejected pair failed, and it leaves out one paper, whose mole fractions are swapped in the archive.

## The interaction parameters of the cubic equations

The database has a \(k_{ij}\) for 161 pairs, from ChemSep. The archive has bubble points for 60 of them. This is the median error in the bubble pressure, and then the median over those pairs:

| Method | \(k_{ij}\) of zero | The database's \(k_{ij}\) | Pairs improved | Pairs worsened |
| --- | --- | --- | --- | --- |
| Peng-Robinson | 10.8% | 2.9% | 41 | 7 |
| SRK | 9.3% | 3.5% | 40 | 8 |

A pair counts as improved or worsened if its error changed by more than one percentage point. The parameters were fitted with Peng-Robinson. If each equation could choose its own, they'd nearly agree: the best values differ by at most 0.02 for 59 of the 60 pairs. That's why SRK uses them too.

Twelve pairs include an alcohol heavy enough for Peng-Robinson's 1978 alpha function, and the archive covers five of them. The parameters were probably fitted with the 1976 form, but the best values for methanol with water and with CO2 are within 0.01 of the database's. Those for 1-pentanol and 2-propanol with n-hexane and for ethanol with propane would be higher by 0.04 to 0.1, each on the evidence of only one or two papers.

Water with CO2 is the one large failure. The database's value suits the gas, and it makes the pressure over the water-rich liquid about 30 times too high. [Henry's law](#gases-dissolved-in-water) suits the liquid. For CO2 with methyl acetate and for ethylene with n-heptane, the errors grow from about 2% to 11% and 7%. The other pairs that got worse are light hydrocarbons, where zero was already good and the change is under 5 points.

To repeat this, run the following command. The first run downloads about 700 files:

```bash
uv run python scripts/compare_kij.py
```

## Gases dissolved in water

The archive also has the solubilities of three of the gases that the [`"henry"` method](property-packages.md#gases-dissolved-in-water) covers. For each point, this compares the calculated mole fraction of the gas in the water with the measured one, at the same temperature and pressure:

| Gas | Pressure, bar | Points | Papers | `"henry"` | PC-SAFT | Peng-Robinson |
| --- | --- | --- | --- | --- | --- | --- |
| Nitrogen | 0-10 | 5 | 1 | 2.3% | 60% | 99% |
| | 10-50 | 33 | 2 | 1.4% | 56% | 99% |
| | 50-100 | 15 | 2 | 2.2% | 57% | 99% |
| CO2 | 0-10 | 156 | 13 | 4.4% | 33% | 97% |
| | 10-50 | 107 | 9 | 5.0% | 21% | 95% |
| | 50-100 | 40 | 6 | 6.3% | 18% | 86% |
| | Over 100 | 31 | 6 | 8.1% | 22% | 82% |
| Methane | 0-10 | 19 | 2 | 39% | 28% | 95% |
| | 10-50 | 5 | 2 | 5.3% | 26% | 92% |
| | 50-100 | 26 | 4 | 3.8% | 21% | 96% |
| | Over 100 | 20 | 5 | 6.2% | 32% | 90% |

These are median errors. Nothing was fitted to these points, but the constants themselves come from older measurements of the same kind. Three things to know:

- **Henry's law with an ideal vapor is good only at low pressure.** Its median error for CO2 is 2.7% below 10 bar, 17% from 10 to 50 bar, and 134% above 100 bar. That's why the method uses Peng-Robinson for the vapor.
- **One paper on methane is doubtful.** It has 18 of the 19 points below 10 bar. At 303 K, its solubility rises 14-fold while the pressure rises 6-fold, but it should be proportional at low pressure. The other six papers on methane have median errors of 3% to 7%.
- **One paper is left out**, because its water holds salt and lies beside a solid hydrate.

To repeat the comparison, run:

```bash
uv run python scripts/compare_henry.py
```

## Reproduce the whole study

One command verifies the data, fits the model, tests the held-out paper, and runs a small process on the result:

```bash
uv run python scripts/qualify.py --output artifacts/qualification
```

It writes the fit, a JSON report, and a coverage table. CI runs it on every pull request, keeps the files, and fails if a case that once qualified no longer does. The rejected fit is part of the record: CI also fails if its outcome changes.

These results cover the vapor-liquid data for one pair. They say nothing about its excess enthalpy, and they don't carry over to other mixtures.

## Compare with an independent implementation

Agreement with data can't tell a wrong equation from a wrong parameter. For that, [`just clapeyron-oracles`](contributing.md#set-up) compares PC-SAFT pressures with [Clapeyron.jl](https://github.com/ClapeyronThermo/Clapeyron.jl), using the same parameters on both sides. The 12 cases cover pure fluids and a mixture without association, and they must agree to 2 parts in 100,000. CI runs this too.
