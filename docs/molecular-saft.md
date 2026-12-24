---
tags: [PC-SAFT, association, hydrogen bonding, polymer]
description: PC-SAFT for associating fluids, with densities, phase equilibrium, and parameter fitting through exact derivatives.
api:
  - fugacio.thermo.saft
  - fugacio.thermo
---

# PC-SAFT

<p class="fg-lede" markdown>Hydrogen bonds hold water and alcohols together in ways that a cubic equation can't describe. PC-SAFT models them directly, from a light gas to a dense liquid.</p>

PC-SAFT (perturbed-chain statistical associating fluid theory) treats a molecule as a chain of attracting spheres. Some of them carry sites that can bond to other molecules. Fugacio implements the 2001 model of Gross and Sadowski, along with Wertheim's theory for the association.

## Use it as a property package

For most work, ask `package_for` for `"pcsaft"` and pass the result to any unit:

```python
import jax.numpy as jnp
from fugacio.sim import package_for

pkg = package_for(("methanol", "n-hexane"), "pcsaft")
x = jnp.array([0.4, 0.6])

bubble = pkg.bubble_pressure(320.0, x)
bubble.value                                             # 77692 Pa
bubble.composition                                       # [0.4376, 0.5624]
pkg.enthalpy(320.0, bubble.value, x, phase="liquid")     # -29875 J/mol
```

This pair has no fitted interaction parameter, so the result is a prediction from the two pure components. The package has the same methods as every other [property package](property-packages.md), and its results are differentiable with respect to the state and the molecular parameters.

## Parameters

Each component needs three parameters, and an associating component needs two more:

| Parameter | Symbol | Meaning |
| --- | --- | --- |
| `m` | \(m\) | Number of segments in the chain |
| `sigma` | \(\sigma\) | Segment diameter |
| `epsilon` | \(\epsilon/k\) | Depth of the attraction between segments |
| `epsilon_ab` | \(\epsilon^{AB}/k\) | Strength of the bond between sites |
| `kappa_ab` | \(\kappa^{AB}\) | Volume in which sites can bond |

An associating component also has a site scheme: `2B`, `3B`, or `4C`. In your own arrays, give the number of sites of each type as `n_sites_a` and `n_sites_b`: 1 and 1 for `2B`, 2 and 1 for `3B`, or 2 and 2 for `4C`. Only unlike sites bond, so the self-bonding `1A` scheme isn't supported, and a component with one type of site doesn't associate.

`saft_parameters_for` collects the published values and any binary corrections in the database. `saft_parameters` builds a set from your own arrays; pass `sigma_in_angstrom=True` if your diameters are in angstroms, as most papers give them.

```python
from fugacio.thermo import saft_parameters_for

water = saft_parameters_for(["water"])
water.associating  # True
```

## Density and derived properties

PC-SAFT is one function, the residual Helmholtz energy in terms of density, temperature, and composition. Every other property is a derivative of it, taken by automatic differentiation. A call at a given pressure first solves for the density:

```python
from fugacio.thermo.saft import molar_density, psat_saft, residual_properties

pure = jnp.ones(1)
molar_density(water, 298.15, 1e5, pure, phase="liquid")  # 51179 mol/m^3

departure = residual_properties(water, 298.15, 1e5, pure, phase="liquid")
departure.enthalpy  # -42788 J/mol
departure.cp        # 21.79 J/(mol K)

psat_saft(water, 373.15, 1.0e5)  # 100890 Pa, starting from a guess of 1 bar
```

That density is 922 kg/m³, about 8% below the real value. Water is hard for a model this simple, even though its vapor pressure comes out well. Use [`"iapws"`](reference-fluids.md) for pure water.

The `phase` argument picks the density root. With `"stable"`, you get the root with the lower Gibbs energy. If the phase you ask for doesn't exist at that state, the solver returns the one that does.

## Fit parameters

Because the derivatives are exact, fitting is ordinary least squares, straight through the saturation solver. This example fits *n*-pentane to four points from its reference equation of state:

```python
from fugacio.thermo import reference_fluid, saturation_state
from fugacio.thermo.saft import fit_saft_pure

pentane = reference_fluid("n-pentane")
temperatures = jnp.array([280.0, 300.0, 320.0, 340.0])
states = [saturation_state(pentane, t=t) for t in temperatures]

start = saft_parameters_for(["n-pentane"])
fitted, cost = fit_saft_pure(
    start,
    temperatures,
    jnp.array([s.p for s in states]),
    jnp.array([s.rho_liquid for s in states]),
)
fitted.m        # [2.698], from 2.690
fitted.epsilon  # [231.12] K, from 231.20 K
```

The small shift, mostly in the segment diameter, cuts the liquid density error from about 1.5% to under 0.2%. The vapor pressures stay within 0.04%.

Give the fit enough data. Vapor pressures over a narrow range fit almost any combination of \(m\) and \(\epsilon\), so include liquid densities, and check that the result is physically reasonable.

For a mixture, `fit_saft_kij` fits the binary correction \(k_{ij}\) to bubble pressures at one temperature.

## How it's checked

- **Thermodynamic identities:** the pressure must equal the density derivative of the energy, and the fugacities must add up to the Gibbs energy. The tests check these and compare each gradient with finite differences.
- **An independent implementation:** [`just clapeyron-oracles`](contributing.md#set-up) compares pressures with [Clapeyron.jl](https://github.com/ClapeyronThermo/Clapeyron.jl) for hydrocarbons, which don't associate, using identical parameters.
