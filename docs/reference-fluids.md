---
tags: [steam, IAPWS, refrigerant, CO2, Helmholtz]
description: Reference equations of state for water, carbon dioxide, refrigerants, and other pure fluids, with steam tables and utility calculations.
api:
  - fugacio.thermo.helmholtz
  - fugacio.thermo
  - fugacio.sim
---

# Reference fluids and steam

<p class="fg-lede" markdown>When a design depends on the properties of steam, carbon dioxide, or a refrigerant, use the reference equation for that fluid. Fugacio includes <!-- generated: reference-fluid-count --> of them, all differentiable.</p>

These are the equations behind NIST REFPROP and CoolProp: IAPWS-95 for water, Span-Wagner for carbon dioxide, and the recommended equation for each of the others. [Components](components.md#reference-fluids) lists every fluid.

## Steam tables

A steam problem rarely starts from temperature and density. The `state_*` functions accept the pairs you're likely to know:

| Known | Function |
| --- | --- |
| Temperature and pressure | `state_tp` |
| Pressure and enthalpy | `state_ph` |
| Pressure and entropy | `state_ps` |
| Pressure and vapor quality | `state_pq` |
| Temperature and vapor quality | `state_tq` |

A turbine is a pressure-entropy problem. Expand superheated steam to atmospheric pressure at constant entropy, and see how wet the exhaust is:

```python
from fugacio.thermo import reference_fluid, state_ps, state_tp

water = reference_fluid("water")
inlet = state_tp(water, 723.15, 40e5)
exhaust = state_ps(water, 1e5, inlet.s)

exhaust.t  # 372.76 K
exhaust.q  # 0.9306, so 7% of the exhaust is water
```

--8<-- "figures/ts-diagram.html"

Properties that aren't defined for a two-phase state, such as the heat capacity, are NaN there.

Two things to watch for:

- **Stay in range.** These functions [don't check the published limits](https://github.com/fugacio/fugacio/issues/44), so compare your state with the [table of ranges](components.md#reference-fluids). A flash through a property package does check them. Above the critical point there's no saturated state, but `saturation_state` still returns one, at a lower pressure than the one you gave.
- **Don't force a phase that isn't there.** `state_tp` picks the stable phase by itself. If you pass `phase="liquid"` or `phase="vapor"` where that phase doesn't exist, you can get [a density that solves nothing](https://github.com/fugacio/fugacio/issues/43).

Units are molar SI, so enthalpy is in J/mol. Divide by `water.molar_mass`, in kg/mol, for J/kg.

## Saturation

`saturation_state` takes either a temperature or a pressure:

```python
from fugacio.thermo import saturation_state

sat = saturation_state(water, t=450.0)
sat.p               # 932204 Pa
sat.h_vaporization  # 36485 J/mol
```

The solver balances the pressure and Gibbs energy of the two phases, and the result is differentiable. You can test that against physics. The Clausius-Clapeyron equation gives the slope of the vapor pressure curve from the heat of vaporization, and `jax.grad` gives it from the solved curve:

```python
import jax
from fugacio.thermo.helmholtz import saturation_pressure

jax.grad(lambda t: saturation_pressure(water, t))(450.0)       # 21774.4 Pa/K

volume_change = 1 / sat.rho_vapor - 1 / sat.rho_liquid
sat.h_vaporization / (450.0 * volume_change)                    # 21774.4 Pa/K
```

## One function, every property

A reference equation is a single function, the reduced Helmholtz energy \(\alpha(\delta, \tau)\) in terms of reduced density and inverse reduced temperature. Pressure, heat capacity, and the speed of sound are all combinations of its derivatives. Many libraries write each derivative by hand. Fugacio stores the published coefficients and lets automatic differentiation do the rest:

```python
from fugacio.thermo.helmholtz import (
    isobaric_heat_capacity, pressure, speed_of_sound,
)

rho = 838.025 / water.molar_mass         # mol/m^3
pressure(water, rho, 500.0)              # 10000386 Pa
speed_of_sound(water, rho, 500.0)        # 1271.28 m/s
isobaric_heat_capacity(water, rho, 500.0)  # 82.91 J/(mol K)
```

Both the pressure and the speed of sound match the check values that IAPWS publishes for its equation.

## Viscosity and thermal conductivity of water

Water also has the full IAPWS equations for viscosity and thermal conductivity, including the sharp rise near the critical point:

```python
from fugacio.thermo import water_thermal_conductivity, water_viscosity

rho = 322.0 / 0.018015268                # the critical density, mol/m^3
water_viscosity(647.35, rho)             # 4.296e-05 Pa*s
water_thermal_conductivity(647.35, rho)  # 1.4438 W/(m K)
```

`reference_surface_tension` covers the surface tension of the reference fluids.

## Steam and cooling water

`fugacio.sim` turns a duty into a utility flow with real water properties:

```python
from fugacio.sim import (
    STEAM_LEVELS, condensate_flash_fraction, cooling_water,
    steam_heating, steam_turbine,
)

steam_heating(2.5e6, pressure=STEAM_LEVELS["mp"]).mass_flow  # 1.250 kg/s
cooling_water(3.2e6).mass_flow  # 51.05 kg/s
steam_turbine(10.0, p_in=40e5, t_in=723.15, p_out=1e5).power / 1e6   # 6.097 MW
condensate_flash_fraction(42e5, 5e5)                                 # 0.219
```

`steam_turbine` assumes an isentropic efficiency of 0.75 unless you pass another. `STEAM_LEVELS` holds typical low, medium, and high header pressures: 5, 11, and 42 bar. The last line says that 22% of a high-pressure condensate turns to steam when you let it down to the low-pressure header.

Use the `"iapws"` [property package](property-packages.md) to put steam through any unit in a flowsheet.

## How it's checked

- The tests compare IAPWS-95 with the values printed in its release, and the transport equations with their own check tables.
- [`just oracles`](contributing.md#set-up) compares six common fluids with [CoolProp](https://github.com/CoolProp/CoolProp) over a grid of states and spot-checks the rest, to about 1 part in 10⁸.

The coefficients come from CoolProp's fluid library through `scripts/gen_helmholtz.py`, which keeps the citation of each original paper. Fugacio doesn't need CoolProp at run time.
