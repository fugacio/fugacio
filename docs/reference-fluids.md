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

- **Stay in range.** Each equation has [published limits](components.md#reference-fluids). Outside them, every field of the state is NaN, and a unit operation that needs the state fails. `saturation_state` returns NaN above the critical point, where there's no saturated state. The melting curve isn't checked, so a cold, dense state can be a liquid that would really be ice.
- **Don't force a phase that isn't there.** `state_tp` picks the stable phase by itself. Pass `phase="liquid"` or `phase="vapor"` to follow one phase past the saturation line, as a metastable state. Where that phase no longer exists at all, the state is NaN.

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

`STEAM_LEVELS` holds typical low, medium, and high header pressures: 5, 11, and 42 bar. The last line says that 22% of a high-pressure condensate turns to steam when you let it down to the low-pressure header.

`steam_turbine` assumes an isentropic `efficiency` of 0.75 unless you pass another. Its result also describes the exhaust, which can be wet:

```python
turbine = steam_turbine(10.0, p_in=40e5, t_in=723.15, p_out=10e3)
turbine.power / 1e6      # 8.500 MW
turbine.t_out            # 318.96 K
turbine.q_out            # 0.957, the vapor fraction, or NaN with one phase
turbine.h_out / 18.0153  # 2481.2 kJ/kg, from J/mol
```

## In a flowsheet

A [property package](property-packages.md) puts a reference fluid through any unit. Use `"iapws"` for water, and `"reference"` for any of the others. This refrigeration cycle evaporates propane at 253 K and condenses it at 20 bar:

```python
import jax.numpy as jnp
from fugacio.sim import Stream, compressor, heater, package_for, valve

propane = package_for(("propane",), "reference")
gas = Stream.from_fractions(
    ("propane",), jnp.ones(1), flow=100.0, t=350.0, p=20e5,
)
liquid = heater(gas, vapor_fraction=0.0, model=propane).outlet
cold = valve(liquid, 2.4452e5, model=propane)
evaporator = heater(cold, vapor_fraction=1.0, model=propane)
work = compressor(evaporator.outlet, 20e5, model=propane).work

liquid.t                # 330.41 K
evaporator.outlet.t     # 253.15 K
evaporator.duty / work  # 1.457, the coefficient of performance
```

## How it's checked

- The tests compare IAPWS-95 with the values printed in its release, and the transport equations with their own check tables.
- [`just oracles`](contributing.md#set-up) compares six common fluids with [CoolProp](https://github.com/CoolProp/CoolProp) over a grid of states and spot-checks the rest, to about 1 part in 10⁸.

The coefficients come from CoolProp's fluid library through `scripts/gen_helmholtz.py`, which keeps the citation of each original paper. Fugacio doesn't need CoolProp at run time.
