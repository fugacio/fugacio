---
tags: [reactor, CSTR, PFR, kinetics, chemical equilibrium, Gibbs]
description: Heats of reaction, chemical equilibrium, rate laws, and reactors, all differentiable with respect to conditions and kinetics.
api:
  - fugacio.thermo
  - fugacio.sim
---

# Reactions and reactors

<p class="fg-lede" markdown>Write a reaction as you would on paper. Fugacio works out its heat, its equilibrium, and what comes out of a reactor.</p>

## Heat and equilibrium of a reaction

```python
from fugacio.thermo import Reaction, reaction_properties

components = ("nitrogen", "hydrogen", "ammonia")
synthesis = Reaction.parse("nitrogen + 3 hydrogen = 2 ammonia", components)

cold = reaction_properties(synthesis, 298.15)
cold.delta_h  # -91880 J/mol, so the reaction releases heat
cold.k        # 558035

hot = reaction_properties(synthesis, 700.0)
hot.k         # 8.827e-05
```

The equilibrium constant falls by almost ten orders of magnitude between room temperature and 700 K. Ammonia is favored when it's cold, but the reaction is then far too slow, and that conflict shapes the whole process.

These values come from each component's heat and Gibbs energy of formation, corrected to temperature with its ideal-gas heat capacity. The standard state is an ideal gas at 1 bar.

## Equilibrium composition

`equilibrium` finds the composition at which every reaction is at rest:

```python
import jax
import jax.numpy as jnp
from fugacio.thermo.reaction_equilibrium import equilibrium

feed = jnp.array([1.0, 3.0, 0.0])
result = equilibrium(synthesis, feed, 700.0, 100e5)
result.y       # [0.2008, 0.6024, 0.1968]
result.extent  # [0.3289], so 33% of the nitrogen reacts

# How much does each bar of pressure help?
slope = jax.grad(lambda p: equilibrium(synthesis, feed, 700.0, p).y[2])
slope(100e5) * 1e5  # 0.001321
```

--8<-- "figures/ammonia.html"

Pass a list of reactions to solve several at once. If a solve fails, the fields are NaN, and `result.report` says why.

`equilibrium` treats the gas as ideal. At 100 bar that's a little off, and `basis="phi"` corrects it with fugacity coefficients from a cubic equation of state:

```python
from fugacio.thermo import component_arrays

gas = component_arrays(components)
real = equilibrium(
    synthesis, feed, 700.0, 100e5,
    basis="phi", tc=gas["tc"], pc=gas["pc"], omega=gas["omega"],
)
real.extent  # [0.3409]
```

This function takes arrays instead of component names, so it can't look up interaction parameters. Pass `kij` if you want them.

The reactors in the next section always include this correction for a cubic package, which is their default.

!!! note "Small errors in formation data matter"

    An equilibrium constant depends exponentially on the Gibbs energy of reaction, so an error of 1 kJ/mol at 500 K changes it by about 27%. Published values for the same molecule can differ by that much. If a result disagrees with your reference, compare `reaction_properties(...).k` first.

    Ethanol is an example. Fugacio's Gibbs energy of formation is -167.73 kJ/mol, but some textbooks give about -168.49, which makes the equilibrium constant for hydrating ethylene 36% larger at 298 K. The Active Thermochemical Tables' enthalpy and the CRC Handbook's entropy give -167.64, close to Fugacio's value. For 34 common species, Fugacio's enthalpies are within 1.1 kJ/mol of those tables, and its entropies are within 1.1 J/mol/K.

## Reactors

The reactors in `fugacio.sim` work on streams and close an energy balance that includes the heat of reaction. Give each one either an outlet temperature, `t_out`, or a heat input, `duty`:

```python
from fugacio.sim import Stream, conversion, equilibrium_reactor

feed = Stream.from_fractions(
    components, jnp.array([0.25, 0.75, 0.0]), flow=100.0, t=700.0, p=100e5,
)

isothermal = equilibrium_reactor(feed, synthesis, t_out=700.0)
isothermal.duty / 1e3                           # -909.3 kW must be removed
conversion(feed, isothermal.outlet, "nitrogen")  # 0.341

adiabatic = equilibrium_reactor(feed, synthesis, duty=0.0)
adiabatic.outlet.t                              # 820.2 K
conversion(feed, adiabatic.outlet, "nitrogen")   # 0.133
```

Without cooling, the reaction heats the gas by 120 K, and the conversion drops from 34% to 13%. That's why ammonia converters cool the gas between beds.

| Reactor | What it assumes |
| --- | --- |
| `equilibrium_reactor` | The outlet reaches chemical equilibrium |
| `stoichiometric_reactor` | You specify the `conversion` or the `extent` |
| `cstr` | A well-mixed tank with a given volume and kinetics |
| `pfr` | Plug flow through a given volume, with kinetics |
| `batch_reactor` | A closed batch over time, at a constant volume or pressure |

They use Peng-Robinson unless you pass a [property package](property-packages.md) as `model`, and they all take `t_out` or `duty`, but not both. With neither, the reactor stays at the feed's temperature.

The equilibrium solver doesn't need a good starting point. The feed can lack a reactant or a product, and a reaction can run to completion. An adiabatic reactor can reach 3500 K with the common gases, whose heat capacities stay physical when they're hot. With other components, the limit is 2000 K. A flame that would be hotter raises an error, and its report says `OUT_OF_DOMAIN`.

Several reactions can each have their own conversion in a `stoichiometric_reactor`. Name the reactant that each one refers to, as in `conversion=[0.8, 0.1], key=["methane", "water"]`.

### Add kinetics

A real reactor may not reach equilibrium. `ReferenceRate` gives the rate at a reference temperature and its activation energy. With `detailed_balance=True`, the reverse rate follows from the equilibrium constant, so the reaction always stops in the right place:

```python
from fugacio.sim import ReactionSet, ReferenceRate, cstr, pfr

rate = ReferenceRate(
    k_forward=jnp.asarray(1e-7), ea_forward=jnp.asarray(80_000.0),
    forward_orders=jnp.array([1.0, 3.0, 0.0]),
    k_reverse=jnp.asarray(0.0), ea_reverse=jnp.asarray(0.0),
    reverse_orders=jnp.array([0.0, 0.0, 2.0]),
    reference_temperature=jnp.asarray(700.0), detailed_balance=True,
)
kinetics = ReactionSet.from_reactions(
    synthesis, [rate], phase="vapor", rate_basis="activity"
)

tank = cstr(feed, kinetics, 10.0, t_out=700.0)   # 10 m^3
tube = pfr(feed, kinetics, 10.0, t_out=700.0)
conversion(feed, tank.outlet, "nitrogen")  # 0.215
conversion(feed, tube.outlet, "nitrogen")  # 0.274
```

Both fall short of the 34% limit. The tube does better than the tank at the same volume, because most of its gas sees a higher reactant concentration. Here, `k_forward` is in mol/(m³ s), and `ea_forward` is in J/mol. The values are made up for the example, so use your own for real work.

For a reaction in a liquid, set `phase="liquid"`. Liquid kinetics are usually measured with concentrations, such as a first-order rate constant in 1/h. With `rate_basis="normalized_concentration"`, the rate law receives each concentration divided by 1 mol/m³, so the number carries over once the time is in seconds:

```python
butanes = ("n-butane", "isobutane")
isomerization = Reaction.parse("n-butane = isobutane", butanes)
first_order = ReferenceRate(
    k_forward=jnp.asarray(31.1 / 3600),  # 31.1 per hour at 360 K
    ea_forward=jnp.asarray(65_700.0),
    forward_orders=jnp.array([1.0, 0.0]),
    k_reverse=jnp.asarray(0.0), ea_reverse=jnp.asarray(0.0),
    reverse_orders=jnp.array([0.0, 1.0]),
    reference_temperature=jnp.asarray(360.0), detailed_balance=True,
)
in_liquid = ReactionSet.from_reactions(
    isomerization, [first_order], phase="liquid",
    rate_basis="normalized_concentration",
)
butane = Stream.from_fractions(
    butanes, jnp.array([1.0, 0.0]), flow=45.0, t=330.0, p=25e5,
)
cooled = cstr(butane, in_liquid, 10.0, t_out=340.0)
conversion(butane, cooled.outlet, "n-butane")  # 0.639
cooled.duty / 1e3                              # -145 kW
```

The equilibrium constant itself always comes from fugacities, whichever basis the rate uses. If the contents would boil at the temperature you ask for, the reactor raises an error that says so.

`PowerLaw`, `MassActionReversible`, and `LHHW` are also available, with concentrations in mol/m³. A plain `PowerLaw` has no reverse reaction, so it can push a reaction further than equilibrium allows:

```python
from fugacio.thermo import PowerLaw

irreversible = PowerLaw(
    a=jnp.asarray(5.0e3), ea=jnp.asarray(40_000.0),
    orders=jnp.array([1.0, 1.0, 0.0]),
)
runaway = cstr(feed, synthesis, 10.0, irreversible, t_out=700.0)
conversion(feed, runaway.outlet, "nitrogen")  # 0.9995, far past the 34% limit
```

Nothing warns you, because the solve is correct for the rate law it was given. Use `detailed_balance=True`, or a rate law with a reverse term, whenever equilibrium matters.

An adiabatic tank with an exothermic reaction can have more than one steady state. `cstr` starts the tank up from the feed and follows it until it settles, so you get the state that a real tank would reach. To look for an ignited state, start it hotter with `t_init`:

```python
slow = PowerLaw(
    a=jnp.asarray(1.0e6), ea=jnp.asarray(100_000.0),
    orders=jnp.array([1.0, 0.0, 0.0]),
)
cold = cstr(feed, synthesis, 0.01, slow, duty=0.0)
hot = cstr(feed, synthesis, 0.01, slow, duty=0.0, t_init=1200.0)
cold.outlet.t  # 705.9 K, barely reacting
hot.outlet.t   # 1579 K, ignited
```

### Follow a batch

`batch_reactor` takes a time instead of a volume, and the feed is the charge, in mol. Give it a `volume` for a rigid vessel, whose pressure then changes as the reaction runs:

```python
from fugacio.sim import batch_reactor

batch = batch_reactor(feed, kinetics, 60.0, volume=0.1, t_out=700.0)
batch.contents.p / 1e5  # 58.1 bar after a minute
batch.heat / 1e3        # -71.9 kJ
```

Without a `volume`, the batch stays at the feed's pressure. `batch.time`, `batch.component_profile`, `batch.temperature_profile`, and `batch.pressure_profile` hold the whole path.

The parameters of a rate law are part of the gradient like any other input. You can fit them to data, or ask how much an uncertain activation energy matters.

[Reactive workflows](reactive-workflows.md) covers rate units and the full set of results, such as profiles along a tube.

## React and separate together

When products leave as they form, the reaction keeps going:

- `reactive_flash` finds chemical and phase equilibrium together in one drum.
- `reactive_column` is a [rigorous column](distillation.md) with a reacting volume on each stage. The classic example makes methyl acetate, which leaves overhead while water leaves at the bottom.

Both take a property package as `model`. This drum makes ethyl acetate from ethanol and acetic acid, and most of the ester leaves in the vapor:

```python
from fugacio.sim import package_for, reactive_flash

names = ("acetic acid", "ethanol", "ethyl acetate", "water")
ester = Reaction.parse("acetic acid + ethanol = ethyl acetate + water", names)
acid = Stream.from_fractions(
    names, jnp.array([0.5, 0.5, 0.0, 0.0]), flow=2.0, t=350.0, p=101325.0,
)
drum = reactive_flash(
    acid, ester, 352.0, 101325.0, model=package_for(names, "unifac"),
)
drum.extent   # 0.914 mol/s, of at most 1
drum.beta     # 0.900 of the products are vapor
drum.vapor.z  # [0.0386, 0.0460, 0.5044, 0.4110]
```

## How it's checked

[`just oracles`](contributing.md#set-up) compares the heats, equilibrium constants, and compositions with [Cantera](https://github.com/Cantera/cantera). Cantera is given Fugacio's own formation data, so any difference points to the calculation and not to the data.
