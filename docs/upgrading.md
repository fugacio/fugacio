---
search:
  boost: 0.5
description: Breaking changes in recent Fugacio releases, and what to use instead.
---

# Upgrading

<p class="fg-lede" markdown>Fugacio is still before version 1.0, so a minor release can break your code. This page maps the interfaces removed or renamed since version 0.8 to their replacements, newest release first.</p>

The [changelog](changelog.md) lists every release. If you skipped a version, work through its section too.

## Upgrade to 0.11

Fugacio 0.11 corrects the numbers: property data, saturation points, equipment costs, and the controllers. Expect results to change, and compare them with a run on the old version if they matter.

### Unit operations and flowsheets

| Before | After |
| --- | --- |
| `batch_reactor(feed, reactions, rate_laws, volume, time)` | `batch_reactor(feed, reactions, time, rate_laws, volume=volume)` |
| `batch_reactor(..., adiabatic=True)` | `batch_reactor(..., duty=0.0)` |
| `pfr(..., tol=, max_iter=)` | Remove the arguments; they had no effect |
| `eo.StoichiometricReactor(nu=nu, key=(0,), conversion=x)`, adiabatic by default | `eo.StoichiometricReactor(reactions=reactions, conversion=x, key="name")`, at the feed's temperature by default. Pass `duty=0.0` for an adiabatic one |
| Default outlet pressures, flash conditions, split fractions, and stage counts in `fugacio.sim.eo` blocks | Give them; they're required |
| `eo.Scales(enthalpy_flow=, enthalpy_molar=, entropy_molar=)` | Remove the arguments |
| `Flowsheet.solve_with_info(...)` passing any keyword on to the solver | Only `method`, `tol`, and `max_iter`; a misspelled option raises `TypeError` |
| `KeyError` for a parameter missing from an `EOFlowsheet` solve | `ValueError`, naming the parameter |
| `ConvergenceError` from `Stream.from_fractions` for bad fractions | `ValueError`, which also covers a negative flow, temperature, or pressure |
| `heat_exchanger` returning a capped duty that misses its specification | It raises `ConvergenceError`; pass `check=False` for the capped duty |
| `purity(product, i, x)`, `component_flow(product, i, flow)` | `purity(i, product, x)`, `component_flow(i, product, flow)`, in the same order as `recovery`. The component `i` can also be a name |
| `SideDraw(stage, phase, fraction)` | `SideDraw(stage, phase, ratio=fraction)`, or `rate=` for a draw in mol/s |
| `absorber(gas, liquid, n_stages)`, `stripper(liquid, gas, n_stages)` | Name the arguments, as in `absorber(gas=gas, liquid=liquid, n_stages=6)`. The two functions took them in different orders |
| `sweeps=` and `homotopy=` on `rigorous_column` | Remove them; the solver now does what they were for by itself |
| `conversion(feed, outlet, component_index=0)` | `conversion(feed, outlet, component)`, with a name or an index |
| `decanter(feed, pkg, t=t)`, `three_phase_flash(feed, t, p, pkg)`, `reactive_flash(feed, reactions, t, p, pkg)` | Pass the package as `model=pkg`; without it, they use Peng-Robinson |
| `solve_with_info` on a flowsheet raising `ConvergenceError` for a failed unit | It returns the report with that unit's name; `solve` still raises |
| `steam_turbine(..., isentropic_efficiency=)` | `steam_turbine(..., efficiency=)`, as on the other machines, and the same in the copilot's tool |
| `t_init=` on heaters, valves, mixers, exchangers, and other energy-balanced units | Remove it; the solver never needed it. `cstr` keeps its own, which picks a steady state |
| `minimize(..., inner_iter=)`, and the same for `argmin` | Remove the argument |
| `minimize(..., method="gradient-descent")` | `method="bfgs"`, the default, or `method="newton"` |
| `argmin_with_info(...)` | `minimize(...)`, whose `x` you can now differentiate |
| `fugacio.sim.bubble_pressure(...)` for two components with Antoine coefficients | `package_for(components, method).bubble_pressure(t, x)` |
| `fugacio.sim.antoine_psat` | `fugacio.thermo.antoine_psat` |
| `azeotrope_pressure(..., tol=, max_iter=)`, and the same for `azeotrope_temperature` | Remove the arguments |
| Diagrams and `residue_curve` with any object that has bubble-point methods | Pass a property package |
| `result.solver_info()["dense_fallback"]`, `LinearReport.used_dense_fallback` | Remove them; the column's linear solver no longer needs a fallback |
| `fugacio.sim.mpc.qp` | `fugacio.sim.qp`; `fugacio.sim.mpc` still exports `solve_qp` |
| `solve_design` returning its best attempt when it can't meet the targets | It raises `ConvergenceError`, or gives NaN in compiled code; pass `check=False` for the best attempt |
| `solve_design(..., tol=)` and `meet_spec(..., tol=)` as an absolute miss, or as the width of a bracket | `tol` is relative to each target, or absolute for a target of zero |
| `decanter_with_info(..., check=)` and `three_phase_flash_with_info(..., check=)` | Remove the argument; these and `flash_drum_with_info` never raise for a failed solve, so look at the `report` |
| `column_diameter(..., molar_mass=0.06)`, in kg/mol and 0.05 by default | `molar_mass=60.0`, in g/mol and required |
| Building a `SpecResult`, `FlowsheetOptResult`, `EOOptResult`, or `ODEResult` yourself, or unpacking one | They hold a `report` instead of flags and step counts. You can still read `converged`, and `n_iter` or `n_steps` |
| `controller(simulate, manipulated=, controlled=, set_point=, lo=, hi=)` | `DesignSpec(manipulated=, measure=, target=, lo=, hi=)` |
| `pressure=` in `steam_heating`, `cooling_water`, `steam_enthalpy`, and `saturated_steam_temperature`; `temperature=` in `steam_enthalpy` | `p=` and `t=`, as in the unit operations |
| `from fugacio.sim import Flash`, and the other equation-oriented blocks, with `Block`, `Context`, and `Scales` | `from fugacio.sim.eo import Flash`. `EOFlowsheet` is still in both |
| `cylinder_volume`, `vapor_molar_volume_ideal`, `CEPCI_REF`, and `TEAR_METHODS` from `fugacio.sim` | Import them from `fugacio.sim.economics`, and `TEAR_METHODS` from `fugacio.sim.flowsheet` |
| `method="broyden"` for a recycle, and `recycle_method="broyden"` for a saved case | `"anderson"`, the new default |
| `--overrides` on `fugacio study` commands | Put the overrides in the study file; the option always failed |

Some results change too:

- `batch_reactor` uses a property package, Peng-Robinson by default, instead of the ideal gas. Its result has a report, and it raises if the integration isn't accurate enough. Without a `volume`, it holds the pressure.
- `cstr` returns the steady state that a tank reaches when it starts up from the feed. Pass `t_init` to start from another temperature.
- The points of a `pfr` profile are no longer evenly spaced. Use `result.coordinate`.
- `rigorous_column` converges from a cold start for far more columns, such as those with two sharp purities, light gases, or a strongly nonideal liquid. If you tuned a `guess` or `max_iter` to get there, you can probably remove it. `max_iter` now caps the total number of linear solves.
- `stoichiometric_reactor` takes several reactions, with extents or conversions. A reaction that doesn't conserve its elements raises `ValueError`.
- `splitter` and `component_separator` raise `ConvergenceError` for an invalid feed, as the other units do.
- The efficiency of an `eo.Turbine` is 0.85 by default, as in `turbine`. It was 0.75.
- `gilliland_stages` uses Molokanov's correlation, so stage counts shift by a few percent. Below the minimum reflux ratio it returns NaN, and at the minimum, infinity.
- `rigorous_column` raises `ValueError` if the pressure falls from one stage to the next below, or if you give `p` together with `p_top` or `p_bottom`, which it used to ignore. A saved case whose column pressure falls doesn't pass its operating limits.
- Two side draws of the same phase from one stage each have their own flow. Both used to have the flow of the two together, so the column made mass.
- `rigorous_column` fails if `reflux_temperature` is above the bubble point of the distillate, and refuses a vapor draw from a total condenser. It warns if the liquid on a stage would split into two liquids.
- An `eo.Column` takes `p_top`, `p_bottom`, and `reflux_temperature` itself, not in its `options`, so they have derivatives. It refuses side draws, which it used to lose.
- `fugacio example` doesn't replace a file that has a different case.
- `EOFlowsheet` raises `TypeError` for a block whose specification is a function. Pass a number, or the name of a parameter.
- `shortcut_column` raises `ValueError` if the light key isn't the more volatile one, or if the products don't add up to the feed.
- Binary diagrams run from 0 to 1 by default. Azeotrope searches find heterogeneous azeotropes too, and mark them with `heterogeneous`.
- `heater` takes any `vapor_fraction` for a mixture, not only 0 and 1.
- `compressor` and `turbine` raise `ValueError` for a liquid whose model gives it the same energy at any pressure, such as NRTL. They used to return zero work. Use `pump`, or a cubic equation of state.
- `heat_exchanger` with `ua`, `area`, or `min_approach` now works when the curves pinch inside the exchanger. It used to fail or return half of the largest possible duty. It also works when the hot stream enters above a critical temperature of a cold stream that uses an activity model.
- `minimize`, `argmin`, and `least_squares` use new methods that scale the problem themselves. Remove any scaling that you added to help them. Their `tol` is now relative.
- `argmin` raises when an optimization fails under `jax.grad` too, instead of returning NaN derivatives. Compiled code still gets NaN.
- A failed solve in compiled code has NaN derivatives everywhere. Some, such as those of a flowsheet or a column, used to be zero.
- One failed member of a batch no longer turns the gradients of the others into NaN under `jax.vmap`, as long as you mask its result, for example with `jnp.where`.
- `mix` carries the derivative of a stream that starts to flow, enthalpy included. An empty inlet used to count for its flow but not its heat.
- `LHHW` rates respond to an adsorption constant of zero, and a `DynamicFlash` responds to opening a closed draw. Both derivatives used to be zero.
- An implicit time step that fails gives NaN derivatives, and the integrators promote a single-precision state to double precision.
- Where two cases meet, such as a valve that's exactly shut, a component that's absent, or two equal temperatures, a derivative is that of one side. It used to be the average of both in many places, which is right for neither.
- `nonlinear_mpc` computes exact curvature by default. Pass `method="bfgs"` if you can't differentiate the model twice.
- A recycle that's torn behind a compressor starts by itself. The first pass began with an empty stream at the feed's pressure there, and failed with an error about raising the pressure.
- `heat_exchanger` divides the exchanger into 4 `zones` by default, not 1, and again at each bubble and dew point. A boiling or condensing stream gets a larger `ua`, and a `min_approach` that holds at the pinch too. With a single zone, the two curves could cross unnoticed. Pass `zones=1` for the old numbers; you get a warning if the curves cross. The result has a new field, `duty_fraction`, with the size of each section.
- `flash_drum` and `adiabatic_flash` give NaN in compiled code if they'd raise the pressure. Only a direct call used to refuse that.
- `rigorous_column` raises `ValueError` for a feed below the pressure of its stage. It used to accept one, as if a pump came for free.
- `decanter` warns if a product would boil away whole. It used to warn only near the boiling point.
- A temperature or a pressure that looks like another unit gets an `UnlikelyStateWarning`, and a temperature above 10,000 K is an error.
- The interest rate of `capital_recovery_factor`, `annualized_capital`, and `total_annual_cost` can't be above 1. Give 0.1 for 10%.
- The optimization study of a saved case says what stopped it, and a comparison says whether the property package, the solver, or the acceptance policy differs.
- A second feed with the same name raises `ValueError` in `EOFlowsheet` and `DynamicFlowsheet` too. The second one used to replace the first.
- Recycles use Anderson acceleration by default. Hard loops take a fraction of the passes that Broyden's method needed, and some converge that used to stall.
- A `guess` for a flowsheet can come from other operating pressures. A unit that would have to raise the pressure of the old stream used to refuse the new plant.
- The optimization study of a saved case follows the pressure limits of its units as constraints. It used to run into them, stop short of the optimum, and fail.
- `rigorous_column` with two specifications of one product starts again from other reflux ratios if the first search stalls.
- `purity` and other targets that a column misses are printed with as many digits as it takes to tell them from the result.
- A recycle that grows without limit, because something that enters can't leave, fails with the status `INFEASIBLE` and a message that says so. Such a plant could pass for converged at an enormous flow.
- `heat_exchanger` raises `ValueError` for a negative `dp_hot` or `dp_cold`.
- `steam_quality_after_letdown` and `condensate_flash_fraction` give NaN if the pressure rises, and `steam_turbine` if its efficiency isn't above 0 and at most 1.
- An integer in the first estimate of `minimize`, `least_squares`, or `levenberg_marquardt` counts as a number like any other. It used to stay fixed.
- Peng-Robinson and SRK mixtures change slightly far above the critical temperature of a component, above 1390 K for nitrogen in Peng-Robinson, where their enthalpy used to jump.
- A stream can feed one unit only. Two units with the same inlet used to get the whole stream each, so the flowsheet made material. Divide the stream with a `splitter`.
- `mix` refuses a negative flow in any inlet, even if the other inlets make up for it.
- `minimize` and `argmin` handle variables of very different scales. They could report convergence far from the optimum when one variable was around 1 and another around 1e5.
- `flash_drum` warns if its vapor is really a second liquid, which an equation of state can give above the bubble pressure. `pump` accepts such a stream.
- `reactive_flash` looks for a better extent if an outlet is unstable, and keeps the one with the lowest Gibbs energy.

### Property data and equilibrium

| Before | After |
| --- | --- |
| `bubble_pressure_eos(..., tol=, max_iter=)`, and the same for `dew_pressure_eos`, the PC-SAFT saturation functions, and their `*_with_info` twins | Remove the arguments |
| `dew_pressure_gamma(..., tol=, max_iter=)`, `dew_temperature_gamma(..., tol=, max_iter=, inner_iter=)`, and their `*_with_info` twins | Remove the arguments |
| `psat_seeds` | `psat_eos_with_info` for one component; the saturation functions seed themselves |
| `fit_nrtl_binary(t, x, p_exp, tc, pc, omega, vapor_pressure=vapor_pressures_for(names))` | `fit_nrtl_binary(names, t, x, p_exp)`. It takes measured vapor pressures by itself |
| `fit_uniquac_binary(t, x, p_exp, tc, pc, omega, r, q)` | `fit_uniquac_binary(names, t, x, p_exp)`; `r` and `q` are optional keywords |
| `joback_estimate(groups, n_atoms, name, formula, mw)` | `joback_estimate(groups, name=name)`; the groups give the rest |
| Unpacking `ideal_gas_coeffs(...)` into five arrays | Keep the tuple whole and pass it on, because it now holds seven arrays |
| `liquid_reference_fugacity(eos, t, p, tc, pc, omega)` | `ln_liquid_reference_fugacity(vapor_pressure, t, p, omega)`, which returns the logarithm; get the first argument from `vapor_pressures_for(components)` |
| `reference_domain(t, composition, tc, eos, pc, omega)` | `reference_domain(t, composition, vapor_pressure)` |
| `heterogeneous_azeotrope(..., eos=)` | Remove the argument |
| `eos.a_pure(eos, t, tc, pc, omega)` | `eos.omega_a * (R * tc)**2 / pc * alpha(eos, t, tc, omega)` |
| `helmholtz_package_for("propane")` | `package_for(("propane",), "reference")` |
| `package_for(("propane",), "iapws")`, or a saved case with that method | `"reference"` for any fluid but water |
| `henry_constant(t, a, b, c, d)` for your own coefficients | `henry_constant(gas, t)`, which has the constants of 14 gases in water |
| `diffcheck.max_jacobian_error(f, x)` | Compare `jax.jacobian(f)(x)` with `diffcheck.finite_difference_jacobian(f, x)` |
| `newton_system_with_info(residual, x0, theta)` | `newton_system_with_info(residual, params, x0)`, the order that every other solver uses |
| `fixed_point_with_info(g, x0, theta)` | `fixed_point_with_info(g, params, x0)` |
| `binodal_curve(model, temperatures=...)` | `binodal_curve(model, t=...)` |
| `mixture_liquid_volume` and `mixture_surface_tension` | `liquid_mixture_volume` and `liquid_mixture_surface_tension` |
| `nrtl_gamma`, `uniquac_gamma`, `wilson_gamma`, `margules_gamma`, `van_laar_gamma`, `regular_solution_gamma`, `flory_huggins_gamma` | `gamma(model, x, t)`, or `jnp.exp` of the function's `ln_gamma` twin |
| `residual_enthalpy(...)`, `residual_entropy(...)`, `residual_gibbs(...)` | `residual_properties(...).enthalpy`, `.entropy`, `.gibbs` |
| `equilibrium_constant_of(reaction, t)` | `reaction_properties(reaction, t).k` |
| `parse_reaction(equation, components)` | `Reaction.parse(equation, components).nu` |
| `gradient_descent` | `levenberg_marquardt`, or an optimizer library |
| `margules_excess_gibbs`, `volume_fractions`, `gibbs_ig_mixture`, `energy_flash_report`, and `saturation_fugacity_coefficient` from `fugacio.thermo` | Import them from `fugacio.thermo.activity` (the first two), `.ideal`, `.package`, and `.reference` |
| `equilibrium.classify_trivial(z, k, beta, k_wilson, z_factor)` | `equilibrium.classify_single_phase(z, k_wilson, z_factor)` |

- With an activity model and `vapor="eos"`, a compressed liquid no longer flashes to a "vapor" that is a liquid root of the cubic equation. Water at 300 K and 50 bar did. The vapor now ends where the equation loses it.
- Ideal-gas heat capacities of the common gases and solvents follow the TRC tables within 0.4% from cryogenic temperatures to 1500 K. They were up to four times too low in the cold.
- Peng-Robinson and SRK use the database's interaction parameters by default, as PC-SAFT already did. They used to take every \(k_{ij}\) as zero, which gave the bubble pressure of methane and carbon dioxide an RMS error of 14.6% instead of 0.5%. A pair without a fitted value still gets zero. For the old behavior, pass `use_database_kij=False` to `package_for`, or put it in a saved case's `options`.
- Peng-Robinson, SRK, and Redlich-Kwong use exact constants, such as 0.4572355 instead of 0.45724, so that their critical point falls exactly on \(T_c\) and \(P_c\). Results change by about 0.01%.
- Peng-Robinson uses its 1978 revision for components with an acentric factor above 0.491, as other simulators do. The RMS error in the vapor pressure of n-octadecane drops from 10% to 3%.
- NRTL, UNIQUAC, and UNIFAC packages use measured vapor pressures. They used to take them from Peng-Robinson, which is off by up to 10% for water and alcohols. The ethanol and water azeotrope at 1 atm moves from 96% to 88% ethanol, and the measured value is 89%.
- UNIQUAC parameters from the database come with the molecular sizes that they were fitted with, so ethanol and water have an azeotrope in UNIQUAC too.
- `fit_nrtl_binary` and `fit_uniquac_binary` use measured vapor pressures, and warn if they have to estimate or extrapolate one. They used to estimate all of them without a word, which gives other parameters, so refit yours. The copilot's `fit_activity_parameters` had the same fault.
- `nrtl_from_database` and `uniquac_from_database` raise `KeyError` for a pair without parameters, as `package_for` does. They used to take it as ideal without a word. Pass `strict=False` if that's what you want.
- If you call `gamma_phi_package` yourself, pass `vapor_pressure=vapor_pressures_for(names)`. Without it, the vapor pressures are estimates, and the call warns you, as `bubble_pressure_gamma`, `flash_vlle`, and their relatives now do. Refit any parameters of your own against the new ones.
- About 90 other wrong values in the component database are fixed, mostly liquid viscosities and surface tensions.
- Swap the second and third arguments in every call to `newton_system_with_info` and `fixed_point_with_info`. If you miss one and both are arrays of the same shape, nothing raises an error, and the solver uses your first guess as the parameters.
- UNIFAC covers 362 components instead of 97, and the NRTL table 320 pairs instead of 186. A UNIFAC mixture whose groups have no interaction parameters now raises `KeyError`.
- Components can also be given by formula or synonym. A formula that several isomers share raises an error.
- A phase that doesn't exist at a temperature and pressure gives NaN, and so does a reference fluid outside its published range. Both used to give a plausible number.
- `package_for(components, "henry")` is new. It models gases dissolved in water, which no other method does well. See [Gases dissolved in water](property-packages.md#gases-dissolved-in-water).
- A pure liquid property above the critical temperature is NaN. In a mixture, a dissolved gas counts as its own liquid at a lower temperature.
- Vapor-liquid flashes find splits that they used to miss. For an immiscible pair, such as water and hexane, up to 10% of the two-phase states came back as one phase.
- Bubble temperatures from an equation of state are found when the envelope has another edge below the first boiling point, and saturation points no longer shift if the fractions don't add up to exactly one.
- A dew point is where the first liquid condenses. For a wet gas, or for water and a hydrocarbon, it could be the point where the hydrocarbons condense, although the water condenses long before. A natural gas at 69 bar gave 276 K instead of 332 K.
- Dew temperatures from an activity model solve all of the equations. For pairs that hardly mix, such as water and tetrahydrofuran, up to 11% of them were off by a few tenths of a kelvin, with a liquid that was far off.
- A bubble point fails where a liquid only splits into two liquids, instead of returning the pressure or temperature of that boundary.
- `heterogeneous_azeotrope` finds azeotropes close to the end of the miscibility gap. It and `binary_binodal` always return the liquid with less of component 1 first.
- Functions that you call directly, such as `flash_lle`, `bubble_temperature_gamma`, `equilibrium`, `solve_qp`, and `dare`, compile once. They used to compile on every call, so a loop over temperatures runs hundreds of times faster.
- A composition needs one fraction for each component, or you get a `ValueError`. A single number used to count for all of them in some functions, such as `liquid_density`.
- A temperature, pressure, enthalpy, entropy, or vapor fraction must be one number. An array raises `ValueError`, because an array with as many temperatures as there are components used to be mixed up with them silently. Use `jax.vmap` to calculate many states.
- `binary_binodal`, `binodal_curve`, and `heterogeneous_azeotrope` find a miscibility gap wherever it lies. They used to miss one that didn't include their default `feed`.
- `equilibrium` handles reactions that run to completion and feeds that lack a reactant. Dependent reactions, and reactions that don't conserve their elements, raise `ValueError`.
- An unknown `phase` or fractions that don't add up to 1 raise `ValueError`.
- `flash_lle` and `decanter` return the most stable pair of liquids. They could end at another pair that also has equal activities, or fail near a critical point. If three liquids form, the report says `INFEASIBLE`.
- The vapor of `flash_vlle` and `three_phase_flash` is always the lightest phase. With an equation of state, a liquid could take its place.
- With dissolved gases, a dense mixture of gas and solvents no longer passes for the vapor. Ethanol, water, and carbon dioxide at 285 K and 20 bar used to flash to vapor only.
- `Reaction.parse` reads names that start with a number, such as 2-propanol, and a reaction and a package can use different synonyms for a component.
- `heat_of_vaporization` and the COSTALD volume are NaN above the critical temperature, as other liquid properties are.
- `joback_estimate` raises `ValueError` for molecules of more than about 25 carbon atoms, where the method's critical temperature stops making sense.
- `fit_nrtl_binary`, `fit_uniquac_binary`, and the `predict_*_from_unifac` functions start from several estimates and keep the best fit. They could stop at a poor one without a word.

### Dynamics and control

| Before | After |
| --- | --- |
| `solve_qp(..., settings=QPSettings(...))` | Remove the settings; the solver runs until its answer is optimal |
| `LinearMPC.solve(..., settings=)` and `LinearMPC.step(..., settings=)` | Remove the argument |
| `MPCResult.feasible` | `MPCResult.converged`, and `report` for the cause |
| `solve_qp_canonical(...)` returning the solution alone | `solve_qp_canonical(...).x` |
| `p_only(kc)` | `PID(kc)` |
| `integrate(...).success` | `integrate(...).converged`, and `report` for the cause |
| `dare`, `care`, `dlqr`, `lqr`, and `kalman_gain` with `iters=` | Remove the argument |
| `fugacio.sim.dynamics.simulate` | `odeint` |

- `linear_mpc` chooses where its disturbance acts, so a plant that integrates no longer keeps an offset. Pass `disturbance="output"` for the old model.
- `odeint` and `DynamicFlowsheet.simulate` give a `StepSizeWarning` when a path stops at NaN, or when its steps are too long for `"rk4"` or `"dopri5"`. Such a path could settle smoothly at a wrong state. The new method `"tr_bdf2"` handles stiff systems at any step.
- `integrate` and the implicit methods of `odeint` return NaN when a step doesn't converge or the steps run out, and `integrate` takes 10,000 steps at most by default.
- `optimal_control` holds each input over its own interval. It used to apply the next one early.
- `moving_horizon_estimate` applies its bounds to every state in the window, not only the first.
- `ThermalMass` holds a liquid by default and takes its enthalpy from a property package.
- `nonlinear_mpc` needs `u_prev` when you limit the rate of the inputs.
- `KalmanFilter.step` and `KalmanFilter.filter` need `u_now` and `us_now` for a model whose input acts on the output directly, that is, one with a `d`. They used to apply the previous input.
- `settling_time` interpolates between samples, and returns NaN if the record ends outside the band.
- The dynamic units check their sizes and initial states, a composition has to add up to one, and `DynamicFlowsheet` refuses negative feeds and measurements that aren't a single number.
- A tank can run dry with the implicit methods. They used to fail when the level reached zero.
- `care` and `dare` return NaN if the input weight isn't positive definite, and `care` if no feedback can stabilize the system.
- `step_info` and the metrics recognize a response to a disturbance, which starts at its setpoint. Its overshoot and rise time are NaN, its settling band is a fraction of the largest deviation, and `StepInfo` has a new last field, `peak_deviation`.
- `OptimizeResult` has a new last field, `at_bound`, so code that unpacks the whole tuple needs one more name.

### Heat integration and costs

| Before | After |
| --- | --- |
| `Exchanger.dt_a` and `dt_b` | `Exchanger.dt_hot_end` and `dt_cold_end` |
| `HeatExchangerNetwork(exchangers, hot_utility, ...)` | `HeatExchangerNetwork(exchangers, dt_min)`, which `verify_network` completes |
| `make_stream(t_supply, t_target, cp)` | `make_heat_stream(t_supply, t_target, cp)` |
| `rate=` in `annualized_capital`, `total_annual_cost`, and `capital_recovery_factor` | `interest_rate=` |
| `rate=` in `npv` and `discounted_payback` | `discount_rate=` |
| `utility_cost(duty_w=...)` | `utility_cost(duty=...)` |
| `OptimalDtMin.converged` | Remove it; the search always ends at its best point |

- Compressors, trays, and fired heaters no longer count their purchased cost twice, and a fired heater costs about a fifth as much as before. An unknown material raises `KeyError`, and `EquipmentCost.in_range` tells you whether the correlation covers the size and pressure.
- `synthesize_network` designs only networks that respect every stream's supply and target. It reports what's wrong in `problems`. If the minimum utilities need it, streams split, and `Exchanger` has a `hot_fraction` and a `cold_fraction`. Pass `split=False` for a network of whole streams.
- Pinch temperatures are NaN for streams without a pinch.
- A target's `hot_utility` has to heat, and its `cold_utility` has to cool. `utility_temperatures` tells you how hot and how cold they must be.
- A vessel above 320 barg is out of range, and above 1,416 barg it has no price. It used to cost the same as one at atmospheric pressure, and `in_range` was true.
- `optimize_flowsheet` raises `ValueError` for a bound on something that isn't a design variable, such as a misspelled name.
- `lmtd` is zero if the approach is zero at either end.

### Saved cases and the command line

| Before | After |
| --- | --- |
| `"flow": "co"` on an exchanger | `"flow": "parallel"` |
| `"fraction"` on a side draw | `"ratio"`, or `"rate"` for a molar flow |
| `within_size_range` in an equipment record | `in_range`, which covers the pressure too |
| One `tray` item for a stack of trays | The same item with `"quantity": n` |
| `"method": "SLSQP"` and a numeric `status` in an optimization record | `"SQP"` and a name, such as `"converged"` |
| `fallback_policy` in a column's `linear_system` record | Remove it |
| `render_report` and `render_artifact` from `fugacio.sim.cases.results` | Import them from `fugacio.sim.cases.reports` |

- `fugacio` keeps compiled kernels in your user cache directory, so later commands start faster. Use `--jax-cache off` to turn that off.
- Commands that solve or read a result print a report. For a script that reads JSON, add `--json`, which also makes errors JSON.
- `fugacio inspect --report` is now `fugacio inspect`.
- Exit code 2 now only means that a run failed its checks. A mistyped command gives 1.
- Optimization studies report the shadow price of each constraint.
- A run refuses a value for a parameter that a specification adjusts. It used to ignore it. To get another result, change the specification's target.
- Balances and recycles are held to the size of the plant's own feeds. A plant with less than 1 mol/s could lose part of its feed and still pass. At 1e-9 mol/s, one lost 16%.
- A temperature difference that you calculate, such as a duty over a UA, needs a `delta_` unit. In `degC`, it came out 273.15 too low.
- A vessel under a vacuum costs more than one at atmospheric pressure, as it does outside of a case.
- A metric that repeats a value given for a feed is marked `declared_input`, so a design can't rest on it.
- A column feed below the pressure of its stage, and a separator outlet above its inlet pressure, fail the operating limits.

### Copilot

| Before | After |
| --- | --- |
| `steam_turbine` with `mass_flow_kg_s`, `inlet_pressure_pa`, `inlet_temperature_k`, `outlet_pressure_pa` | `mass_flow`, `pressure`, `temperature`, `pressure_out`, in the same units |
| `size_column` with an optional `molar_mass` in kg/mol | `molar_mass` in g/mol, required |
| `steam_state` with `enthalpy_kj_kg` or `entropy_kj_kg_k` | `enthalpy` or `entropy`, in the same units |

- Every tool call is checked against the tool's schema, so an unknown or mistyped argument gets an error instead of being ignored.
- `heat_integration_targets` and `optimum_dt_min` choose the first utility that's hot or cold enough, and refuse one that isn't. They used to price high-pressure steam for any temperature.
- `composite_curves` no longer takes `points` or `film_coefficient`, and `size_column` no longer takes `pressure_barg`. The `reactor` and `reactive_flash` tools take a list of equations, and return a list of extents.
- `ChatResponse.provider_blocks` holds the provider's whole reply.

## Upgrade to 0.10

Fugacio 0.10 runs sequential flowsheets, equation-oriented flowsheets, and saved cases on [one process graph](process-runtime.md).

| Removed or changed | What to do |
| --- | --- |
| The `eo_jacobian` option and the `--eo-jacobian` flag | Use `plant_solver` or `--plant-solver` for saved cases, and `linear_solver` for `EOFlowsheet` |
| The separate equation-oriented adapter for saved cases | Nothing; `backend="eo"` now solves the shared graph |
| Equation-oriented streams, which now have \(2C + 2\) coordinates, including the vapor inventory | Constrain the new coordinates in any custom equations |
| Private unknowns inside equation-oriented compressors and heat exchangers | Read the unit's results instead |
| Equation-oriented exchanger equations | Nothing; they now call `heat_exchanger`, with a single section |
| Replaying runs with old numerical options, and rebuilding old column profiles | Run the saved case again with the current version |
| `fugacio.thermo.implicit.newton_system` | Use `newton_system_with_info`, and check its report |

## Upgrade to 0.9

Fugacio 0.9 rebuilt the engine around two promises: a failed solve never looks like an answer, and a new operating point never triggers a new compilation. To keep them, it removed older interfaces instead of deprecating them.

Most projects need these five changes:

1. Replace `eos=`, `kij=`, and the old model builders with [one `model=` argument](#one-property-argument).
2. Add `.outlet` where you use the result of a [heater, pump, compressor, or turbine](#unit-results) as a stream.
3. Move the volume to the third position in calls to [`cstr` and `pfr`](#reactors).
4. Replace `solve_column` with [`rigorous_column`](#columns).
5. Expect [an exception or NaN](#failed-solves) from a solve that used to return a number.

### Failed solves

| Kind of call | What happens when it fails |
| --- | --- |
| An equilibrium function or package method, such as `flash_pt` or `psat_eos` | Returns NaN |
| Its `*_with_info` twin | Returns the best iterate, with a `SolveReport` that says why |
| A unit operation, reactor, or column | Raises `ConvergenceError`, or `ValueError` for an impossible request |
| The same unit inside `jax.jit`, a recycle, or an optimizer | Returns NaN outlets |

Derivatives of a failed solve aren't finite, so an optimizer can't use them by accident. Two statuses are new: `OUT_OF_DOMAIN`, for a request that the model can't answer, and `TRIVIAL`, for an iteration that collapsed onto two identical phases.

```python
from fugacio.thermo import PR, SolveStatus, get, psat_eos, psat_eos_with_info

methane = get("methane")
constants = methane.tc, methane.pc, methane.omega

psat_eos(PR, 300.0, *constants)  # nan, because methane is supercritical

solved = psat_eos_with_info(PR, 300.0, *constants)
SolveStatus(int(solved.report.status)).name  # "OUT_OF_DOMAIN"
```

[Reliability](reliability.md) describes the whole contract.

### Other changes in behavior

**Phase stability is always checked.** Every property package has a `stability` method that searches both its liquid and its vapor branch. As a result:

- `flash_drum` warns with `PhysicalAcceptanceWarning` if an outlet would split again.
- Every warning from Fugacio is a `FugacioWarning`, including the one from a fit that ran out of iterations, which used to be a `RuntimeWarning`.
- `flash_drum_checked` audits the outlets, and its `check()` raises an error instead.
- `flash_lle` and `decanter` test a liquid before they split it.
- A `Flowsheet` with a `model` audits every stream, and `solve()` raises `PhysicalAcceptanceError` if one fails.

**Recycles use Broyden's method by default.** Pass `method="wegstein"`, or `SolverOptions(recycle_method="wegstein")` for a saved case, to go back. A recycle with nothing to start from raises `ValueError`, so supply a first guess with `Flowsheet.tear`.

**Compiled code is reused.** A new temperature, pressure, or parameter runs the code that's already compiled. To keep it between programs, see [Performance](performance.md#compile-once-kernels).

### One property argument

Every simulation call takes `model=`, a property package. Leave it out for Peng-Robinson.

```python
import jax.numpy as jnp
from fugacio.sim import EOFlowsheet, Stream, flash_drum, package_for

feed = Stream.from_fractions(
    ("methane", "propane", "n-pentane"), jnp.array([0.5, 0.3, 0.2]),
    flow=100.0, t=320.0, p=20e5,
)

# Before: flash_drum(feed, 320.0, 20e5, eos=SRK)
srk = package_for(feed.components, "srk")
vapor, liquid = flash_drum(feed, 320.0, 20e5, model=srk)

# Before: EOFlowsheet(eos=SRK)
plant = EOFlowsheet(model=srk)
```

`model` is a keyword on every unit operation, and anything that isn't a package raises `TypeError`.

| Removed | Use instead |
| --- | --- |
| `eos_model_for`, `nrtl_model_for`, `uniquac_model_for`, `unifac_model_for`, `saft_model_for` | `package_for(components, method)` |
| `unifac_model_for(components, dortmund=True)` | `package_for(components, "dortmund")` |
| `as_package(model, components)` | Build the package directly |
| `package_for(..., strict=False)` | `package_for(..., parameter_policy="allow_ideal")` |
| `flash_vle(feed, t, p, model)` | `flash_drum(feed, t, p, model=package)` |
| `relative_volatility(eos, t, p, z, tc, pc, omega, ref=, kij=)` | `relative_volatility(model, t, p, z, ref=)` |

!!! warning "Missing parameters are now an error"

    `package_for` raises `KeyError` when an NRTL or UNIQUAC pair has no parameters. The old functions silently treated the pair as ideal. If you want that, ask for it with `parameter_policy="allow_ideal"`.

### Unit results

| Unit | Returns |
| --- | --- |
| `flash_drum` | `(vapor, liquid)`, as before |
| `valve`, `mix` | A `Stream`, as before |
| `heater` | `HeaterResult`, with `outlet`, `duty`, and `report` |
| `pump` | `PumpResult`, with `outlet`, `work`, and `report` |
| `compressor`, `turbine` | `WorkResult`, with `outlet`, `work`, `ideal_work`, and `report` |
| `flash_drum_with_info`, `adiabatic_flash` | `FlashDrumResult`, with `vapor`, `liquid`, `duty`, and `report` |

A flowsheet unit can return one of these results whole. The flowsheet then keeps its heat, work, and report in `FlowsheetResult.units`.

Some details also changed:

- `heater` accepts `vapor_fraction`. For a pure fluid, `t_out` exactly at the saturation temperature raises `ValueError`, because the vapor fraction would be unknown. Specify `vapor_fraction` or `duty` instead.
- `decanter` and `three_phase_flash` take any property package, and use Peng-Robinson by default. For polar liquids, pass an activity model, such as `model="nrtl"`.
- `three_phase_flash` raises an error for a feed that doesn't form three phases, and suggests what to call instead.

### Columns

| Removed | Use instead |
| --- | --- |
| `solve_column(feed, n_stages, feed_stage, reflux, d)` | `rigorous_column([ColumnFeed(feed, feed_stage + 1)], n_stages + 1, p=feed.p, specs=[reflux_ratio(reflux), distillate_rate(d)])` |
| `ColumnResult` | `RigorousColumnResult` |
| `reactive_distillation`, `ReactiveColumnResult` | `reactive_column`, or `rigorous_column` with `reactions` and `reaction_volumes` |

`rigorous_column` counts the condenser as stage 1, which is why both stage numbers grow by one. It also closes an energy balance on each stage instead of assuming constant flow, so expect a slightly different profile.

### Reactors

| Before | After |
| --- | --- |
| `cstr(feed, reactions, rate_laws, volume)`, and the same for `pfr` | `cstr(feed, reactions, volume, rate_laws)` |
| `adiabatic=True` on a flow reactor | `duty=0.0` |
| `ReactorResult` | `ReactionResult`, `StoichiometricResult`, or `BatchResult` |
| `equilibrium_reactor(..., basis=, eos=, kij=)` | `equilibrium_reactor(..., model=package)` |
| `stoichiometric_reactor(..., adiabatic=, t_lo=, t_hi=)` | `stoichiometric_reactor(..., duty=0.0, model=package)` |
| `pfr(..., integration_rtol=, integration_atol=)` | `pfr(..., steps=)`, which now defaults to 64 instead of 200 |
| `equilibrium_reactor(..., rate_basis=)` | Remove the argument; it had no effect on equilibrium |

The flow reactors now use the package's fugacities, volumes, and enthalpies. `stoichiometric_reactor` raises `ValueError` if a reaction would use more of a reactant than the feed holds. `batch_reactor` still takes `adiabatic=True`, but it now conserves internal energy, as a closed, rigid vessel should.

### Flowsheets

- `Flowsheet` has a `model` field, and `solve_with_info` takes `guess` and `audit`.
- `FlowsheetResult` adds `units`, `audits`, and `accepted`, which is true only if the solve converged and every audit passed.
- `CaseFlowsheet` is gone. Saved cases use `Flowsheet`.
- `BalanceBoundary` takes `units`, the names of the units whose heat and work cross the boundary.

### Thermodynamics

| Removed | Use instead |
| --- | --- |
| `EOSModel`, `eos_model` | `CubicPackage`, `cubic_package` |
| `GammaPhiModel`, `gamma_phi_model` | `GammaPhiPackage`, `gamma_phi_package` |
| `SAFTModel`, `saft_model` | `SAFTPackage`, `saft_package` |
| `EquilibriumModel` | The `PropertyPackage` protocol |
| `molar_enthalpy`, `molar_entropy`, `molar_gibbs`, `molar_cp` | `package.enthalpy`, `entropy`, `gibbs`, and `heat_capacity`, each with `phase=` |
| `flash_ph`, `flash_ps`, `mixture_enthalpy`, `mixture_entropy` | The package methods with the same names |
| `stable_phase` | `package.flash_pt(t, p, z).beta`: 0 is liquid, and 1 is vapor |
| `stability_analysis`, `stability_saft` | `package.stability(t, p, z)` |
| `stability_analysis_general` | `fugacio.thermo.stability.tpd_search` |
| `TangentPlaneResult` | `fugacio.thermo.stability.StabilityResult` |
| `accepted_value` | `gate_derivative` or `gate_tree`, in `fugacio.thermo.implicit` |
| `P_REF` and `T_REF` from `fugacio.thermo.properties` | The same names from `fugacio.thermo` |
| `speed_of_sound_ideal`, and the PC-SAFT association scheme `"1A"` | Nothing |

The package constructors also need ideal-gas heat capacities:

```python
from fugacio.thermo import (
    component_arrays, cubic_package, get, ideal_gas_coeffs,
)

names = ["methane", "propane", "n-pentane"]
arrays = component_arrays(names)
heat_capacity = ideal_gas_coeffs([get(name) for name in names])
z = jnp.array([0.5, 0.3, 0.2])

# Before: eos_model(tc, pc, omega).flash_pt(320.0, 20e5, z)
package = cubic_package(
    arrays["tc"], arrays["pc"], arrays["omega"], heat_capacity
)
result = package.flash_pt(320.0, 20e5, z)

# Before: molar_enthalpy(320.0, 20e5, z, tc, pc, omega, cp, phase="vapor")
enthalpy = package.enthalpy(320.0, 20e5, z, phase="vapor")
```

Bubble and dew calls return a named tuple, `SaturationResult`, so `p, y = package.bubble_pressure(t, x)` still works. `bracketed_root_with_info` now reports `INVALID_INPUT` for a bracket without a sign change. The plain `bracketed_root` still returns a number there, so use the reported form if you aren't sure of your bracket.

### Saved cases and the command line

| Before | After |
| --- | --- |
| A `flash` unit takes `t` and `p` | It takes `p` and either `t` or `duty` |
| A `heater` takes `t_out` or `duty` | It also takes `vapor_fraction` |
| `fugacio inspect ID --report` for runs only | It reports on any saved result |
| `JAX_COMPILATION_CACHE_DIR` | `--jax-cache`, or `FUGACIO_JAX_CACHE` |

Saved files now follow your system's default permissions instead of always being private.

### Copilot

| Before | After |
| --- | --- |
| `chat(..., temperature=0.0, max_tokens=1024)` | `temperature=None`, which sends no temperature, and `max_tokens=16000` |
| `run_llm_agent` and `llm_planner` take `temperature` | They don't, and `max_tokens` is 16,000 |
| `run_design_agent(..., max_tokens=4096)` | `max_tokens=16000` |
| `stop_reason` is `"answer"` or `"budget"` | It can also be `"refusal"` or `"max_tokens"` |

The default models changed too. Pass `model` to a provider to choose your own.

If you wrote your own provider, `ChatResponse` gained `stop_reason` and `provider_blocks`, and `Message` gained `is_error` and `provider_blocks`. The Anthropic provider asks for server-side fallbacks after a refusal. Pass `fallbacks=None` on a platform that doesn't support them.
