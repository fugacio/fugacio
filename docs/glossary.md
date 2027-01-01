---
description: Definitions of the thermodynamics, process, control, and JAX terms used in the Fugacio documentation.
---

# Glossary

<p class="fg-lede" markdown>Fugacio sits between chemical engineering and numerical computing, and each field has its own shorthand. These are the terms the guides use most.</p>

## Thermodynamics

Activity coefficient (γ)
:   How far a component in a liquid mixture departs from ideal behavior. A value of 1 is ideal.

Azeotrope
:   A mixture whose vapor and liquid have the same composition, so ordinary distillation can't separate it further.

Bubble point
:   The condition at which a liquid forms its first bubble of vapor.

Cubic equation of state
:   A pressure equation that is cubic in volume, such as Peng-Robinson. It's fast and handles both phases of nonpolar mixtures well.

Cricondenbar, cricondentherm
:   The highest pressure and the highest temperature at which a mixture can exist as two phases.

Dew point
:   The condition at which a vapor forms its first drop of liquid.

Flash
:   A calculation that finds how a feed splits into phases at given conditions, such as temperature and pressure (PT) or pressure and enthalpy (PH).

Fugacity
:   The effective pressure of a component. Phases are in equilibrium when each component has the same fugacity in all of them. The project is named after it.

Gamma-phi method
:   Phase equilibrium with an activity model for the liquid and an equation of state for the vapor.

Group contribution
:   Estimating properties from the functional groups in a molecule. UNIFAC does this for activity coefficients, and Joback does it for pure-component constants.

Helmholtz equation of state
:   A multiparameter equation written in terms of the Helmholtz energy. The published equations for water and other well-measured fluids take this form.

Holdout
:   Measurements kept out of a parameter fit and used only to check it.

K-value
:   The ratio of a component's mole fraction in the vapor to its mole fraction in the liquid, \(K_i = y_i / x_i\).

\(k_{ij}\)
:   A binary interaction parameter that corrects an equation of state for a particular pair of components. Zero means no correction.

Property package
:   The object that supplies both phase equilibrium and energy for a set of components. See [Property packages](property-packages.md).

Property qualification
:   Fugacio's record that a model reproduced independent measurements of a specific system within a stated tolerance. See [Measured qualification](qualification.md).

Residue curve
:   The path that the liquid composition follows during simple distillation. A map of them shows which separations are possible.

Tangent-plane distance
:   A measure of whether a phase would lower its energy by splitting. A negative value proves that the phase is unstable.

Vapor quality
:   The share of a boiling pure fluid that is vapor, from 0 for all liquid to 1 for all vapor.

## Process simulation

Approach temperature
:   The smallest temperature difference between the two sides of a heat exchanger.

Distillate, bottoms
:   The products that leave the top and the bottom of a column.

Duty
:   The rate at which heat is added or removed, in watts.

Equation oriented
:   Solving every unit and stream equation of a flowsheet together, instead of one unit at a time.

MESH equations
:   The material balance, equilibrium, summation, and heat balance equations of each stage in a rigorous column.

Murphree efficiency
:   How closely the vapor that leaves a stage approaches equilibrium with the liquid. A value of 1 is an ideal stage.

Pinch
:   The point where hot and cold composite curves come closest. It limits how much heat a process can recover.

Recycle
:   A stream that returns to an earlier unit, which makes the flowsheet a loop that has to be converged.

Reflux ratio
:   The liquid returned to the top of a column divided by the distillate withdrawn.

Sequential modular
:   Solving a flowsheet one unit at a time, in order, and iterating on recycles.

Tear stream
:   The stream in a recycle loop whose value is guessed and corrected until the loop closes.

## Optimization and control

Active constraint
:   A limit that holds with equality at the optimum, so that loosening it would improve the result.

Anti-windup
:   Logic that stops a controller's integral term from growing while its output is at a limit.

Design specification
:   A target for one result that's met by adjusting one input.

Manipulated variable
:   An input that a controller or a design specification is allowed to change.

Receding horizon
:   The model predictive control pattern of planning several moves ahead, applying the first, and planning again.

Shadow price
:   How much the best objective changes as a constraint moves. It's zero for a constraint that isn't active.

Supertargeting
:   Finding the minimum approach temperature that balances the cost of heat-exchanger area against the cost of utilities.

## JAX and differentiation

Compile
:   The first time JAX runs a function on inputs of a given shape, it translates the function to machine code. Later calls reuse that code.

Implicit differentiation
:   Finding the derivative of a converged solution from the equations it satisfies, instead of from the iterations that found it. See [Differentiability](differentiability.md).

JVP, VJP
:   Jacobian-vector and vector-Jacobian products: the forward-mode and reverse-mode building blocks of automatic differentiation.

Pytree
:   A nested structure of containers and arrays that JAX can differentiate and transform as a unit. Streams and property packages are pytrees.

Tracing
:   Running a function with symbolic inputs to record its operations. Traced code can't raise an error based on a value, so failures show up as NaN.

Warm start
:   Beginning an iteration from a previous solution.
