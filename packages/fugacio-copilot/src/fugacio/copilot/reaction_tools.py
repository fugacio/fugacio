"""Copilot tools for reaction thermochemistry, equilibrium, reactors, and kinetics."""

from __future__ import annotations

from typing import Any

import jax.numpy as jnp

from fugacio.copilot.phase_tools import activity_method
from fugacio.copilot.registry import (
    METHOD,
    JsonDict,
    ToolSpec,
    amounts,
    choice,
    component_list,
    distinct,
    floats,
    number,
    numbers,
    package,
    parameters,
    positive,
    pressure,
    stream_dict,
    temperature,
    with_evidence,
)
from fugacio.sim import (
    Stream,
    cstr,
    equilibrium_reactor,
    pfr,
    reactive_flash,
    stoichiometric_reactor,
)
from fugacio.thermo import (
    PowerLaw,
    Reaction,
    component_arrays,
    get,
    reaction_properties,
    require_converged,
)
from fugacio.thermo.constants import R
from fugacio.thermo.reaction_equilibrium import equilibrium
from fugacio.thermo.reaction_system import element_matrix


def _reaction(equation: str, components: list[str]) -> Reaction:
    """Parse one reaction and check that it conserves every element.

    Raises:
        ValueError: If a side doesn't parse, names an unlisted component, or an element
            doesn't balance.
    """
    try:
        rxn = Reaction.parse(equation, components)
    except (KeyError, ValueError) as exc:
        raise ValueError(
            f"can't read the reaction {equation!r}: {exc.args[0]}. Write it as "
            "'nitrogen + 3 hydrogen = 2 ammonia', with every species in components"
        ) from None
    elements, rows = element_matrix(components)
    created = {e: float(jnp.asarray(row) @ rxn.nu) for e, row in zip(elements, rows, strict=True)}
    wrong = [f"{e} by {change:+g}" for e, change in created.items() if abs(change) > 1e-9]
    if wrong:
        formulas = ", ".join(f"{name} is {get(name).formula}" for name in components)
        raise ValueError(
            f"{equation!r} doesn't balance: it changes {', '.join(wrong)} ({formulas})"
        )
    return rxn


def _heat_of_reaction(
    equation: str, components: list[str], temperature: float = 298.15
) -> JsonDict:
    """Standard enthalpy/entropy/Gibbs of reaction and ``K(T)`` for one reaction."""
    names = distinct(components)
    props = reaction_properties(_reaction(equation, names), temperature)
    return {
        "equation": equation,
        "components": names,
        "temperature_k": temperature,
        "standard_state": "ideal gas at 1 bar",
        "delta_h_rxn_j_mol": float(props.delta_h),
        "delta_s_rxn_j_mol_k": float(props.delta_s),
        "delta_g_rxn_j_mol": float(props.delta_g),
        "ln_k": float(props.ln_k),
        "k": float(props.k),
        "exothermic": float(props.delta_h) < 0.0,
    }


def _reaction_equilibrium(
    components: list[str],
    equations: list[str],
    n: list[float],
    temperature: float,
    pressure: float,
    basis: str = "ideal-gas",
) -> JsonDict:
    """Gas-phase chemical-equilibrium composition for one or more reactions."""
    names = distinct(components)
    feed = amounts(names, n, "n")
    rxns = [_reaction(e, names) for e in equations]
    reactions: Any = rxns[0] if len(rxns) == 1 else rxns
    kwargs: JsonDict = {"basis": basis}
    if basis == "phi":
        arr = component_arrays(names)
        kwargs |= {"tc": arr["tc"], "pc": arr["pc"], "omega": arr["omega"]}
    res = equilibrium(reactions, feed, temperature, pressure, **kwargs)
    require_converged(res.report, "reaction equilibrium")
    return {
        "components": names,
        "equations": equations,
        "temperature_k": temperature,
        "pressure_pa": pressure,
        "basis": basis,
        "extent_mol": floats(jnp.atleast_1d(res.extent)),
        "moles": floats(res.moles),
        "mole_fractions": floats(res.y),
        "k": floats(jnp.atleast_1d(res.k)),
    }


def _reactor(
    components: list[str],
    equations: list[str],
    n: list[float],
    temperature: float,
    pressure: float,
    mode: str = "equilibrium",
    adiabatic: bool = False,
    t_out: float | None = None,
    conversion: float | None = None,
    extents: list[float] | None = None,
    a: float | None = None,
    ea: float | None = None,
    orders: list[float] | None = None,
    volume: float | None = None,
    phase: str = "vapor",
    method: str = "pr",
) -> JsonDict:
    """Reactor with material and energy balances."""
    if adiabatic and t_out is not None:
        raise ValueError("choose an adiabatic reactor or an outlet temperature, not both")
    kinetic = {"a": a, "ea": ea, "orders": orders, "volume": volume}
    fixed = {"conversion": conversion, "extents": extents}
    wanted = {"stoichiometric": fixed, "equilibrium": {}}.get(mode, kinetic)
    extra = [k for k, v in (kinetic | fixed).items() if v is not None and k not in wanted]
    if extra:
        raise ValueError(f"mode={mode!r} doesn't use {', '.join(extra)}")
    names = distinct(components)
    rxns = [_reaction(equation, names) for equation in equations]
    if len(rxns) > 1 and (mode in ("cstr", "pfr") or conversion is not None):
        raise ValueError(
            "several reactions need mode='equilibrium', or mode='stoichiometric' with extents"
        )
    feed = Stream(
        amounts(names, n, "n"), jnp.asarray(temperature), jnp.asarray(pressure), tuple(names)
    )
    model = package(names, method)
    heat: JsonDict = {"t_out": t_out, "duty": 0.0 if adiabatic else None, "model": model}
    res: Any
    if mode == "equilibrium":
        res = equilibrium_reactor(feed, rxns, phase=phase, **heat)
    elif mode == "stoichiometric":
        if (conversion is None) == (extents is None):
            raise ValueError("mode='stoichiometric' takes exactly one of conversion and extents")
        if extents is not None and len(extents) != len(rxns):
            raise ValueError("extents needs one entry for each equation")
        given = None if extents is None else jnp.asarray(extents, dtype=float)
        res = stoichiometric_reactor(feed, rxns, extent=given, conversion=conversion, **heat)
    else:
        if a is None or ea is None or orders is None or volume is None:
            raise ValueError(f"mode={mode!r} needs a, ea, orders, and volume")
        if len(orders) != len(names):
            raise ValueError("orders needs one entry per component; use 0 where it has no effect")
        law = PowerLaw(a=jnp.asarray(a), ea=jnp.asarray(ea), orders=jnp.asarray(orders))
        unit = cstr if mode == "cstr" else pfr
        res = unit(feed, rxns[0], volume, law, phase=phase, **heat)
    result = {
        "mode": mode,
        "components": names,
        "outlet": stream_dict(res.outlet),
        "duty_w": float(res.duty),
        "extents_mol_s": floats(jnp.atleast_1d(res.extent)),
        "conversion": [
            (fed - left) / fed if fed > 0.0 else None
            for fed, left in zip(floats(feed.n), floats(res.outlet.n), strict=True)
        ],
    }
    return with_evidence(result, model)


def _reactive_flash(
    components: list[str],
    equations: list[str],
    n: list[float],
    temperature: float,
    pressure: float,
    method: str = "nrtl",
) -> JsonDict:
    """Flash with simultaneous chemical and vapor-liquid equilibrium (gamma-phi)."""
    names = distinct(components)
    model = package(names, method)
    rxns = [_reaction(equation, names) for equation in equations]
    feed = Stream(
        amounts(names, n, "n"), jnp.asarray(temperature), jnp.asarray(pressure), tuple(names)
    )
    res = reactive_flash(feed, rxns, temperature, pressure, model=model)
    products = {
        name: {"flow_mol_s": float(s.total), "composition": floats(s.z) if s.total > 0 else None}
        for name, s in (("vapor", res.vapor), ("liquid", res.liquid))
    }
    result = {
        "components": names,
        "equations": equations,
        "temperature_k": temperature,
        "pressure_pa": pressure,
        "method": method,
        "vapor_fraction": float(res.beta),
        "extents_mol_s": floats(jnp.atleast_1d(res.extent)),
        "duty_w": float(res.duty),
        **products,
    }
    return with_evidence(result, model)


def _fit_kinetics(temperature: list[float], rate_constant: list[float]) -> JsonDict:
    """Fit Arrhenius ``k = A exp(-Ea/RT)`` to ``(T, k)`` data (log-linear least squares)."""
    if len(temperature) != len(rate_constant):
        raise ValueError(
            "temperature and rate_constant need one entry for each data point; they have "
            f"{len(temperature)} and {len(rate_constant)}"
        )
    if min(temperature) <= 0.0 or min(rate_constant) <= 0.0:
        raise ValueError("temperatures and rate constants must be above zero")
    if len(set(temperature)) < 2:
        raise ValueError("an activation energy takes data at two temperatures or more")
    t = jnp.asarray(temperature, dtype=float)
    ln_k = jnp.log(jnp.asarray(rate_constant, dtype=float))
    x = -1.0 / (R * t)
    ea = jnp.sum((x - x.mean()) * (ln_k - ln_k.mean())) / jnp.sum((x - x.mean()) ** 2)
    ln_a = ln_k.mean() - ea * x.mean()
    misfit = float(jnp.sum((ln_k - ln_a - ea * x) ** 2))
    spread = float(jnp.sum((ln_k - ln_k.mean()) ** 2))
    return {
        "pre_exponential_a": float(jnp.exp(ln_a)),
        "pre_exponential_unit": "the unit of the rate constants",
        "activation_energy_j_mol": float(ea),
        "r_squared": 1.0 - misfit / spread if spread > 0.0 else None,
        "n_points": len(temperature),
    }


def reaction_tool_specs() -> list[ToolSpec]:
    """Tools for reaction thermochemistry, equilibrium, reactors, and kinetics.

    Returns:
        The tools.
    """
    equation = {
        "type": "string",
        "description": (
            "Balanced reaction of components, such as 'nitrogen + 3 hydrogen = 2 ammonia'"
        ),
    }
    equations = {
        "type": "array",
        "items": equation,
        "minItems": 1,
        "maxItems": 20,
        "description": "Independent reactions",
    }
    flows = numbers("Feed flow of each component (mol/s)", high=20)
    state = {
        "components": component_list(),
        "equations": equations,
        "n": flows,
        "temperature": temperature("Feed temperature"),
        "pressure": pressure(),
    }
    return [
        ToolSpec(
            name="heat_of_reaction",
            description=(
                "Standard enthalpy, entropy, and Gibbs energy of a reaction, and its "
                "equilibrium constant, from ideal-gas formation data."
            ),
            parameters=parameters(
                {"equation": equation, "components": component_list()},
                {"temperature": temperature("Temperature, 298.15 by default")},
            ),
            run=_heat_of_reaction,
        ),
        ToolSpec(
            name="reaction_equilibrium",
            description=(
                "Gas-phase chemical equilibrium of one or more reactions at a fixed "
                "temperature and pressure. Use basis='phi' at high pressure."
            ),
            parameters=parameters(
                {
                    "components": component_list(),
                    "equations": equations,
                    "n": numbers("Feed amount of each component (mol)", high=20),
                    "temperature": temperature(),
                    "pressure": pressure(),
                },
                {
                    "basis": choice(
                        ["ideal-gas", "phi"],
                        "Fugacities: ideal-gas (default) or phi, from Peng-Robinson",
                    )
                },
            ),
            run=_reaction_equilibrium,
        ),
        ToolSpec(
            name="reactor",
            description=(
                "Reactor with an energy balance. mode='equilibrium' brings one or more reactions "
                "to equilibrium, 'stoichiometric' takes extents, or the conversion of one "
                "reaction, and 'cstr' and 'pfr' take one reaction with a, ea, orders, and "
                "volume. The outlet has the feed's "
                "temperature, or t_out, and the duty follows; with adiabatic=true, the outlet "
                "temperature follows."
            ),
            parameters=parameters(
                state,
                {
                    "mode": choice(
                        ["equilibrium", "stoichiometric", "cstr", "pfr"],
                        "Reactor model (default equilibrium)",
                    ),
                    "adiabatic": {"type": "boolean", "description": "No heat exchange"},
                    "t_out": temperature("Outlet temperature"),
                    "conversion": number(
                        "Fraction of the limiting reactant that reacts", minimum=0, maximum=1
                    ),
                    "extents": numbers("Extent of each reaction (mol/s)", high=20),
                    "a": positive(
                        "Rate constant at infinite temperature, for a rate in mol/(m^3 s) and "
                        "concentrations in mol/m^3"
                    ),
                    "ea": number("Activation energy (J/mol)"),
                    "orders": numbers("Reaction order in each component", high=20),
                    "volume": positive("Reactor volume (m^3)"),
                    "phase": choice(
                        ["vapor", "liquid"],
                        "Phase that reacts (default vapor); stoichiometric ignores it",
                    ),
                    "method": METHOD,
                },
            ),
            run=_reactor,
        ),
        ToolSpec(
            name="reactive_flash",
            description=(
                "Flash at a fixed temperature and pressure with chemical equilibrium in a "
                "nonideal liquid, such as an esterification; returns both products and the "
                "extent."
            ),
            parameters=parameters(state, {"method": activity_method("nrtl")}),
            run=_reactive_flash,
        ),
        ToolSpec(
            name="fit_kinetics",
            description=(
                "Fit the Arrhenius constants A and Ea to rate constants measured at two "
                "temperatures or more, by least squares on ln k."
            ),
            parameters=parameters(
                {
                    "temperature": numbers("Temperatures (K)", low=2),
                    "rate_constant": numbers(
                        "Rate constant at each temperature (any unit; the prefactor gets the same)",
                        low=2,
                    ),
                }
            ),
            run=_fit_kinetics,
        ),
    ]
