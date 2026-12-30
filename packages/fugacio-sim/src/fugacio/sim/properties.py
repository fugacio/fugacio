"""Stream property bridge: enthalpy, entropy, flows, and transport for a `Stream`.

Unit operations close *material and energy* balances, so they need a stream's
enthalpy and entropy, not just its composition. This module resolves a stream's
(static) component names to the array constants the `fugacio.thermo` kernels
expect (caching that lookup, since names never change during a solve) and
exposes the resulting molar and total-flow properties.

Enthalpy and entropy use the stream's resolved phase inventory when present.
Otherwise, they run the equilibrium flash at its ``(T, P)`` and blend the phase
properties. The same calls handle subcooled liquid, superheated vapor, and
partially vaporized streams. Properties are differentiable with respect to the stream's flows,
temperature, and pressure (the component constants aren't differentiated, which
is exactly right: they are reference data, not decision variables).

Which *thermodynamic method* evaluates those properties is set by the ``model``
argument, a `fugacio.thermo.PropertyPackage` (build one by name with
`fugacio.sim.models.package_for`). Left unset, the stream's components resolve
to a Peng-Robinson `fugacio.thermo.CubicPackage`. Pass an NRTL/UNIFAC gamma-phi
package, a PC-SAFT package, or a reference-fluid package instead and every unit
operation downstream uses it for its energy balance as well as its phase split.
`resolve_package` performs that resolution and checks that the package
describes the stream's components in the stream's order.

Sizing-grade physical properties are surfaced too: phase densities and
volumetric flows (`liquid_density`, `vapor_volumetric_flow`),
viscosities, thermal conductivities, and surface tension, all evaluated at the
stream's state through the curated correlations and mixture rules in
`fugacio.thermo`. A stream-aware Souders-Brown helper
(`column_diameter_for`) wires them straight into the equipment-sizing
correlations of `fugacio.sim.economics`.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace
from functools import cache, lru_cache, partial

import jax
import jax.numpy as jnp
from jax import Array

from fugacio.sim.economics import column_diameter
from fugacio.sim.stream import Stream
from fugacio.thermo import (
    PR,
    CubicEOS,
    CubicPackage,
    PropertyPackage,
    component_arrays,
    cubic_package,
    get,
    ideal_gas_coeffs,
)
from fugacio.thermo import (
    gas_mixture_thermal_conductivity as _gas_k,
)
from fugacio.thermo import (
    gas_mixture_viscosity as _gas_mu,
)
from fugacio.thermo import (
    liquid_density as _liquid_density,
)
from fugacio.thermo import (
    liquid_mixture_thermal_conductivity as _liquid_k,
)
from fugacio.thermo import (
    liquid_mixture_viscosity as _liquid_mu,
)
from fugacio.thermo import (
    mixture_surface_tension as _surface_tension,
)
from fugacio.thermo._kernel import compile_kernel
from fugacio.thermo.data import kij_from_database
from fugacio.thermo.ideal import CpCoeffs

ArrayLike = Array | float

#: What a unit accepts as its thermodynamic method: a property package, the name of a
#: method, which `package_for` turns into one with its default options, or ``None`` for
#: Peng-Robinson.
Model = PropertyPackage | str | None


@cache
def _resolve(components: tuple[str, ...]) -> tuple[Array, Array, Array, Array, CpCoeffs]:
    """Resolve component names to ``(tc, pc, omega, mw, cp)`` array constants (cached)."""
    # The first lookup may happen while a flowsheet is being traced. Keep
    # cached constants concrete so no tracer escapes into later evaluations.
    with jax.ensure_compile_time_eval():
        arr = component_arrays(list(components))
        cp = ideal_gas_coeffs([get(c) for c in components])
        return arr["tc"], arr["pc"], arr["omega"], arr["mw"], cp


_CUBIC_METHODS = {
    "Peng-Robinson": "pr",
    "Soave-Redlich-Kwong": "srk",
    "Redlich-Kwong": "rk",
    "van der Waals": "vdw",
}


def default_package(
    components: Sequence[str],
    *,
    eos: CubicEOS = PR,
    kij: Array | None = None,
    use_database_kij: bool | None = None,
) -> CubicPackage:
    """The cubic-EOS package a stream falls back to when no ``model`` is given.

    Args:
        components: Component names, in order.
        eos: Cubic equation of state.
        kij: Binary interaction matrix, instead of the database's.
        use_database_kij: Whether to use the database's interaction parameters, which are
            zero for a pair that it lacks. ``None`` uses them for Peng-Robinson and SRK.

    Returns:
        The package.

    Raises:
        ValueError: If ``kij`` doesn't have a row and a column for each component.
    """
    from fugacio.thermo.provenance import FITTED_KIJ, database_evidence

    count = len(components)
    if kij is not None and jnp.shape(kij) != (count, count):
        raise ValueError(f"kij must have shape ({count}, {count}), got {jnp.shape(kij)}")

    method = _CUBIC_METHODS.get(eos.name, "custom")
    from_database = method in FITTED_KIJ if use_database_kij is None else use_database_kij
    explicit = kij is not None
    if from_database and not explicit:
        kij = kij_from_database(list(components))
    tc, pc, omega, _, cp = _resolve(tuple(components))
    return replace(
        cubic_package(tc, pc, omega, cp, kij=kij, eos=eos),
        component_names=tuple(get(c).name for c in components),
        evidence=database_evidence(
            tuple(components),
            method,
            use_database_kij=from_database,
            explicit_kij=explicit,
        ),
    )


@lru_cache(maxsize=128)
def _named_package(components: tuple[str, ...], method: str) -> PropertyPackage:
    """Build a package by name once, with concrete constants even inside a trace."""
    from fugacio.sim.models import package_for

    with jax.ensure_compile_time_eval():
        return package_for(components, method)


def resolve_package(components: Sequence[str], model: Model = None) -> PropertyPackage:
    """Pick the property package a unit should use for ``components``.

    Args:
        components: Component names, in the stream's order.
        model: A property package, or the name of a method such as ``"nrtl"``, which
            means ``package_for(components, "nrtl")``. ``None`` is Peng-Robinson.

    Returns:
        The package.

    Raises:
        TypeError: if ``model`` is neither a property package nor a name.
        ValueError: if the method is unknown, or the package's components don't match
            the stream's.
        KeyError: if the method lacks parameters for the components.
    """
    if isinstance(model, str):
        return _named_package(tuple(components), model)
    if model is not None and not isinstance(model, PropertyPackage):
        raise TypeError(
            f"unsupported thermodynamic model {type(model).__name__}; pass a method name such "
            "as 'nrtl', or a package from fugacio.sim.package_for"
        )
    pkg = default_package(components) if model is None else model
    if pkg.n_components != len(components):
        raise ValueError(
            f"property package describes {pkg.n_components} components but the stream has "
            f"{len(components)} ({', '.join(components)})"
        )
    names = getattr(pkg, "component_names", ())
    if names and tuple(get(c).name for c in components) != names:
        raise ValueError(
            f"property package component order {names} does not match stream {tuple(components)}; "
            "reorder the stream or rebuild the package"
        )
    return pkg


def _composition(n: Array) -> Array:
    """Finite trial composition even for an absent or empty phase."""
    total = jnp.sum(n)
    return jnp.where(total > 0.0, n / jnp.where(total > 0, total, 1.0), jnp.ones_like(n) / n.size)


def _share(vapor_n: Array, total: Array) -> Array:
    """Vapor fraction, or zero for an empty stream, with a finite derivative either way."""
    flows = total > 0.0
    return jnp.where(flows, jnp.sum(vapor_n) / jnp.where(flows, total, 1.0), 0.0)


def _split_property(stream: Stream, vapor_n: Array, pkg: PropertyPackage, prop: str) -> Array:
    """Evaluate a molar property of a stream whose vapor holds ``vapor_n`` (mol/s)."""
    nl = stream.n - vapor_n
    beta = _share(vapor_n, stream.total)
    fn = getattr(pkg, prop)

    def liquid(_: None) -> Array:
        return fn(stream.t, stream.p, _composition(nl), phase="liquid")

    def vapor(_: None) -> Array:
        return fn(stream.t, stream.p, _composition(vapor_n), phase="vapor")

    def both(_: None) -> Array:
        return (1.0 - beta) * liquid(None) + beta * vapor(None)

    index = jnp.where(beta <= 0.0, 0, jnp.where(beta >= 1.0, 2, 1)).astype(jnp.int32)
    return jax.lax.switch(index, [liquid, both, vapor], None)


@partial(compile_kernel, static_argnames=("prop",))
def _stream_property(stream: Stream, pkg: PropertyPackage, prop: str) -> Array:
    """Evaluate a preserved phase split or resolve an unspecified PT state."""
    z = _composition(stream.n)

    def resolved(_: None) -> Array:
        return _split_property(stream, jnp.asarray(stream.vapor_n), pkg, prop)

    def unspecified(_: None) -> Array:
        return getattr(pkg, "mixture_" + prop)(stream.t, stream.p, z)

    # No vapor flow doesn't make an empty stream a liquid.
    known = stream.phase_known & (stream.total > 0.0)
    return jax.lax.cond(known, resolved, unspecified, None)


def molar_enthalpy(stream: Stream, *, model: Model = None) -> Array:
    """Molar enthalpy of the stream (J/mol), relative to the package's reference.

    Args:
        stream: The stream.
        model: Property package. ``None`` means Peng-Robinson over the stream's components.

    Returns:
        Enthalpy (J/mol).
    """
    return _stream_property(stream, resolve_package(stream.components, model), "enthalpy")


def molar_entropy(stream: Stream, *, model: Model = None) -> Array:
    """Molar entropy of the stream (J/mol/K), relative to the package's reference.

    The first trace of an absent component changes the entropy of mixing infinitely fast.
    The derivative with respect to its flow leaves that term out.

    Args:
        stream: The stream.
        model: Property package. ``None`` means Peng-Robinson over the stream's components.

    Returns:
        Entropy (J/mol/K).
    """
    return _stream_property(stream, resolve_package(stream.components, model), "entropy")


def molar_volume(stream: Stream, *, model: Model = None) -> Array:
    """Two-phase-aware molar volume of the stream (m^3/mol).

    Args:
        stream: The stream.
        model: Property package. ``None`` means Peng-Robinson over the stream's components.

    Returns:
        Molar volume (m^3/mol).
    """
    return _stream_property(stream, resolve_package(stream.components, model), "volume")


@compile_kernel
def _vapor_fraction(stream: Stream, pkg: PropertyPackage) -> Array:
    return jax.lax.cond(
        stream.phase_known,
        lambda _: _share(jnp.asarray(stream.vapor_n), stream.total),
        lambda _: pkg.flash_pt(stream.t, stream.p, _composition(stream.n)).beta,
        None,
    )


def vapor_fraction(stream: Stream, *, model: Model = None) -> Array:
    """Molar vapor fraction: the retained inventory, else the equilibrium at ``(T, P)``.

    Args:
        stream: The stream.
        model: Property package. ``None`` means Peng-Robinson over the stream's components.

    Returns:
        Vapor fraction, from 0 to 1.
    """
    return _vapor_fraction(stream, resolve_package(stream.components, model))


def enthalpy_flow(stream: Stream, *, model: Model = None) -> Array:
    """Total enthalpy flow of the stream (W = J/s).

    Args:
        stream: The stream.
        model: Property package. ``None`` means Peng-Robinson over the stream's components.

    Returns:
        Enthalpy flow (W).
    """
    return stream.total * molar_enthalpy(stream, model=model)


def _phase_enthalpy_flow(product: Stream, phase: str, pkg: PropertyPackage) -> Array:
    """Enthalpy flow (W) of a product that's known to be one phase, which may be absent."""
    return jax.lax.cond(
        product.total > 0.0,
        lambda s: s.total * pkg.enthalpy(s.t, s.p, _composition(s.n), phase=phase),
        lambda s: jnp.asarray(0.0),
        product,
    )


def entropy_flow(stream: Stream, *, model: Model = None) -> Array:
    """Total entropy flow of the stream (W/K).

    See `molar_entropy` about the derivative with respect to an absent component.

    Args:
        stream: The stream.
        model: Property package. ``None`` means Peng-Robinson over the stream's components.

    Returns:
        Entropy flow (W/K).
    """
    return stream.total * molar_entropy(stream, model=model)


def volumetric_flow(stream: Stream, *, model: Model = None) -> Array:
    """Actual volumetric flow of the stream at its state (m^3/s).

    Args:
        stream: The stream.
        model: Property package. ``None`` means Peng-Robinson over the stream's components.

    Returns:
        Flow (m^3/s).
    """
    return stream.total * molar_volume(stream, model=model)


def molar_mass(stream: Stream) -> Array:
    """Mole-fraction-averaged molar mass of the stream (g/mol).

    Args:
        stream: The stream.

    Returns:
        Molar mass (g/mol).
    """
    _, _, _, mw, _ = _resolve(stream.components)
    return jnp.sum(_composition(stream.n) * mw)


def mass_flow(stream: Stream) -> Array:
    """Total mass flow of the stream (kg/s).

    Args:
        stream: The stream.

    Returns:
        Flow (kg/s).
    """
    _, _, _, mw, _ = _resolve(stream.components)
    return jnp.sum(stream.n * mw) * 1.0e-3


# --------------------------------------------------------------------------- #
# Volumetric and transport properties at the stream state
# --------------------------------------------------------------------------- #


def _names(stream: Stream) -> list[str]:
    return list(stream.components)


def liquid_density(stream: Stream) -> Array:
    """Saturated-liquid mass density at the stream's ``T`` and composition (kg/m^3).

    A dissolved gas counts with the volume of its liquid at a lower temperature
    (`fugacio.thermo.correlations.liquid_mixture_temperatures`). The result is NaN
    if the mixture itself is above its estimated critical temperature.

    Args:
        stream: The stream.

    Returns:
        Density (kg/m^3).
    """
    return _liquid_density(_names(stream), stream.t, _composition(stream.n))


def vapor_density(stream: Stream, *, model: Model = None) -> Array:
    """Vapor mass density on the package's vapor branch at the stream's ``(T, P)`` (kg/m^3).

    Args:
        stream: The stream.
        model: Property package. ``None`` means Peng-Robinson over the stream's components.

    Returns:
        Density (kg/m^3).
    """
    pkg = resolve_package(stream.components, model)
    volume = pkg.volume(stream.t, stream.p, _composition(stream.n), phase="vapor")
    return molar_mass(stream) * 1.0e-3 / volume


def liquid_volumetric_flow(stream: Stream) -> Array:
    """Volumetric flow if the stream is all liquid (m^3/s).

    Args:
        stream: The stream.

    Returns:
        Flow (m^3/s).
    """
    return mass_flow(stream) / liquid_density(stream)


def vapor_volumetric_flow(stream: Stream, *, model: Model = None) -> Array:
    """Volumetric flow if the stream is all vapor (m^3/s).

    Args:
        stream: The stream.
        model: Property package. ``None`` means Peng-Robinson over the stream's components.

    Returns:
        Flow (m^3/s).
    """
    return mass_flow(stream) / vapor_density(stream, model=model)


def liquid_viscosity(stream: Stream) -> Array:
    """Liquid-mixture viscosity at the stream's ``T`` (Pa*s), Grunberg-Nissan.

    Args:
        stream: The stream.

    Returns:
        Viscosity (Pa*s).
    """
    return _liquid_mu(_names(stream), stream.t, _composition(stream.n))


def vapor_viscosity(stream: Stream) -> Array:
    """Dilute-gas mixture viscosity at the stream's ``T`` (Pa*s), Wilke.

    Args:
        stream: The stream.

    Returns:
        Viscosity (Pa*s).
    """
    return _gas_mu(_names(stream), stream.t, _composition(stream.n))


def liquid_thermal_conductivity(stream: Stream) -> Array:
    """Liquid-mixture thermal conductivity at the stream's ``T`` (W/m/K), DIPPR9H.

    Args:
        stream: The stream.

    Returns:
        Thermal conductivity (W/m/K).
    """
    return _liquid_k(_names(stream), stream.t, _composition(stream.n))


def vapor_thermal_conductivity(stream: Stream) -> Array:
    """Gas-mixture thermal conductivity at the stream's ``T`` (W/m/K), Wassiljewa.

    Args:
        stream: The stream.

    Returns:
        Thermal conductivity (W/m/K).
    """
    return _gas_k(_names(stream), stream.t, _composition(stream.n))


def surface_tension(stream: Stream) -> Array:
    """Liquid-mixture surface tension at the stream's ``T`` (N/m).

    Args:
        stream: The stream.

    Returns:
        Surface tension (N/m).
    """
    return _surface_tension(_names(stream), stream.t, _composition(stream.n))


def column_diameter_for(
    vapor: Stream,
    liquid: Stream | None = None,
    *,
    k_drum: ArrayLike = 0.07,
    flooding: ArrayLike = 0.8,
    model: Model = None,
) -> Array:
    """Souders-Brown column/drum diameter sized from the actual stream states (m).

    The vapor density, molar mass, and flow come from ``vapor``; the liquid
    density from ``liquid`` (defaulting to the vapor stream's composition at
    its own temperature, the saturated-liquid view of the same material, a
    sensible drum approximation).

    Args:
        vapor: Vapor stream.
        liquid: Liquid stream, if there is one.
        k_drum: Souders-Brown capacity factor (m/s).
        flooding: Design velocity as a fraction of the flooding velocity.
        model: Property package for the vapor density.

    Returns:
        Diameter (m).
    """
    rho_v = vapor_density(vapor, model=model)
    rho_l = liquid_density(liquid if liquid is not None else vapor)
    return column_diameter(
        vapor.total,
        rho_v,
        rho_l,
        molar_mass=molar_mass(vapor) * 1.0e-3,
        k_drum=k_drum,
        flooding=flooding,
    )
