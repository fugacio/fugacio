"""Property packages: one object that owns phase equilibrium *and* energy.

A process simulator needs two things from its thermodynamics: "what splits?"
(fugacities, K-values, flashes) and "how much energy?" (enthalpy, entropy,
volume). A `PropertyPackage` answers both through one interface that every
energy-balanced unit operation, the rigorous column, and the equation-oriented
engine consume. It is implemented for all four method classes Fugacio carries:

* `CubicPackage`: phi-phi on a cubic EOS (PR, SRK, RK, vdW), the default;
* `GammaPhiPackage`: an activity-coefficient liquid (NRTL, UNIQUAC, Wilson,
  UNIFAC, ...) with an ideal or EOS vapor. Its liquid enthalpy is the pure-liquid
  enthalpies plus the *excess enthalpy* obtained by automatic differentiation of
  the excess Gibbs energy (Gibbs-Helmholtz), so heat of mixing comes for free and
  stays consistent with the activity coefficients themselves;
* `SAFTPackage`: PC-SAFT with Wertheim association, residual properties from the
  temperature derivatives of the residual Helmholtz energy;
* `HelmholtzPackage`: a pure reference fluid (IAPWS-95 water, Span-Wagner CO2,
  ...) wrapped as a one-component package, so steam and refrigerant loops can be
  simulated with reference-grade properties inside the same flowsheet engine.

**One contract for every package.** Each iterative calculation has a checked
``*_with_info`` method returning the best state and a
`fugacio.thermo.diagnostics.SolveReport`: ``flash_pt_with_info``,
``bubble_pressure_with_info``, ``dew_pressure_with_info``,
``bubble_temperature_with_info``, ``dew_temperature_with_info``,
``flash_ph_with_info``, and ``flash_ps_with_info``. The matching value-only
method returns NaN whenever that report fails, so a failed or out-of-domain
solve never returns a finite number. ``stability`` runs the shared tangent-plane
search (`fugacio.thermo.stability`) on the package's own fugacity branches.

A new thermodynamic method plugs into the whole engine by subclassing
`_PackageBase` and implementing the single-phase primitives (``ln_phi``,
``enthalpy``, ``entropy``, ``volume``) and ``n_components``; every other method, including a generic
flash, saturation solves, stability, and energy flashes, is derived from them
and may be overridden with a faster specialized solver. Packages are registered
JAX pytrees whose model parameters are differentiable leaves, so a flowsheet
built on any of them is differentiable with respect to the thermodynamic
parameters as well as the operating conditions.

Enthalpy and entropy are relative to the ideal-gas reference at ``T_REF`` /
``P_REF``, except for `HelmholtzPackage`, whose reference is the one built into
the published formulation. Only differences are physical, and any consistent
reference cancels in a balance, so don't mix packages with different
references across one energy balance.
"""

from __future__ import annotations

import functools
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, ClassVar, NamedTuple, Protocol, runtime_checkable

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array, lax

from fugacio.thermo._kernel import compile_kernel
from fugacio.thermo._saturation import SaturationSeed, solve_saturation
from fugacio.thermo._shapes import require_fractions, require_scalar
from fugacio.thermo.activity.models import ActivityModel
from fugacio.thermo.constants import P_REF, R
from fugacio.thermo.departure import residual_properties
from fugacio.thermo.diagnostics import (
    SolveReport,
    SolveStatus,
    nan_unless_converged,
    residual_report,
    with_status,
)
from fugacio.thermo.energy import EnergyFlashResult, locate_temperature
from fugacio.thermo.eos import PR, CubicEOS, is_vapor, ln_phi_mixture, molar_volume
from fugacio.thermo.equilibrium import (
    FlashResult,
    FlashSolveResult,
    SaturationResult,
    SaturationSolveResult,
    flash_pt_with_info,
    input_report,
    phase_compositions,
    saturation_seed,
    solve_flash,
    wilson_k,
)
from fugacio.thermo.gammaphi import (
    bubble_pressure_gamma_with_info,
    bubble_temperature_gamma_with_info,
    default_temperature_bracket,
    dew_pressure_gamma_with_info,
    dew_temperature_gamma_with_info,
    flash_pt_gamma_with_info,
    reference_domain,
    reference_temperature_bracket,
    vapor_pressure_limit,
)
from fugacio.thermo.helmholtz.fluids import HelmholtzFluid, in_published_range
from fugacio.thermo.helmholtz.props import ln_fugacity_coefficient as _hf_ln_phi
from fugacio.thermo.helmholtz.props import phase_properties
from fugacio.thermo.helmholtz.saturation import (
    T_SAT_MAX_FRACTION,
    saturation_pressure_with_info,
    saturation_temperature_with_info,
)
from fugacio.thermo.helmholtz.states import density_tp, inverse_state
from fugacio.thermo.ideal import (
    CpCoeffs,
    enthalpy_ig,
    enthalpy_ig_mixture,
    entropy_ig,
    entropy_ig_mixture,
)
from fugacio.thermo.implicit import (
    bracketed_root_with_info,
    gate_derivative,
    gate_tree,
    implicit_solution,
)
from fugacio.thermo.provenance import PackageEvidence
from fugacio.thermo.reference import (
    ln_liquid_reference_fugacity,
    pure_liquid_volumes,
)
from fugacio.thermo.saft.equilibrium import (
    flash_pt_saft_with_info,
)
from fugacio.thermo.saft.parameters import SaftParameters
from fugacio.thermo.saft.properties import PhaseState, phase_state
from fugacio.thermo.stability import (
    StabilityResult,
    enrichment_starts,
    feed_potentials,
    tpd_search,
)
from fugacio.thermo.vapor_pressure import VaporPressure, given_or_estimated

ArrayLike = Array | float
LnPhiFn = Callable[[Array], Array]

#: Vapor fractions closer than this to 0 or 1 are treated as single-phase when a
#: bulk property is differentiated (so the absent phase is never differentiated).
_SINGLE_PHASE_EPS = 1.0e-9
#: Largest scaled error of an energy flash that's accepted.
_ENERGY_TOLERANCE = 1.0e-7

#: The scaled error at which the vapor fraction of a boiling fluid is exact enough, and the
#: most steps to get there. A nearly pure fluid needs about five.
_BOILING_TOLERANCE = 1.0e-10
_BOILING_STEPS = 40

#: Whether each of two phases is a vapor, where the liquid comes first.
_BOTH = np.array([False, True])

#: Solve methods that run through a compiled kernel (see `_compiled`). The
#: value-only wrappers (``flash_pt``, ``bubble_pressure``, ...) aren't listed:
#: they call these kernels and mask a failure, and compiling them separately
#: would compile each nested solve a second time.
_COMPILED_METHODS = (
    "flash_pt_with_info",
    "stability",
    "bubble_pressure_with_info",
    "dew_pressure_with_info",
    "bubble_temperature_with_info",
    "dew_temperature_with_info",
    "mixture_enthalpy",
    "mixture_entropy",
    "mixture_volume",
    "flash_ph_with_info",
    "flash_ps_with_info",
    "flash_tv",
)

_KERNELS: dict[tuple[Any, ...], Any] = {}


def _strip_weak_type(value: Any) -> Any:
    return jnp.asarray(value, dtype=jnp.asarray(value).dtype)


def _check_state(values: Sequence[Any], named: Mapping[str, Any]) -> None:
    """Check that a temperature, a pressure, and the like are single numbers."""
    for value in values:
        require_scalar("a temperature, pressure, enthalpy, or entropy", value)
    for name in ("t", "p", "h", "s"):
        if name in named:
            require_scalar(name, named[name])


def _check_composition(pkg: Any, args: Sequence[Any], kwargs: dict[str, Any]) -> None:
    """Explain a composition of the wrong length before the calculation trips over it."""
    composition = next((kwargs[name] for name in ("z", "x", "y") if name in kwargs), None)
    if composition is None and args:
        *args, composition = args  # every compiled method takes it last
    _check_state(args, kwargs)
    if composition is not None:
        require_fractions("the composition", composition, pkg.n_components, pkg.component_names)


#: Methods that evaluate one phase, whose compositions follow the temperature and pressure.
_PHASE_METHODS = (
    "ln_phi",
    "enthalpy",
    "entropy",
    "volume",
    "gibbs",
    "heat_capacity",
    "fugacity_and_z",
    "in_domain",
    "k_values",
    "k_seed",
)


def _sized(method: Callable[..., Any]) -> Callable[..., Any]:
    """Check the shape of the state, which could broadcast to a wrong answer."""

    @functools.wraps(method)
    def call(self: Any, *args: Any, **kwargs: Any) -> Any:
        _check_state(args[:2], kwargs)
        for value in (*args[2:], *(kwargs[name] for name in ("x", "y", "z") if name in kwargs)):
            require_fractions("the composition", value, self.n_components, self.component_names)
        return method(self, *args, **kwargs)

    return call


def _compiled(method: Callable[..., Any]) -> Callable[..., Any]:
    """Evaluate a package method through a compiled kernel cached per method and options.

    The package and the state arguments are dynamic, so every package with the
    same structure (class, component count, static settings) shares one
    compilation, and a new state or new parameter values reuse it. Array
    keyword options stay dynamic; other options (tolerances, iteration caps)
    are part of the cache key. A package that isn't a registered pytree runs
    eagerly, as does a call with an unhashable option.
    """

    @functools.wraps(method)
    def call(self: Any, *args: Any, **kwargs: Any) -> Any:
        _check_composition(self, args, kwargs)
        if not _is_pytree(self):
            return method(self, *args, **kwargs)
        dynamic = {
            k: v for k, v in kwargs.items() if isinstance(v, Array | np.ndarray | jax.core.Tracer)
        }
        static = tuple(sorted((k, v) for k, v in kwargs.items() if k not in dynamic))
        key = (method, static)
        try:
            kernel = _KERNELS.get(key)
        except TypeError:
            return method(self, *args, **kwargs)
        if kernel is None:
            fixed = dict(static)

            def run(pkg: Any, positional: tuple[Any, ...], named: dict[str, Any]) -> Any:
                return method(pkg, *positional, **named, **fixed)

            kernel = _KERNELS.setdefault(key, compile_kernel(run))
        positional = tuple(jnp.asarray(a, dtype=float) for a in args)
        pkg, named = jax.tree_util.tree_map(_strip_weak_type, (self, dynamic))
        return kernel(pkg, positional, named)

    return call


class EnergySolveResult(NamedTuple):
    """A PH/PS flash state and its independently verified solve report."""

    value: EnergyFlashResult
    report: SolveReport


@runtime_checkable
class PropertyPackage(Protocol):
    """Structural type of a property package (equilibrium + energy + volume).

    Implementations bundle their component constants and model parameters, so
    callers pass only the state ``(T, P, composition)``. ``phase`` is
    ``"liquid"`` or ``"vapor"`` and selects the phase branch to evaluate.
    Subclassing `_PackageBase` supplies every derived method.
    """

    @property
    def component_names(self) -> tuple[str, ...]:
        """Canonical component names, in the package's composition order."""
        ...

    @property
    def evidence(self) -> PackageEvidence:
        """Parameter provenance and the observed ranges behind the package."""
        ...

    @property
    def n_components(self) -> int:
        """Number of components the package describes."""
        ...

    def signature(self) -> tuple[Any, ...]:
        """Hashable description of the package *structure* (not its values)."""
        ...

    def ln_phi(self, t: ArrayLike, p: ArrayLike, x: Array, *, phase: str) -> Array:
        """Log fugacity coefficients ``ln phi_i`` of the phase at ``(T, P, x)``."""
        ...

    def enthalpy(self, t: ArrayLike, p: ArrayLike, x: Array, *, phase: str) -> Array:
        """Single-phase molar enthalpy (J/mol)."""
        ...

    def entropy(self, t: ArrayLike, p: ArrayLike, x: Array, *, phase: str) -> Array:
        """Single-phase molar entropy (J/mol/K)."""
        ...

    def volume(self, t: ArrayLike, p: ArrayLike, x: Array, *, phase: str) -> Array:
        """Single-phase molar volume (m^3/mol)."""
        ...

    def ln_phi_function(self, t: ArrayLike, p: ArrayLike, *, phase: str) -> LnPhiFn:
        """A composition-only ``ln phi`` at fixed ``(T, P)`` for repeated trial evaluations."""
        ...

    def in_domain(self, t: ArrayLike, p: ArrayLike, z: Array) -> Array:
        """Whether the model is defined for the components present at ``(T, P)``."""
        ...

    def k_values(self, t: ArrayLike, p: ArrayLike, x: Array, y: Array) -> Array:
        """Equilibrium ratios ``K_i = phi_i^L(x) / phi_i^V(y)``."""
        ...

    def k_seed(self, t: ArrayLike, p: ArrayLike, x: Array) -> Array:
        """Composition-light K-value estimate used to initialize solvers."""
        ...

    def flash_pt_with_info(self, t: ArrayLike, p: ArrayLike, z: Array) -> FlashSolveResult:
        """Isothermal-isobaric vapor-liquid flash and its report."""
        ...

    def flash_pt(self, t: ArrayLike, p: ArrayLike, z: Array) -> FlashResult:
        """Isothermal-isobaric flash; NaN on failure."""
        ...

    def stability(self, t: ArrayLike, p: ArrayLike, z: Array) -> StabilityResult:
        """Tangent-plane stability of feed ``z`` at ``(T, P)``."""
        ...

    def bubble_pressure_with_info(self, t: ArrayLike, x: Array) -> SaturationSolveResult:
        """Bubble pressure and incipient vapor at fixed ``T``, ``x``, with a report."""
        ...

    def bubble_pressure(self, t: ArrayLike, x: Array) -> SaturationResult:
        """Bubble pressure and incipient vapor ``(P, y)``; NaN on failure."""
        ...

    def dew_pressure_with_info(self, t: ArrayLike, y: Array) -> SaturationSolveResult:
        """Dew pressure and incipient liquid at fixed ``T``, ``y``, with a report."""
        ...

    def dew_pressure(self, t: ArrayLike, y: Array) -> SaturationResult:
        """Dew pressure and incipient liquid ``(P, x)``; NaN on failure."""
        ...

    def bubble_temperature_with_info(
        self,
        p: ArrayLike,
        x: Array,
        *,
        t_min: ArrayLike | None = None,
        t_max: ArrayLike | None = None,
    ) -> SaturationSolveResult:
        """Bubble temperature and incipient vapor at fixed ``P``, ``x``, with a report."""
        ...

    def bubble_temperature(
        self,
        p: ArrayLike,
        x: Array,
        *,
        t_min: ArrayLike | None = None,
        t_max: ArrayLike | None = None,
    ) -> SaturationResult:
        """Bubble temperature and incipient vapor ``(T, y)``; NaN on failure."""
        ...

    def dew_temperature_with_info(
        self,
        p: ArrayLike,
        y: Array,
        *,
        t_min: ArrayLike | None = None,
        t_max: ArrayLike | None = None,
    ) -> SaturationSolveResult:
        """Dew temperature and incipient liquid at fixed ``P``, ``y``, with a report."""
        ...

    def dew_temperature(
        self,
        p: ArrayLike,
        y: Array,
        *,
        t_min: ArrayLike | None = None,
        t_max: ArrayLike | None = None,
    ) -> SaturationResult:
        """Dew temperature and incipient liquid ``(T, x)``; NaN on failure."""
        ...

    def mixture_enthalpy(self, t: ArrayLike, p: ArrayLike, z: Array) -> Array:
        """Two-phase-aware molar enthalpy of a feed ``z`` at ``(T, P)`` (J/mol)."""
        ...

    def mixture_entropy(self, t: ArrayLike, p: ArrayLike, z: Array) -> Array:
        """Two-phase-aware molar entropy of a feed ``z`` at ``(T, P)`` (J/mol/K)."""
        ...

    def mixture_volume(self, t: ArrayLike, p: ArrayLike, z: Array) -> Array:
        """Two-phase-aware molar volume of a feed ``z`` at ``(T, P)`` (m^3/mol)."""
        ...

    def flash_ph_with_info(
        self,
        p: ArrayLike,
        h: ArrayLike,
        z: Array,
        *,
        t_init: ArrayLike = ...,
        t_min: float = ...,
        t_max: float = ...,
        tol: float = ...,
        max_iter: int = ...,
    ) -> EnergySolveResult:
        """Isenthalpic flash with an independent energy and equilibrium report."""
        ...

    def flash_ph(self, p: ArrayLike, h: ArrayLike, z: Array, **options: Any) -> EnergyFlashResult:
        """Isenthalpic flash; NaN on failure."""
        ...

    def flash_ps_with_info(
        self,
        p: ArrayLike,
        s: ArrayLike,
        z: Array,
        *,
        t_init: ArrayLike = ...,
        t_min: float = ...,
        t_max: float = ...,
        tol: float = ...,
        max_iter: int = ...,
    ) -> EnergySolveResult:
        """Isentropic flash with an independent entropy and equilibrium report."""
        ...

    def flash_ps(self, p: ArrayLike, s: ArrayLike, z: Array, **options: Any) -> EnergyFlashResult:
        """Isentropic flash; NaN on failure."""
        ...


class _BulkState(NamedTuple):
    """An equilibrium state at ``(T, P, z)`` and one bulk property, without derivatives.

    ``regime`` is 0 for a liquid, 1 for two phases, and 2 for a vapor. ``imbalance`` is
    the largest error of the equilibrium equations ``ln K = ln phi^L - ln phi^V``.
    """

    flash: FlashResult
    regime: Array
    liquid: Array
    vapor: Array
    value: Array
    imbalance: Array
    solved: Array


def _energy_scale(target: ArrayLike, prop: str) -> Array:
    """The size that an error of a molar enthalpy or entropy is compared with."""
    return jnp.maximum(jnp.abs(target), 1e4 if prop == "enthalpy" else 10.0)


def _detached(tree: Any) -> Any:
    """``tree`` with every array leaf cut off from differentiation.

    Stopping only a solver's output is too late for eager linearization: its implicit
    rule can already have assembled a Jacobian. An opaque custom package passes through.
    """
    return jax.tree_util.tree_map(
        lambda value: (
            lax.stop_gradient(value) if isinstance(value, Array | jax.core.Tracer) else value
        ),
        tree,
    )


def _phase_classification(pkg: Any, t: ArrayLike, p: ArrayLike, z: Array) -> FlashResult:
    """Flash without tracing its derivative, to locate the phase regime."""
    package, temperature, pressure, composition = _detached((pkg, t, p, z))
    return lax.stop_gradient(package.flash_pt(temperature, pressure, composition))


def _is_pytree(pkg: Any) -> bool:
    """Whether a package is a registered pytree of array leaves.

    Such a package can cross a compilation boundary and its parameters are
    differentiable. A package holding an opaque leaf (an unregistered activity
    model, say) is evaluated eagerly instead.
    """
    leaves = jax.tree_util.tree_leaves(pkg)
    if len(leaves) == 1 and leaves[0] is pkg:
        return False
    return all(
        isinstance(leaf, Array | np.ndarray | np.generic | float | int | jax.core.Tracer)
        for leaf in leaves
    )


def _checked_energy_flash(
    pkg: Any, result: EnergyFlashResult, p: ArrayLike, target: ArrayLike, z: Array, prop: str
) -> EnergySolveResult:
    """Attach the report of an energy flash, and gate its derivatives with it."""
    report = energy_flash_report(pkg, result, p, target, z, prop=prop)
    return EnergySolveResult(gate_tree(result, report.converged, (pkg, p, target, z)), report)


def _heat_capacity(pkg: Any) -> CpCoeffs:
    """The ideal-gas heat capacities behind a package's enthalpy and entropy.

    Raises:
        ValueError: If the package was built without them.
    """
    if pkg.cp is None:
        from fugacio.thermo.components import get, names

        database = set(names())
        missing = [n for n in pkg.component_names if n in database and get(n).cp_ig is None]
        whose = f" of {', '.join(missing)}" if missing else ""
        raise ValueError(
            "this calculation needs an enthalpy or entropy, but the ideal-gas heat capacity"
            f"{whose} is unknown; phase equilibrium and volumes still work"
        )
    return pkg.cp


def _boil(
    pkg: Any,
    p: Array,
    z: Array,
    start: tuple[Array, Array, Array],
    prop: str | None,
    specify: Callable[[Array, Array], tuple[Array, Array]],
    missed: Array,
) -> tuple[Array, FlashResult, Array, Array, Array]:
    """Solve for a boiling state with the vapor fraction as an unknown of its own.

    A nearly pure fluid, or an azeotrope, boils over a range too narrow for the temperature
    to say how much of it is vapor. A step takes the vapor fraction from the specification
    and ``ln K`` from the fugacities, and corrects the temperature by Newton's method on the
    material balance, with the slope of the package's estimated K-values. A pure fluid is
    the limit ``K = 1``.

    Args:
        pkg: Property package, detached from differentiation.
        p: Pressure (Pa).
        z: Overall mole fractions, shape ``(n,)``.
        start: Temperature close to the boiling range (K), vapor fraction, and ``ln K``.
        prop: Property of the phases that the specification depends on, if any.
        specify: Maps a vapor fraction and that property of the liquid and the vapor to the
            fraction to use next and the error of the specification.
        missed: Error of the state to start from. If it's small, nothing runs.

    Returns:
        The temperature, the split, the property of both phases, the largest error,
        which is infinite if nothing ran or the two phases are the same, and the number of
        steps.
    """

    def step(t: Array, beta: Array, ln_k: Array) -> tuple[Any, Any]:
        k = jnp.exp(ln_k)
        x, y = phase_compositions(z, k, beta)
        unbalanced = jnp.abs(jnp.sum(y) - jnp.sum(x))
        split = FlashResult(beta, x / jnp.sum(x), y / jnp.sum(y), k)
        props = ("z",) if prop is None else ("z", prop)
        ln_phi, (z_, *values) = pkg._phases(t, p, jnp.stack([split.x, split.y]), _BOTH, props)
        gap = ln_phi[0] - ln_phi[1]
        kept = values[0] if values else jnp.zeros(2)
        beta, off = specify(beta, kept)
        error = jnp.max(jnp.append(jnp.abs(gap - ln_k), jnp.maximum(unbalanced, off)))
        _, slope = jax.jvp(lambda t_: jnp.log(pkg.k_seed(t_, p, split.x)), (t,), (jnp.ones(()),))
        k = jnp.exp(gap)
        share = 1.0 + beta * (k - 1.0)
        change = -jnp.sum(z * (k - 1.0) / share) / jnp.sum(slope * z * k / share**2)
        error = jnp.where(jnp.isfinite(error) & (z_[1] > (1.0 + 1e-6) * z_[0]), error, jnp.inf)
        return (t + change, beta, gap + slope * change), (t, split, kept, error)

    def unfinished(carry: tuple) -> Array:
        _, (*_, error), i = carry
        return (error > _BOILING_TOLERANCE) & (i < _BOILING_STEPS)

    def body(carry: tuple) -> tuple:
        following, _, i = carry
        return *step(*following), i + 1

    begin = jnp.where(missed <= _BOILING_TOLERANCE, _BOILING_STEPS, 0)
    nothing = (start[0], FlashResult(start[1], z, z, z), jnp.zeros(2), jnp.asarray(jnp.inf))
    _, found, end = lax.while_loop(unfinished, body, (start, nothing, begin))
    return *found, end - begin


class _PackageBase:
    """Generic machinery shared by every concrete package.

    Subclasses provide the four single-phase primitives (``ln_phi``,
    ``enthalpy``, ``entropy``, ``volume``) and ``n_components``. Everything
    else is derived here from those primitives: a successive-substitution PT
    flash, phi-phi saturation pressures, saturation temperatures on a scanned
    bracket, tangent-plane stability, two-phase-aware bulk properties, and
    energy-specified flashes. Concrete packages override the calculations for
    which they have faster specialized solvers.
    """

    #: Whether one equation of state describes both phases, so that `_state` can take the
    #: kind of phase as a traced value.
    _one_model: ClassVar[bool] = False

    component_names: tuple[str, ...] = ()
    evidence: PackageEvidence = PackageEvidence()

    def __init_subclass__(cls, **kwargs: Any) -> None:
        """Compile the solve methods a subclass defines (see `_compiled`), and check others."""
        super().__init_subclass__(**kwargs)
        for name in _PHASE_METHODS:
            method = cls.__dict__.get(name)
            if method is not None:
                setattr(cls, name, _sized(method))
        for name in _COMPILED_METHODS:
            method = cls.__dict__.get(name)
            if method is not None:
                setattr(cls, name, _compiled(method))

    # -- primitives every subclass must supply ----------------------------- #
    def ln_phi(self, t: ArrayLike, p: ArrayLike, x: Array, *, phase: str) -> Array:
        """Log fugacity coefficients of the phase at ``(T, P, x)``."""
        raise NotImplementedError

    def enthalpy(self, t: ArrayLike, p: ArrayLike, x: Array, *, phase: str) -> Array:
        """Single-phase molar enthalpy (J/mol)."""
        raise NotImplementedError

    def entropy(self, t: ArrayLike, p: ArrayLike, x: Array, *, phase: str) -> Array:
        """Single-phase molar entropy (J/mol/K)."""
        raise NotImplementedError

    def volume(self, t: ArrayLike, p: ArrayLike, x: Array, *, phase: str) -> Array:
        """Single-phase molar volume (m^3/mol)."""
        raise NotImplementedError

    @property
    def n_components(self) -> int:
        """Number of components."""
        raise NotImplementedError

    def signature(self) -> tuple[Any, ...]:
        """Hashable structural description (class name plus static metadata)."""
        return (type(self).__name__, self.n_components, self.component_names)

    # -- hooks with generic defaults ---------------------------------------- #
    def ln_phi_function(self, t: ArrayLike, p: ArrayLike, *, phase: str) -> LnPhiFn:
        """``ln phi`` as a function of composition alone, at fixed ``(T, P)``.

        Stability searches evaluate hundreds of trial compositions; a package
        with composition-independent parts (a gamma-phi liquid reference) caches
        them here.
        """
        return lambda w: self.ln_phi(t, p, w, phase=phase)

    def in_domain(self, t: ArrayLike, p: ArrayLike, z: Array) -> Array:
        """Whether the model is defined for the components present at ``(T, P)``."""
        return jnp.asarray(True)

    def k_values(self, t: ArrayLike, p: ArrayLike, x: Array, y: Array) -> Array:
        """Equilibrium ratios ``K_i = phi_i^L(x) / phi_i^V(y)`` at ``(T, P)``."""
        ln_l = self.ln_phi(t, p, x, phase="liquid")
        ln_v = self.ln_phi(t, p, y, phase="vapor")
        return jnp.exp(ln_l - ln_v)

    def k_seed(self, t: ArrayLike, p: ArrayLike, x: Array) -> Array:
        """Composition-light K-values for initializing flashes and staged solvers.

        Packages with critical constants use the Wilson correlation (a phi-phi
        model evaluated with ``x == y`` returns ``K = 1`` wherever the equation of
        state has a single density root, which is useless for initialization).
        Others use the fugacity-coefficient ratio of the two branches at ``x``.
        """
        tc, pc, omega = (getattr(self, name, None) for name in ("tc", "pc", "omega"))
        if tc is not None and pc is not None and omega is not None:
            return wilson_k(t, p, tc, pc, omega)
        return self.k_values(t, p, x, x)

    def saturation_bracket(self, composition: Array) -> tuple[Array, Array]:
        """Default temperature bracket for saturation solves at ``composition``."""
        tc = getattr(self, "tc", None)
        if tc is not None:
            return default_temperature_bracket(tc, composition)
        return jnp.asarray(150.0), jnp.asarray(700.0)

    def gibbs(self, t: ArrayLike, p: ArrayLike, x: Array, *, phase: str) -> Array:
        """Single-phase molar Gibbs energy ``G = H - T S`` (J/mol)."""
        t_arr = jnp.asarray(t, dtype=float)
        return self.enthalpy(t, p, x, phase=phase) - t_arr * self.entropy(t, p, x, phase=phase)

    def heat_capacity(self, t: ArrayLike, p: ArrayLike, x: Array, *, phase: str) -> Array:
        """Single-phase isobaric heat capacity ``(dH/dT)_P`` by autodiff (J/mol/K)."""
        return jax.grad(lambda tt: self.enthalpy(tt, p, x, phase=phase))(
            jnp.asarray(t, dtype=float)
        )

    # -- PT flash ------------------------------------------------------------ #
    def flash_pt_with_info(
        self, t: ArrayLike, p: ArrayLike, z: Array, *, tol: float = 1e-12, max_iter: int = 300
    ) -> FlashSolveResult:
        """Isothermal-isobaric vapor-liquid flash by successive substitution on ``ln_phi``.

        Seeded from `k_seed`. A single-phase feed collapses onto the trivial
        solution ``K = 1``; its phase is the branch with the lower Gibbs energy.
        """
        z = jnp.asarray(z, dtype=float)
        t_arr, p_arr = jnp.asarray(t, dtype=float), jnp.asarray(p, dtype=float)
        k0 = jnp.clip(lax.stop_gradient(self.k_seed(t_arr, p_arr, z)), 1e-10, 1e10)
        differentiable = _is_pytree(self)

        def phases(theta: Any, x: Array, y: Array) -> tuple[Array, Array, Array]:
            pkg, t_, p_, _ = theta if differentiable else (self, *theta)
            ln_phi, (z_,) = pkg._phases(t_, p_, jnp.stack([x, y]), _BOTH, ("z",))
            return ln_phi[0], ln_phi[1], z_[1]

        def single_phase(*_: Array) -> Array:
            support = z > 0
            ln_z = jnp.log(jnp.where(support, z, 1.0))
            ln_phi, _ = self._phases(t_arr, p_arr, jnp.stack([z, z]), _BOTH)
            g_l, g_v = jnp.sum(jnp.where(support, z * (ln_z + ln_phi), 0.0), axis=1)
            return jnp.where(lax.stop_gradient(g_l <= g_v), 0.0, 1.0)

        theta = (self, t_arr, p_arr, z) if differentiable else (t_arr, p_arr, z)
        solved = solve_flash(phases, theta, z, k0, single_phase, tol=tol, max_iter=max_iter)
        report = with_status(solved.report, ~input_report(t, p, z), SolveStatus.INVALID_INPUT)
        report = with_status(report, ~self.in_domain(t, p, z), SolveStatus.OUT_OF_DOMAIN)
        return FlashSolveResult(gate_tree(solved.value, report.converged, theta), report)

    def flash_pt(self, t: ArrayLike, p: ArrayLike, z: Array) -> FlashResult:
        """Isothermal-isobaric flash; NaN when `flash_pt_with_info` reports failure."""
        solved = self.flash_pt_with_info(t, p, z)
        return nan_unless_converged(solved.value, solved.report)

    # -- phase stability ----------------------------------------------------- #
    def stability(
        self,
        t: ArrayLike,
        p: ArrayLike,
        z: Array,
        *,
        iterations: int = 160,
        tol: float = 1e-7,
    ) -> StabilityResult:
        """Tangent-plane stability of feed ``z`` at ``(T, P)`` on both phase branches.

        The feed is referred to its lower-Gibbs single phase. Trial phases start
        from the feed, the Wilson-like vapor and liquid estimates, and every
        pure-component enrichment, on both the liquid and the vapor branch, so a
        liquid-liquid split is found as reliably as a vapor-liquid one. See
        `fugacio.thermo.stability.tpd_search`.
        """
        z = jnp.asarray(z, dtype=float)
        support = z > 0
        branches = (
            self.ln_phi_function(t, p, phase="liquid"),
            self.ln_phi_function(t, p, phase="vapor"),
        )
        d = feed_potentials(branches, z, support)
        k = jnp.clip(lax.stop_gradient(self.k_seed(t, p, z)), 1e-10, 1e10)
        starts = jnp.concatenate((enrichment_starts(z), (z * k)[None, :], (z / k)[None, :]))
        return tpd_search(branches, d, support, starts, z=z, iterations=iterations, tol=tol)

    # -- saturation points (generic phi-phi) --------------------------------- #
    def fugacity_and_z(
        self, t: ArrayLike, p: ArrayLike, x: Array, *, phase: str
    ) -> tuple[Array, Array]:
        """``ln phi`` and the compressibility factor of one phase branch.

        A package that finds both from one density solve overrides this.
        """
        z = jnp.asarray(p) * self.volume(t, p, x, phase=phase) / (R * jnp.asarray(t))
        return self.ln_phi(t, p, x, phase=phase), z

    def _state(
        self, t: Array, p: Array, x: Array, phase: Any, props: tuple[str, ...]
    ) -> tuple[Array, tuple[Array, ...]]:
        """``ln phi`` of one phase, and its ``z`` (compressibility), enthalpy, or entropy.

        Packages override this to share work between them. One whose ``_one_model`` is set
        also takes ``phase`` as a traced value, which says whether it's a vapor.
        """

        def value(prop: str) -> Array:
            if prop == "z":
                return p * self.volume(t, p, x, phase=phase) / (R * t)
            return getattr(self, prop)(t, p, x, phase=phase)

        return self.ln_phi(t, p, x, phase=phase), tuple(value(prop) for prop in props)

    def _phases(
        self, t: Array, p: Array, w: Array, vapor: np.ndarray, props: tuple[str, ...] = ()
    ) -> tuple[Array, tuple[Array, ...]]:
        """`_state` of several phases, one per row of ``w``.

        If one model describes both kinds of phase, it's compiled once.
        """
        if self._one_model:
            return jax.vmap(lambda x, v: self._state(t, p, x, v, props))(w, jnp.asarray(vapor))
        rows = [
            self._state(t, p, x, "vapor" if v else "liquid", props)
            for x, v in zip(w, vapor, strict=True)
        ]
        return jax.tree_util.tree_map(lambda *parts: jnp.stack(parts), *rows)

    def _present(
        self, t: Array, p: Array, w: Array, regime: Array, props: tuple[str, ...]
    ) -> tuple[Array, tuple[Array, ...]]:
        """`_phases` of a liquid and a vapor. If one of them is absent, both are the other.

        An absent phase may have no root, and its derivative would be NaN.
        """
        if self._one_model:
            vapor = jnp.stack([regime == 2, regime >= 1])
            return jax.vmap(lambda x, v: self._state(t, p, x, v, props))(w, vapor)

        def unless(absent: Array, x: Array, phase: str) -> Any:
            """The state of a phase, or zeros in its place."""

            def state(_: None) -> Any:
                return self._state(t, p, x, phase, props)

            blank = jnp.zeros_like(x), tuple(jnp.zeros(()) for _ in props)
            return lax.cond(absent, lambda _: blank, state, None)

        # One conditional per phase compiles each phase once.
        liquid = unless(regime == 2, w[0], "liquid")
        vapor = unless(regime == 0, w[1], "vapor")
        return jax.tree_util.tree_map(
            lambda a, b: jnp.stack([jnp.where(regime == 2, b, a), jnp.where(regime == 0, a, b)]),
            liquid,
            vapor,
        )

    def _saturation_seed(
        self,
        given: Array,
        feed: Array,
        bracket: tuple[ArrayLike, ArrayLike] | None,
        *,
        bubble: bool,
    ) -> SaturationSeed:
        """Where to start a pressure solve (no ``bracket``) or a temperature solve."""
        tc, pc, omega = (getattr(self, name, None) for name in ("tc", "pc", "omega"))
        if tc is not None and pc is not None and omega is not None:
            return saturation_seed(
                given, feed, tc, pc, omega, bubble=bubble, pressure=bracket is None, bracket=bracket
            )
        t = given if bracket is None else 0.5 * (jnp.asarray(bracket[0]) + jnp.asarray(bracket[1]))
        p = jnp.asarray(1e5) if bracket is None else given
        k = jnp.clip(self.k_seed(t, p, feed), 1e-10, 1e10)
        if bracket is not None:
            return SaturationSeed(t, k, jnp.asarray(bracket[0]), jnp.asarray(bracket[1]))
        scale = jnp.sum(feed * k) if bubble else 1.0 / jnp.sum(feed / k)
        return SaturationSeed(p * scale, k / scale, jnp.asarray(1e3), jnp.asarray(5e8))

    def _saturation(
        self,
        given: ArrayLike,
        feed: Array,
        bracket: tuple[ArrayLike, ArrayLike] | None = None,
        *,
        bubble: bool,
    ) -> SaturationSolveResult:
        """A bubble or dew pressure, or with a temperature ``bracket``, a temperature."""
        given = jnp.asarray(given, dtype=float)
        feed = jnp.asarray(feed, dtype=float)
        params = self if _is_pytree(self) else None

        def fugacity(
            pkg: Any, t: Array, p: Array, w: Array, vapor: np.ndarray
        ) -> tuple[Array, Array]:
            ln_phi, (z,) = (self if pkg is None else pkg)._phases(t, p, w, vapor, ("z",))
            return ln_phi, z

        found, other, report = solve_saturation(
            fugacity,
            params,
            given,
            feed,
            self._saturation_seed(given, feed, bracket, bubble=bubble),
            bubble=bubble,
            pressure=bracket is None,
        )
        t, p = (given, found) if bracket is None else (found, given)
        report = with_status(report, ~self.in_domain(t, p, feed), SolveStatus.OUT_OF_DOMAIN)
        report = with_status(report, ~input_report(given, 1.0, feed), SolveStatus.INVALID_INPUT)
        value = SaturationResult(found, other)
        return SaturationSolveResult(
            gate_tree(value, report.converged, (params, given, feed)), report
        )

    def _bracket(
        self, feed: Array, t_min: ArrayLike | None, t_max: ArrayLike | None
    ) -> tuple[ArrayLike, ArrayLike]:
        lower, upper = self.saturation_bracket(jnp.asarray(feed))
        return (lower if t_min is None else t_min, upper if t_max is None else t_max)

    def bubble_pressure_with_info(self, t: ArrayLike, x: Array) -> SaturationSolveResult:
        """Bubble pressure and incipient vapor at fixed ``T``, ``x``, with a report.

        Substitution and Newton's method on the package's fugacity coefficients,
        with a search for the two-phase envelope if they fail. The report is
        ``TRIVIAL`` or ``INFEASIBLE`` where no bubble point exists.
        """
        return self._saturation(t, x, bubble=True)

    def bubble_pressure(self, t: ArrayLike, x: Array) -> SaturationResult:
        """Bubble pressure and incipient vapor ``(P, y)``; NaN on failure."""
        solved = self.bubble_pressure_with_info(t, x)
        return nan_unless_converged(solved.value, solved.report)

    def dew_pressure_with_info(self, t: ArrayLike, y: Array) -> SaturationSolveResult:
        """Dew pressure and incipient liquid at fixed ``T``, ``y``, with a report.

        Above the critical temperature, a mixture can have two dew pressures.
        This is the lower one.
        """
        return self._saturation(t, y, bubble=False)

    def dew_pressure(self, t: ArrayLike, y: Array) -> SaturationResult:
        """Dew pressure and incipient liquid ``(P, x)``; NaN on failure."""
        solved = self.dew_pressure_with_info(t, y)
        return nan_unless_converged(solved.value, solved.report)

    def bubble_temperature_with_info(
        self,
        p: ArrayLike,
        x: Array,
        *,
        t_min: ArrayLike | None = None,
        t_max: ArrayLike | None = None,
    ) -> SaturationSolveResult:
        """Bubble temperature and incipient vapor at fixed ``P``, ``x``, with a report.

        Solved like `bubble_pressure_with_info`, with the temperature as the
        unknown. It's confined to ``[t_min, t_max]`` (by default
        `saturation_bracket`), and a bracket without a bubble point is reported
        rather than returning an end of it.
        """
        return self._saturation(p, x, self._bracket(x, t_min, t_max), bubble=True)

    def bubble_temperature(
        self,
        p: ArrayLike,
        x: Array,
        *,
        t_min: ArrayLike | None = None,
        t_max: ArrayLike | None = None,
    ) -> SaturationResult:
        """Bubble temperature and incipient vapor ``(T, y)``; NaN on failure."""
        solved = self.bubble_temperature_with_info(p, x, t_min=t_min, t_max=t_max)
        return nan_unless_converged(solved.value, solved.report)

    def dew_temperature_with_info(
        self,
        p: ArrayLike,
        y: Array,
        *,
        t_min: ArrayLike | None = None,
        t_max: ArrayLike | None = None,
    ) -> SaturationSolveResult:
        """Dew temperature and incipient liquid at fixed ``P``, ``y``, with a report."""
        return self._saturation(p, y, self._bracket(y, t_min, t_max), bubble=False)

    def dew_temperature(
        self,
        p: ArrayLike,
        y: Array,
        *,
        t_min: ArrayLike | None = None,
        t_max: ArrayLike | None = None,
    ) -> SaturationResult:
        """Dew temperature and incipient liquid ``(T, x)``; NaN on failure."""
        solved = self.dew_temperature_with_info(p, y, t_min=t_min, t_max=t_max)
        return nan_unless_converged(solved.value, solved.report)

    # -- derived: two-phase-aware bulk properties -------------------------- #
    def _bulk_state(self, t: Array, p: Array, z: Array, prop: str) -> _BulkState:
        """Flash ``z``, and blend the molar property ``prop`` of the phases, detached."""
        solved = self.flash_pt_with_info(t, p, z)
        flash = solved.value
        beta = flash.beta
        regime = jnp.where(
            beta <= _SINGLE_PHASE_EPS, 0, jnp.where(beta >= 1.0 - _SINGLE_PHASE_EPS, 2, 1)
        )
        # A present phase of a single-phase state has the composition of the feed.
        flash = flash._replace(
            x=jnp.where(regime == 0, z, flash.x), y=jnp.where(regime == 2, z, flash.y)
        )
        # Normalized, as in the equations that differentiate this.
        phases = jnp.stack([flash.x / jnp.sum(flash.x), flash.y / jnp.sum(flash.y)])
        both = jnp.where(regime == 1, phases, z)
        liquid, vapor = self._phases(t, p, both, _BOTH, (prop,))[1][0]
        blend = (1.0 - beta) * liquid + beta * vapor
        value = jnp.where(regime == 0, liquid, jnp.where(regime == 2, vapor, blend))
        value = jnp.where(solved.report.converged, value, jnp.nan)
        return _BulkState(
            flash,
            regime,
            liquid,
            vapor,
            value,
            solved.report.residual_norm,
            solved.report.converged,
        )

    @staticmethod
    def _split_equations(
        theta: tuple[Any, ...], regime: Array, u: Array, known: Array, prop: str | None = None
    ) -> tuple[Array, Array]:
        """Equations for ``u = (beta, ln K)``, and the bulk property ``prop`` of the split.

        A single-phase state keeps its ``known`` value. ``theta`` is ``(package, T, P, z)``.
        """
        pkg, t, p, z = theta
        two = regime == 1
        beta, ln_k = jnp.where(two, u[0], 0.5), jnp.where(two, u[1:], 0.0)
        k = jnp.exp(ln_k)
        x, y = phase_compositions(z, k, beta)
        both = jnp.where(two, jnp.stack([x / jnp.sum(x), y / jnp.sum(y)]), z)
        ln_phi, values = pkg._present(t, p, both, regime, () if prop is None else (prop,))
        balance = jnp.sum(z * (k - 1.0) / (1.0 + beta * (k - 1.0)))
        split = jnp.concatenate([balance[None], ln_k - (ln_phi[0] - ln_phi[1])])
        # Where there's one phase, both rows hold it.
        value = (1.0 - beta) * values[0][0] + beta * values[0][1] if values else jnp.zeros(())
        return jnp.where(two, split, u - known), value

    def _parameters(self, *values: Array) -> tuple[tuple[Any, ...], Callable[[Any], Any]]:
        """Differentiable parameters, and a function that restores ``(package, *values)``."""
        if _is_pytree(self):
            return (self, *values), lambda theta: theta
        return values, lambda theta: (self, *theta)

    def _bulk_property(self, t: ArrayLike, p: ArrayLike, z: Array, prop: str) -> Array:
        """Phase-fraction-weighted molar property of the equilibrium mixture at ``(T, P)``.

        A detached flash gives the value. Its derivative, traced only when it's needed, comes
        from one system in the split and the property. A failed flash gives a NaN property.
        """
        theta, restore = self._parameters(
            jnp.asarray(t, dtype=float), jnp.asarray(p, dtype=float), jnp.asarray(z, dtype=float)
        )
        pkg, *point = restore(_detached(theta))
        state = pkg._bulk_state(*point, prop)
        known = jnp.concatenate([state.flash.beta[None], jnp.log(state.flash.k), state.value[None]])
        detached = lax.stop_gradient((state.regime.astype(float), known))

        def equations(u: Array, arguments: Any) -> Array:
            current, (regime, known_) = arguments
            split, value = self._split_equations(
                restore(current), regime.astype(jnp.int32), u[:-1], known_[:-1], prop
            )
            return jnp.concatenate([split, (u[-1] - value)[None]])

        u = implicit_solution(
            equations, lax.stop_gradient(known), (theta, detached), jnp.asarray(True)
        )
        return gate_derivative(u[-1], state.solved, theta)

    def mixture_enthalpy(self, t: ArrayLike, p: ArrayLike, z: Array) -> Array:
        """Molar enthalpy of an equilibrium feed ``z`` at ``(T, P)`` (J/mol of feed).

        Runs the isothermal flash and blends the phase enthalpies by vapor
        fraction, so the latent heat is included automatically; in a single-phase
        region it reduces to that phase's enthalpy.
        """
        return self._bulk_property(t, p, z, "enthalpy")

    def mixture_entropy(self, t: ArrayLike, p: ArrayLike, z: Array) -> Array:
        """Molar entropy of an equilibrium feed ``z`` at ``(T, P)`` (J/mol/K of feed)."""
        return self._bulk_property(t, p, z, "entropy")

    def mixture_volume(self, t: ArrayLike, p: ArrayLike, z: Array) -> Array:
        """Molar volume of an equilibrium feed ``z`` at ``(T, P)`` (m^3/mol of feed)."""
        return self._bulk_property(t, p, z, "volume")

    # -- derived: energy-specified flashes --------------------------------- #
    def _energy_flash(
        self,
        p: ArrayLike,
        target: ArrayLike,
        z: Array,
        prop: str,
        t_init: ArrayLike,
        t_min: ArrayLike,
        t_max: ArrayLike,
        tol: float,
        max_iter: int,
    ) -> EnergySolveResult:
        """Find the temperature, and the split, at which ``prop`` equals ``target``.

        A detached search returns the last state that it evaluated, along with that
        state's own residuals, which grade the result. The derivative comes from one
        system in ``(T, beta, ln K)``, or in ``T`` alone where one phase exists.
        """
        theta, restore = self._parameters(
            jnp.asarray(p, dtype=float),
            jnp.asarray(target, dtype=float),
            jnp.asarray(z, dtype=float),
        )
        pkg, p_, target_, z_ = restore(_detached(theta))
        t_init, t_min, t_max = lax.stop_gradient((t_init, t_min, t_max))

        def evaluate(t: Array) -> tuple[Array, _BulkState]:
            state = pkg._bulk_state(t, p_, z_, prop)
            return state.value - target_, state

        ended, state, _, count = locate_temperature(
            evaluate, t_init, t_min, t_max, tol=tol, max_iter=max_iter
        )
        t, state, steps = pkg._boiling_state(ended, p_, target_, z_, state, prop)
        flash, regime, two_phase = state.flash, state.regime, state.regime == 1
        scale = _energy_scale(target_, prop)
        beta = flash.beta
        closure = (1.0 - beta) * flash.x + beta * flash.y - z_
        checks = [
            jnp.where(two_phase, state.imbalance, 0.0),
            (state.value - target_) / scale,
            jnp.sum(z_) - 1.0,
            jnp.maximum(-beta, 0.0) + jnp.maximum(beta - 1.0, 0.0),
        ]
        report = residual_report(
            jnp.concatenate([closure, jnp.stack(checks)]),
            _ENERGY_TOLERANCE,
            iterations=count + steps,
        )
        # A search for a target that it can't reach stops at a limit: its own or the model's.
        below, above = (1.0 - 1e-6) * ended, (1.0 + 1e-6) * ended
        missed = ~report.converged & jnp.isfinite(target_)
        at_end = (below <= t_min) | (above >= t_max)
        report = with_status(report, missed & at_end, SolveStatus.INFEASIBLE)
        beyond = ~(pkg.in_domain(below, p_, z_) & pkg.in_domain(above, p_, z_))
        outside = (missed & beyond) | ~pkg.in_domain(t, p_, z_)
        report = with_status(report, outside, SolveStatus.OUT_OF_DOMAIN)

        known = jnp.concatenate([t[None], beta[None], jnp.log(flash.k)])
        detached = lax.stop_gradient((regime.astype(float), known))

        def equations(u: Array, arguments: Any) -> Array:
            current, (regime_, known_) = arguments
            package, pressure, specified, feed = restore(current)
            index = regime_.astype(jnp.int32)
            point = (package, u[0], pressure, feed)
            split, value = self._split_equations(point, index, u[1:], known_[1:], prop)
            return jnp.concatenate([(value - specified)[None], split])

        u = implicit_solution(
            equations, lax.stop_gradient(known), (theta, detached), report.converged
        )
        k = jnp.exp(u[2:])
        feed = restore(theta)[-1]
        x, y = phase_compositions(feed, k, u[1])
        result = EnergyFlashResult(
            t=u[0],
            beta=u[1],
            x=jnp.where(two_phase, x, jnp.where(regime == 0, feed, lax.stop_gradient(flash.x))),
            y=jnp.where(two_phase, y, jnp.where(regime == 2, feed, lax.stop_gradient(flash.y))),
            k=k,
        )
        return EnergySolveResult(gate_tree(result, report.converged, theta), report)

    def _boiling_state(
        self, t: Array, p: Array, target: Array, z: Array, state: _BulkState, prop: str
    ) -> tuple[Array, _BulkState, Array]:
        """Finish an energy flash that stopped inside or beside a narrow boiling range.

        The lever rule between the phases gives the vapor fraction. The better of the two
        states is returned, because a single phase can meet the target too. The last result
        is the number of steps.
        """
        scale = _energy_scale(target, prop)

        def lever(beta: Array, values: Array) -> tuple[Array, Array]:
            liquid, vapor = values
            value = (1.0 - beta) * liquid + beta * vapor
            following = jnp.clip((target - liquid) / (vapor - liquid), 0.0, 1.0)
            return following, jnp.abs(value - target) / scale

        two_phase = state.regime == 1
        missed = jnp.abs(state.value - target) / scale
        missed = jnp.where(two_phase, jnp.maximum(missed, state.imbalance), missed)
        start = (
            t,
            jnp.where(two_phase, state.flash.beta, 0.5),
            jnp.where(two_phase, jnp.log(state.flash.k), 0.0),
        )
        t_boil, split, (liquid, vapor), error, steps = _boil(self, p, z, start, prop, lever, missed)
        value = (1.0 - split.beta) * liquid + split.beta * vapor
        boiling = _BulkState(
            split, jnp.ones_like(state.regime), liquid, vapor, value, error, state.solved
        )
        better = error < jnp.where(jnp.isfinite(missed), missed, jnp.inf)
        chosen = jax.tree_util.tree_map(lambda a, b: jnp.where(better, a, b), boiling, state)
        return jnp.where(better, t_boil, t), chosen, steps

    def flash_ph_with_info(
        self,
        p: ArrayLike,
        h: ArrayLike,
        z: Array,
        *,
        t_init: ArrayLike = 300.0,
        t_min: float = 50.0,
        t_max: float = 1500.0,
        tol: float = 1e-8,
        max_iter: int = 100,
    ) -> EnergySolveResult:
        """Isenthalpic flash: find ``T`` so the feed enthalpy equals ``h``.

        The temperature is a safeguarded Newton/bisection root of the monotone
        enthalpy residual on ``[t_min, t_max]`` and is differentiated by the
        implicit function theorem with respect to ``p``, ``h``, ``z`` and the
        package's own parameters. The report independently verifies energy,
        material, and equilibrium closure of the returned state.
        """
        return self._energy_flash(p, h, z, "enthalpy", t_init, t_min, t_max, tol, max_iter)

    def flash_ph(self, p: ArrayLike, h: ArrayLike, z: Array, **options: Any) -> EnergyFlashResult:
        """Isenthalpic flash; NaN when `flash_ph_with_info` reports failure."""
        solved = self.flash_ph_with_info(p, h, z, **options)
        return nan_unless_converged(solved.value, solved.report)

    def flash_ps_with_info(
        self,
        p: ArrayLike,
        s: ArrayLike,
        z: Array,
        *,
        t_init: ArrayLike = 300.0,
        t_min: float = 50.0,
        t_max: float = 1500.0,
        tol: float = 1e-8,
        max_iter: int = 100,
    ) -> EnergySolveResult:
        """Isentropic flash: find ``T`` so the feed entropy equals ``s``.

        The backbone of isentropic compressor and turbine models; same solver,
        differentiability, and independent verification as `flash_ph_with_info`.
        """
        return self._energy_flash(p, s, z, "entropy", t_init, t_min, t_max, tol, max_iter)

    def flash_ps(self, p: ArrayLike, s: ArrayLike, z: Array, **options: Any) -> EnergyFlashResult:
        """Isentropic flash; NaN when `flash_ps_with_info` reports failure."""
        solved = self.flash_ps_with_info(p, s, z, **options)
        return nan_unless_converged(solved.value, solved.report)

    def flash_tv(
        self,
        t: ArrayLike,
        v: ArrayLike,
        z: Array,
        *,
        p_min: float = 1.0e3,
        p_max: float = 1.0e9,
        tol: float = 1e-10,
        max_iter: int = 200,
    ) -> tuple[Array, FlashResult]:
        """Isothermal-isochoric flash: the pressure at which the feed volume equals ``v``.

        Solves ``V(T, P, z) = v`` for ``ln P`` on ``[p_min, p_max]`` (the bulk
        molar volume decreases monotonically with pressure), the specification a
        fixed-volume vessel or a receiver imposes. Returns ``(P, flash)``, NaN
        when no pressure in the bracket reproduces ``v``, or when every high one
        does. The liquid of an activity model is incompressible, so its volume
        doesn't say what its pressure is.
        """
        params = (self, jnp.asarray(t, dtype=float), jnp.asarray(v, dtype=float), jnp.asarray(z))

        def residual(ln_p: Array, params: Any) -> Array:
            pkg, t_, v_, z_ = params
            return jnp.log(pkg.mixture_volume(t_, jnp.exp(ln_p), z_)) - jnp.log(v_)

        solved = bracketed_root_with_info(
            residual,
            params,
            jnp.log(jnp.asarray(p_min)),
            jnp.log(jnp.asarray(p_max)),
            tol,
            max_iter,
        )
        found = with_status(
            solved.report,
            solved.value >= jnp.log(jnp.asarray(p_max)) - 1e-9,
            SolveStatus.INFEASIBLE,
        )
        p_star = nan_unless_converged(jnp.exp(solved.value), found)
        flash = self.flash_pt(t, p_star, z)
        # Any higher pressure gives an incompressible liquid the same volume.
        now, compressed = (self.volume(t, p, z, phase="liquid") for p in (p_star, 1.01 * p_star))
        rigid = (flash.beta <= 1e-8) & (jnp.abs(now - compressed) <= 1e-13 * now)
        fixed = with_status(found, rigid, SolveStatus.INFEASIBLE)
        return nan_unless_converged((p_star, flash), fixed)


for _name in _COMPILED_METHODS:
    setattr(_PackageBase, _name, _compiled(_PackageBase.__dict__[_name]))
for _name in _PHASE_METHODS:
    setattr(_PackageBase, _name, _sized(_PackageBase.__dict__[_name]))


# --------------------------------------------------------------------------- #
# Cubic equation of state
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class CubicPackage(_PackageBase):
    """Phi-phi property package on a cubic equation of state.

    Attributes:
        tc: Critical temperatures (K).
        pc: Critical pressures (Pa).
        omega: Acentric factors.
        cp: Ideal-gas heat-capacity coefficients (`fugacio.thermo.ideal.CpCoefficients`), or
            ``None``. Without them, an enthalpy or entropy raises ``ValueError``.
        kij: Binary interaction matrix (``None`` means zeros).
        eos: Cubic equation of state (static; default Peng-Robinson).
        component_names: Component names, in the order of the arrays.
        evidence: Where the parameters come from and the range they cover.
    """

    tc: Array
    pc: Array
    omega: Array
    cp: CpCoeffs | None
    kij: Array | None = None
    eos: CubicEOS = PR

    component_names: tuple[str, ...] = ()
    evidence: PackageEvidence = field(default_factory=PackageEvidence)

    @property
    def n_components(self) -> int:
        """Number of components."""
        return int(self.tc.shape[0])

    def signature(self) -> tuple[Any, ...]:
        """Class, component count, cubic, and whether a ``kij`` matrix is present."""
        return (
            "CubicPackage",
            self.n_components,
            repr(self.eos),
            self.kij is not None,
            self.component_names,
        )

    def fugacity_and_z(
        self, t: ArrayLike, p: ArrayLike, x: Array, *, phase: str
    ) -> tuple[Array, Array]:
        """``ln phi`` and ``Z`` on the requested cubic root."""
        return ln_phi_mixture(
            self.eos, t, p, x, self.tc, self.pc, self.omega, phase=phase, kij=self.kij
        )

    def ln_phi(self, t: ArrayLike, p: ArrayLike, x: Array, *, phase: str) -> Array:
        """Log fugacity coefficients from the cubic EOS."""
        return self.fugacity_and_z(t, p, x, phase=phase)[0]

    _one_model = True

    def _state(
        self, t: Array, p: Array, x: Array, phase: Any, props: tuple[str, ...]
    ) -> tuple[Array, tuple[Array, ...]]:
        ln_phi, z = self.fugacity_and_z(t, p, x, phase=phase)
        return ln_phi, tuple(
            z if prop == "z" else getattr(self, prop)(t, p, x, phase=phase) for prop in props
        )

    def enthalpy(self, t: ArrayLike, p: ArrayLike, x: Array, *, phase: str) -> Array:
        """Ideal-gas enthalpy plus the cubic residual enthalpy (J/mol)."""
        h_ig = enthalpy_ig_mixture(t, x, *_heat_capacity(self))
        res = residual_properties(
            self.eos, t, p, x, self.tc, self.pc, self.omega, phase=phase, kij=self.kij
        )
        return h_ig + res.enthalpy

    def entropy(self, t: ArrayLike, p: ArrayLike, x: Array, *, phase: str) -> Array:
        """Ideal-gas entropy (with mixing) plus the cubic residual entropy (J/mol/K)."""
        s_ig = entropy_ig_mixture(t, p, x, *_heat_capacity(self))
        res = residual_properties(
            self.eos, t, p, x, self.tc, self.pc, self.omega, phase=phase, kij=self.kij
        )
        return s_ig + res.entropy

    def volume(self, t: ArrayLike, p: ArrayLike, x: Array, *, phase: str) -> Array:
        """Molar volume ``Z R T / P`` on the requested cubic root (m^3/mol)."""
        return molar_volume(
            self.eos, t, p, x, self.tc, self.pc, self.omega, phase=phase, kij=self.kij
        )

    def flash_pt_with_info(
        self, t: ArrayLike, p: ArrayLike, z: Array, *, tol: float = 1e-12, max_iter: int = 300
    ) -> FlashSolveResult:
        """Isothermal-isobaric vapor-liquid flash via the cubic EOS."""
        return flash_pt_with_info(
            self.eos,
            t,
            p,
            z,
            self.tc,
            self.pc,
            self.omega,
            kij=self.kij,
            tol=tol,
            max_iter=max_iter,
        )


jax.tree_util.register_dataclass(
    CubicPackage,
    data_fields=["tc", "pc", "omega", "cp", "kij"],
    meta_fields=["eos", "component_names", "evidence"],
)


# --------------------------------------------------------------------------- #
# Gamma-phi (activity-coefficient liquid)
# --------------------------------------------------------------------------- #


def _excess_gibbs_over_rt(activity: ActivityModel, x: Array, t: Array) -> Array:
    """``g^E / (R T) = sum_i x_i ln gamma_i``."""
    return jnp.sum(x * activity.ln_gamma(x, t))


def excess_enthalpy(activity: ActivityModel, x: Array, t: ArrayLike) -> Array:
    """Excess (mixing) enthalpy ``h^E = -R T^2 d(g^E/RT)/dT`` (J/mol) by autodiff.

    The Gibbs-Helmholtz relation turns the temperature derivative of the excess
    Gibbs energy into the heat of mixing. Taking that derivative with
    automatic differentiation keeps ``h^E`` exactly consistent with the
    activity coefficients (and their temperature dependence), with no separate
    correlation to maintain.

    Args:
        activity: Liquid activity-coefficient model.
        x: Liquid mole fractions.
        t: Temperature (K).

    Returns:
        The molar excess enthalpy of the liquid mixture.
    """
    t_arr = jnp.asarray(t, dtype=float)
    x = jnp.asarray(x)
    along = jnp.ones_like(t_arr)
    _, dg_dt = jax.jvp(lambda tt: _excess_gibbs_over_rt(activity, x, tt), (t_arr,), (along,))
    return -R * t_arr**2 * dg_dt


def excess_entropy(activity: ActivityModel, x: Array, t: ArrayLike) -> Array:
    """Excess entropy ``s^E = (h^E - g^E) / T`` (J/mol/K).

    Args:
        activity: Liquid activity model.
        x: Mole fractions, shape ``(n,)``.
        t: Temperature (K).

    Returns:
        Entropy (J/mol/K).
    """
    t_arr = jnp.asarray(t, dtype=float)
    x = jnp.asarray(x)
    g_e = R * t_arr * _excess_gibbs_over_rt(activity, x, t_arr)
    return (excess_enthalpy(activity, x, t_arr) - g_e) / t_arr


@dataclass(frozen=True)
class GammaPhiPackage(_PackageBase):
    """Gamma-phi property package: activity-coefficient liquid, ideal or EOS vapor.

    The liquid fugacity is ``x_i gamma_i f_i^{0,L}(T, P)`` (see
    `fugacio.thermo.reference`), expressed here as an effective liquid fugacity
    coefficient ``phi_i^L = gamma_i f_i^{0,L} / P`` so the package presents the
    same ``ln_phi`` interface as the phi-phi routes. The liquid enthalpy is

        h^L(T, P, x) = sum_i x_i h_i^{L,pure}(T, P) + h^E(T, x)

    where the pure liquid follows from its reference fugacity by the Gibbs-Helmholtz
    relation, ``h_i^{L,pure} = h_i^ig - R T**2 d(ln f_i^{0,L})/dT``, and the excess
    enthalpy from the activity model by the same relation (`excess_enthalpy`). The
    entropy is built the same way, so the fugacities, enthalpies, and entropies always
    agree. With an ideal vapor, the heat of vaporization is then the Clapeyron value
    ``R T**2 d(ln Psat)/dT``, which is a few percent high at 1 atm because a real
    vapor takes up less space.

    ``Psat`` is a measured vapor pressure (`fugacio.thermo.vapor_pressure`), as in the
    data that activity-model parameters are fitted to. It exists only below each
    component's critical temperature: a state with a present supercritical component is out of the
    package's domain (every checked calculation reports ``OUT_OF_DOMAIN``).

    Attributes:
        activity: Liquid activity-coefficient model (a differentiable pytree).
        tc: Critical temperatures (K).
        pc: Critical pressures (Pa).
        omega: Acentric factors.
        cp: Ideal-gas heat-capacity coefficients (`fugacio.thermo.ideal.CpCoefficients`), or
            ``None``. Without them, an enthalpy or entropy raises ``ValueError``.
        vapor_pressure: Vapor pressures of the components.
        kij: Binary interaction matrix for an EOS vapor (``None`` means zeros).
        eos: Cubic EOS used for the saturation reference and, if selected, the vapor.
        vapor: ``"ideal"`` (phi^V = 1) or ``"eos"`` (static).
        poynting: Include the Poynting correction in the reference (static).
        phi_saturation: Include the saturation fugacity coefficient (static).
        component_names: Component names, in the order of the arrays.
        evidence: Where the parameters come from and the range they cover.
    """

    activity: ActivityModel
    tc: Array
    pc: Array
    omega: Array
    cp: CpCoeffs | None
    vapor_pressure: VaporPressure
    kij: Array | None = None
    eos: CubicEOS = PR
    vapor: str = "ideal"
    poynting: bool = False
    phi_saturation: bool = False

    component_names: tuple[str, ...] = ()
    evidence: PackageEvidence = field(default_factory=PackageEvidence)

    @property
    def n_components(self) -> int:
        """Number of components."""
        return int(self.tc.shape[0])

    def signature(self) -> tuple[Any, ...]:
        """Class, component count, activity-model class, and the static flags."""
        return (
            "GammaPhiPackage",
            self.component_names,
            self.n_components,
            type(self.activity).__name__,
            repr(self.eos),
            self.vapor,
            self.poynting,
            self.phi_saturation,
            self.kij is not None,
        )

    def _ln_reference(self, t: ArrayLike, p: ArrayLike) -> Array:
        """``ln f_i^{0,L}(T, P)`` of the pure liquids."""
        return ln_liquid_reference_fugacity(
            self.vapor_pressure,
            t,
            p,
            self.omega,
            eos=self.eos,
            poynting=self.poynting,
            phi_saturation=self.phi_saturation,
        )

    def _vapor_pressure(self, t: ArrayLike, p: ArrayLike, y: Array) -> Array:
        """The pressure at which the cubic equation still has a vapor; ``p`` if it has one."""
        return vapor_pressure_limit(
            self.eos,
            t,
            p,
            y,
            self.tc,
            self.pc,
            self.omega,
            self.kij,
            self.vapor_pressure.condensable,
        )

    def _liquid_reference(self, t: ArrayLike, p: ArrayLike) -> Array:
        """Composition-independent ``ln f^{0,L} - ln P`` of the liquid branch."""
        return self._ln_reference(t, p) - jnp.log(jnp.asarray(p))

    def in_domain(self, t: ArrayLike, p: ArrayLike, z: Array) -> Array:
        """Every present component must have a vapor pressure at ``T``."""
        return reference_domain(t, z, self.vapor_pressure)

    def saturation_bracket(self, composition: Array) -> tuple[Array, Array]:
        """Temperatures between which every present component has a vapor pressure."""
        return reference_temperature_bracket(self.vapor_pressure, composition)

    def ln_phi(self, t: ArrayLike, p: ArrayLike, x: Array, *, phase: str) -> Array:
        """Effective ``ln phi``: ``ln gamma + ln f^{0,L} - ln P`` (liquid) or the vapor model."""
        x = jnp.asarray(x)
        if not is_vapor(phase):
            return self.activity.ln_gamma(x, t) + self._liquid_reference(t, p)
        if self.vapor == "ideal":
            return jnp.zeros_like(x)
        ln_phi, _ = ln_phi_mixture(
            self.eos,
            t,
            self._vapor_pressure(t, p, x),
            x,
            self.tc,
            self.pc,
            self.omega,
            phase="vapor",
            kij=self.kij,
        )
        return ln_phi

    def ln_phi_function(self, t: ArrayLike, p: ArrayLike, *, phase: str) -> LnPhiFn:
        """Liquid trials reuse one reference fugacity; only ``ln gamma`` varies."""
        if is_vapor(phase):
            return super().ln_phi_function(t, p, phase=phase)
        reference = self._liquid_reference(t, p)
        return lambda w: self.activity.ln_gamma(w, t) + reference

    def _state(
        self, t: Array, p: Array, x: Array, phase: Any, props: tuple[str, ...]
    ) -> tuple[Array, tuple[Array, ...]]:
        energies = tuple(prop for prop in props if prop != "z")
        if phase == "vapor" or not energies:
            return super()._state(t, p, x, phase, props)

        def ln_activity(t: Array) -> Array:
            return self.activity.ln_gamma(x, t) + self._ln_reference(t, p)

        # One derivative gives the enthalpy, the entropy, and the fugacity.
        ln_f, slope = jax.jvp(ln_activity, (t,), (jnp.ones_like(t),))
        cp = _heat_capacity(self)

        def value(prop: str) -> Array:
            if prop == "enthalpy":
                return x @ (enthalpy_ig(t, *cp) - R * t**2 * slope)
            if prop == "entropy":
                pure = entropy_ig(t, P_REF, *cp) - R * (ln_f - jnp.log(P_REF) + t * slope)
                mixing = jnp.where(x > 0.0, x * jnp.log(jnp.where(x > 0.0, x, 1.0)), 0.0)
                return x @ pure - R * jnp.sum(mixing)
            volume = self.volume(t, p, x, phase="liquid")
            return volume if prop == "volume" else p * volume / (R * t)

        return ln_f - jnp.log(p), tuple(value(prop) for prop in props)

    def enthalpy(self, t: ArrayLike, p: ArrayLike, x: Array, *, phase: str) -> Array:
        """Liquid: pure saturated-liquid enthalpies plus ``h^E``; vapor: ideal gas (+ EOS)."""
        t_arr = jnp.asarray(t, dtype=float)
        x = jnp.asarray(x)
        if is_vapor(phase):
            h = enthalpy_ig_mixture(t_arr, x, *_heat_capacity(self))
            if self.vapor == "eos":
                h = (
                    h
                    + residual_properties(
                        self.eos,
                        t_arr,
                        self._vapor_pressure(t_arr, p, x),
                        x,
                        self.tc,
                        self.pc,
                        self.omega,
                        phase="vapor",
                        kij=self.kij,
                    ).enthalpy
                )
            return h
        return self._state(t_arr, jnp.asarray(p, dtype=float), x, "liquid", ("enthalpy",))[1][0]

    def entropy(self, t: ArrayLike, p: ArrayLike, x: Array, *, phase: str) -> Array:
        """Liquid: saturated-liquid entropies, ideal mixing, ``s^E``; vapor: ideal gas (+ EOS)."""
        t_arr = jnp.asarray(t, dtype=float)
        x = jnp.asarray(x)
        if is_vapor(phase):
            s = entropy_ig_mixture(t_arr, p, x, *_heat_capacity(self))
            if self.vapor == "eos":
                s = (
                    s
                    + residual_properties(
                        self.eos,
                        t_arr,
                        self._vapor_pressure(t_arr, p, x),
                        x,
                        self.tc,
                        self.pc,
                        self.omega,
                        phase="vapor",
                        kij=self.kij,
                    ).entropy
                )
            return s
        return self._state(t_arr, jnp.asarray(p, dtype=float), x, "liquid", ("entropy",))[1][0]

    def volume(self, t: ArrayLike, p: ArrayLike, x: Array, *, phase: str) -> Array:
        """Liquid: mole-fraction sum of pure saturated-liquid volumes; vapor: ideal gas or EOS."""
        x = jnp.asarray(x)
        t_arr = jnp.asarray(t, dtype=float)
        if not is_vapor(phase):
            psat = self.vapor_pressure.reference_pressure(t_arr)
            v_l = pure_liquid_volumes(self.eos, t_arr, psat, self.tc, self.pc, self.omega)
            return jnp.sum(x * self.vapor_pressure.liquid_volumes(v_l))
        if self.vapor == "ideal":
            return R * t_arr / jnp.asarray(p, dtype=float)
        limit = self._vapor_pressure(t_arr, p, x)
        volume = molar_volume(
            self.eos, t_arr, limit, x, self.tc, self.pc, self.omega, phase="vapor", kij=self.kij
        )
        return volume * limit / jnp.asarray(p, dtype=float)

    def _kw(self) -> dict[str, Any]:
        return {
            "eos": self.eos,
            "kij": self.kij,
            "vapor": self.vapor,
            "poynting": self.poynting,
            "phi_saturation": self.phi_saturation,
            "vapor_pressure": self.vapor_pressure,
        }

    def flash_pt_with_info(
        self, t: ArrayLike, p: ArrayLike, z: Array, *, tol: float = 1e-12, max_iter: int = 300
    ) -> FlashSolveResult:
        """Isothermal-isobaric gamma-phi flash."""
        return flash_pt_gamma_with_info(
            self.activity,
            t,
            p,
            z,
            self.tc,
            self.pc,
            self.omega,
            tol=tol,
            max_iter=max_iter,
            **self._kw(),
        )

    def k_seed(self, t: ArrayLike, p: ArrayLike, x: Array) -> Array:
        """``gamma_i(x) Psat_i / P``: the modified Raoult K-values (ideal vapor)."""
        gamma = jnp.exp(self.activity.ln_gamma(x, t))
        return gamma * self.vapor_pressure.pressure(t) / jnp.asarray(p, dtype=float)

    def bubble_pressure_with_info(self, t: ArrayLike, x: Array) -> SaturationSolveResult:
        """Bubble pressure and incipient vapor at fixed ``T``, ``x``, with a report."""
        return bubble_pressure_gamma_with_info(
            self.activity, t, x, self.tc, self.pc, self.omega, **self._kw()
        )

    def dew_pressure_with_info(self, t: ArrayLike, y: Array) -> SaturationSolveResult:
        """Dew pressure and incipient liquid at fixed ``T``, ``y``, with a report."""
        return dew_pressure_gamma_with_info(
            self.activity, t, y, self.tc, self.pc, self.omega, **self._kw()
        )

    def bubble_temperature_with_info(
        self,
        p: ArrayLike,
        x: Array,
        *,
        t_min: ArrayLike | None = None,
        t_max: ArrayLike | None = None,
    ) -> SaturationSolveResult:
        """Bubble temperature and incipient vapor (native gamma-phi solve)."""
        return bubble_temperature_gamma_with_info(
            self.activity,
            p,
            x,
            self.tc,
            self.pc,
            self.omega,
            t_min=t_min,
            t_max=t_max,
            **self._kw(),
        )

    def dew_temperature_with_info(
        self,
        p: ArrayLike,
        y: Array,
        *,
        t_min: ArrayLike | None = None,
        t_max: ArrayLike | None = None,
    ) -> SaturationSolveResult:
        """Dew temperature and incipient liquid (native gamma-phi solve)."""
        return dew_temperature_gamma_with_info(
            self.activity,
            p,
            y,
            self.tc,
            self.pc,
            self.omega,
            t_min=t_min,
            t_max=t_max,
            **self._kw(),
        )


jax.tree_util.register_dataclass(
    GammaPhiPackage,
    data_fields=["activity", "tc", "pc", "omega", "cp", "vapor_pressure", "kij"],
    meta_fields=["eos", "vapor", "poynting", "phi_saturation", "component_names", "evidence"],
)


# --------------------------------------------------------------------------- #
# PC-SAFT
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class SAFTPackage(_PackageBase):
    """PC-SAFT property package (phi-phi on the molecular equation of state).

    Residual enthalpy and entropy come from the temperature derivatives of the
    reduced residual Helmholtz energy (`fugacio.thermo.saft.properties`), so
    association effects on the heat of mixing and vaporization are captured.

    Attributes:
        params: PC-SAFT parameter set (a differentiable pytree).
        tc: Critical temperatures (K), used to seed the flash K-values.
        pc: Critical pressures (Pa), used to seed the flash K-values.
        omega: Acentric factors, used to seed the flash K-values.
        cp: Ideal-gas heat-capacity coefficients (`fugacio.thermo.ideal.CpCoefficients`), or
            ``None``. Without them, an enthalpy or entropy raises ``ValueError``.
        component_names: Component names, in the order of the arrays.
        evidence: Where the parameters come from and the range they cover.
    """

    params: SaftParameters
    tc: Array
    pc: Array
    omega: Array
    cp: CpCoeffs | None

    component_names: tuple[str, ...] = ()
    evidence: PackageEvidence = field(default_factory=PackageEvidence)

    @property
    def n_components(self) -> int:
        """Number of components."""
        return int(self.tc.shape[0])

    def signature(self) -> tuple[Any, ...]:
        """Class and component count."""
        return ("SAFTPackage", self.n_components, self.component_names)

    _one_model = True

    def _branch(self, t: ArrayLike, p: ArrayLike, x: Array, phase: str | Array) -> PhaseState:
        vapor = is_vapor(phase) if isinstance(phase, str) else phase
        return phase_state(self.params, t, p, x, vapor=vapor)

    def _state(
        self, t: Array, p: Array, x: Array, phase: Any, props: tuple[str, ...]
    ) -> tuple[Array, tuple[Array, ...]]:
        state = self._branch(t, p, x, phase)

        def value(prop: str) -> Array:
            if prop == "z":
                return state.z
            if prop == "volume":
                return 1.0 / state.rho
            if prop == "enthalpy":
                return enthalpy_ig_mixture(t, x, *_heat_capacity(self)) + state.enthalpy
            return entropy_ig_mixture(t, p, x, *_heat_capacity(self)) + state.entropy

        return state.ln_phi, tuple(value(prop) for prop in props)

    def ln_phi(self, t: ArrayLike, p: ArrayLike, x: Array, *, phase: str) -> Array:
        """Log fugacity coefficients on the PC-SAFT density branch ``phase``."""
        return self._branch(t, p, x, phase).ln_phi

    def fugacity_and_z(
        self, t: ArrayLike, p: ArrayLike, x: Array, *, phase: str
    ) -> tuple[Array, Array]:
        """``ln phi`` and ``Z`` from one density solve."""
        state = self._branch(t, p, x, phase)
        return state.ln_phi, state.z

    def enthalpy(self, t: ArrayLike, p: ArrayLike, x: Array, *, phase: str) -> Array:
        """Ideal-gas enthalpy plus the PC-SAFT residual enthalpy (J/mol)."""
        h_ig = enthalpy_ig_mixture(t, x, *_heat_capacity(self))
        return h_ig + self._branch(t, p, x, phase).enthalpy

    def entropy(self, t: ArrayLike, p: ArrayLike, x: Array, *, phase: str) -> Array:
        """Ideal-gas entropy (with mixing) plus the PC-SAFT residual entropy (J/mol/K)."""
        s_ig = entropy_ig_mixture(t, p, x, *_heat_capacity(self))
        return s_ig + self._branch(t, p, x, phase).entropy

    def volume(self, t: ArrayLike, p: ArrayLike, x: Array, *, phase: str) -> Array:
        """Molar volume ``1 / rho`` on the requested density branch (m^3/mol)."""
        return 1.0 / self._branch(t, p, x, phase).rho

    def flash_pt_with_info(
        self, t: ArrayLike, p: ArrayLike, z: Array, *, tol: float = 1e-12, max_iter: int = 300
    ) -> FlashSolveResult:
        """Isothermal-isobaric vapor-liquid flash via PC-SAFT."""
        return flash_pt_saft_with_info(
            self.params, t, p, z, self.tc, self.pc, self.omega, tol=tol, max_iter=max_iter
        )


jax.tree_util.register_dataclass(
    SAFTPackage,
    data_fields=["params", "tc", "pc", "omega", "cp"],
    meta_fields=["component_names", "evidence"],
)


# --------------------------------------------------------------------------- #
# Pure reference fluid (multiparameter Helmholtz EOS)
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class HelmholtzPackage(_PackageBase):
    """One-component package on a reference multiparameter Helmholtz EOS.

    Wraps a `fugacio.thermo.helmholtz.HelmholtzFluid` (IAPWS-95 water, Span-Wagner
    CO2, ...) so a pure utility or working fluid can flow through the ordinary
    unit operations with reference-grade properties. Compositions are the
    one-element vector ``[1.0]``; the "flash" is the saturation-line test of a
    pure substance (vapor fraction 0 or 1 away from the dome), and the energy
    flashes resolve directly to the steam-table state functions `state_ph` /
    `state_ps`, including the quality inside the dome.

    Enthalpy and entropy carry the reference state of the published formulation
    (not the ideal-gas ``T_REF`` reference of the mixture packages).

    Attributes:
        fluid: The reference fluid.
        component_names: Component names, in the order of the arrays.
        evidence: Where the parameters come from and the range they cover.
    """

    fluid: HelmholtzFluid

    component_names: tuple[str, ...] = ()
    evidence: PackageEvidence = field(default_factory=PackageEvidence)

    @property
    def n_components(self) -> int:
        """Always one."""
        return 1

    def signature(self) -> tuple[Any, ...]:
        """Class and fluid name."""
        return ("HelmholtzPackage", self.fluid.name, self.component_names)

    def _density(self, t: ArrayLike, p: ArrayLike, phase: str) -> Array:
        """Molar density of a phase, or for ``"auto"`` of the stable one; NaN if there's none."""
        t, p = jnp.asarray(t, dtype=float), jnp.asarray(p, dtype=float)
        if phase != "auto":
            phase = "vapor" if is_vapor(phase) else "liquid"
        rho, ok = density_tp(self.fluid, t, p, phase)
        return gate_derivative(jnp.where(ok, rho, jnp.nan), ok, (self.fluid, t, p))

    def _property(self, name: str, t: ArrayLike, p: ArrayLike, phase: str) -> Array:
        return getattr(phase_properties(self.fluid, self._density(t, p, phase), t), name)

    def ln_phi(self, t: ArrayLike, p: ArrayLike, x: Array, *, phase: str) -> Array:
        """Pure-fluid ``ln phi`` on the requested density branch, as a length-1 vector."""
        return jnp.reshape(_hf_ln_phi(self.fluid, self._density(t, p, phase), t), (1,))

    def enthalpy(self, t: ArrayLike, p: ArrayLike, x: Array, *, phase: str) -> Array:
        """Molar enthalpy on the requested branch (J/mol)."""
        return self._property("h", t, p, phase)

    def entropy(self, t: ArrayLike, p: ArrayLike, x: Array, *, phase: str) -> Array:
        """Molar entropy on the requested branch (J/mol/K)."""
        return self._property("s", t, p, phase)

    def volume(self, t: ArrayLike, p: ArrayLike, x: Array, *, phase: str) -> Array:
        """Molar volume ``1 / rho`` on the requested branch (m^3/mol)."""
        return 1.0 / self._density(t, p, phase)

    def _psat(self, t: Array) -> tuple[Array, SolveReport]:
        t_sat = jnp.clip(t, self.fluid.t_triple, T_SAT_MAX_FRACTION * self.fluid.t_critical)
        solved = saturation_pressure_with_info(self.fluid, t_sat)
        return solved.value, solved.report

    def in_domain(self, t: ArrayLike, p: ArrayLike, z: Array) -> Array:
        """Within the published range of the formulation."""
        return in_published_range(self.fluid, t, p)

    def flash_pt_with_info(
        self, t: ArrayLike, p: ArrayLike, z: Array, *, tol: float = 1e-12, max_iter: int = 300
    ) -> FlashSolveResult:
        """Pure-fluid phase test: all vapor below ``Psat(T)`` (or above ``Tc``), else liquid.

        Exactly on the saturation line a PT specification can't fix the phase
        amounts; use a PH/PS specification (or a stream's retained inventory).
        """
        t_arr = jnp.asarray(t, dtype=float)
        p_arr = jnp.asarray(p, dtype=float)
        psat, psat_report = self._psat(t_arr)
        supercritical = t_arr >= self.fluid.t_critical
        vapor = supercritical | (p_arr < psat)
        beta = jnp.where(vapor, 1.0, 0.0)
        one = jnp.ones(1)
        report = residual_report(jnp.zeros(1))
        report = with_status(report, ~supercritical & ~psat_report.converged, psat_report.status)
        report = with_status(report, ~input_report(t, p, z), SolveStatus.INVALID_INPUT)
        report = with_status(report, ~self.in_domain(t, p, one), SolveStatus.OUT_OF_DOMAIN)
        k = jnp.reshape(psat / p_arr, (1,))
        value = FlashResult(beta=beta, x=one, y=one, k=k)
        return FlashSolveResult(gate_tree(value, report.converged, (self, t, p, z)), report)

    def stability(
        self, t: ArrayLike, p: ArrayLike, z: Array, *, iterations: int = 160, tol: float = 1e-7
    ) -> StabilityResult:
        """A pure fluid is stable on its lower-Gibbs branch; the test compares the branches.

        The distance is that of the other branch, or infinity if only one exists.
        """
        g = jnp.stack([self.ln_phi(t, p, jnp.ones(1), phase=b)[0] for b in ("liquid", "vapor")])
        exists = jnp.isfinite(g)
        g = lax.stop_gradient(jnp.where(exists, g, jnp.inf))
        any_exists = jnp.any(exists)
        return StabilityResult(
            stable=any_exists,
            tpd=jnp.where(jnp.all(exists), jnp.abs(g[0] - g[1]), jnp.inf),
            trial=jnp.ones(1),
            branch=jnp.argmin(g),
            converged=any_exists,
        )

    def k_seed(self, t: ArrayLike, p: ArrayLike, x: Array) -> Array:
        """``Psat(T) / P`` as a length-1 vector."""
        psat, _ = self._psat(jnp.asarray(t, dtype=float))
        return jnp.reshape(psat / jnp.asarray(p, dtype=float), (1,))

    def mixture_enthalpy(self, t: ArrayLike, p: ArrayLike, z: Array) -> Array:
        """Stable-branch molar enthalpy at ``(T, P)`` (J/mol)."""
        return self._property("h", t, p, "auto")

    def mixture_entropy(self, t: ArrayLike, p: ArrayLike, z: Array) -> Array:
        """Stable-branch molar entropy at ``(T, P)`` (J/mol/K)."""
        return self._property("s", t, p, "auto")

    def mixture_volume(self, t: ArrayLike, p: ArrayLike, z: Array) -> Array:
        """Stable-branch molar volume at ``(T, P)`` (m^3/mol)."""
        return 1.0 / self._density(t, p, "auto")

    def _energy_state(self, p: ArrayLike, target: ArrayLike, prop: str) -> EnergyFlashResult:
        """The ``(P, h)`` or ``(P, s)`` state, with a NaN temperature if there is none."""
        found = inverse_state(self.fluid, jnp.asarray(p, float), jnp.asarray(target, float), prop)
        single = jnp.where(found.rho[0] < self.fluid.rho_critical, 1.0, 0.0)
        beta = jnp.where(found.two_phase, found.q, single)
        t = jnp.where(found.ok, found.t, jnp.nan)
        one = jnp.ones(1)
        return EnergyFlashResult(t=t, beta=beta, x=one, y=one, k=one)

    def flash_ph_with_info(
        self,
        p: ArrayLike,
        h: ArrayLike,
        z: Array,
        *,
        t_init: ArrayLike = 300.0,
        t_min: float = 50.0,
        t_max: float = 1500.0,
        tol: float = 1e-8,
        max_iter: int = 100,
    ) -> EnergySolveResult:
        """Steam-table ``(P, h)`` state, with an independent verification report.

        The reference-fluid state functions initialize themselves, so the
        iteration options of the mixture packages are accepted but unused.
        """
        result = self._energy_state(p, h, "h")
        return _checked_energy_flash(self, result, p, h, z, "enthalpy")

    def flash_ps_with_info(
        self,
        p: ArrayLike,
        s: ArrayLike,
        z: Array,
        *,
        t_init: ArrayLike = 300.0,
        t_min: float = 50.0,
        t_max: float = 1500.0,
        tol: float = 1e-8,
        max_iter: int = 100,
    ) -> EnergySolveResult:
        """Steam-table ``(P, s)`` state, with an independent verification report."""
        result = self._energy_state(p, s, "s")
        return _checked_energy_flash(self, result, p, s, z, "entropy")

    def bubble_pressure_with_info(self, t: ArrayLike, x: Array) -> SaturationSolveResult:
        """Saturation pressure at ``T`` (pure fluid), with a report."""
        t_arr = jnp.asarray(t, dtype=float)
        solved = saturation_pressure_with_info(self.fluid, t_arr)
        domain = (t_arr >= self.fluid.t_triple) & (
            t_arr < T_SAT_MAX_FRACTION * self.fluid.t_critical
        )
        report = with_status(solved.report, ~domain, SolveStatus.OUT_OF_DOMAIN)
        report = with_status(report, ~input_report(t_arr, 1.0, x), SolveStatus.INVALID_INPUT)
        value = SaturationResult(solved.value, jnp.ones(1))
        return SaturationSolveResult(gate_tree(value, report.converged, (self, t, x)), report)

    def dew_pressure_with_info(self, t: ArrayLike, y: Array) -> SaturationSolveResult:
        """Saturation pressure at ``T`` (pure fluid), with a report."""
        return self.bubble_pressure_with_info(t, y)

    def bubble_temperature_with_info(
        self,
        p: ArrayLike,
        x: Array,
        *,
        t_min: ArrayLike | None = None,
        t_max: ArrayLike | None = None,
    ) -> SaturationSolveResult:
        """Saturation temperature at ``P`` (pure fluid), with a report."""
        p_arr = jnp.asarray(p, dtype=float)
        solved = saturation_temperature_with_info(self.fluid, p_arr)
        domain = (p_arr >= self.fluid.p_triple) & (p_arr < self.fluid.p_critical)
        report = with_status(solved.report, ~domain, SolveStatus.OUT_OF_DOMAIN)
        report = with_status(report, ~input_report(p_arr, 1.0, x), SolveStatus.INVALID_INPUT)
        value = SaturationResult(solved.value, jnp.ones(1))
        return SaturationSolveResult(gate_tree(value, report.converged, (self, p, x)), report)

    def dew_temperature_with_info(
        self,
        p: ArrayLike,
        y: Array,
        *,
        t_min: ArrayLike | None = None,
        t_max: ArrayLike | None = None,
    ) -> SaturationSolveResult:
        """Saturation temperature at ``P`` (pure fluid), with a report."""
        return self.bubble_temperature_with_info(p, y)


jax.tree_util.register_dataclass(
    HelmholtzPackage, data_fields=["fluid"], meta_fields=["component_names", "evidence"]
)


# --------------------------------------------------------------------------- #
# Constructors and verification
# --------------------------------------------------------------------------- #


def cubic_package(
    tc: Array,
    pc: Array,
    omega: Array,
    cp: CpCoeffs | None,
    *,
    kij: Array | None = None,
    eos: CubicEOS = PR,
) -> CubicPackage:
    """Construct a `CubicPackage` from component constants and ``Cp`` coefficients.

    Args:
        tc: Critical temperatures (K).
        pc: Critical pressures (Pa).
        omega: Acentric factors.
        cp: Ideal-gas heat-capacity coefficients (`fugacio.thermo.ideal.CpCoefficients`), or
            ``None``. Without them, an enthalpy or entropy raises ``ValueError``.
        kij: Binary interaction matrix of the cubic equation, shape ``(n, n)``. ``None``
            means zeros.
        eos: Cubic equation of state.

    Returns:
        The package.
    """
    return CubicPackage(
        tc=jnp.asarray(tc, dtype=float),
        pc=jnp.asarray(pc, dtype=float),
        omega=jnp.asarray(omega, dtype=float),
        cp=None if cp is None else tuple(jnp.asarray(c, dtype=float) for c in cp),
        kij=None if kij is None else jnp.asarray(kij, dtype=float),
        eos=eos,
    )


def gamma_phi_package(
    activity: ActivityModel,
    tc: Array,
    pc: Array,
    omega: Array,
    cp: CpCoeffs | None,
    *,
    kij: Array | None = None,
    eos: CubicEOS = PR,
    vapor: str = "ideal",
    poynting: bool = False,
    phi_saturation: bool = False,
    vapor_pressure: VaporPressure | None = None,
) -> GammaPhiPackage:
    """Construct a `GammaPhiPackage` from an activity model and component constants.

    Pass ``vapor_pressure=vapor_pressures_for(names)`` for database components.

    Args:
        activity: Liquid activity model.
        tc: Critical temperatures (K).
        pc: Critical pressures (Pa).
        omega: Acentric factors.
        cp: Ideal-gas heat-capacity coefficients (`fugacio.thermo.ideal.CpCoefficients`), or
            ``None``. Without them, an enthalpy or entropy raises ``ValueError``.
        kij: Binary interaction matrix of an EOS vapor.
        eos: Cubic equation of state for an EOS vapor and for the corrections.
        vapor: ``"ideal"`` for an ideal-gas vapor, or ``"eos"`` for one from ``eos``.
        poynting: Whether to correct the liquid for pressures above its vapor pressure.
        phi_saturation: Whether to correct the liquid for its vapor's nonideality at saturation.
        vapor_pressure: Vapor pressures of the components. ``None`` estimates them from the
            critical constants, with a warning.

    Returns:
        The package.

    Raises:
        ValueError: If ``vapor`` isn't ``"ideal"`` or ``"eos"``.
    """
    if vapor not in ("ideal", "eos"):
        raise ValueError(f"unknown vapor model {vapor!r}; use 'ideal' or 'eos'")
    return GammaPhiPackage(
        activity=activity,
        tc=jnp.asarray(tc, dtype=float),
        pc=jnp.asarray(pc, dtype=float),
        omega=jnp.asarray(omega, dtype=float),
        cp=None if cp is None else tuple(jnp.asarray(c, dtype=float) for c in cp),
        vapor_pressure=given_or_estimated(vapor_pressure, tc, pc, omega),
        kij=None if kij is None else jnp.asarray(kij, dtype=float),
        eos=eos,
        vapor=vapor,
        poynting=poynting,
        phi_saturation=phi_saturation,
    )


def saft_package(
    params: SaftParameters, tc: Array, pc: Array, omega: Array, cp: CpCoeffs | None
) -> SAFTPackage:
    """Construct a `SAFTPackage` from PC-SAFT parameters, seeding constants, and ``Cp``.

    Args:
        params: PC-SAFT parameters.
        tc: Critical temperatures (K), for first estimates.
        pc: Critical pressures (Pa), for first estimates.
        omega: Acentric factors, for first estimates.
        cp: Ideal-gas heat-capacity coefficients (`fugacio.thermo.ideal.CpCoefficients`), or
            ``None``. Without them, an enthalpy or entropy raises ``ValueError``.

    Returns:
        The package.
    """
    return SAFTPackage(
        params=params,
        tc=jnp.asarray(tc, dtype=float),
        pc=jnp.asarray(pc, dtype=float),
        omega=jnp.asarray(omega, dtype=float),
        cp=None if cp is None else tuple(jnp.asarray(c, dtype=float) for c in cp),
    )


def helmholtz_package(fluid: HelmholtzFluid) -> HelmholtzPackage:
    """Wrap a reference fluid as a one-component `HelmholtzPackage`.

    Args:
        fluid: Reference fluid (`fugacio.thermo.helmholtz.reference_fluid`).

    Returns:
        The package.
    """
    return HelmholtzPackage(fluid=fluid)


def equilibrium_split(
    pkg: PropertyPackage, t: ArrayLike, p: ArrayLike, z: Array
) -> FlashSolveResult:
    """Isothermal flash whose derivative follows the phases that exist.

    ``flash_pt`` differentiates its K-values even where only one phase exists, and
    those of an absent phase can have a singular derivative. Here, a single-phase
    result has a constant vapor fraction, and the present phase has the composition of
    the feed, so material balances built on it have regular derivatives everywhere.

    Args:
        pkg: Property package.
        t: Temperature (K).
        p: Pressure (Pa).
        z: Overall mole fractions, shape ``(n,)``.

    Returns:
        The split and its report.
    """
    values = tuple(jnp.asarray(v, dtype=float) for v in (t, p, z))
    if _is_pytree(pkg):
        theta, restore = (pkg, *values), lambda tree: tree
    else:
        theta, restore = values, lambda tree: (pkg, *tree)
    package, *point = restore(_detached(theta))
    flash, report = package.flash_pt_with_info(*point)
    single = (flash.beta <= 0.0) | (flash.beta >= 1.0)
    known = jnp.concatenate([flash.beta[None], jnp.log(flash.k)])
    detached = lax.stop_gradient((jnp.where(single, 0.0, 1.0), known))

    def equations(u: Array, arguments: Any) -> Array:
        current, (two_phase, known_) = arguments
        return _PackageBase._split_equations(
            restore(current), two_phase.astype(jnp.int32), u, known_
        )[0]

    u = implicit_solution(equations, lax.stop_gradient(known), (theta, detached), report.converged)
    feed, k = values[2], jnp.exp(u[1:])
    x, y = phase_compositions(feed, k, u[0])
    value = FlashResult(
        beta=u[0],
        x=jnp.where(single, jnp.where(flash.beta <= 0.0, feed, lax.stop_gradient(flash.x)), x),
        y=jnp.where(single, jnp.where(flash.beta >= 1.0, feed, lax.stop_gradient(flash.y)), y),
        k=k,
    )
    return FlashSolveResult(gate_tree(value, report.converged, theta), report)


def vapor_fraction_flash(
    pkg: PropertyPackage,
    p: ArrayLike,
    fraction: ArrayLike,
    z: Array,
    *,
    where: str | None = None,
) -> EnergySolveResult:
    """Temperature and phase split of a mixture at a given pressure and vapor fraction.

    A bubble point, a dew point, and a state between them each need one solve, and only
    that one runs. The derivative comes from one system in ``(T, ln K)``, which is
    regular at both ends, so it's one-sided there rather than zero.

    Args:
        pkg: Property package of at least two components. A pure fluid boils at one
            temperature, whatever its vapor fraction.
        p: Pressure (Pa).
        fraction: Molar vapor fraction, from 0 to 1.
        z: Overall mole fractions.
        where: ``"bubble"``, ``"dew"``, or ``"between"``, if that's known in advance.
            Then only that solve is compiled.

    Returns:
        The state and its report. ``x`` and ``y`` of an incipient phase are its
        composition.
    """
    values = tuple(jnp.asarray(v, dtype=float) for v in (p, fraction, z))
    if _is_pytree(pkg):
        theta, restore = (pkg, *values), lambda tree: tree
    else:
        theta, restore = values, lambda tree: (pkg, *tree)
    package, p_, fraction_, z_ = restore(_detached(theta))

    def end(bubble: bool) -> Callable[[None], tuple[Array, Array, SolveReport]]:
        def solve(_: None) -> tuple[Array, Array, SolveReport]:
            method = "bubble" if bubble else "dew"
            solved = getattr(package, f"{method}_temperature_with_info")(p_, z_)
            t, other = solved.value
            x, y = (z_, other) if bubble else (other, z_)
            liquid = package.ln_phi(t, p_, x, phase="liquid")
            return t, liquid - package.ln_phi(t, p_, y, phase="vapor"), solved.report

        return solve

    def between(_: None) -> tuple[Array, Array, SolveReport]:
        lower, upper = package.saturation_bracket(z_)
        seeds = [
            package._saturation_seed(p_, z_, (lower, upper), bubble=b).value for b in (True, False)
        ]

        def evaluate(t: Array) -> tuple[Array, FlashSolveResult]:
            solved = package.flash_pt_with_info(t, p_, z_)
            excess = solved.value.beta - fraction_
            return jnp.where(solved.report.converged, excess, jnp.nan), solved

        guess = (1.0 - fraction_) * seeds[0] + fraction_ * seeds[1]
        # Substitution at a fixed fraction finds the states between close boiling points,
        # and most others. The search is for the rest.
        zero, ln_k = jnp.zeros(()), jnp.log(package.k_seed(guess, p_, z_))
        t, split, _values, error, steps = _boil(
            package,
            p_,
            z_,
            (guess, fraction_, ln_k),
            None,
            lambda *_: (fraction_, zero),
            jnp.asarray(jnp.inf),
        )
        found = error <= _BOILING_TOLERANCE
        t_search, solved, excess, count = locate_temperature(
            evaluate, guess, lower, upper, tol=1e-9, max_iter=jnp.where(found, 0, 200)
        )
        errors = jnp.stack([excess, solved.report.residual_norm])
        report = residual_report(jnp.where(found, error, errors), 1e-6, iterations=steps + count)
        # Above the critical point, a liquid turns into a vapor without a split between.
        single = (solved.value.beta <= 0.0) | (solved.value.beta >= 1.0)
        missing = ~report.converged & solved.report.converged & single
        k = jnp.where(found, split.k, solved.value.k)
        report = with_status(report, missing, SolveStatus.TRIVIAL)
        return jnp.where(found, t, t_search), jnp.log(k), report

    solves: dict[str, Callable[[None], tuple[Array, Array, SolveReport]]]
    solves = {"bubble": end(True), "between": between, "dew": end(False)}
    if where is None:
        branch = jnp.where(fraction_ <= 0.0, 0, jnp.where(fraction_ >= 1.0, 2, 1))
        t, ln_k, report = lax.switch(branch, list(solves.values()), None)
    else:
        t, ln_k, report = solves[where](None)
    report = with_status(report, ~package.in_domain(t, p_, z_), SolveStatus.OUT_OF_DOMAIN)

    def equations(u: Array, arguments: Any) -> Array:
        current, pressure, beta, feed = restore(arguments)
        state = jnp.concatenate([beta[None], u[1:]])
        point = (current, u[0], pressure, feed)
        return _PackageBase._split_equations(point, jnp.asarray(1), state, state)[0]

    known = lax.stop_gradient(jnp.concatenate([t[None], ln_k]))
    u = implicit_solution(equations, known, theta, report.converged)
    k = jnp.exp(u[1:])
    x, y = phase_compositions(values[2], k, values[1])
    result = EnergyFlashResult(t=u[0], beta=values[1], x=x, y=y, k=k)
    return EnergySolveResult(gate_tree(result, report.converged, theta), report)


def phase_average(
    pkg: PropertyPackage,
    prop: str,
    t: ArrayLike,
    p: ArrayLike,
    x: Array,
    y: Array,
    beta: Array,
) -> Array:
    """Bulk molar property of a liquid and a vapor, evaluating only the phases present.

    Args:
        pkg: Property package.
        prop: Name of its method for one phase: ``"enthalpy"``, ``"entropy"``, or ``"volume"``.
        t: Temperature (K).
        p: Pressure (Pa).
        x: Liquid mole fractions, shape ``(n,)``.
        y: Vapor mole fractions, shape ``(n,)``.
        beta: Molar vapor fraction. At or beyond 0 and 1, there's one phase, and the
            derivative with respect to ``beta`` is zero.

    Returns:
        The property, in the units of ``prop``.
    """
    all_liquid, all_vapor = beta <= 0.0, beta >= 1.0
    if isinstance(pkg, _PackageBase) and pkg._one_model:
        t, p = jnp.asarray(t, dtype=float), jnp.asarray(p, dtype=float)
        regime = jnp.where(all_liquid, 0, jnp.where(all_vapor, 2, 1))
        both = jnp.stack([jnp.where(all_vapor, y, x), jnp.where(all_liquid, x, y)])
        liquid, vapor = pkg._present(t, p, both, regime, (prop,))[1][0]
    else:
        # One conditional per phase compiles each phase once.
        fn, zero = getattr(pkg, prop), jnp.asarray(0.0)
        liquid = lax.cond(all_vapor, lambda: zero, lambda: fn(t, p, x, phase="liquid"))
        vapor = lax.cond(all_liquid, lambda: zero, lambda: fn(t, p, y, phase="vapor"))
    fraction = jnp.where(all_liquid, 0.0, jnp.where(all_vapor, 1.0, beta))
    return (1.0 - fraction) * liquid + fraction * vapor


def energy_flash_report(
    pkg: PropertyPackage,
    result: EnergyFlashResult,
    p: ArrayLike,
    target: ArrayLike,
    z: Array,
    *,
    prop: str = "enthalpy",
    tol: float = 1e-7,
) -> SolveReport:
    """Verify an energy flash independently from its temperature iteration.

    The residual checks component closure, composition normalization, phase
    fractions, equifugacity of present phases, and the specified molar
    property. The iteration count is zero because this is a verification of
    the returned state, not its iteration log. A state outside the package's
    domain is ``OUT_OF_DOMAIN``.

    Args:
        pkg: Property package.
        result: The state to verify.
        p: Pressure (Pa).
        target: Specified molar enthalpy (J/mol) or entropy (J/mol/K).
        z: Overall mole fractions, shape ``(n,)``.
        prop: ``"enthalpy"`` or ``"entropy"``.
        tol: Largest scaled residual that's accepted.

    Returns:
        The report.
    """
    # A report has no derivative, so nothing here should be traced for one.
    pkg, result, p, target, z = _detached((pkg, result, p, target, z))
    beta = result.beta
    value = phase_average(pkg, prop, result.t, p, result.x, result.y, beta)
    scale = _energy_scale(target, prop)
    from fugacio.thermo.acceptance import equilibrium_residual

    equilibrium = equilibrium_residual(
        pkg,
        result.t,
        p,
        FlashResult(beta, result.x, result.y, result.y / jnp.maximum(result.x, 1e-300)),
        z,
    )
    errors = jnp.concatenate(
        [
            (1 - beta) * result.x + beta * result.y - z,
            equilibrium,
            jnp.array(
                [
                    (value - target) / scale,
                    jnp.sum(z) - 1.0,
                    jnp.maximum(-beta, 0.0) + jnp.maximum(beta - 1.0, 0.0),
                ]
            ),
        ]
    )
    report = residual_report(errors, tol)
    return with_status(report, ~pkg.in_domain(result.t, p, z), SolveStatus.OUT_OF_DOMAIN)


__all__ = [
    "CubicPackage",
    "EnergySolveResult",
    "GammaPhiPackage",
    "HelmholtzPackage",
    "PropertyPackage",
    "SAFTPackage",
    "cubic_package",
    "energy_flash_report",
    "equilibrium_split",
    "excess_enthalpy",
    "excess_entropy",
    "gamma_phi_package",
    "helmholtz_package",
    "phase_average",
    "saft_package",
]
