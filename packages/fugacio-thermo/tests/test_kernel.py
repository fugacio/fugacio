"""Compiled kernels: the same derivatives as `jax.jit`, from few programs."""

from __future__ import annotations

import logging
from dataclasses import replace
from typing import Any, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from fugacio.thermo import bubble_pressure_gamma, margules
from fugacio.thermo._iteration import beneath, known, primal_call, settled
from fugacio.thermo._kernel import compile_function, compile_kernel
from fugacio.thermo.components import component_arrays, get
from fugacio.thermo.diagnostics import SolveStatus, residual_report
from fugacio.thermo.ideal import ideal_gas_coeffs
from fugacio.thermo.package import cubic_package


class _Result(NamedTuple):
    total: Any
    products: Any
    count: Any
    ok: Any


def _function(x: Any, y: Any, flags: Any, power: int = 2) -> _Result:
    """A little of everything: options, integers, and results without a derivative."""
    scaled = jnp.where(flags, x, 2.0 * x)
    return _Result(
        jnp.sum(scaled**power) * y,
        {"p": jnp.sin(scaled) * y, "s": jnp.exp(y)},
        jnp.sum(flags),
        y > 0,
    )


_X, _Y, _FLAGS = jnp.array([0.3, 1.2, -0.7]), jnp.asarray(1.7), jnp.array([True, False, True])


def _compiled(function: Any, caplog: Any) -> list[str]:
    """Names of the programs that JAX compiles for a call."""
    caplog.clear()
    with caplog.at_level(logging.WARNING, logger="jax"), jax.log_compiles():
        jax.block_until_ready(function())
    messages = [record.getMessage() for record in caplog.records]
    return [m.split()[1] for m in messages if m.startswith("Compiling ")]


def _assert_same(a: Any, b: Any) -> None:
    assert jax.tree_util.tree_structure(a) == jax.tree_util.tree_structure(b)
    for x, y in zip(jax.tree_util.tree_leaves(a), jax.tree_util.tree_leaves(b), strict=True):
        np.testing.assert_allclose(x, y, rtol=1e-13, atol=1e-15)


def test_a_kernel_has_the_values_and_derivatives_of_its_function():
    kernel = compile_kernel(_function, static_argnames=("power",))
    _assert_same(kernel(_X, _Y, _FLAGS, power=3), _function(_X, _Y, _FLAGS, power=3))

    def real(function: Any) -> Any:
        def f(x: Any, y: Any) -> Any:
            r = function(x, y, _FLAGS, power=3)
            return r.total + jnp.sum(r.products["p"]) + r.products["s"]

        return f

    exact, compiled = real(_function), real(kernel)
    for transform in (
        lambda f: jax.grad(f, argnums=(0, 1))(_X, _Y),
        lambda f: jax.grad(f, argnums=1)(_X, _Y),
        lambda f: jax.jvp(f, (_X, _Y), (jnp.ones(3), jnp.ones(()))),
        lambda f: jax.linearize(f, _X, _Y)[1](jnp.ones(3), jnp.ones(())),
        lambda f: jax.hessian(f)(_X, _Y),
        lambda f: jax.jacrev(jax.jacfwd(f, argnums=1))(_X, _Y),
        lambda f: jax.jit(jax.grad(f))(_X, _Y),
        lambda f: jax.vmap(jax.grad(f), in_axes=(0, None))(jnp.stack([_X, 2 * _X]), _Y),
        lambda f: jax.grad(lambda x: jnp.sum(jax.vmap(f, (0, None))(x, _Y)))(jnp.stack([_X, _X])),
    ):
        _assert_same(transform(compiled), transform(exact))


def test_a_nan_derivative_stays_where_it_belongs():
    kernel = compile_kernel(lambda x, y: (jnp.sqrt(x), 2.0 * y))
    _, tangents = jax.jvp(kernel, (0.0, 1.0), (0.0, 1.0))
    assert jnp.isnan(tangents[0]) and tangents[1] == 2.0
    assert jax.grad(lambda y: kernel(0.0, y)[1])(1.0) == 2.0


def test_other_inputs_and_nesting_need_no_new_program(caplog):
    def function(x: Any, y: Any) -> Any:
        return jnp.tanh(x * y) + x**3, jnp.cos(y) * x

    kernel = compile_kernel(function)
    x, y = jnp.asarray(0.4), jnp.asarray(1.1)
    jax.grad(lambda a: kernel(a, y)[0])(x)

    def again() -> Any:
        by_y = jax.grad(lambda b: kernel(x, b)[1])(y)
        both = jax.grad(lambda a: kernel(a, 2.0 * a)[0] * kernel(a, a)[1])(x)

        def outer(a: Any) -> Any:
            # An implicit solver linearizes its equations at a detached solution.
            _, slope = jax.linearize(lambda b: kernel(b, y)[0], jax.lax.stop_gradient(a))
            return a * slope(1.0)

        return by_y, both, jax.linearize(outer, x)[0]

    names = _compiled(again, caplog)
    assert not [n for n in names if "_linearize" in n]
    assert names, "the log has to show the small programs around the kernel"


def test_the_parameters_of_a_package_take_part_only_when_they_vary(caplog):
    names = ["propane", "n-butane"]
    a = component_arrays(names)
    package = cubic_package(a["tc"], a["pc"], a["omega"], ideal_gas_coeffs([get(n) for n in names]))
    z = jnp.array([0.4, 0.6])

    def enthalpy(t: Any, **parameters: Any) -> Any:
        return replace(package, **parameters).mixture_enthalpy(t, 8e5, z)

    jax.grad(enthalpy)(330.0)

    def linearized(function: Any) -> int:
        return sum("_linearize" in name for name in _compiled(function, caplog))

    # The first parameter that varies makes a program for all of them.
    assert linearized(lambda: jax.grad(enthalpy)(331.0)) == 0
    assert linearized(lambda: jax.grad(lambda tc: enthalpy(330.0, tc=tc))(package.tc)) == 1
    assert linearized(lambda: jax.grad(lambda pc: enthalpy(330.0, pc=pc))(package.pc)) == 0

    slope = jax.grad(lambda tc: enthalpy(330.0, tc=tc))(package.tc)
    step = jnp.array([1e-3, 0.0])
    difference = enthalpy(330.0, tc=package.tc + step) - enthalpy(330.0, tc=package.tc - step)
    assert float(slope[0]) == pytest.approx(float(difference) / 2e-3, rel=1e-5)


def test_known_numbers_leave_their_tracers():
    seen: list[Any] = []

    def record(x: Any) -> Any:
        seen.append((known(x), isinstance(settled(x, detach=True), jax.core.Tracer)))
        return beneath(lambda v: seen.append(type(v)) or v, x, detach=True) + x

    assert jax.grad(record)(2.0) == 1.0
    assert seen[0] == (True, False)
    assert not issubclass(seen[1], jax.core.Tracer)
    seen.clear()
    assert jax.jit(record)(2.0) == 4.0
    assert seen[0] == (False, True)
    assert issubclass(seen[1], jax.core.Tracer)
    # Dropping a derivative takes a request, because an outer one may still need it.
    jax.grad(lambda x: seen.append(settled(x)) or x)(2.0)
    assert isinstance(seen[-1], jax.core.Tracer)


def test_a_detached_solver_reuses_its_programs(caplog):
    @jax.jit
    def solver(x: Any) -> Any:
        return jax.lax.while_loop(lambda v: jnp.all(v > 1e-3), lambda v: v / 2.0, x)

    x = jnp.asarray(3.0)
    solver(x)

    def nested(a: Any) -> Any:
        return jax.linearize(lambda b: b + primal_call(solver, (b,)), a)[1](1.0)

    names = _compiled(lambda: jax.linearize(nested, x)[0], caplog)
    assert not [n for n in names if "solver" in n]
    assert any("solver" in n for n in _compiled(lambda: solver(jnp.ones(2)[:1]), caplog))


def test_a_result_can_ignore_the_inputs_and_a_report_has_no_derivative():
    def function(x: Any) -> Any:
        return {"fixed": jnp.asarray(3.0), "x": 2.0 * x, "report": residual_report(x * jnp.ones(2))}

    kernel = compile_kernel(function)
    value, push = jax.linearize(kernel, 1.0)
    tangents = push(1.0)
    assert value["fixed"] == 3.0 and tangents["fixed"] == 0.0
    assert tangents["x"] == 2.0
    assert tangents["report"].residual_norm == 0.0

    def status(x: Any) -> Any:
        report = kernel(x)["report"]
        assert int(report.status) == int(SolveStatus.MAX_ITERATIONS)
        return x

    jax.grad(status)(1.0)


def test_single_precision_inputs_have_derivatives():
    kernel = compile_kernel(lambda x, y: (x**2, x * y))
    single = jnp.asarray(3.0, dtype=jnp.float32)
    for x, y in ((single, 2.0), (single, single), (3.0, single)):
        for transform in (jax.grad, jax.jacfwd):
            slope = transform(lambda v, y=y: jnp.sum(jnp.stack(kernel(v, y))))(x)
            assert float(slope) == pytest.approx(6.0 + float(y))


def test_a_complex_result_keeps_its_imaginary_part():
    kernel = compile_kernel(lambda x: (x * (1.0 + 2.0j), x**2))
    value, tangent = jax.jvp(lambda x: jnp.imag(kernel(x)[0]), (1.5,), (1.0,))
    assert value == 3.0 and tangent == 2.0


def test_an_empty_input_has_an_empty_derivative():
    kernel = compile_kernel(lambda x: (x * 2.0, jnp.ones(2)))
    assert jax.grad(lambda x: jnp.sum(kernel(x)[0]))(jnp.zeros(0)).shape == (0,)


def test_a_compiled_function_takes_any_call():
    traces = []

    @compile_function("power", "unused")
    def scaled(x: Any, model: Any = None, *, power: Any = 2) -> Any:
        traces.append(1)
        factor = 1.0 if model is None else model.factor
        return factor * jnp.asarray(x) ** (power[0] if isinstance(power, list) else power)

    class Model:
        factor = 3.0

    # A whole number, a real one, and an array share a program.
    assert [float(scaled(x)) for x in (2, 2.0, jnp.asarray(2.0))] == [4.0, 4.0, 4.0]
    assert len(traces) == 1
    assert float(scaled(2.0, power=3)) == 8.0
    # Neither a model that JAX can't see into nor an unhashable option can be compiled.
    assert float(scaled(2.0, Model())) == 12.0
    assert float(scaled(2.0, power=[3])) == 8.0
    assert float(jax.grad(scaled)(3.0)) == pytest.approx(6.0)
    assert float(jax.jit(jax.grad(scaled))(3.0)) == pytest.approx(6.0)


def test_estimated_vapor_pressures_warn_on_every_call():
    c = component_arrays(["ethanol", "water"])
    model = margules(0.5, 0.5)
    for _ in range(2):
        with pytest.warns(UserWarning, match="estimates from the critical constants"):
            bubble_pressure_gamma(model, 350.0, jnp.array([0.4, 0.6]), c["tc"], c["pc"], c["omega"])
