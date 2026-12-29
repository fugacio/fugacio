"""Room for compiled kernels in a long session."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import pytest

from fugacio.sim import compilation


def test_old_kernels_are_released_before_the_process_runs_out_of_maps(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    maps, released = [49, 100], []
    clear = jax.clear_caches
    monkeypatch.setattr(compilation, "_kernels", compilation._Kernels())
    monkeypatch.setattr(compilation, "_memory_maps", lambda: tuple(maps))
    monkeypatch.setattr(jax, "clear_caches", lambda: (released.append(1), clear()))

    assert not compilation.make_room()
    maps[0] = 51
    assert not compilation.make_room()  # Nothing compiled since the last look.

    @jax.jit
    def crowded(x: jax.Array) -> jax.Array:
        # Releasing kernels while JAX traces a function is safe.
        compilation.make_room()
        return jnp.sin(x) * x

    jax.jit(jnp.tan)(jnp.ones(4))
    value, slope = jax.value_and_grad(crowded)(2.0)
    assert float(value) == pytest.approx(1.8185948536513634)
    assert float(slope) == pytest.approx(0.0770037537313969)
    assert released == [1]
    # The function above filled the space by itself, so releasing it again is no use.
    assert not compilation.make_room()
    jax.jit(jnp.cos)(jnp.ones(5))
    assert compilation.make_room()


def test_no_limit_on_memory_maps_leaves_the_kernels_alone(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(compilation, "_kernels", compilation._Kernels())
    monkeypatch.setattr(compilation, "_memory_maps", lambda: None)
    assert not compilation.make_room()
