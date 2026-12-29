"""Room for compiled kernels in a long session."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import pytest

from fugacio.sim import compilation


def test_old_kernels_are_released_before_the_process_runs_out_of_maps(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    maps, released = [59, 100], []
    clear = jax.clear_caches
    monkeypatch.setattr(compilation, "_seen", set())
    monkeypatch.setattr(compilation, "_memory_maps", lambda: tuple(maps))
    monkeypatch.setattr(jax, "clear_caches", lambda: (released.append(1), clear()))

    assert not compilation.make_room("first")
    maps[0] = 61
    assert not compilation.make_room("first")  # Already compiled.

    @jax.jit
    def crowded(x: jax.Array) -> jax.Array:
        # Releasing kernels while JAX traces a function is safe.
        assert compilation.make_room("second")
        return jnp.sin(x) * x

    value, slope = jax.value_and_grad(crowded)(2.0)
    assert float(value) == pytest.approx(1.8185948536513634)
    assert float(slope) == pytest.approx(0.0770037537313969)
    assert compilation.make_room("first")  # Released with the others.
    assert len(released) == 2


def test_no_limit_on_memory_maps_leaves_the_kernels_alone(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(compilation, "_seen", set())
    monkeypatch.setattr(compilation, "_memory_maps", lambda: None)
    assert not compilation.make_room("anything")
