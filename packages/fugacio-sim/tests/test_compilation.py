"""Room for compiled kernels in a long session."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import jax
import jax.numpy as jnp
import pytest

from fugacio.sim import compilation


def test_old_kernels_are_released_before_the_process_runs_out_of_maps(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # The kernels of a plant with a recycle take about 60% of the maps, and must stay.
    maps, released = [62, 100], []
    clear = jax.clear_caches
    monkeypatch.setattr(compilation, "_kernels", compilation._Kernels())
    monkeypatch.setattr(compilation, "_memory_maps", lambda: tuple(maps))
    monkeypatch.setattr(jax, "clear_caches", lambda: (released.append(1), clear()))

    assert not compilation.make_room()
    maps[0] = 76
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


def test_the_compilation_cache_goes_in_the_user_cache_directory(tmp_path) -> None:
    program = (
        "import jax, jax.numpy as jnp\n"
        "from fugacio.sim import enable_compilation_cache\n"
        "print(enable_compilation_cache())\n"
        "jax.jit(jnp.sin)(jnp.ones(3))\n"
    )
    env = {**os.environ, "XDG_CACHE_HOME": str(tmp_path), "LOCALAPPDATA": str(tmp_path)}
    env.pop("JAX_COMPILATION_CACHE_DIR", None)
    run = subprocess.run(
        [sys.executable, "-c", program], env=env, capture_output=True, text=True, check=True
    )
    directory = Path(run.stdout.strip())
    assert any(directory.iterdir())
    if sys.platform != "darwin":
        assert tmp_path.resolve() in directory.parents
