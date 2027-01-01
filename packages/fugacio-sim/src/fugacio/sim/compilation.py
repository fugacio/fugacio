"""Compilation settings: a persistent cache, shared kernels, and room for new ones.

Every Fugacio kernel compiles once per process (see `fugacio.sim.units`), but a
fresh process compiles again. `enable_compilation_cache` points JAX's
persistent compilation cache at a directory so a second process (a CLI run, a
worker in a sweep, a notebook restart) loads the compiled executables instead.

The cache is keyed by the JAX version, the backend, and the exact program, so
a stale entry is never reused for a different computation. The directory grows with
every distinct program compiled, and it's safe to delete. The command line keeps its
cache in `default_cache_directory`, and a Python program has no cache until you enable
one.
"""

from __future__ import annotations

import hashlib
import os
import platform
import sys
from collections.abc import Callable
from dataclasses import dataclass
from functools import wraps
from pathlib import Path
from typing import Any

import jax
from jax import monitoring


def default_cache_directory() -> Path:
    """The user's cache directory for programs compiled for this kind of processor.

    Compiled programs use the instructions of the processor that they were compiled on,
    so machines that share a home directory get a directory for each kind.

    Returns:
        The directory, which might not exist yet.
    """
    if sys.platform == "win32":
        root = Path(os.environ.get("LOCALAPPDATA") or Path.home() / "AppData" / "Local")
    elif sys.platform == "darwin":
        root = Path.home() / "Library" / "Caches"
    else:
        root = Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache")
    processor = [platform.machine(), platform.processor()]
    cpuinfo = Path("/proc/cpuinfo")
    if cpuinfo.exists():
        lines = cpuinfo.read_text(encoding="utf-8", errors="replace").splitlines()
        processor += sorted({v for v in lines if v.startswith(("flags", "Features"))})
    kind = hashlib.sha256("\n".join(processor).encode()).hexdigest()[:8]
    return root / "fugacio" / f"jax-{platform.machine() or 'cpu'}-{kind}"


def enable_compilation_cache(
    directory: str | Path | None = None, *, min_compile_time_s: float = 0.0
) -> Path:
    """Keep compiled programs on disk, so that the next process doesn't compile them again.

    Call it before the first computation when possible. Calling it later also
    works: the cache is re-initialized so the next compilation uses it.

    Args:
        directory: Cache directory. It's created if missing. ``None`` means
            `default_cache_directory`, which the command line uses too.
        min_compile_time_s: Only programs that took at least this long to
            compile are stored. The default, zero, stores every program, since
            process kernels are small individually but numerous.

    Returns:
        The resolved cache directory.
    """
    path = Path(directory or default_cache_directory()).expanduser().resolve()
    path.mkdir(parents=True, exist_ok=True)
    jax.config.update("jax_compilation_cache_dir", str(path))
    jax.config.update("jax_persistent_cache_min_compile_time_secs", float(min_compile_time_s))
    # JAX decides once per process whether the cache is in use, at the first
    # compilation. Reset that decision so a late call still takes effect.
    try:
        from jax._src import compilation_cache
    except ImportError:  # pragma: no cover - private module moved
        return path
    reset = getattr(compilation_cache, "reset_cache", None)
    if callable(reset):
        reset()
    return path


def share_kernels(function: Callable[..., Any]) -> Callable[..., Any]:
    """Compile a function so that it calls the kernels it shares instead of copying them.

    XLA copies a compiled function, such as the root of a cubic equation of state, into
    each of its uses. A large solver compiles and runs faster when it doesn't. Put this
    decorator inside `jax.jit`. It has no effect on versions of JAX without the setting.

    Args:
        function: The function to compile.

    Returns:
        The compiled function.
    """

    @wraps(function)
    def traced(*args: Any, **kwargs: Any) -> Any:
        try:
            from jax.experimental.xla_metadata import set_xla_metadata
        except ImportError:
            return function(*args, **kwargs)
        with set_xla_metadata(inlineable="false"):
            return function(*args, **kwargs)

    return traced


#: Share of the memory maps a process may have at which old kernels are released. The
#: kernels of a plant with a recycle take about 60% of them, and releasing those would
#: compile the plant again at every design point. The rest must hold what compiles between
#: two calls of `make_room`, which is up to 16% for the same plant.
_CROWDED = 0.75


@dataclass
class _Kernels:
    """What `make_room` knows about the kernels that JAX holds.

    Attributes:
        changed: Whether JAX compiled anything since the last look.
        released: Whether the last look released the kernels.
    """

    changed: bool = True
    released: bool = False


_kernels = _Kernels()


def _notice_compilation(event: str, *_: Any, **__: Any) -> None:
    _kernels.changed |= "compile" in event


monitoring.register_event_duration_secs_listener(_notice_compilation)


def _memory_maps() -> tuple[int, int] | None:
    """Memory maps of this process and the most it may have, where Linux tells."""
    try:
        with open("/proc/self/maps", "rb") as maps:
            count = sum(1 for _ in maps)
        return count, int(Path("/proc/sys/vm/max_map_count").read_text())
    except (OSError, ValueError):
        return None


def make_room() -> bool:
    """Release JAX's compiled kernels if the next large program might not fit.

    JAX keeps every kernel for the life of the process, and each takes a few memory maps.
    Linux allows a process 65,530 of them by default, which some 15 columns of different
    structure use up. XLA then aborts the process. The solvers that compile large programs
    call this first. It takes no time unless something was compiled since the last call.

    Returns:
        Whether it released the kernels. Those still in use compile again when needed.
    """
    if not _kernels.changed:
        return False
    maps = _memory_maps()
    crowded = maps is not None and maps[0] > _CROWDED * maps[1]
    # A program that fills this much by itself would compile again at every call.
    release = crowded and not _kernels.released
    if release:
        jax.clear_caches()
    _kernels.changed, _kernels.released = False, release
    return release


__all__ = ["default_cache_directory", "enable_compilation_cache", "make_room", "share_kernels"]
