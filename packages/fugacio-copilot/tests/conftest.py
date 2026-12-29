"""Release compiled kernels between modules.

The tools reach most of the engine, and JAX keeps every kernel it compiles for the life
of the process. Together they take more than 10 GB, enough to abort the test run. The
on-disk cache makes a kernel that a later module needs again cheap to reload.
"""

from collections.abc import Iterator

import jax
import pytest


@pytest.fixture(autouse=True, scope="module")
def release_compiled_kernels() -> Iterator[None]:
    yield
    jax.clear_caches()
