# Common developer tasks. Run `just` (with no args) to list them.

default:
    @just --list

# Create/refresh the workspace virtual environment and lockfile.
sync:
    uv sync --all-packages

# Auto-format and auto-fix lint issues.
fmt:
    uv run ruff format .
    uv run ruff check --fix .

# Lint + format check (no changes made).
lint:
    uv run ruff check .
    uv run ruff format --check .

# Static type check.
types:
    uv run mypy

# Enforce the thermo < sim < copilot import boundaries.
imports:
    uv run lint-imports

# Run the test suite (hermetic; oracle tests excluded).
test:
    uv run pytest

# The unit suite without the whole-plant case studies (several minutes of compiles).
test-fast:
    uv run pytest -m 'not oracle and not plant'

# Opt-in differential tests against external references (thermo / chemicals).
oracles:
    uv run --group oracles pytest -m oracle

# Reconstruct measured evidence and verify held-out predictions and process closure.
qualify:
    uv run python scripts/qualify.py

# Fresh-process, cold-cache column benchmark with physical and gradient checks.
benchmark *args:
    uv run python scripts/benchmark_process.py {{args}}

# Requires Julia 1.10.10 on PATH; the Julia package environment is fully pinned.
clapeyron-oracles:
    julia --project=scripts/julia -e 'using Pkg; Pkg.instantiate()'
    uv run python scripts/clapeyron_oracle.py generate /tmp/fugacio-oracle-input.json
    julia --project=scripts/julia scripts/julia/oracle.jl /tmp/fugacio-oracle-input.json /tmp/fugacio-oracle-output.json
    uv run python scripts/clapeyron_oracle.py verify /tmp/fugacio-oracle-output.json

# Default checks plus measured qualification (foreign oracles have their own tasks).
check: lint types imports test qualify

# Serve the docs site locally with live reload (http://127.0.0.1:8000).
# Social cards are CI-only, so no Cairo/Pango is needed for a local preview.
docs-serve:
    uv run --group docs mkdocs serve

# Build the docs site exactly as CI does (warnings are errors). Enables the
# social-card plugin via CI=true, which needs Cairo/Pango installed locally.
docs-build:
    CI=true uv run --group docs mkdocs build --strict

# Run the Python examples in the docs and check the results they show.
docs-test *pages:
    uv run python scripts/docs_examples.py {{pages}}

# Redraw the docs figures from engine results (minutes of compiles for all of them).
docs-figures *names:
    uv run python scripts/docs_figures.py {{names}}

# Check that the figures' labels fit and are readable on a phone.
docs-figures-check:
    uv run --no-project --with playwright python scripts/check_figures.py
