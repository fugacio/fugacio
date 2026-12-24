"""MkDocs hooks: generated reference tables and links from prose to the API.

The hooks do four things on every build, so none of them can go stale:

* A ``<!-- generated: NAME -->`` comment in a page becomes a table read from the
  installed packages (`TABLES` lists the names).
* Inline code that names a public symbol links to its entry in the API
  reference. Only the first mention in each section links.
* ``llms.txt`` lists every page with its description, for language models.
* Parts of the theme that a screen reader would announce without a name get one.
"""

from __future__ import annotations

import argparse
import re
from collections.abc import Callable, Iterator
from html import unescape
from pathlib import Path
from typing import Any
from unittest.mock import patch

import griffe

PACKAGES = ("fugacio.thermo", "fugacio.sim", "fugacio.copilot")
SOURCES = [f"packages/{name}/src" for name in ("fugacio-thermo", "fugacio-sim", "fugacio-copilot")]

# Exported names that prose also uses for an argument, a unit, or a plain word.
_SKIP = {"R", "get", "area", "field", "ensure", "report"}


def _table(headers: list[str], rows: list[list[str]], right: frozenset[int] = frozenset()) -> str:
    rule = ["---:" if k in right else "---" for k in range(len(headers))]
    lines = [headers, rule, *rows]
    return "\n".join("| " + " | ".join(cell for cell in row) + " |" for row in lines)


def _cell(text: str) -> str:
    return " ".join(text.split()).replace("|", "\\|")


# ---------- Generated tables ----------


def _components() -> str:
    from fugacio.thermo.components import DATABASE

    rows = [
        [
            c.name,
            re.sub(r"(\d+)", r"<sub>\1</sub>", c.formula),
            c.cas,
            f"{c.mw:.2f}",
            f"{c.tc:.1f}",
            f"{c.pc / 1e5:.1f}",
            f"{c.omega:.3f}",
            f"{c.tb:.1f}",
        ]
        for c in sorted(DATABASE.values(), key=lambda c: c.name.lower())
    ]
    return _table(
        ["Name", "Formula", "CAS number", "M, g/mol", "Tc, K", "Pc, bar", "ω", "Tb, K"],
        rows,
        frozenset(range(3, 8)),
    )


def _component_count() -> str:
    from fugacio.thermo.components import DATABASE

    return str(len(DATABASE))


def _fluid_count() -> str:
    from fugacio.thermo import reference_fluid_names

    return str(len(reference_fluid_names()))


def _fluids() -> str:
    from fugacio.thermo import reference_fluid, reference_fluid_names

    rows = []
    for name in reference_fluid_names():
        f = reference_fluid(name)
        rows.append(
            [
                name,
                f.cas,
                f"{f.t_critical:.2f}",
                f"{f.p_critical / 1e5:.2f}",
                f"{f.t_triple:.2f}",
                f"{f.t_max:.0f}",
                f"{f.p_max / 1e6:.0f}",
                f"`{f.bibtex_eos}`",
            ]
        )
    return _table(
        ["Fluid", "CAS number", "Tc, K", "Pc, bar", "Tmin, K", "Tmax, K", "Pmax, MPa", "Source"],
        rows,
        frozenset(range(2, 7)),
    )


_TOOL_GROUPS = (
    (
        "Components and properties",
        (
            "list_components",
            "component_properties",
            "physical_properties",
            "binary_diffusivity",
            "saturation_pressure",
            "bubble_pressure",
        ),
    ),
    (
        "Reference fluids and steam",
        (
            "steam_state",
            "reference_fluid_state",
            "reference_saturation",
            "steam_utility_requirements",
            "steam_turbine",
        ),
    ),
    (
        "Phase behavior",
        (
            "activity_coefficients",
            "vle_diagram",
            "find_azeotrope",
            "liquid_liquid_split",
            "three_phase_flash",
            "residue_curve_map",
            "solvent_screening",
            "fit_activity_parameters",
        ),
    ),
    (
        "PC-SAFT",
        (
            "saft_flash",
            "saft_density",
            "saft_saturation_pressure",
            "saft_bubble_pressure",
            "saft_residual_enthalpy",
        ),
    ),
    (
        "Unit operations",
        (
            "flash_drum",
            "heat_exchanger",
            "two_sided_heat_exchanger",
            "compressor",
            "pump",
            "valve",
            "flash_sensitivity",
            "optimize_flash_temperature",
        ),
    ),
    (
        "Distillation and absorption",
        (
            "shortcut_distillation",
            "rigorous_distillation",
            "absorber",
            "optimize_column_reflux",
            "size_column",
        ),
    ),
    (
        "Reactions",
        ("heat_of_reaction", "reaction_equilibrium", "reactor", "reactive_flash", "fit_kinetics"),
    ),
    (
        "Economics",
        (
            "equipment_cost",
            "heat_exchanger_cost",
            "utility_cost",
            "annual_cost",
            "net_present_value",
        ),
    ),
    (
        "Heat integration",
        (
            "heat_integration_targets",
            "composite_curves",
            "optimum_dt_min",
            "heat_exchanger_network",
        ),
    ),
    (
        "Dynamics and control",
        (
            "identify_fopdt",
            "tune_pid",
            "closed_loop_response",
            "recommend_pid_tuning",
            "lqr_design",
            "kalman_design",
            "simulate_mpc",
            "tune_mpc_weights",
        ),
    ),
    (
        "Measured evidence",
        (
            "measured_corpus",
            "inspect_thermodynamic_evidence",
            "checked_flash",
            "fit_measured_binary",
        ),
    ),
    ("Process cases", ("case_format", "case_example", "validate_case", "solve_case")),
)


def _tools() -> str:
    from fugacio.copilot import default_registry

    registry = default_registry()
    listed = [name for _, names in _TOOL_GROUPS for name in names]
    if sorted(listed) != sorted(registry):
        difference = sorted(set(listed) ^ set(registry))
        raise ValueError(f"update _TOOL_GROUPS in scripts/docs_hooks.py: {difference}")
    parts = []
    for title, names in _TOOL_GROUPS:
        rows = []
        for name in names:
            schema = registry[name].parameters
            required = set(schema.get("required", ()))
            arguments = ", ".join(
                f"`{key}`" + ("" if key in required else "?")
                for key in schema.get("properties", {})
            )
            does = _cell(registry[name].description).replace("^2", "²").replace("^3", "³")
            rows.append([f"`{name}`", does, arguments or "None"])
        parts.append(f"## {title}\n\n" + _table(["Tool", "What it does", "Arguments"], rows))
    return "\n\n".join(parts)


def _tool_count() -> str:
    from fugacio.copilot import default_registry

    return str(len(default_registry()))


#: What to write for each setting that isn't a single number with a unit.
_STRUCTURED = {
    "condenser": '`"total"` (the default), `"partial"`, or `null`',
    "feed_stages": "A list with a stage number for each inlet",
    "flow": '`"counter"` (the default) or `"co"`',
    "fractions": "A list with a fraction for each outlet",
    "key": "The name of the reactant that `conversion` refers to",
    "n_stages": "A whole number from 2 to 500",
    "nu": "A list with a stoichiometric coefficient for each component",
    "reaction_set": "The name of a set under `reaction_sets`",
    "reaction_volumes": "A list with a volume for each stage",
    "reboiler": '`"kettle"` (the default) or `null`',
    "side_draws": "A list of [side draws](#side-draws-and-stage-duties)",
    "specs": "A list of [column specifications](#column-specifications)",
    "split_to_top": "A list with a fraction for each component",
    "stage_duties": "A list of [stage duties](#side-draws-and-stage-duties)",
    "steps": "A whole number from 1 to 4,096; 64 by default",
    "zones": "A whole number from 1 to 100; 1 by default",
}


def _case_units() -> str:
    from fugacio.sim.cases.quantities import UNITS
    from fugacio.sim.cases.registry import registry_schema

    si: dict[tuple[int, ...], str] = {}
    for name, unit in UNITS.items():
        if unit.factor == 1.0 and unit.offset == 0.0:
            si.setdefault(tuple(unit.dimension), name)

    def count(bounds: list[int]) -> str:
        lo, hi = bounds
        return str(lo) if lo == hi else f"{lo} or more"

    parts = []
    for kind in registry_schema():
        one_of, required = kind["exactly_one"], kind["required"]
        rows = []
        for setting in kind["settings"]:
            scalar = kind["scalar_settings"].get(setting)
            if scalar is None:
                unit, limits = _STRUCTURED[setting], ""
            else:
                dimension = tuple(scalar["si_dimension"])
                unit = "Dimensionless" if not any(dimension) else si.get(dimension, "")
                if scalar["temperature_difference"]:
                    unit = "delta_K"
                unit = unit if unit == "Dimensionless" else f"`{unit}`"
                lo, hi = scalar["lower_si"], scalar["upper_si"]
                if lo is not None and hi is not None:
                    limits = f"{lo:g} to {hi:g}"
                elif lo is not None:
                    limits = f"At least {lo:g}"
                elif scalar["positive"]:
                    limits = "Positive"
                else:
                    limits = ""
            if setting in required:
                need = "Required"
            elif setting in one_of:
                need = "Exactly one of these"
            elif scalar and scalar["default_si"] is not None:
                need = f"Defaults to {scalar['default_si']:g}"
            else:
                need = "Optional"
            rows.append([f"`{setting}`", need, unit, limits])
        parts.append(
            f"### `{kind['kind']}`\n\n{kind['description']} "
            f"Inlets: {count(kind['inlets'])}. Outlets: {count(kind['outlets'])}.\n\n"
            + _table(["Setting", "Needed", "Value, in SI units", "Limits"], rows)
        )
    return "\n\n".join(parts)


def _case_quantities() -> str:
    from fugacio.sim.cases import quantities as q

    labels = {
        "Dimensionless": q.DIMENSIONLESS,
        "Pressure": q.PRESSURE,
        "Molar flow": q.FLOW,
        "Mass flow": q.MASS_FLOW,
        "Power": q.POWER,
        "Energy": q.ENERGY,
        "Molar energy": q.MOLAR_ENERGY,
        "Length": q.LENGTH,
        "Area": q.AREA,
        "Volume": q.VOLUME,
        "Concentration": q.CONCENTRATION,
        "Reaction rate": q.REACTION_RATE,
        "Time": q.TIME,
        "Heat conductance": q.CONDUCTANCE,
        "Heat-transfer coefficient": q.FILM,
        "Money": q.MONEY,
        "Annual cost": q.ANNUAL_COST,
        "Energy price": q.ENERGY_PRICE,
    }
    names: dict[tuple[int, ...], list[str]] = {}
    for name, unit in q.UNITS.items():
        names.setdefault(tuple(unit.dimension), []).append(name)
    temperatures = names.pop(tuple(q.TEMPERATURE))
    rows = [
        ["Temperature", ", ".join(f"`{u}`" for u in temperatures if "delta" not in u)],
        ["Temperature difference", ", ".join(f"`{u}`" for u in temperatures if "delta" in u)],
    ]
    for label, dimension in labels.items():
        rows.append([label, ", ".join(f"`{u}`" for u in names.pop(tuple(dimension)))])
    if names:
        raise ValueError(f"label these units in scripts/docs_hooks.py: {names}")
    return _table(["Quantity", "Units"], rows)


class _Captured(Exception):
    """Carries the parser out of the CLI's `main` before it parses anything."""


def _cli_parser() -> argparse.ArgumentParser:
    from fugacio.sim.cases import cli

    def capture(parser: argparse.ArgumentParser, *_: Any, **__: Any) -> None:
        raise _Captured(parser)

    with patch.object(argparse.ArgumentParser, "parse_args", capture):
        try:
            cli.main([])
        except _Captured as caught:
            return caught.args[0]
    raise RuntimeError("the CLI no longer builds its parser in main()")


_CLI_ABOUT = {
    "example": "Export a built-in case as JSON.",
    "registry": "Print every unit kind a case can use, with its ports and settings.",
    "validate": "Check a case and its property package without solving it.",
    "diagnose": "Report the process structure (partitions, tears, and matrix sizes) without "
    "solving it.",
    "run": "Solve a case, audit it, and save the run.",
    "sweep": "Run a case at every point of a parameter grid.",
    "optimize": "Minimize or maximize a metric over bounded parameters.",
    "sensitivities": "Differentiate metrics with respect to parameters, and check the result "
    "against finite differences.",
    "profile": "Record timings and peak memory for a run and its derivatives.",
    "inspect": "Verify a saved artifact's hash and print it.",
    "compare": "Compare two saved runs, metric by metric.",
    "replay": "Run a saved case again with its recorded settings.",
}

_CLI_OPTIONS = {
    "--backend": "How to solve the flowsheet: unit by unit, or as one system of equations.",
    "--column-solver": "The linear solver inside rigorous columns.",
    "--plant-solver": "The linear solver for the process Jacobian.",
    "--recycle-method": "The method that converges recycle loops.",
    "--overrides": "A JSON file of parameter values for this run.",
    "--workspace": "The directory that stores runs and studies.",
    "--jax-cache": "Keep compiled kernels in this directory. The `FUGACIO_JAX_CACHE` environment "
    "variable sets the default.",
    "--report": "Also write a report in Markdown to this file.",
    "--output": "Also write the result as JSON to this file.",
    "name": "The example to export.",
    "output": "The file to write.",
    "artifact_id": "The ID printed when the artifact was saved.",
    "baseline_id": "The run to compare against.",
    "candidate_id": "The run to compare.",
    "run_id": "The run to repeat.",
}


def _or(names: list[str]) -> str:
    quoted = [f"`{name}`" for name in names]
    if len(quoted) < 3:
        return " or ".join(quoted)
    return ", ".join(quoted[:-1]) + f", or {quoted[-1]}"


def _cli_row(action: argparse.Action) -> list[str]:
    flag = action.option_strings[0] if action.option_strings else ""
    label = flag or action.dest
    switch = flag and action.nargs == 0  # such as --report, which `run` gives a file
    about = (not switch and _CLI_OPTIONS.get(label)) or f"{(action.help or '').rstrip('.')}."
    about = about[0].upper() + about[1:]
    if action.choices:
        about += f" Choose {_or(list(action.choices))}."
    if flag and isinstance(action.default, str):
        about += f" The default is `{action.default}`."
    return [f"`{flag or label.upper()}`", about]


def _cli() -> str:
    parser = _cli_parser()
    sub = next(a for a in parser._actions if isinstance(a, argparse._SubParsersAction))
    missing = set(sub.choices) ^ set(_CLI_ABOUT)
    if missing:
        raise ValueError(f"describe these commands in scripts/docs_hooks.py: {sorted(missing)}")
    actions = {
        name: [a for a in command._actions if not isinstance(a, argparse._HelpAction)]
        for name, command in sub.choices.items()
    }
    # The studies declare --overrides but always reject it (issue 30).
    actions = {
        name: [a for a in found if name == "run" or "--overrides" not in a.option_strings]
        for name, found in actions.items()
    }
    used: dict[str, list[argparse.Action]] = {}
    for action in (a for found in actions.values() for a in found if a.option_strings):
        used.setdefault(action.option_strings[0], []).append(action)
    shared = {flag: found[0] for flag, found in used.items() if len(found) > 2}

    parts = []
    for name, found in actions.items():
        usage = " ".join(
            [f"fugacio {name}", *(a.dest.upper() for a in found if not a.option_strings)]
        )
        flags = [a.option_strings[0] for a in found if a.option_strings]
        if flags:
            usage += " [OPTIONS]"
        rows = [
            _cli_row(a)
            for a in found
            if a.dest not in {"case", "request"} and not set(a.option_strings) & set(shared)
        ]
        text = f"### `{name}`\n\n{_CLI_ABOUT[name]}\n\n```bash\n{usage}\n```\n\n"
        if rows:
            text += _table(["Argument", "Meaning"], rows) + "\n\n"
        common = [flag for flag in flags if flag in shared]
        also = "also " if rows else ""
        if len(common) == len(shared):
            text += f"It {also}takes every [shared option](#shared-options)."
        elif common:
            names = " and ".join(f"`{flag}`" for flag in common)
            text += f"It {also}takes {names} from the [shared options](#shared-options)."
        parts.append(text)
    options = _table(["Option", "Meaning"], [_cli_row(action) for action in shared.values()])
    parts.append(f"## Shared options\n\n{options}")
    return "\n\n".join(parts)


TABLES: dict[str, Callable[[], str]] = {
    "components": _components,
    "component-count": _component_count,
    "reference-fluids": _fluids,
    "reference-fluid-count": _fluid_count,
    "copilot-tools": _tools,
    "copilot-tool-count": _tool_count,
    "case-units": _case_units,
    "case-quantities": _case_quantities,
    "cli": _cli,
}


# ---------- Links from inline code to the API reference ----------


def _targets() -> dict[str, dict[str, str]]:
    """Map each public name to ``{canonical path: module that exports it}``."""
    loader = griffe.GriffeLoader(search_paths=SOURCES)
    for package in PACKAGES:
        loader.load(package)
    loader.resolve_aliases(implicit=False)
    found: dict[str, dict[str, str]] = {}

    def visit(module: griffe.Module) -> None:
        exported = set(module.exports or ())
        for name, member in module.members.items():
            if name.startswith("_"):
                continue
            if member.is_alias:
                # Only names a package root re-exports on purpose.
                if name not in exported:
                    continue
                try:
                    member = member.final_target
                except griffe.AliasResolutionError:
                    continue
                if not member.path.startswith("fugacio."):
                    continue
            if member.is_module:
                visit(member)
                continue
            if member.is_class or member.is_function:
                found.setdefault(name, {}).setdefault(member.path, module.path)
                if member.is_class:
                    for sub, method in member.members.items():
                        if not sub.startswith("_") and not method.is_alias:
                            found.setdefault(f"{name}.{sub}", {}).setdefault(
                                method.path, module.path
                            )

    for package in PACKAGES:
        visit(loader.modules_collection[package])
    return found


_CACHE: dict[str, Any] = {}


def _resolve(text: str, prefer: list[str]) -> str | None:
    """Return the API identifier for a piece of inline code, if there's exactly one."""
    name = text.removesuffix("()")
    if not re.fullmatch(r"[A-Za-z_][\w.]*", name) or name in _SKIP:
        return None
    if name.startswith("fugacio."):
        return name if name.count(".") > 1 else None
    if "targets" not in _CACHE:
        _CACHE["targets"] = _targets()
    choices = _CACHE["targets"].get(name)
    if not choices:
        return None
    if len(choices) == 1:
        return next(iter(choices))
    for module in prefer:
        inside = [path for path in choices if path.startswith(f"{module}.")]
        if len(inside) == 1:
            return inside[0]
    return None


_TAGS = re.compile(r"(<[^>]+>)")


def _link_code(html: str, prefer: list[str]) -> str:
    """Wrap the first mention of each public symbol in a section in a cross-reference."""

    def pieces() -> Iterator[str]:
        blocked = 0  # depth inside elements that must not contain another link
        seen: set[str] = set()
        parts = _TAGS.split(html)
        k = 0
        while k < len(parts):
            part = parts[k]
            tag = re.match(r"</?([a-zA-Z][\w-]*)", part) if part.startswith("<") else None
            name = tag.group(1).lower() if tag else ""
            if name in {"a", "pre", "h1", "h2", "h3", "h4", "h5", "h6", "svg", "autoref"}:
                closing = part.startswith("</")
                if re.fullmatch(r"h[1-6]", name) and not closing:
                    seen = set()
                    own = re.search(r'id="([^"]+)"', part)
                    if own:
                        seen.add(own.group(1))
                blocked += -1 if closing else 1
            elif part == "<code>" and not blocked and parts[k + 2] == "</code>":
                target = _resolve(unescape(parts[k + 1]), prefer)
                if target and target not in seen:
                    seen.add(target)
                    yield (
                        f'<autoref identifier="{target}" optional class="fg-api">'
                        f"<code>{parts[k + 1]}</code></autoref>"
                    )
                    k += 3
                    continue
            yield part
            k += 1

    return "".join(pieces())


# ---------- MkDocs events ----------


def on_page_markdown(markdown: str, *, page: Any, **_: Any) -> str:
    """Expand the generated tables, and drop the instructions for ``docs_examples.py``."""

    def expand(match: re.Match[str]) -> str:
        name = match.group(1)
        if name not in TABLES:
            raise ValueError(f"{page.file.src_path}: unknown generated table {name!r}")
        if name not in _CACHE:
            _CACHE[name] = TABLES[name]()
        return _CACHE[name]

    # The API pages are so long that they'd come first in every search.
    if not page.file.src_path.startswith("api/"):
        page.meta.setdefault("search", {"boost": 3})

    markdown = re.sub(r"^[ ]*<!-- docs-test: .*?-->\n", "", markdown, flags=re.S | re.M)
    return re.sub(r"<!-- generated: ([\w-]+) -->", expand, markdown)


def on_page_content(html: str, *, page: Any, **_: Any) -> str:
    """Link inline code to the API reference."""
    prefer = page.meta.get("api", [])
    return html if prefer is False else _link_code(html, prefer)


_CELL_NAME = re.compile(r"(?<=<code>)[a-z0-9_.]{9,}(?=</code>)")

#: A number and its unit in running text. Code, scripts, and tags are matched
#: first, so that nothing inside them changes.
_QUANTITY = re.compile(
    r"<(pre|code|script|style|svg|title)\b.*?</\1>|<[^>]*>"
    r"|(?<=\d) (?=(?:K|s|ms|h|bar|k?Pa|MPa|atm|°C|k?mol|k?g|kg/m³|mol/s|kg/s|m[²³]?|m/s"
    r"|[kM]?W|kW/K|W/K|W/m²|k?J/mol|[GM]i?B)(?![\w/]))",
    re.S,
)

#: A navigation section with a page of its own. Its label holds only an icon, so
#: the section takes its name from the link.
_SECTION = re.compile(
    r'(md-nav__container">.*?md-ellipsis">\s*)([^<]+?)(\s*<.*?)aria-labelledby="__nav_\w+_label"',
    re.S,
)


def on_post_page(output: str, **_: Any) -> str:
    """Tidy what the theme and the plugins write."""
    # A screen reader would announce these without a name, or with a duplicate.
    search = '<div class="md-search" data-md-component="search" role="dialog"'
    output = output.replace(search, f'{search} aria-label="Search"')
    output = _SECTION.sub(r'\1\2\3aria-label="\2"', output)
    # The table of contents is one landmark, not one for each of its lists.
    output = re.sub(
        r'<nav class="md-nav" aria-label="[^"]*">', '<nav class="md-nav" role="none">', output
    )
    # The loading bar is only decoration.
    output = output.replace(
        'data-md-component="progress" role="progressbar"',
        'data-md-component="progress" aria-hidden="true"',
    )
    output = output.replace(
        '<nav class="md-path" aria-label="Navigation"',
        '<nav class="md-path" aria-label="Breadcrumbs"',
    )
    # The tooltip of a link to a symbol is its import path, not escaped markup.
    output = re.sub(
        r'title="&lt;code class=[^"]*?&lt;code&gt;([\w.]+)&lt;/code&gt;\)"', r'title="\1"', output
    )
    # A line never breaks between a number and its unit.
    output = _QUANTITY.sub(lambda m: "\u00a0" if m[0] == " " else m[0], output)
    # On a narrow screen, a name in a table breaks after an underscore.
    return re.sub(
        r"<td.*?</td>",
        lambda cell: _CELL_NAME.sub(lambda name: name[0].replace("_", "_<wbr>"), cell[0]),
        output,
        flags=re.S,
    )


def on_post_build(*, config: Any, **_: Any) -> None:
    """Write ``llms.txt`` from the navigation."""
    lines = [f"# {config.site_name}", "", f"> {config.site_description}", ""]

    def walk(items: Any, depth: int) -> None:
        for item in items:
            if item.is_section:
                lines.extend(["", f"{'#' * min(depth, 4)} {item.title}", ""])
                walk(item.children, depth + 1)
            elif item.is_page:
                about = item.meta.get("description", "")
                tail = f": {about}" if about else ""
                lines.append(f"- [{item.title}]({item.canonical_url}){tail}")

    walk(_CACHE["nav"].items, 2)
    text = re.sub(r"\n{3,}", "\n\n", "\n".join(lines)).strip() + "\n"
    Path(config.site_dir, "llms.txt").write_text(text, encoding="utf-8")


def on_nav(nav: Any, **_: Any) -> None:
    """Keep the navigation for ``llms.txt``."""
    _CACHE["nav"] = nav
