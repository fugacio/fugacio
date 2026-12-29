"""Every public function of the three packages describes its arguments and its result.

The check lives here because the copilot is the one package that depends on both of
the others. It covers module-level functions of modules without a leading underscore.
"""

from __future__ import annotations

import importlib
import inspect
import pkgutil
import re
from collections.abc import Callable, Iterator
from typing import Any

import pytest

PACKAGES = ("fugacio.thermo", "fugacio.sim", "fugacio.copilot")
#: Modules whose docstrings aren't finished. Remove a module once they are.
PENDING = {"fugacio.sim.distillation"}
#: Units that the description of an argument with this name has to state.
UNITS = {
    "t": r"K\b|\(s\)|units", "tc": r"\(K\)", "tb": r"\(K\)", "t_out": r"\(K\)", "t_min": r"\(K\)",
    "t_max": r"\(K\)", "t_ref": r"\(K\)", "p": r"Pa\b|Hessian", "pc": r"\(Pa\)", "p_out": r"\(Pa\)",
    "p_ref": r"\(Pa\)", "dp": r"\(Pa\)", "psat": r"\(Pa\)", "duty": r"\((W|J)\)",
    "mw": r"\(g/mol\)", "rho": r"\(mol/m\^3\)",
}  # fmt: skip
_SECTION = re.compile(r"^(Args|Returns|Yields|Raises|Warns|Attributes|Examples?|Notes?):\s*$", re.M)
_ENTRY = re.compile(r"^ {4}(\*{0,2}\w+(?:, \*{0,2}\w+)*)(?: \([^)]*\))?:(.*(?:\n {5,}.*)*)", re.M)


def public_functions() -> Iterator[tuple[str, Callable[..., Any]]]:
    for package in PACKAGES:
        root = importlib.import_module(package)
        for info in pkgutil.walk_packages(root.__path__, package + "."):
            if any(part.startswith("_") for part in info.name.split(".")) or info.name in PENDING:
                continue
            module = importlib.import_module(info.name)
            for name, value in vars(module).items():
                own = getattr(value, "__module__", None) == info.name
                if own and not name.startswith("_") and inspect.isfunction(_unwrap(value)):
                    yield f"{info.name}.{name}", value


def _unwrap(value: Any) -> Any:
    return inspect.unwrap(value) if callable(value) and not inspect.isclass(value) else value


def sections(docstring: str) -> dict[str, str]:
    parts = _SECTION.split(docstring)
    return dict(zip(parts[1::2], parts[2::2], strict=True))


def problems(function: Callable[..., Any]) -> list[str]:
    docstring = inspect.getdoc(function) or ""
    documented = sections(docstring)
    names = _SECTION.findall(docstring)
    signature = inspect.signature(_unwrap(function))
    described = {
        name.strip("* "): " ".join(text.split())
        for listed, text in _ENTRY.findall(documented.get("Args", ""))
        for name in listed.split(",")
    }
    found = [
        f"no description of {name!r}" for name in signature.parameters if not described.get(name)
    ]
    found += [f"two sections {name!r}" for name in documented if names.count(name) > 1]
    found += [f"no argument {name!r}" for name in described if name not in signature.parameters]
    found += [
        f"no unit for {name!r}: {text!r}"
        for name, text in described.items()
        if name in UNITS and name in signature.parameters and not re.search(UNITS[name], text)
    ]
    returns_nothing = signature.return_annotation in (None, "None")
    if not returns_nothing and not documented.keys() & {"Returns", "Yields"}:
        found.append("no description of the result")
    return found


@pytest.mark.parametrize("package", PACKAGES)
def test_public_functions_describe_their_arguments_and_results(package: str) -> None:
    faults = {
        name: found
        for name, function in public_functions()
        if name.startswith(package + ".") and (found := problems(function))
    }
    assert not faults, "\n".join(f"{name}: {'; '.join(found)}" for name, found in faults.items())


def test_the_check_notices_each_kind_of_fault() -> None:
    def function(t: float, x: float) -> float:
        """Summary.

        Args:
            t: Temperature.
            z: Something else.
        """
        return t * x

    assert problems(function) == [
        "no description of 'x'",
        "no argument 'z'",
        "no unit for 't': 'Temperature.'",
        "no description of the result",
    ]
