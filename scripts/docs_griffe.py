"""A Griffe extension that prepares the packages' docstrings for the site.

It reads ``#:`` comments as docstrings, because the packages document their
constants that way and Griffe would otherwise leave them out::

    #: Universal gas constant ``R`` (J/mol/K), CODATA 2018.
    R = 8.314462618

It also translates what's left of reStructuredText, which Markdown shows as is:
the double colon before an indented block and roles such as ``:func:``. Powers
outside code, as in ``m^3``, become superscripts.
"""

from __future__ import annotations

import ast
import re
from typing import Any

import griffe

_SUPERSCRIPT = str.maketrans("-0123456789", "⁻⁰¹²³⁴⁵⁶⁷⁸⁹")
_ROLE = re.compile(r":(?:py:)?(?:attr|class|data|exc|func|meth|mod):`~?")
_CODE = re.compile(r"(``.+?``|`[^`\n]+`)", re.S)


def comment_above(lines: list[str], lineno: int) -> str:
    """Return the ``#:`` comment that ends on the line before ``lineno``."""
    found: list[str] = []
    for line in reversed(lines[: lineno - 1]):
        text = line.strip()
        if not text.startswith("#:"):
            break
        found.append(text[2:].removeprefix(" "))
    return "\n".join(reversed(found)).strip()


def to_markdown(text: str) -> str:
    """Translate reStructuredText markup, leaving literal blocks alone."""
    done: list[str] = []
    literal: int | None = None
    for line in _ROLE.sub("`", text).splitlines():
        indent = len(line) - len(line.lstrip())
        if literal is not None and line.strip() and indent <= literal:
            literal = None
        if literal is None and re.fullmatch(r"-{3,}", line.strip()) and done and done[-1].strip():
            line = line.replace("-", "=")  # a heading one level below the module's
        elif literal is None and line.rstrip().endswith("::"):
            line = line.rstrip()[:-1]
            literal = indent
        elif literal is None:
            parts = _CODE.split(line)
            parts[::2] = [
                re.sub(r"(?<=[a-zA-Z])\^(-?\d)\b", lambda m: m[1].translate(_SUPERSCRIPT), part)
                for part in parts[::2]
            ]
            line = "".join(parts)
        done.append(line)
    return "\n".join(done)


def type_of(value: Any) -> str | None:
    """Name the type of a constant from the expression that sets it."""
    try:
        node = ast.parse(str(value), mode="eval").body
    except SyntaxError:
        return None
    if isinstance(node, ast.Constant):
        return type(node.value).__name__
    if isinstance(node, ast.Tuple | ast.Dict | ast.List):
        return type(node).__name__.lower()
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
        return node.func.id if node.func.id[0].isupper() or node.func.id == "tuple" else None
    return None


class SiteDocstrings(griffe.Extension):
    """Complete and translate the docstring of every object."""

    def on_attribute_instance(
        self, *, node: ast.AST | griffe.ObjectNode, attr: griffe.Attribute, **_: Any
    ) -> None:
        if attr.docstring or not attr.lineno or isinstance(node, griffe.ObjectNode):
            return
        text = comment_above(attr.lines_collection[attr.filepath], attr.lineno)
        if text:
            attr.docstring = griffe.Docstring(
                to_markdown(text), lineno=attr.lineno - 1, parent=attr
            )
            if attr.annotation is None and attr.value is not None:
                attr.annotation = type_of(attr.value)

    def on_instance(self, *, obj: griffe.Object, **_: Any) -> None:
        if obj.docstring:
            obj.docstring.value = to_markdown(obj.docstring.value)
