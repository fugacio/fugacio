"""A Griffe extension that reads ``#:`` comments as docstrings.

The packages document their constants with ``#:`` comments, as in::

    #: Universal gas constant ``R`` (J/mol/K), CODATA 2018.
    R = 8.314462618

Griffe knows only string docstrings, so without this the constants would be
missing from the API reference.
"""

from __future__ import annotations

import ast
from typing import Any

import griffe


def comment_above(lines: list[str], lineno: int) -> str:
    """Return the ``#:`` comment that ends on the line before ``lineno``."""
    found: list[str] = []
    for line in reversed(lines[: lineno - 1]):
        text = line.strip()
        if not text.startswith("#:"):
            break
        found.append(text[2:].removeprefix(" "))
    return "\n".join(reversed(found)).strip()


class CommentDocstrings(griffe.Extension):
    """Give an attribute the ``#:`` comment above it as its docstring."""

    def on_attribute_instance(
        self, *, node: ast.AST | griffe.ObjectNode, attr: griffe.Attribute, **_: Any
    ) -> None:
        if attr.docstring or not attr.lineno or isinstance(node, griffe.ObjectNode):
            return
        text = comment_above(attr.lines_collection[attr.filepath], attr.lineno)
        if text:
            attr.docstring = griffe.Docstring(text, lineno=attr.lineno - 1, parent=attr)
