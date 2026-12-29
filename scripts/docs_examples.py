"""Run the Python examples in the documentation and the README, and check the results they show.

    uv run python scripts/docs_examples.py                  # every page
    uv run python scripts/docs_examples.py quickstart cli   # selected pages

The Python blocks on a page run in order, in one namespace and in a temporary
directory, with each page in its own process. When an expression ends with a
comment that starts with a value, such as ``flash.beta  # 0.747 mol/mol``, the
value is compared with the real one to the precision shown. When a block prints
something and a ``text`` block comes next, the two are compared in the same way,
word by word.

Lines of code that would scroll sideways on a wide screen also fail, in every
language.

A comment before a block changes how it's handled, and doesn't appear on the site:

* ``<!-- docs-test: skip (REASON) -->`` doesn't run it.
* ``<!-- docs-test: raises ValueError -->`` expects its last statement to fail.
* ``<!-- docs-test: only -->`` runs a block that the page itself doesn't show;
  the block goes inside the same comment.
"""

from __future__ import annotations

import argparse
import ast
import contextlib
import io
import math
import os
import re
import subprocess
import sys
import tempfile
import time
import tokenize
import warnings
from collections.abc import Iterator
from dataclasses import dataclass
from itertools import pairwise
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs"
# The number of characters that fit in a code block on a wide screen.
WIDTH = 80

_BLOCK = re.compile(
    r"^(?P<indent>[ ]*)(?:<!-- docs-test: (?P<mark>[^\n]*?) -->\n[ ]*)?"
    r"```python[^\n]*\n(?P<code>.*?)^(?P=indent)```",
    re.S | re.M,
)
_FENCE = re.compile(r"^[ ]*```(?P<language>[^\n]*)\n(?P<body>.*?)^[ ]*```", re.S | re.M)
_HIDDEN = re.compile(r"^<!-- docs-test: only\n(?P<code>.*?)^-->", re.S | re.M)
_NUMBER = r"-?\d[\d,]*(?:\.\d+)?(?:e[+-]?\d+)?"
_VALUE = re.compile(
    rf"(?P<list>\[{_NUMBER}(?:, {_NUMBER})*\])|(?P<word>True|False|None|nan)\b"
    rf"|(?P<text>\"[^\"]*\"|'[^']*')|(?P<number>{_NUMBER})(?![\w^/-])"
)


@dataclass(frozen=True)
class Block:
    line: int
    code: str
    mark: str = ""


def blocks(text: str) -> Iterator[Block]:
    """Yield a page's Python blocks in order."""
    found = []
    for match in _BLOCK.finditer(text):
        indent = len(match["indent"])
        code = "\n".join(line[indent:] for line in match["code"].splitlines())
        line = text.count("\n", 0, match.start("code")) + 1
        found.append(Block(line, code, match["mark"] or ""))
    for match in _HIDDEN.finditer(text):
        found.append(Block(text.count("\n", 0, match.start("code")) + 1, match["code"]))
    yield from sorted(found, key=lambda block: block.line)


def wide_lines(text: str) -> Iterator[tuple[int, int]]:
    """Yield the lines of code that would scroll sideways, with their widths."""
    indent = None
    hidden = False
    for number, line in enumerate(text.splitlines(), 1):
        hidden = "-->" not in line and (hidden or line.startswith("<!-- docs-test: only"))
        if hidden:
            continue
        if line.lstrip().startswith("```"):
            indent = len(line) - len(line.lstrip()) if indent is None else None
        elif indent is not None and len(line) - indent > WIDTH:
            yield number, len(line) - indent


def _matches(shown: str, actual: float) -> bool:
    """Compare a printed number with a value, to one unit in its last digit."""
    shown = shown.replace(",", "")
    mantissa, _, exponent = shown.partition("e")
    decimals = len(mantissa.partition(".")[2])
    unit = 10.0 ** (int(exponent or 0) - decimals)
    if not decimals and not exponent:
        # A round number such as 445,600 is precise to its last nonzero digit.
        digits = mantissa.lstrip("-")
        unit = 10.0 ** (len(digits) - len(digits.rstrip("0"))) if digits.strip("0") else 1.0
        unit = min(unit, max(abs(float(shown)) * 0.01, 1.0)) if unit > 1 else 0.5
    return math.isfinite(actual) and abs(actual - float(shown)) <= unit * 1.0001


def mismatch(comment: str, actual: Any) -> str | None:
    """Explain how a trailing comment disagrees with a value, if it does."""
    comment = re.sub(r"^(?:about|approximately|->|=)\s*", "", comment.lstrip("# ").strip())
    match = _VALUE.match(comment)
    if not match:
        return None
    shown = match.group()
    try:
        if match["list"]:
            flat = actual.ravel().tolist() if hasattr(actual, "ravel") else list(actual)
            numbers = re.findall(_NUMBER, shown)
            good = len(flat) == len(numbers) and all(map(_matches, numbers, map(float, flat)))
        elif shown == "nan":
            good = math.isnan(float(actual))
        elif shown == "None":
            good = actual is None
        elif match["word"]:
            good = bool(actual) == (shown == "True")
        elif match["text"]:
            good = str(getattr(actual, "value", actual)) == shown[1:-1]
        else:
            good = _matches(shown, float(actual))
    except (TypeError, ValueError):
        return None  # the comment describes the value instead of stating it
    return None if good else f"the page shows {shown}, but the result is {actual!r}"


def printed_blocks(text: str) -> dict[int, tuple[int, str]]:
    """Map the line of a Python block to the ``text`` block that follows it, if one does."""
    fences = [(text.count("\n", 0, m.start("body")) + 1, m) for m in _FENCE.finditer(text)]
    return {
        line: (after, shown["body"])
        for (line, code), (after, shown) in pairwise(fences)
        if code["language"].startswith("python") and shown["language"].strip() == "text"
    }


def printed_mismatch(shown: str, printed: str) -> str | None:
    """Explain how a ``text`` block disagrees with what the code printed, if it does."""
    expected, actual = shown.split(), printed.split()
    if len(expected) != len(actual):
        return f"the page shows {len(expected)} words, but the code printed {len(actual)}"
    for word, real in zip(expected, actual, strict=True):
        numbers = re.findall(_NUMBER, word), re.findall(_NUMBER, real)
        same_text = re.sub(_NUMBER, "#", word) == re.sub(_NUMBER, "#", real)
        if not same_text or not all(
            _matches(a, float(b.replace(",", ""))) for a, b in zip(*numbers, strict=True)
        ):
            return f"the page shows {word}, but the code printed {real}"
    return None


def _comments(code: str) -> dict[int, str]:
    """Map line numbers to their trailing comments."""
    tokens = tokenize.generate_tokens(io.StringIO(code).readline)
    return {t.start[0]: t.string for t in tokens if t.type == tokenize.COMMENT}


def run_page(path: Path, *, verbose: bool = False) -> int:
    """Run one page and return its number of failures."""
    text = path.read_text(encoding="utf-8")
    name = path.relative_to(ROOT)
    namespace: dict[str, Any] = {"__name__": "__main__"}
    failures = 0
    shown_after = printed_blocks(text)
    for block in blocks(text):
        if block.mark.startswith("skip"):
            continue
        expected = block.mark.removeprefix("raises ") if block.mark.startswith("raises") else ""
        start = time.perf_counter()
        problem = ""
        printed = io.StringIO()
        output = contextlib.redirect_stdout(printed)
        try:
            tree = ast.parse(block.code)
            comments = _comments(block.code)
            for node in tree.body:
                where = f"{name}:{block.line + node.lineno - 1}"
                if not isinstance(node, ast.Expr):
                    with output:
                        exec(compile(ast.Module([node], []), where, "exec"), namespace)
                    continue
                with output:
                    value = eval(compile(ast.Expression(node.value), where, "eval"), namespace)
                source = ast.get_source_segment(block.code, node) or ""
                if verbose and value is not None:
                    print(f"    {source.splitlines()[0][:80]}  ->  {value!r}"[:400])
                wrong = mismatch(comments.get(node.end_lineno or 0, ""), value)
                if wrong:
                    failures += 1
                    print(f"{where}: {wrong}")
        except Exception as error:
            problem = f"{type(error).__name__}: {error}"
            if expected and type(error).__name__ == expected:
                problem = ""
            elif verbose:
                import traceback

                traceback.print_exc()
        else:
            if expected:
                problem = f"expected {expected}, but nothing was raised"
        line, shown = shown_after.get(block.line, (0, ""))
        if shown and printed.getvalue():
            wrong = printed_mismatch(shown, printed.getvalue())
            if wrong:
                failures += 1
                print(f"{name}:{line}: {wrong}")
        if verbose:
            print(printed.getvalue(), end="")
        if problem:
            failures += 1
            print(f"{name}:{block.line}: {problem.splitlines()[0][:500]}")
        if verbose:
            print(f"  {name}:{block.line} took {time.perf_counter() - start:.1f} s", flush=True)
    return failures


def page_name(path: Path) -> str:
    """Name a page by its place on the site, or as README.md."""
    return str(path.relative_to(DOCS if path.is_relative_to(DOCS) else ROOT))


def pages(names: list[str]) -> list[Path]:
    """Return the pages to run, in a stable order."""
    if names:
        stems = [name.removeprefix("docs/").removesuffix(".md") for name in names]
        return [(ROOT if stem == "README" else DOCS) / f"{stem}.md" for stem in stems]
    return [
        path
        for path in (ROOT / "README.md", *sorted(DOCS.rglob("*.md")))
        if "includes" not in path.parts and any(True for _ in blocks(path.read_text("utf-8")))
    ]


def main() -> int:
    parser = argparse.ArgumentParser(description="Run the examples in the documentation.")
    parser.add_argument("pages", nargs="*", help="page names, such as quickstart")
    parser.add_argument("-v", "--verbose", action="store_true", help="show every result")
    parser.add_argument("--one", action="store_true", help=argparse.SUPPRESS)
    options = parser.parse_args()
    chosen = pages(options.pages)
    if options.one:
        warnings.simplefilter("ignore")
        with tempfile.TemporaryDirectory() as folder:
            # Examples read the repository's data by relative path.
            Path(folder, "examples").symlink_to(ROOT / "examples")
            os.chdir(folder)
            return min(run_page(chosen[0], verbose=options.verbose), 100)
    failed = []
    for path in chosen:
        name = page_name(path)
        start = time.perf_counter()
        command = [sys.executable, __file__, "--one", name, *(["-v"] if options.verbose else [])]
        status = subprocess.run(command, check=False).returncode
        for line, width in wide_lines(path.read_text()):
            print(f"{name}:{line}: {width} characters of code; the limit is {WIDTH}")
            status = status or 1
        seconds = time.perf_counter() - start
        print(f"{'FAILED' if status else 'passed'} {name} in {seconds:.0f} s", flush=True)
        if status:
            failed.append(name)
    print(f"{len(chosen) - len(failed)} of {len(chosen)} pages passed")
    return bool(failed)


if __name__ == "__main__":
    raise SystemExit(main())
