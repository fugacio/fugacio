"""Check that the text of every documentation figure fits at each screen size.

    uv run --with playwright python scripts/check_figures.py            # every figure
    uv run --with playwright python scripts/check_figures.py txy pinch  # selected figures

It draws each figure in a browser at the width of a phone, a tablet, and a desktop
column. Labels must be at least 11 px high, stay inside the figure, and not touch each
other. Pass ``--shots DIRECTORY`` to keep a picture of each one.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

DOCS = Path(__file__).resolve().parents[1] / "docs"
#: Widths of a figure (px): a phone, a tablet or a card, and the desktop column.
WIDTHS = (328, 480, 690)
#: Smallest type that's comfortable to read (px).
SMALLEST = 11.0

_PAGE = """<!doctype html><html data-md-color-scheme="default"><head><style>{css}</style>
<style>:root{{--md-text-font-family:"Liberation Sans",Arial,sans-serif;
--md-code-font-family:monospace}}body{{margin:20px;width:{width}px;background:#fff}}</style>
</head><body data-md-color-scheme="default" class="md-typeset">{figure}</body></html>"""

_MEASURE = """() => {
  const frame = document.querySelector("svg").getBoundingClientRect();
  return [...document.querySelectorAll("svg text")].map((t) => {
    const b = t.getBoundingClientRect();
    const size = parseFloat(getComputedStyle(t).fontSize) * t.getScreenCTM().a;
    return {text: t.textContent, size, x: b.x - frame.x, y: b.y - frame.y,
            w: b.width, h: b.height, W: frame.width, H: frame.height};
  });
}"""


def problems(labels: list[dict]) -> list[str]:
    """Labels that are too small, cut off, or on top of each other."""
    found = []
    for i, a in enumerate(labels):
        if a["size"] < SMALLEST:
            found.append(f"{a['text']!r} is {a['size']:.1f} px high")
        beyond = max(-a["x"], a["x"] + a["w"] - a["W"], -a["y"], a["y"] + a["h"] - a["H"])
        if beyond > 1.0:
            found.append(f"{a['text']!r} leaves the figure by {beyond:.0f} px")
        for b in labels[i + 1 :]:
            across = min(a["x"] + a["w"], b["x"] + b["w"]) - max(a["x"], b["x"])
            # A line box is taller than its letters, so let the boxes overlap a little.
            slack = 0.32 * min(a["h"], b["h"])
            down = min(a["y"] + a["h"], b["y"] + b["h"]) - max(a["y"], b["y"]) - slack
            if across > 0.5 and down > 0.5:
                found.append(f"{a['text']!r} touches {b['text']!r}")
    return found


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("names", nargs="*", help="figures to check (default: all)")
    parser.add_argument("--shots", type=Path, help="directory for a picture of each figure")
    arguments = parser.parse_args()
    from playwright.sync_api import sync_playwright

    css = (DOCS / "assets" / "stylesheets" / "fugacio.css").read_text(encoding="utf-8")
    folder = DOCS / "includes" / "figures"
    names = arguments.names or sorted(p.stem for p in folder.glob("*.html"))
    failures = 0
    with sync_playwright() as browser_kit:
        # Set CHROMIUM to use a browser that's already installed.
        browser = browser_kit.chromium.launch(executable_path=os.environ.get("CHROMIUM"))
        page = browser.new_page(device_scale_factor=2)
        for name in names:
            figure = (folder / f"{name}.html").read_text(encoding="utf-8")
            for width in WIDTHS:
                page.set_viewport_size({"width": width + 40, "height": 900})
                page.set_content(_PAGE.format(css=css, width=width, figure=figure))
                for problem in problems(page.evaluate(_MEASURE)):
                    failures += 1
                    print(f"{name} at {width} px: {problem}")
                if arguments.shots:
                    arguments.shots.mkdir(parents=True, exist_ok=True)
                    path = arguments.shots / f"{name}-{width}.png"
                    page.locator("figure").screenshot(path=str(path))
        browser.close()
    print(f"{len(names)} figures, {failures} problems")
    return int(failures > 0)


if __name__ == "__main__":
    raise SystemExit(main())
