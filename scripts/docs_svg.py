"""A small SVG toolkit for the documentation figures.

The figures are inlined into the pages, so they're drawn with CSS classes
instead of colors: one file follows the site's light and dark schemes, its
fonts, and its text size. ``docs/assets/stylesheets/fugacio.css`` styles the
classes, and ``docs/assets/javascripts/figures.js`` reads the ``data-plot``
attribute to add a crosshair and tooltip.

The stylesheet enlarges the text of a figure on a narrow screen, up to 21
units, so leave that much room around a label. ``scripts/check_figures.py``
finds the labels that don't fit.

`Figure` holds one or more `Panel` plots or a process flow diagram drawn with
the `Diagram` methods. ``scripts/docs_figures.py`` holds the figures themselves.
"""

from __future__ import annotations

import json
import math
from collections.abc import Callable, Iterable, Sequence
from html import escape
from pathlib import Path


def _n(value: float) -> str:
    """Format a coordinate with at most one decimal place."""
    text = f"{value:.1f}"
    return text[:-2] if text.endswith(".0") else text


def nice_ticks(lo: float, hi: float, count: int = 5) -> list[float]:
    """Return round tick positions inside ``[lo, hi]``."""
    raw = (hi - lo) / max(count, 1)
    power = 10 ** math.floor(math.log10(raw))
    step = min((m * power for m in (1, 2, 2.5, 5, 10)), key=lambda s: abs(s - raw))
    first = math.ceil(lo / step - 1e-9)
    return [k * step for k in range(first, math.floor(hi / step + 1e-9) + 1)]


def plain(value: float) -> str:
    """Format a tick without trailing zeros, with thousands separators."""
    if abs(value) < 1e-12:
        return "0"
    text = f"{value:,.4f}".rstrip("0").rstrip(".")
    return text.replace("-", "\N{MINUS SIGN}")


class Figure:
    """An SVG canvas with a title, a text description, and a caption."""

    def __init__(self, width: float, height: float, *, label: str) -> None:
        self.width, self.height, self.label = width, height, label
        self.body: list[str] = []
        self.panels: list[Panel] = []

    def add(self, markup: str) -> None:
        self.body.append(markup)

    def text(self, x: float, y: float, content: str, cls: str = "", anchor: str = "start") -> None:
        extra = f' class="{cls}"' if cls else ""
        mid = f' text-anchor="{anchor}"' if anchor != "start" else ""
        self.add(f'<text x="{_n(x)}" y="{_n(y)}"{extra}{mid}>{escape(content)}</text>')

    def path(self, points: Iterable[tuple[float, float]], cls: str, *, close: bool = False) -> None:
        d = "M" + "L".join(f"{_n(x)} {_n(y)}" for x, y in points) + ("Z" if close else "")
        self.add(f'<path class="{cls}" d="{d}"/>')

    def panel(self, box: tuple[float, float, float, float], **options: object) -> Panel:
        made = Panel(self, box, **options)  # type: ignore[arg-type]
        self.panels.append(made)
        return made

    def svg(self) -> str:
        """Return the figure as one line of SVG, which Markdown leaves alone."""
        data = [p.data() for p in self.panels if p.series]
        plot = f' data-plot="{escape(json.dumps(data, separators=(",", ":")))}"' if data else ""
        return (
            f'<svg class="fg-svg" viewBox="0 0 {_n(self.width)} {_n(self.height)}" role="img" '
            f'aria-label="{escape(self.label)}"{plot}>{"".join(self.body)}</svg>'
        )

    def save(self, path: Path, caption: str = "") -> None:
        """Write the figure with its caption as a snippet a page can include."""
        note = f"<figcaption>{caption}</figcaption>" if caption else ""
        frame = f'<div class="fg-plot-frame">{self.svg()}</div>'
        path.write_text(
            f'<figure class="fg-figure" data-search-exclude>{frame}{note}</figure>\n',
            encoding="utf-8",
        )


class Panel:
    """One set of axes on a `Figure`."""

    def __init__(
        self,
        figure: Figure,
        box: tuple[float, float, float, float],
        *,
        xlim: tuple[float, float],
        ylim: tuple[float, float],
        xlabel: str,
        ylabel: str,
        xticks: Sequence[float] | None = None,
        yticks: Sequence[float] | None = None,
        xfmt: Callable[[float], str] = plain,
        yfmt: Callable[[float], str] = plain,
        xname: str = "",
        invert_y: bool = False,
    ) -> None:
        self.fig = figure
        self.left, self.top, self.w, self.h = box
        self.xlim, self.ylim, self.invert_y = xlim, ylim, invert_y
        self.xname = xname or xlabel
        self.series: list[dict[str, object]] = []
        xticks = nice_ticks(*xlim) if xticks is None else xticks
        yticks = nice_ticks(*ylim) if yticks is None else yticks
        right, bottom = self.left + self.w, self.top + self.h
        for tick in yticks:
            y = self.y(tick)
            figure.add(f'<path class="grid" d="M{_n(self.left)} {_n(y)}H{_n(right)}"/>')
            figure.text(self.left - 7, y + 5, yfmt(tick), "tick", "end")
        figure.add(f'<path class="axis" d="M{_n(self.left)} {_n(bottom)}H{_n(right)}"/>')
        for tick in xticks:
            x = self.x(tick)
            figure.add(f'<path class="axis" d="M{_n(x)} {_n(bottom)}v5"/>')
            figure.text(x, bottom + 23, xfmt(tick), "tick", "middle")
        figure.text(right, bottom + 48, xlabel, "", "end")
        figure.text(max(self.left - 44, 0), self.top - 16, ylabel)

    def x(self, value: float) -> float:
        lo, hi = self.xlim
        return self.left + (value - lo) / (hi - lo) * self.w

    def y(self, value: float) -> float:
        lo, hi = self.ylim
        frac = (value - lo) / (hi - lo)
        return self.top + (frac if self.invert_y else 1 - frac) * self.h

    def line(
        self,
        xs: Sequence[float],
        ys: Sequence[float],
        cls: str,
        *,
        name: str = "",
        digits: int = 1,
        unit: str = "",
        style: str = "line",
    ) -> None:
        """Draw a curve. A ``name`` also adds it to the hover readout."""
        points = [(float(a), float(b)) for a, b in zip(xs, ys, strict=True)]
        self.fig.path(((self.x(a), self.y(b)) for a, b in points), f"{style} {cls}")
        if name:
            self.series.append(
                {
                    "name": name,
                    "cls": cls,
                    "unit": unit,
                    "digits": digits,
                    "x": [float(f"{a:.5g}") for a, _ in points],
                    "y": [float(f"{b:.5g}") for _, b in points],
                }
            )

    def area(self, xs: Sequence[float], lo: Sequence[float], hi: Sequence[float], cls: str) -> None:
        upper = [(self.x(float(a)), self.y(float(b))) for a, b in zip(xs, hi, strict=True)]
        lower = [(self.x(float(a)), self.y(float(b))) for a, b in zip(xs, lo, strict=True)]
        self.fig.path(upper + lower[::-1], f"area {cls}", close=True)

    def dot(self, x: float, y: float, cls: str, r: float = 5) -> None:
        self.fig.add(
            f'<circle class="dot {cls}" cx="{_n(self.x(x))}" cy="{_n(self.y(y))}" r="{_n(r)}"/>'
        )

    def note(
        self,
        x: float,
        y: float,
        content: str,
        *,
        dx: float = 0,
        dy: float = 0,
        cls: str = "halo",
        anchor: str = "start",
    ) -> None:
        """Write a label at data coordinates, offset in pixels."""
        self.fig.text(self.x(x) + dx, self.y(y) + dy, content, cls, anchor)

    def hline(self, y: float) -> None:
        self.fig.path([(self.left, self.y(y)), (self.left + self.w, self.y(y))], "ref")

    def vline(self, x: float) -> None:
        self.fig.path([(self.x(x), self.top), (self.x(x), self.top + self.h)], "ref")

    def data(self) -> dict[str, object]:
        """Return what the browser needs to place a crosshair on this panel."""
        return {
            "box": [self.left, self.top, self.w, self.h],
            "xlim": list(self.xlim),
            "ylim": list(self.ylim[::-1] if self.invert_y else self.ylim),
            "xname": self.xname,
            "series": self.series,
        }


class Diagram(Figure):
    """A `Figure` with the symbols of a process flow diagram."""

    def pipe(
        self,
        points: Sequence[tuple[float, float]],
        cls: str = "",
        *,
        head: bool = True,
        tear: bool = False,
    ) -> None:
        """Draw a stream through ``points`` and end it with an arrowhead."""
        pts = [(float(a), float(b)) for a, b in points]
        (x0, y0), (x1, y1) = pts[-2], pts[-1]
        length = math.hypot(x1 - x0, y1 - y0) or 1.0
        ux, uy = (x1 - x0) / length, (y1 - y0) / length
        end = pts[:-1] + ([(x1 - 7 * ux, y1 - 7 * uy)] if head else [pts[-1]])
        self.path(end, f"pipe {cls}{' tear' if tear else ''}".strip())
        if head:
            base = (x1 - 9 * ux, y1 - 9 * uy)
            self.path(
                [
                    (x1, y1),
                    (base[0] - 4.5 * uy, base[1] + 4.5 * ux),
                    (base[0] + 4.5 * uy, base[1] - 4.5 * ux),
                ],
                f"head {cls}".strip(),
                close=True,
            )

    def drum(self, x: float, y: float, w: float = 40, h: float = 84) -> None:
        """Draw a vertical vessel centered at ``(x, y)`` with dished heads."""
        cap = w * 0.28
        top, bottom = y - h / 2 + cap, y + h / 2 - cap
        self.add(
            f'<path class="vessel" d="M{_n(x - w / 2)} {_n(top)}'
            f"A{_n(w / 2)} {_n(cap)} 0 0 1 {_n(x + w / 2)} {_n(top)}V{_n(bottom)}"
            f'A{_n(w / 2)} {_n(cap)} 0 0 1 {_n(x - w / 2)} {_n(bottom)}Z"/>'
        )

    def level(self, x: float, y: float, w: float = 40) -> None:
        """Mark a liquid level inside a drum."""
        self.path([(x - w / 2 + 4, y), (x + w / 2 - 4, y)], "pipe liquid")

    def column(self, x: float, y: float, w: float = 40, h: float = 180, trays: int = 7) -> None:
        self.drum(x, y, w, h)
        gap = (h - 50) / (trays - 1)
        for k in range(trays):
            level = y - h / 2 + 25 + k * gap
            side = -1 if k % 2 else 1
            self.path([(x - side * w / 2, level), (x + side * w * 0.24, level)], "axis")

    def exchanger(self, x: float, y: float, r: float = 17) -> None:
        self.add(f'<circle class="vessel" cx="{_n(x)}" cy="{_n(y)}" r="{_n(r)}"/>')
        self.path(
            [
                (x - r, y),
                (x - r / 2, y),
                (x - r / 6, y - r / 2),
                (x + r / 6, y + r / 2),
                (x + r / 2, y),
                (x + r, y),
            ],
            "pipe",
        )

    def valve(self, x: float, y: float, s: float = 13) -> None:
        self.path(
            [
                (x - s, y - s * 0.62),
                (x + s, y + s * 0.62),
                (x + s, y - s * 0.62),
                (x - s, y + s * 0.62),
            ],
            "vessel",
            close=True,
        )

    def mixer(self, x: float, y: float, s: float = 13) -> None:
        self.path([(x - s, y - s), (x + s, y), (x - s, y + s)], "vessel", close=True)

    def compressor(self, x: float, y: float, s: float = 17) -> None:
        """Draw a compressor whose suction is on the right."""
        self.path(
            [
                (x + s * 0.65, y - s),
                (x + s * 0.65, y + s),
                (x - s * 0.65, y + s * 0.5),
                (x - s * 0.65, y - s * 0.5),
            ],
            "vessel",
            close=True,
        )

    def splitter(self, x: float, y: float, s: float = 13) -> None:
        self.path([(x + s, y - s), (x - s, y), (x + s, y + s)], "vessel", close=True)

    def stirred(self, x: float, y: float, w: float = 52, h: float = 78) -> None:
        """Draw a stirred tank."""
        self.drum(x, y, w, h)
        self.path([(x, y - h / 2 - 9), (x, y + 12)], "pipe")
        self.path(
            [(x - 13, y + 7), (x + 13, y + 17), (x + 13, y + 7), (x - 13, y + 17)],
            "pipe",
            close=True,
        )
