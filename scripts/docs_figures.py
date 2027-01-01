"""Draw the documentation figures from real engine results.

Every curve on the site comes from a Fugacio calculation in this file, so a
figure can be regenerated when the engine changes:

    uv run python scripts/docs_figures.py            # every figure
    uv run python scripts/docs_figures.py txy pinch  # selected figures

The output is committed to ``docs/includes/figures`` because some of the
calculations take minutes to compile. Pages include a figure by name with a
snippet, and the site's stylesheet colors it for the active scheme.
"""

from __future__ import annotations

import sys
import time
from collections.abc import Callable
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from docs_svg import Diagram, Figure, plain

OUT = Path(__file__).resolve().parents[1] / "docs" / "includes" / "figures"
FIGURES: dict[str, Callable[[], None]] = {}


def figure(function: Callable[[], None]) -> Callable[[], None]:
    """Register a figure under its function name, with dashes for underscores."""
    FIGURES[function.__name__.replace("_", "-")] = function
    return function


def save(fig: Figure, name: str, caption: str = "") -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    fig.save(OUT / f"{name}.html", caption)


@figure
def flash_sweep() -> None:
    """The landing-page figure: vapor flow and its exact slope."""
    from fugacio.sim import Stream, flash_drum

    feed = Stream.from_fractions(
        ("methane", "propane", "n-pentane"), jnp.array([0.5, 0.3, 0.2]), 100.0, 320.0, 20e5
    )

    def vapor_flow(t: jax.Array) -> jax.Array:
        return flash_drum(feed, t, 20e5)[0].total

    ts = np.linspace(230.0, 410.0, 181)
    value_and_slope = jax.jit(jax.value_and_grad(vapor_flow))
    rows = [value_and_slope(float(t)) for t in ts]
    v = np.array([float(a) for a, _ in rows])
    dv = np.array([float(b) for _, b in rows])

    fig = Figure(
        560,
        344,
        label="Vapor flow from a flash drum against drum temperature, with a tangent line whose "
        "slope is the exact derivative computed by jax.grad.",
    )
    ax = fig.panel(
        (44, 40, 496, 232),
        xlim=(230, 410),
        ylim=(30, 105),
        xlabel="Drum temperature, K",
        ylabel="Vapor flow, mol/s",
        xticks=[240, 280, 320, 360, 400],
        yticks=[40, 60, 80, 100],
    )
    k = int(np.argmin(abs(ts - 320.0)))
    fig.add(f'<g class="fg-tangent">{_tangent(ax, ts, v, dv, k)}</g>')
    # The slider script reads the sweep from this element and moves the tangent.
    ax.line(ts, v, "vapor")
    ax.dot(ts[k], v[k], "ink", 6)
    payload = ";".join(f"{t:g},{a:.4f},{b:.5f}" for t, a, b in zip(ts, v, dv, strict=True))
    fig.add(f'<desc class="fg-sweep">{payload}</desc>')
    save(fig, "flash-sweep")


def _tangent(ax: object, ts: np.ndarray, v: np.ndarray, dv: np.ndarray, k: int) -> str:
    half = 34.0
    t0, t1 = ts[k] - half, ts[k] + half
    y0, y1 = v[k] - half * dv[k], v[k] + half * dv[k]
    x = ax.x  # type: ignore[attr-defined]
    y = ax.y  # type: ignore[attr-defined]
    return f'<path class="line ink thin" d="M{x(t0):.1f} {y(y0):.1f}L{x(t1):.1f} {y(y1):.1f}"/>'


@figure
def txy() -> None:
    from fugacio.sim import azeotrope_temperature, package_for, txy_diagram

    pkg = package_for(("ethanol", "water"), "nrtl")
    d = txy_diagram(pkg, 101325.0, n=81)
    az = azeotrope_temperature(pkg, 101325.0)
    x, t = np.asarray(d.x1), np.asarray(d.t)
    fig = Figure(
        560, 364, label="Temperature-composition diagram for ethanol and water at 1 atm with NRTL."
    )
    ax = fig.panel(
        (44, 40, 496, 252),
        xlim=(0, 1),
        ylim=(350, 375),
        xlabel="Ethanol mole fraction",
        ylabel="Temperature, K",
        yticks=[350, 355, 360, 365, 370, 375],
    )
    grid = np.linspace(0, 1, 121)
    bubble = np.interp(grid, x, t)
    mix = jnp.clip(jnp.asarray(grid), 1e-6, 1 - 1e-6)
    dew_t = jax.jit(jax.vmap(lambda z: pkg.dew_temperature(101325.0, jnp.array([z, 1 - z])).value))
    dew = np.asarray(dew_t(mix))
    ax.area(grid, bubble, np.maximum(dew, bubble), "vapor")
    ax.line(grid, dew, "vapor", name="Dew point", unit="K")
    ax.line(grid, bubble, "liquid", name="Bubble point", unit="K")
    xa, ta = float(az.x1), float(az.t)
    ax.dot(xa, ta, "ink")
    ax.note(xa, ta, f"{xa:.3f} ethanol, {ta:.2f} K", dy=-58, anchor="end", dx=59)
    ax.note(0.25, 360.6, "Two phases", anchor="middle")
    ax.note(0.7, 366, "Vapor", cls="strong halo", anchor="middle")
    ax.note(0.12, 352.6, "Liquid", cls="strong halo", anchor="middle")
    save(
        fig,
        "txy",
        "Ethanol and water at 1 atm on the NRTL package. The bubble and dew curves meet at the "
        "azeotrope, which no ordinary column can cross.",
    )


@figure
def residue_map() -> None:
    from fugacio.sim import package_for, residue_curve

    comps = ("acetone", "methanol", "water")
    pkg = package_for(comps, "nrtl")
    fig = Figure(560, 440, label="Residue curves for acetone, methanol, and water at 1 atm.")
    side = 400.0
    left, bottom = 80.0, 392.0
    height = side * np.sqrt(3) / 2

    def xy(z: np.ndarray) -> tuple[float, float]:
        # acetone bottom left, methanol bottom right, water at the top
        return left + side * (z[1] + 0.5 * z[2]), bottom - height * z[2]

    corners = [xy(np.array(c)) for c in ((1, 0, 0), (0, 1, 0), (0, 0, 1))]
    for frac in (0.2, 0.4, 0.6, 0.8):
        for a, b, c in ((0, 1, 2), (1, 2, 0), (2, 0, 1)):
            p, q = np.zeros(3), np.zeros(3)
            p[a] = q[a] = frac
            p[b] = q[c] = 1 - frac
            fig.path([xy(p), xy(q)], "grid")
    starts = [
        (0.88, 0.08, 0.04),
        (0.70, 0.27, 0.03),
        (0.55, 0.42, 0.03),
        (0.35, 0.62, 0.03),
        (0.15, 0.82, 0.03),
        (0.93, 0.02, 0.05),
        (0.04, 0.93, 0.03),
    ]
    for start in starts:
        z0 = jnp.array(start)
        z = np.asarray(residue_curve(pkg, z0, 101325.0).x)
        z = z[np.all(np.isfinite(z), axis=1)]
        pts = [xy(row) for row in z]
        fig.path(pts, "line liquid")
        mid = int(np.argmin(abs(z[:, 2] - 0.3)))
        if 0 < mid < len(pts) - 1:
            (xa, ya), (xb, yb) = pts[mid - 1], pts[mid + 1]
            d = np.hypot(xb - xa, yb - ya)
            ux, uy = (xb - xa) / d, (yb - ya) / d
            cx, cy = pts[mid]
            fig.path(
                [
                    (cx + 6 * ux, cy + 6 * uy),
                    (cx - 4 * ux - 4 * uy, cy - 4 * uy + 4 * ux),
                    (cx - 4 * ux + 4 * uy, cy - 4 * uy - 4 * ux),
                ],
                "head liquid",
                close=True,
            )
    fig.path(corners, "axis", close=True)
    fig.text(corners[0][0], corners[0][1] + 24, "Acetone, 329 K", "strong", "middle")
    fig.text(corners[1][0], corners[1][1] + 24, "Methanol, 338 K", "strong", "middle")
    fig.text(corners[2][0], corners[2][1] - 14, "Water, 373 K", "strong", "middle")
    save(
        fig,
        "residue-map",
        "Residue curves at 1 atm on NRTL. Each curve follows the liquid left behind as the "
        "mixture boils away, so every one ends at water, the highest-boiling component.",
    )


@figure
def ts_diagram() -> None:
    from fugacio.thermo import reference_fluid, saturation_state, state_ps, state_tp

    water = reference_fluid("water")
    m = float(water.molar_mass)
    per_kg = 1e-3 / m  # J/mol/K -> kJ/kg/K

    ts = np.concatenate([np.linspace(290, 640, 50), np.linspace(641.0, 647.09, 24)])
    sat = [saturation_state(water, t=float(t)) for t in ts]
    sl = np.array([float(s.s_liquid) for s in sat]) * per_kg
    sv = np.array([float(s.s_vapor) for s in sat]) * per_kg

    fig = Figure(560, 394, label="Temperature-entropy diagram for water with a turbine expansion.")
    ax = fig.panel(
        (44, 40, 496, 282),
        xlim=(0, 9),
        ylim=(280, 800),
        xlabel="Entropy, kJ/(kg K)",
        ylabel="Temperature, K",
        xticks=[0, 2, 4, 6, 8],
        yticks=[300, 400, 500, 600, 700, 800],
    )
    # The two branches meet at the critical point.
    s_c = 0.5 * (sl[-1] + sv[-1])
    ts, sl, sv = np.append(ts, 647.096), np.append(sl, s_c), np.append(sv, s_c)
    dome = [(ax.x(s), ax.y(t)) for s, t in zip(sl, ts, strict=True)]
    dome += [(ax.x(s), ax.y(t)) for s, t in zip(sv[::-1], ts[::-1], strict=True)]
    fig.path([(dome[0][0], ax.y(280)), *dome, (dome[-1][0], ax.y(280))], "area liquid", close=True)
    for p, label in ((1e5, "1"), (10e5, "10"), (40e5, "40"), (150e5, "150")):
        point = saturation_state(water, p=p)
        t_sat = float(point.t)
        up = np.linspace(t_sat + 0.05, 800.0, 40)
        s_up = [float(state_tp(water, float(t), p).s) * per_kg for t in up]
        s_all = [float(point.s_liquid) * per_kg, float(point.s_vapor) * per_kg, *s_up]
        t_all = [t_sat, t_sat, *up]
        keep = [(s, t) for s, t in zip(s_all, t_all, strict=True) if s <= 9.0]
        ax.line([s for s, _ in keep], [t for _, t in keep], "muted thin")
        s_end, t_end = keep[-1]
        if t_end > 790:
            ax.note(s_end, 800, label, dy=-6, anchor="middle", cls="tick")
        else:
            ax.note(s_end, t_end, label, dx=-6, dy=-8, anchor="end", cls="tick halo")
    ax.line(sl, ts, "liquid")
    ax.line(sv, ts, "vapor")
    inlet = state_tp(water, 723.15, 40e5)
    outlet = state_ps(water, 1e5, inlet.s)
    s0 = float(inlet.s) * per_kg
    ax.line([s0, s0], [723.15, float(outlet.t)], "ink")
    ax.dot(s0, 723.15, "ink")
    ax.dot(s0, float(outlet.t), "ink")
    ax.note(
        s0,
        723.15,
        "Inlet: 450 \N{DEGREE SIGN}C, 40 bar",
        dx=-12,
        dy=4,
        anchor="end",
        cls="strong halo",
    )
    ax.note(
        s0,
        float(outlet.t),
        f"Exhaust: {float(outlet.q) * 100:.1f}% vapor",
        dx=-12,
        dy=-10,
        anchor="end",
        cls="strong halo",
    )
    ax.note(3.6, 470, "Wet steam", anchor="middle")
    save(
        fig,
        "ts-diagram",
        "An isentropic turbine expansion on IAPWS-95. The gray lines are isobars, labeled in bar. "
        "The exhaust lands inside the dome, so its state includes a quality.",
    )


@figure
def ammonia() -> None:
    from fugacio.thermo import Reaction
    from fugacio.thermo.reaction_equilibrium import equilibrium

    comps = ("nitrogen", "hydrogen", "ammonia")
    rxn = Reaction.parse("nitrogen + 3 hydrogen = 2 ammonia", comps)
    feed = jnp.array([1.0, 3.0, 0.0])
    ts = np.linspace(550, 900, 71)
    fig = Figure(560, 344, label="Equilibrium ammonia mole fraction against temperature.")
    ax = fig.panel(
        (44, 40, 412, 232),
        xlim=(550, 900),
        ylim=(0, 0.8),
        xlabel="Temperature, K",
        ylabel="Ammonia mole fraction at equilibrium",
        xticks=[600, 700, 800],
        yticks=[0, 0.2, 0.4, 0.6, 0.8],
    )
    solve = jax.jit(lambda t, p: equilibrium(rxn, feed, t, p).y[2])
    for bar, cls in ((300, "vapor"), (100, "liquid"), (20, "third")):
        y = [float(solve(float(t), bar * 1e5)) for t in ts]
        ax.line(ts, y, cls, name=f"{bar} bar", digits=3)
        ax.note(900, y[-1], f"{bar} bar", dx=8, dy={300: -2, 100: 6, 20: 16}[bar], cls="strong")
    save(
        fig,
        "ammonia",
        "Ammonia synthesis from a stoichiometric feed. High pressure favors the side with fewer "
        "moles, and the exothermic reaction loses yield as the temperature rises.",
    )


@figure
def column_profile() -> None:
    from fugacio.sim import ColumnFeed, Stream, recovery, reflux_ratio, rigorous_column

    feed = Stream.from_fractions(
        ("benzene", "toluene"), jnp.array([0.5, 0.5]), 100.0, 365.0, 1.013e5
    )
    col = rigorous_column(
        [ColumnFeed(feed, stage=6)],
        n_stages=12,
        p=1.013e5,
        specs=[reflux_ratio(2.5), recovery(0, "distillate", 0.99)],
    )
    stages = np.arange(1, 13)
    x = np.asarray(col.x)[:, 0]
    y = np.asarray(col.y)[:, 0]
    fig = Figure(560, 394, label="Stage profiles of a benzene and toluene column.")
    ticks = [1, 3, 6, 9, 12]
    left = fig.panel(
        (44, 40, 230, 282),
        xlim=(0, 1),
        ylim=(0.5, 12.5),
        invert_y=True,
        xlabel="Benzene mole fraction",
        ylabel="Stage, from the top",
        yticks=ticks,
        xticks=[0, 0.5, 1],
    )
    left.line(x, stages, "liquid")
    left.line(y, stages, "vapor")
    for k, s in enumerate(stages):
        left.dot(x[k], s, "liquid", 4)
        left.dot(y[k], s, "vapor", 4)
    left.note(x[3], 4, "Liquid", dx=-12, dy=4, anchor="end", cls="strong halo")
    left.note(y[7], 8, "Vapor", dx=12, dy=4, cls="strong halo")
    right = fig.panel(
        (318, 40, 222, 282),
        xlim=(0, 250),
        ylim=(0.5, 12.5),
        invert_y=True,
        xlabel="Molar flow, mol/s",
        ylabel="",
        yticks=ticks,
        xticks=[0, 100, 200],
    )
    lf, vf = np.asarray(col.liquid_flow), np.asarray(col.vapor_flow)
    right.line(lf[:-1], stages[:-1], "liquid")
    right.line(vf[1:], stages[1:], "vapor")
    for k, s in enumerate(stages):
        if k < 11:
            right.dot(lf[k], s, "liquid", 4)
        if k > 0:
            right.dot(vf[k], s, "vapor", 4)
    right.note(0, 6, "Feed, stage 6", dx=6, dy=4, cls="halo")
    save(
        fig,
        "column-profile",
        "Compositions and internal traffic for the benzene and toluene column. Liquid flow steps "
        "up at the feed stage, and the flows drift from stage to stage because every stage closes "
        "its own energy balance.",
    )


@figure
def pinch() -> None:
    from fugacio.sim import composite_curves, make_heat_stream

    streams = [
        make_heat_stream(20.0, 135.0, cp=2.0, name="C1"),
        make_heat_stream(170.0, 60.0, cp=3.0, name="H1"),
        make_heat_stream(80.0, 140.0, cp=4.0, name="C2"),
        make_heat_stream(150.0, 30.0, cp=1.5, name="H2"),
    ]
    cc = composite_curves(streams, dt_min=10.0)
    fig = Figure(560, 364, label="Hot and cold composite curves with a ten degree pinch.")
    ax = fig.panel(
        (44, 40, 496, 252),
        xlim=(0, 560),
        ylim=(0, 180),
        xlabel="Enthalpy flow, W",
        ylabel="Temperature, \N{DEGREE SIGN}C",
        xticks=[0, 100, 200, 300, 400, 500],
        yticks=[0, 60, 120, 180],
    )
    hh, ht = np.asarray(cc.hot_h), np.asarray(cc.hot_t)
    ch, ct = np.asarray(cc.cold_h), np.asarray(cc.cold_t)
    grid = np.linspace(60, 510, 91)
    ax.area(grid, np.interp(grid, ch, ct), np.interp(grid, hh, ht), "ink")
    ax.line(hh, ht, "vapor")
    ax.line(ch, ct, "liquid")
    ax.line([180, 180], [80, 90], "ink")
    ax.note(
        180,
        90,
        "Pinch: 90 \N{DEGREE SIGN}C hot, 80 \N{DEGREE SIGN}C cold",
        dx=12,
        dy=50,
        cls="strong halo",
    )
    ax.note(70, 8, "60 W to cooling", cls="halo")
    ax.note(556, 172, "20 W from heating", cls="halo", anchor="end", dy=-8)
    ax.note(330, 124, "Hot streams", dx=-4, dy=-14, anchor="end", cls="strong halo")
    ax.note(360, 86, "Cold streams", cls="strong halo")
    save(
        fig,
        "pinch",
        "Composite curves for a four-stream problem. The curves overlap where hot "
        "streams can heat cold ones, which recovers 450 W. The overhangs at each end are the "
        "minimum utilities.",
    )


@figure
def supertarget_cost() -> None:
    from fugacio.sim import make_heat_stream, optimal_dt_min, supertarget

    streams = [
        make_heat_stream(20.0, 135.0, cp=2.0, name="C1"),
        make_heat_stream(170.0, 60.0, cp=3.0, name="H1"),
        make_heat_stream(80.0, 140.0, cp=4.0, name="C2"),
        make_heat_stream(150.0, 30.0, cp=1.5, name="H2"),
    ]
    dts = np.linspace(1.5, 40.0, 155)
    curve = supertarget(streams, jnp.asarray(dts))
    opt = optimal_dt_min(streams, bounds=(1.0, 40.0))
    tac = np.asarray(curve.total_annual_cost)
    utility = np.asarray(curve.utility_cost)
    fig = Figure(560, 344, label="Total annual cost against the minimum approach temperature.")
    ax = fig.panel(
        (44, 40, 412, 232),
        xlim=(0, 40),
        ylim=(0, 150),
        xlabel="Minimum approach temperature, K",
        ylabel="Annual cost, $ per year",
        yticks=[0, 50, 100, 150],
    )
    capital = tac - utility
    ax.line(dts, tac, "ink", name="Total", digits=0)
    ax.line(dts, capital, "liquid", name="Annualized capital", digits=0)
    ax.line(dts, utility, "vapor", name="Utilities", digits=0)
    ax.dot(float(opt.dt_min), float(opt.total_annual_cost), "ink")
    ax.note(
        float(opt.dt_min),
        float(opt.total_annual_cost),
        f"Optimum: {float(opt.dt_min):.2f} K",
        dy=56,
        dx=-14,
        cls="strong halo",
    )
    for y, name in ((tac[-1], "Total"), (capital[-1], "Capital"), (utility[-1], "Utilities")):
        ax.note(40, y, name, dx=8, dy=4)
    save(
        fig,
        "supertarget",
        "Below 5.56 K, these streams need no steam, so a closer approach saves nothing. Above it, "
        "a pinch appears, which adds exchangers and a steam bill that grows with the approach.",
    )


@figure
def pid_step() -> None:
    from fugacio.sim import odeint
    from fugacio.sim.control import FOPDTModel, amigo, imc_tuning, ziegler_nichols

    model = FOPDTModel(gain=jnp.asarray(2.0), tau=jnp.asarray(5.0), dead_time=jnp.asarray(1.5))
    ts = jnp.linspace(0.0, 30.0, 301)
    lags = 12
    fig = Figure(560, 344, label="Closed-loop step responses for three PI tuning rules.")
    ax = fig.panel(
        (44, 40, 496, 232),
        xlim=(0, 30),
        ylim=(0, 1.5),
        xlabel="Time, s",
        ylabel="Measured value",
        yticks=[0, 0.5, 1, 1.5],
    )
    ax.hline(1.0)
    ax.note(30, 1.0, "Setpoint", dy=-8, anchor="end")
    rules = (
        ("Ziegler-Nichols", ziegler_nichols(model, controller="PI"), "vapor", 5.0, 14),
        ("IMC", imc_tuning(model, controller="PI"), "liquid", 3.4, 0),
        ("AMIGO", amigo(model, controller="PI"), "third", 6.0, 0),
    )
    for name, pid, cls, _t, _dy in rules:

        def rhs(t: jax.Array, s: dict, _th: object, pid: object = pid) -> dict:
            y = s["y"]
            u = pid.output(s["c"], 1.0, s["d"][-1])  # type: ignore[attr-defined]
            # The dead time is a chain of equal first-order lags.
            chain = jnp.concatenate([y[None], s["d"][:-1]])
            return {
                "y": (-y + model.gain * u) / model.tau,
                "d": (chain - s["d"]) * lags / model.dead_time,
                "c": pid.derivative(s["c"], 1.0, s["d"][-1]),  # type: ignore[attr-defined]
            }

        start = {"y": jnp.asarray(0.0), "d": jnp.zeros(lags), "c": pid.init_state(0.0)}
        out = np.asarray(odeint(rhs, start, ts, method="rk4", substeps=8)["d"][:, -1])
        ax.line(np.asarray(ts)[::2], out[::2], cls, name=name, digits=2)
        print("   ", name, out.max(), float(ts[int(out.argmax())]))
        if name == "Ziegler-Nichols":
            k = int(out.argmax())
            ax.note(float(ts[k]), out[k], name, dy=-10, anchor="middle", cls="strong halo")
        elif name == "IMC":
            k = int(np.argmin(abs(np.asarray(ts) - 8.0)))
            ax.note(8.0, out[k], name, dy=-8, cls="strong halo")
        else:
            k = int(np.argmin(abs(np.asarray(ts) - 6.0)))
            ax.note(6.0, out[k], name, dx=10, dy=16, cls="strong halo")
    save(
        fig,
        "pid-step",
        "Three PI tunings of the same process: a gain of 2, a 5 s time constant, and 1.5 s of dead "
        "time. The dead time is approximated by a chain of 12 first-order lags.",
    )


@figure
def mpc_step() -> None:
    from fugacio.sim import (
        StateSpace,
        constant_setpoint,
        linear_feedback,
        linear_mpc,
        simulate_closed_loop,
    )

    dt = 0.1
    ss = StateSpace(
        a=jnp.array([[1.0, dt], [0.0, 1.0]]),
        b=jnp.array([[0.5 * dt**2], [dt]]),
        c=jnp.array([[1.0, 0.0]]),
        d=jnp.zeros((1, 1)),
    )
    mpc = linear_mpc(ss, q=10.0, r=0.1, horizon=20, u_min=-1.0, u_max=1.0, du_max=0.3)
    step, ctrl0 = linear_feedback(mpc, jnp.zeros(2))
    n = 60
    loop = simulate_closed_loop(
        lambda x, u: ss.a @ x + ss.b @ u,
        step,
        jnp.zeros(2),
        ctrl0,
        constant_setpoint(1.0, n),
        measure=lambda x: ss.c @ x,
    )
    y = np.asarray(loop.outputs)[:, 0]
    u = np.asarray(loop.inputs)[:, 0]
    ty = np.arange(len(y)) * dt
    fig = Figure(560, 426, label="Closed-loop MPC response with a saturated input.")
    top = fig.panel(
        (44, 40, 496, 130),
        xlim=(0, 6),
        ylim=(0, 1.2),
        xlabel="",
        ylabel="Position",
        yticks=[0, 0.5, 1],
        xname="Time",
    )
    top.hline(1.0)
    top.line(ty, y, "liquid", name="Position", digits=2)
    top.note(6, 1.0, "Setpoint", dy=18, anchor="end")
    low = fig.panel(
        (44, 240, 496, 124),
        xlim=(0, 6),
        ylim=(-1.2, 1.2),
        xlabel="Time, s",
        ylabel="Input",
        yticks=[-1, 0, 1],
        xname="Time",
    )
    low.hline(1.0)
    low.hline(-1.0)
    tu = np.repeat(np.arange(len(u) + 1) * dt, 2)[1:-1]
    low.line(tu, np.repeat(u, 2), "vapor", name="Input", digits=2)
    low.note(6, 1.0, "Upper limit", dy=18, anchor="end")
    low.note(6, -1.0, "Lower limit", dy=-8, anchor="end")
    save(
        fig,
        "mpc-step",
        "A predictive controller moving a frictionless mass to its setpoint. It ramps the "
        "input at the rate limit, holds it at the magnitude limits, and brakes before arrival.",
    )


@figure
def holdout() -> None:
    from fugacio.thermo.experimental import grouped_split, load_corpus
    from fugacio.thermo.measured_regression import fit_measured_nrtl, validate_fit

    data = tuple(o for o in load_corpus() if set(o.components) == {"ethanol", "water"})
    train, test = grouped_split(data, by="source", holdout=("10.1016/j.fluid.2012.12.014",))
    fit = fit_measured_nrtl(train)
    report = validate_fit(fit, test)
    from fugacio.sim import package_for

    pkg = package_for(fit.components, "nrtl", measured_fit=fit)

    def predicted(rows: tuple) -> tuple[np.ndarray, np.ndarray]:
        meas, pred = [], []
        for o in rows:
            by_name = dict(zip(o.components, o.composition(), strict=True))
            x = jnp.asarray([by_name[c] for c in fit.components])
            meas.append(float(o.pressure))
            pred.append(float(pkg.bubble_pressure(float(o.temperature), x)[0]))
        return np.array(meas) / 1e3, np.array(pred) / 1e3

    print("   ", {k: v for k, v in report.items() if "rmse" in str(k)})
    fig = Figure(560, 414, label="Predicted against measured pressure for ethanol and water.")
    lo, hi = 10.0, 1200.0

    def log(v: np.ndarray | float) -> np.ndarray | float:
        return np.log10(v)

    ticks = [10, 30, 100, 300, 1000]
    ax = fig.panel(
        (60, 40, 480, 302),
        xlim=(log(lo), log(hi)),
        ylim=(log(lo), log(hi)),
        xlabel="Measured pressure, kPa",
        ylabel="Predicted pressure, kPa",
        xticks=[log(t) for t in ticks],
        yticks=[log(t) for t in ticks],
        xfmt=lambda v: plain(round(10**v)),
        yfmt=lambda v: plain(round(10**v)),
    )
    ax.line([log(lo), log(hi)], [log(lo), log(hi)], "muted thin")
    for rows, cls in ((train, "liquid"), (test, "vapor")):
        m, p = predicted(rows)
        print("   ", cls, len(m), m.min(), m.max())
        for a, b in zip(m, p, strict=True):
            ax.dot(log(a), log(b), cls, 4.5)
    m = report["metrics"]
    ax.note(log(14), log(700), "Fitted: 2011 publication", dx=14, dy=4, cls="strong")
    ax.dot(log(14), log(700), "liquid", 4.5)
    ax.note(log(14), log(480), "Held out: 2012 publication", dx=14, dy=4, cls="strong")
    ax.dot(log(14), log(480), "vapor", 4.5)
    save(
        fig,
        "holdout",
        "Measured and predicted bubble pressures for ethanol and water. The NRTL fit never sees "
        f"the 2012 measurements, and it predicts them with a relative error of "
        f"{100 * m['pressure_relative_rmse']:.2f}% RMS, although they lie at pressures far above "
        "the fitted range.",
    )


@figure
def jt_sweep() -> None:
    from fugacio.sim import Stream, adiabatic_flash, valve

    comps = ("methane", "ethane", "propane", "n-butane")
    feed = Stream.from_fractions(comps, jnp.array([0.80, 0.08, 0.07, 0.05]), 10.0, 295.0, 90e5)
    bars = np.linspace(15, 60, 46)

    @jax.jit
    def run(p: jax.Array) -> tuple[jax.Array, jax.Array]:
        drum = adiabatic_flash(valve(feed, p), p)
        return drum.liquid.t, drum.liquid.n[3] / feed.n[3]

    rows = [run(float(b) * 1e5) for b in bars]
    t = np.array([float(a) for a, _ in rows])
    rec = 100 * np.array([float(b) for _, b in rows])
    k = int(np.argmin(abs(bars - 25)))
    print("   ", t[k], rec[k])
    fig = Figure(560, 314, label="Separator temperature and butane recovery against pressure.")
    left = fig.panel(
        (44, 40, 216, 202),
        xlim=(15, 60),
        ylim=(240, 290),
        xlabel="Letdown pressure, bar",
        ylabel="Separator temperature, K",
        xticks=[15, 30, 45, 60],
        yticks=[240, 260, 280],
        xname="Pressure, bar",
    )
    left.line(bars, t, "ink", name="Temperature", unit="K")
    left.dot(25, t[k], "ink")
    right = fig.panel(
        (324, 40, 216, 202),
        xlim=(15, 60),
        ylim=(0, 60),
        xlabel="Letdown pressure, bar",
        ylabel="n-Butane recovered, %",
        xticks=[15, 30, 45, 60],
        yticks=[0, 20, 40, 60],
        xname="Pressure, bar",
    )
    right.line(bars, rec, "liquid", name="Recovery", unit="%")
    right.dot(25, rec[k], "liquid")
    save(
        fig,
        "jt-sweep",
        "The Joule-Thomson separator over a range of letdown pressures. The dots mark the saved "
        "case, at 25 bar. A deeper letdown always chills the gas, but butane recovery peaks near "
        "20 bar.",
    )


@figure
def design_spec() -> None:
    from fugacio.sim import Stream, flash_drum

    feed = Stream.from_fractions(
        ("propane", "n-butane", "n-pentane"), jnp.array([0.4, 0.35, 0.25]), 100.0, 330.0, 8e5
    )
    ts = np.linspace(300, 360, 121)
    run = jax.jit(lambda t: flash_drum(feed, t, 8e5)[0].total)
    v = np.array([float(run(float(t))) for t in ts])
    hit = float(np.interp(40.0, v, ts))
    print("   ", hit)
    fig = Figure(560, 314, label="Vapor flow against drum temperature with a 40 mol/s target.")
    ax = fig.panel(
        (44, 40, 496, 202),
        xlim=(300, 360),
        ylim=(0, 100),
        xlabel="Drum temperature, K",
        ylabel="Vapor flow, mol/s",
        yticks=[0, 25, 50, 75, 100],
    )
    ax.hline(40.0)
    ax.note(300, 40, "Setpoint: 40 mol/s", dx=4, dy=-8)
    ax.line(ts, v, "vapor", name="Vapor flow", unit="mol/s")
    ax.dot(hit, 40.0, "ink")
    ax.note(hit, 40, f"{hit:.1f} K", dx=12, dy=26, cls="strong halo")
    save(
        fig,
        "design-spec",
        "The controller moves the drum temperature until the vapor flow meets its setpoint.",
    )


@figure
def stack() -> None:
    fig = Diagram(560, 266, label="Fugacio's three packages, stacked in dependency order.")
    rows = (
        ("fugacio.copilot", "Tools, agent loops, and reports for a language model", "third"),
        ("fugacio.sim", "Streams, units, flowsheets, design, dynamics, and control", "liquid"),
        ("fugacio.thermo", "Properties, phase equilibrium, reactions, and regression", "vapor"),
    )
    for k, (name, what, cls) in enumerate(rows):
        y = 8 + k * 88
        fig.add(f'<rect class="area {cls}" x="0" y="{y}" width="560" height="68" rx="4"/>')
        fig.add(f'<path class="line {cls}" d="M0 {y + 4}v60"/>')
        fig.text(18, y + 27, name, "strong")
        fig.text(18, y + 52, what)
        if k < 2:
            fig.pipe([(530, y + 68), (530, y + 87)])
    save(fig, "stack", "Each package imports only the ones below it, and CI enforces the order.")


@figure
def pfd_recycle() -> None:
    fig = Diagram(
        560, 300, label="Two drums in series, with the flash gas compressed and recycled."
    )
    fig.pipe([(6, 97), (83, 97)])
    fig.pipe([(110, 90), (190, 90)])
    fig.pipe([(210, 48), (210, 18), (548, 18)], "vapor")
    fig.pipe([(210, 132), (210, 200), (390, 200)], "liquid")
    fig.pipe([(410, 158), (410, 90), (341, 90)], "vapor")
    fig.pipe([(319, 90), (250, 90), (250, 262), (52, 262), (52, 83), (83, 83)], "vapor", tear=True)
    fig.pipe([(410, 242), (410, 276), (548, 276)], "liquid")
    fig.mixer(97, 90)
    fig.drum(210, 90)
    fig.level(210, 104)
    fig.drum(410, 200)
    fig.level(410, 214)
    fig.compressor(330, 90)
    fig.text(6, 122, "feed", "strong")
    fig.text(97, 124, "mixer", "", "middle")
    fig.text(198, 156, "hp_drum", "", "end")
    fig.text(330, 62, "compressor", "", "middle")
    fig.text(440, 192, "lp_drum")
    fig.text(440, 216, "at p_low")
    fig.text(548, 42, "gas", "strong", "end")
    fig.text(422, 124, "flash_gas", "strong")
    fig.text(264, 224, "hp_liquid", "strong")
    fig.text(66, 254, "recycle (tear)", "strong")
    fig.text(548, 266, "product", "strong", "end")
    save(
        fig,
        "pfd-recycle",
        "Two-stage separation. The gas flashed from the low-pressure drum is compressed and "
        "returned to the feed, and Fugacio tears the loop at that recycle.",
    )


@figure
def pfd_depropanizer() -> None:
    fig = Diagram(560, 330, label="A depropanizer whose bottoms preheat its feed.")
    fig.pipe([(6, 170), (133, 170)])
    fig.pipe([(167, 170), (290, 170)])
    fig.pipe([(310, 75), (310, 36), (398, 36)], "vapor")
    fig.pipe([(415, 53), (415, 96), (330, 96)], "liquid")
    fig.pipe([(415, 78), (548, 78)], "liquid")
    fig.pipe([(310, 265), (310, 306), (398, 306)], "liquid")
    fig.pipe([(415, 289), (415, 244), (330, 244)], "vapor")
    fig.pipe([(432, 306), (500, 306), (500, 200), (150, 200), (150, 187)], "liquid", tear=True)
    fig.pipe([(150, 153), (150, 96), (60, 96)], "liquid")
    fig.exchanger(150, 170)
    fig.exchanger(415, 36)
    fig.exchanger(415, 306)
    fig.column(310, 170, h=190, trays=8)
    fig.text(6, 160, "feed", "strong")
    fig.text(138, 214, "economizer", "", "end")
    fig.text(178, 160, "preheated", "strong")
    fig.text(440, 40, "condenser")
    fig.text(440, 326, "reboiler")
    fig.text(548, 70, "distillate", "strong", "end")
    fig.text(490, 228, "bottoms", "strong", "end")
    fig.text(6, 88, "bottoms_cooled", "strong")
    save(
        fig,
        "pfd-depropanizer",
        "The depropanizer. Preheating the feed against the bottoms closes a loop around the whole "
        "column, so the bottoms stream is the tear.",
    )


@figure
def pfd_jt() -> None:
    fig = Diagram(560, 190, label="A Joule-Thomson valve followed by an adiabatic drum.")
    fig.pipe([(6, 98), (147, 98)])
    fig.pipe([(173, 98), (330, 98)])
    fig.pipe([(350, 56), (350, 28), (548, 28)], "vapor")
    fig.pipe([(350, 140), (350, 172), (548, 172)], "liquid")
    fig.valve(160, 98)
    fig.drum(350, 98)
    fig.level(350, 112)
    fig.text(6, 88, "feed", "strong")
    fig.text(6, 122, "90 bar, 295 K")
    fig.text(160, 72, "jt_valve", "", "middle")
    fig.text(214, 88, "letdown", "strong")
    fig.text(214, 122, "25 bar")
    fig.text(384, 92, "separator")
    fig.text(384, 116, "zero duty")
    fig.text(384, 20, "gas", "strong")
    fig.text(384, 164, "condensate", "strong")
    save(fig, "pfd-jt")


@figure
def pfd_reactive() -> None:
    fig = Diagram(560, 236, label="A stirred reactor, a separator, and a recycle.")
    y = 140
    fig.pipe([(6, y + 7), (83, y + 7)])
    fig.pipe([(110, y), (204, y)])
    fig.pipe([(256, y), (370, y)])
    fig.pipe([(410, y), (548, y)])
    fig.pipe([(390, y - 42), (390, 26), (52, 26), (52, y - 7), (83, y - 7)], tear=True)
    fig.mixer(97, y)
    fig.stirred(230, y)
    fig.drum(390, y)
    fig.text(6, y + 26, "feed", "strong")
    fig.text(97, y + 34, "mixer", "", "middle")
    fig.text(230, y + 62, "reactor", "", "middle")
    fig.text(390, y + 62, "separator", "", "middle")
    fig.text(220, 18, "recycle", "strong", "middle")
    fig.text(478, y - 10, "product", "strong")
    save(fig, "pfd-reactive")


def main(names: list[str]) -> int:
    unknown = [n for n in names if n not in FIGURES]
    if unknown:
        print(f"unknown figures: {', '.join(unknown)}; choose from {', '.join(FIGURES)}")
        return 1
    for name in names or list(FIGURES):
        start = time.perf_counter()
        FIGURES[name]()
        print(f"{name}: {time.perf_counter() - start:.1f} s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
