/* Hover readouts for the inlined figures and the slider on the landing page.
 * Figures are complete without this script; it only adds detail. */
(() => {
  const NS = "http://www.w3.org/2000/svg";

  const node = (name, attributes = {}) => {
    const made = document.createElementNS(NS, name);
    for (const [key, value] of Object.entries(attributes)) made.setAttribute(key, value);
    return made;
  };

  /* Linear interpolation on a sorted grid; null outside it. */
  const sample = (xs, ys, x) => {
    if (x < xs[0] || x > xs[xs.length - 1]) return null;
    let hi = 1;
    while (hi < xs.length - 1 && xs[hi] < x) hi += 1;
    const span = xs[hi] - xs[hi - 1] || 1;
    return ys[hi - 1] + ((x - xs[hi - 1]) / span) * (ys[hi] - ys[hi - 1]);
  };

  const crosshair = (svg) => {
    const panels = JSON.parse(svg.dataset.plot);
    const frame = svg.parentElement;
    const line = node("path", { class: "cross", visibility: "hidden" });
    const marks = node("g");
    svg.append(line, marks);
    const tip = document.createElement("div");
    tip.className = "fg-tip";
    tip.hidden = true;
    frame.append(tip);

    const hide = () => {
      tip.hidden = true;
      line.setAttribute("visibility", "hidden");
      marks.replaceChildren();
    };

    svg.addEventListener("pointerleave", hide);
    svg.addEventListener("pointermove", (event) => {
      const at = new DOMPoint(event.clientX, event.clientY)
        .matrixTransform(svg.getScreenCTM().inverse());
      const panel = panels.find(({ box: [l, t, w, h] }) =>
        at.x >= l - 4 && at.x <= l + w + 4 && at.y >= t - 8 && at.y <= t + h + 8);
      if (!panel) return hide();
      const [left, top, width, height] = panel.box;
      const [x0, x1] = panel.xlim;
      const [y0, y1] = panel.ylim;
      const px = Math.min(Math.max(at.x, left), left + width);
      const x = x0 + ((px - left) / width) * (x1 - x0);
      const rows = panel.series
        .map((s) => ({ ...s, value: sample(s.x, s.y, x) }))
        .filter((s) => s.value !== null);
      if (!rows.length) return hide();

      line.setAttribute("d", `M${px} ${top}v${height}`);
      line.setAttribute("visibility", "visible");
      marks.replaceChildren(...rows.map((s) => node("circle", {
        class: `dot ${s.cls}`,
        cx: px,
        cy: top + (1 - (s.value - y0) / (y1 - y0)) * height,
        r: 4.5,
      })));

      const head = document.createElement("div");
      head.textContent = `${panel.xname}: ${x.toPrecision(3)}`;
      tip.replaceChildren(head, ...rows.map((s) => {
        const row = document.createElement("div");
        const key = document.createElement("i");
        key.className = s.cls;
        const value = document.createElement("b");
        value.textContent = `${s.value.toFixed(s.digits)}${s.unit ? ` ${s.unit}` : ""}`;
        row.append(key, value, ` ${s.name}`);
        return row;
      }));
      tip.hidden = false;
      const scale = svg.clientWidth / svg.viewBox.baseVal.width;
      const beside = px * scale + 14;
      const fits = beside + tip.offsetWidth <= frame.clientWidth;
      tip.style.left = `${fits ? beside : px * scale - tip.offsetWidth - 14}px`;
      tip.style.top = `${top * scale + 4}px`;
    });
  };

  /* The landing page's flash drum: every position is a precomputed solve. */
  const sweep = (root) => {
    const svg = root.querySelector("svg");
    const input = root.querySelector("input[type=range]");
    const rows = root.querySelector(".fg-sweep").textContent
      .split(";").map((row) => row.split(",").map(Number));
    const tangent = root.querySelector(".fg-tangent path");
    const dot = svg.querySelector("circle.dot");
    const out = Object.fromEntries(["t", "v", "dv"].map((key) =>
      [key, root.querySelector(`[data-out=${key}]`)]));
    const X = (t) => 44 + ((t - 230) / 180) * 496;
    const Y = (v) => 40 + (1 - (v - 30) / 75) * 232;

    const show = (index) => {
      const [t, v, dv] = rows[index];
      // Shorten the tangent where it would leave the plot.
      const reach = (sign) => {
        const rise = sign * dv;
        const room = rise > 0 ? (105 - v) / rise : rise < 0 ? (v - 30) / -rise : Infinity;
        return Math.min(34, room, sign > 0 ? 410 - t : t - 230);
      };
      const [a, b] = [reach(-1), reach(1)];
      tangent.setAttribute("d",
        `M${X(t - a)} ${Y(v - a * dv)}L${X(t + b)} ${Y(v + b * dv)}`);
      dot.setAttribute("cx", X(t));
      dot.setAttribute("cy", Y(v));
      out.t.textContent = `${t.toFixed(0)} K`;
      out.v.textContent = `${v.toFixed(1)} mol/s`;
      out.dv.textContent = `${dv.toFixed(3)} mol/(s K)`;
      input.setAttribute("aria-valuetext",
        `${t.toFixed(0)} kelvins, vapor ${v.toFixed(1)} moles per second`);
    };

    input.max = rows.length - 1;
    input.addEventListener("input", () => show(+input.value));
    const drag = (event) => {
      const at = new DOMPoint(event.clientX, event.clientY)
        .matrixTransform(svg.getScreenCTM().inverse());
      const index = Math.round(((at.x - 44) / 496) * (rows.length - 1));
      input.value = Math.min(Math.max(index, 0), rows.length - 1);
      show(+input.value);
    };
    svg.addEventListener("pointermove", (event) => {
      if (event.pointerType === "mouse" || event.pressure > 0) drag(event);
    });
    show(+input.value);
  };

  const start = () => {
    for (const svg of document.querySelectorAll("svg[data-plot]:not([data-ready])")) {
      svg.dataset.ready = "";
      crosshair(svg);
    }
    for (const root of document.querySelectorAll("[data-sweep]:not([data-ready])")) {
      root.dataset.ready = "";
      sweep(root);
    }
  };

  /* Material's instant navigation replaces the page without reloading it. */
  if (window.document$) window.document$.subscribe(start);
  else document.addEventListener("DOMContentLoaded", start);
})();
