// Three small line charts sharing one x axis (clips made), one crosshair and one tooltip. SVG, no libraries.

const NS = "http://www.w3.org/2000/svg";
const el = (tag, attrs = {}, text) => {
  const e = document.createElementNS(NS, tag);
  for (const [k, v] of Object.entries(attrs)) e.setAttribute(k, v);
  if (text !== undefined) e.textContent = text;
  return e;
};
// The drawing is sized to the chart's real width, so its text stays at its set size on a phone and on a wide screen.
let W = 720, H = 170;
const M = { l: 40, r: 112, t: 10, b: 34 };

function niceStep(max, n) {
  const raw = max / n, p = 10 ** Math.floor(Math.log10(raw)), f = raw / p;
  return (f <= 1 ? 1 : f <= 2 ? 2 : f <= 2.5 ? 2.5 : f <= 5 ? 5 : 10) * p;
}

export const METRICS = [
  { key: "far", title: "Far side made", sub: "Share of views more than 120° from the root picture", fmt: (v) => `${Math.round(v * 100)}%`, max: () => 1, tick: (v) => `${Math.round(v * 100)}%` },
  { key: "disagree", title: "Disagreement between linked views", sub: "Mean over linked pairs of made views, toy units", fmt: (v) => v.toFixed(2) },
  { key: "drift", title: "Difference from the root picture", sub: "Mean over made views, toy units", fmt: (v) => v.toFixed(2) },
];

export function createCharts(root) {
  const charts = METRICS.map((m) => {
    const box = document.createElement("figure");
    box.className = "pl-chart";
    const h = document.createElement("h3"); h.textContent = m.title;
    const p = document.createElement("p"); p.textContent = m.sub;
    const svg = el("svg", { role: "img", tabindex: "0", "aria-label": `${m.title} against clips made, for each schedule. Arrow keys move the readout.` });
    const tip = document.createElement("div"); tip.className = "pl-tip"; tip.hidden = true;
    box.append(h, p, svg, tip);
    root.append(box);
    return { m, svg, tip, layer: null, hair: null };
  });
  let series = [], xmax = 1, cursor = null;

  const x = (k) => M.l + (k / xmax) * (W - M.l - M.r);
  function render() {
    W = Math.max(300, Math.round(root.clientWidth) || 720);
    H = W < 560 ? 150 : 170;
    M.r = W < 560 ? 100 : 112;
    for (const c of charts) {
      const { m, svg } = c;
      svg.replaceChildren();
      svg.setAttribute("viewBox", `0 0 ${W} ${H}`);
      const vals = series.flatMap((s) => Array.from(s.values[m.key]));
      const ymax = m.max ? m.max() : Math.max(0.5, ...vals) * 1.08;
      const y = (v) => H - M.b - (v / ymax) * (H - M.t - M.b);
      const ys = niceStep(ymax, 4);
      for (let v = 0; v <= ymax + 1e-9; v += ys) {
        svg.append(el("line", { x1: M.l, x2: W - M.r, y1: y(v), y2: y(v), class: v === 0 ? "axis" : "grid" }));
        svg.append(el("text", { x: M.l - 6, y: y(v) + 3.5, "text-anchor": "end" }, m.tick ? m.tick(v) : String(+v.toFixed(2))));
      }
      const xs = niceStep(xmax, W < 560 ? 4 : 6);
      for (let k = 0; k <= xmax + 1e-9; k += xs) svg.append(el("text", { x: x(k), y: H - M.b + 15, "text-anchor": "middle" }, String(Math.round(k))));
      svg.append(el("text", { x: M.l, y: H - 2 }, "clips made →"));
      if (!series.length) svg.append(el("text", { x: (W - M.r + M.l) / 2, y: H / 2, "text-anchor": "middle", class: "wait" }, "running the schedules…"));
      const labels = [];
      for (const s of series) {
        const v = s.values[m.key];
        const n = Math.min(v.length, Math.round(s.end) + 1);
        let d = "";
        for (let k = 0; k < n; k++) d += `${k ? "L" : "M"}${x(k).toFixed(1)},${y(v[k]).toFixed(1)}`;
        svg.append(el("path", { d, class: `series ${s.key}` }));
        const ex = x(n - 1), ey = y(v[n - 1]);
        // after it finishes, a schedule's views stay as they are: its last value carries on, dotted
        if (ex < x(xmax) - 1) svg.append(el("path", { d: `M${ex},${ey}H${x(xmax)}`, class: `after ${s.key}` }));
        svg.append(el("circle", { cx: ex, cy: ey, r: 4, class: `end ${s.key}` }));
        labels.push({ y: ey + 4, text: s.short });
      }
      // direct labels in the right margin, at each line's last value, nudged apart where they would overlap
      labels.sort((a, b) => a.y - b.y);
      for (let i = 1; i < labels.length; i++) if (labels[i].y - labels[i - 1].y < 13) labels[i].y = labels[i - 1].y + 13;
      const over = labels.length ? Math.max(0, labels[labels.length - 1].y - (H - M.b + 4)) : 0;
      for (const l of labels) svg.append(el("text", { x: x(xmax) + 8, y: l.y - over, class: "lbl" }, l.text));
      c.hair = el("line", { y1: M.t, y2: H - M.b, class: "hair", visibility: "hidden" });
      svg.append(c.hair);
      const hit = el("rect", { x: M.l, y: M.t, width: W - M.l - M.r, height: H - M.t - M.b, class: "hit" });
      svg.append(hit);
      c.y = y;
    }
    show(cursor);
  }

  function show(k, owner) {
    cursor = k;
    for (const c of charts) {
      if (k === null || !series.length) { c.hair?.setAttribute("visibility", "hidden"); c.tip.hidden = true; continue; }
      c.hair.setAttribute("x1", x(k)); c.hair.setAttribute("x2", x(k)); c.hair.setAttribute("visibility", "visible");
      if (c !== owner) { c.tip.hidden = true; continue; }
      c.tip.replaceChildren();
      const head = document.createElement("div"); head.className = "head"; head.textContent = `after ${k} clips`;
      c.tip.append(head);
      for (const s of series) {
        const v = s.values[c.m.key];
        const row = document.createElement("div");
        const key = document.createElement("i"); key.className = s.key;
        const b = document.createElement("b"); b.textContent = c.m.fmt(v[Math.min(k, v.length - 1)]);
        row.append(key, b, document.createTextNode(s.short + (k > s.end ? " (finished)" : "")));
        c.tip.append(row);
      }
      c.tip.hidden = false;
      const box = c.svg.getBoundingClientRect();
      const left = x(k) * (box.width / W), wide = c.tip.offsetWidth;
      c.tip.style.left = `${Math.max(0, Math.min(box.width - wide, left + (left > box.width * 0.55 ? -wide - 12 : 12)))}px`;
      c.tip.style.top = `${box.top - c.svg.parentElement.getBoundingClientRect().top + 8}px`;
    }
  }

  for (const c of charts) {
    const at = (e) => {
      const box = c.svg.getBoundingClientRect();
      const px = ((e.clientX - box.left) / box.width) * W;
      return Math.max(0, Math.min(xmax, Math.round(((px - M.l) / (W - M.l - M.r)) * xmax)));
    };
    c.svg.addEventListener("pointermove", (e) => series.length && show(at(e), c));
    c.svg.addEventListener("pointerleave", () => show(null));
    c.svg.addEventListener("focus", () => series.length && show(cursor ?? Math.round(xmax / 2), c));
    c.svg.addEventListener("blur", () => show(null));
    c.svg.addEventListener("keydown", (e) => {
      if (!series.length) return;
      const d = { ArrowLeft: -1, ArrowRight: 1, PageDown: -10, PageUp: 10, Home: -1e9, End: 1e9 }[e.key];
      if (d === undefined) return;
      e.preventDefault();
      show(Math.max(0, Math.min(xmax, (cursor ?? 0) + (e.shiftKey ? d * 10 : d))), c);
    });
  }

  render();
  let drawnWidth = root.clientWidth, pending = 0;
  new ResizeObserver(() => {
    if (pending || root.clientWidth === drawnWidth) return;
    pending = requestAnimationFrame(() => { pending = 0; drawnWidth = root.clientWidth; render(); });
  }).observe(root);
  return {
    update(next) {
      series = next;
      xmax = Math.ceil(Math.max(10, ...next.map((s) => s.end)));
      render();
    },
    rerender: render,
  };
}
