// The held-out chart: one line per run (held-out difference against step), a crosshair with a readout of every run
// at that step, and a table with the same numbers. Colours come from CSS classes run-0 .. run-3, one per run slot.
const NS = "http://www.w3.org/2000/svg";
const el = (name, attrs = {}, parent) => {
  const e = document.createElementNS(NS, name);
  for (const [k, v] of Object.entries(attrs)) e.setAttribute(k, v);
  if (parent) parent.appendChild(e);
  return e;
};
const fmt = (v) => v.toFixed(4);
const steps = (v) => v.toLocaleString("en-US");

// A round step that splits 0..v into about n parts (1, 2 or 5 times a power of ten).
function niceStep(v, n) {
  const raw = v / n;
  const p = 10 ** Math.floor(Math.log10(raw));
  for (const m of [1, 2, 5, 10]) if (m * p >= raw) return m * p;
  return 10 * p;
}

export function chart(plot, legend, table) {
  let runs = [];
  let hover = null; // index into the list of steps
  let size = { w: 0, h: 280 };
  const tip = document.createElement("div");
  tip.className = "tr-tip";
  tip.hidden = true;
  plot.tabIndex = 0;
  plot.setAttribute("role", "img");

  const allSteps = () => [...new Set(runs.flatMap((r) => r.points.map((p) => p.step)))].sort((a, b) => a - b);
  const valueAt = (run, step) => {
    let best = null;
    for (const p of run.points) if (p.step <= step) best = p;
    return best && run.points.length && step <= run.points[run.points.length - 1].step ? best : null;
  };

  function draw() {
    const shown = runs.filter((r) => r.points.length);
    plot.replaceChildren();
    if (!shown.length) {
      const p = document.createElement("p");
      p.className = "tr-empty";
      p.textContent = "Press Start. Each run adds a line.";
      plot.appendChild(p);
      plot.setAttribute("aria-label", "No runs yet.");
      return;
    }
    size.w = plot.clientWidth || 600;
    const { w, h } = size;
    const m = { l: 54, r: 78, t: 14, b: 30 };
    const xMax = Math.max(...shown.map((r) => r.goal));
    const yStep = niceStep(Math.max(...shown.flatMap((r) => r.points.map((p) => p.value))) * 1.02, 4);
    const yMax = yStep * Math.ceil((Math.max(...shown.flatMap((r) => r.points.map((p) => p.value))) * 1.02) / yStep);
    const digits = Math.max(0, -Math.floor(Math.log10(yStep) + 1e-9));
    const x = (s) => m.l + (s / xMax) * (w - m.l - m.r);
    const y = (v) => h - m.b - (v / yMax) * (h - m.t - m.b);
    const svg = el("svg", { viewBox: `0 0 ${w} ${h}`, "aria-hidden": "true" }, plot);
    for (let v = 0; v <= yMax + yStep / 2; v += yStep) {
      el("line", { class: "grid", x1: m.l, x2: w - m.r, y1: y(v), y2: y(v) }, svg);
      el("text", { class: "tick", x: m.l - 8, y: y(v) + 4, "text-anchor": "end" }, svg).textContent = v.toFixed(digits);
    }
    const xStep = niceStep(xMax, 5);
    for (let s = 0; s <= xMax + 1e-9; s += xStep) {
      el("text", { class: "tick", x: x(s), y: h - m.b + 18, "text-anchor": "middle" }, svg).textContent = steps(s);
    }
    const ends = [];
    for (const r of shown) {
      const d = r.points.map((p, i) => `${i ? "L" : "M"}${x(p.step).toFixed(1)},${y(p.value).toFixed(1)}`).join("");
      el("path", { class: `line run-${r.slot}`, d }, svg);
      const last = r.points[r.points.length - 1];
      el("circle", { class: `dot run-${r.slot}`, cx: x(last.step), cy: y(last.value), r: 4 }, svg);
      ends.push({ r, y: y(last.value), x: x(last.step), v: last.value });
    }
    // end labels only when they stand clear of each other; the legend and readout carry them otherwise
    ends.sort((a, b) => a.y - b.y);
    const clear = ends.every((e, i) => i === 0 || e.y - ends[i - 1].y >= 14);
    if (clear) for (const e of ends) el("text", { class: "end", x: e.x + 9, y: e.y + 4 }, svg).textContent = fmt(e.v);
    const list = allSteps();
    if (hover !== null && list.length) {
      const s = list[Math.min(hover, list.length - 1)];
      el("line", { class: "cross", x1: x(s), x2: x(s), y1: m.t, y2: h - m.b }, svg);
      tip.replaceChildren();
      const head = document.createElement("p");
      head.textContent = `Step ${steps(s)}`;
      tip.appendChild(head);
      for (const r of shown) {
        const p = valueAt(r, s);
        if (!p) continue;
        const row = document.createElement("div");
        const key = document.createElement("span");
        key.className = `key run-${r.slot}`;
        const strong = document.createElement("strong");
        strong.textContent = fmt(p.value);
        const name = document.createElement("span");
        name.textContent = r.name;
        row.append(key, strong, name);
        tip.appendChild(row);
      }
      tip.hidden = false;
      plot.appendChild(tip);
      const left = x(s) + 12;
      tip.style.left = `${Math.min(left, w - tip.offsetWidth - 8)}px`;
      if (left > w - tip.offsetWidth - 8) tip.style.left = `${Math.max(8, x(s) - tip.offsetWidth - 12)}px`;
    } else {
      tip.hidden = true;
    }
    plot.setAttribute("aria-label", `Held-out difference by step. ${shown.map((r) => `${r.name}: ${fmt(r.points[r.points.length - 1].value)} at step ${steps(r.points[r.points.length - 1].step)}`).join("; ")}. Use the arrow keys to read each step.`);
    pointer.map = (px) => {
      const s = ((px - m.l) / (w - m.l - m.r)) * xMax;
      let best = 0;
      list.forEach((v, i) => { if (Math.abs(v - s) < Math.abs(list[best] - s)) best = i; });
      return best;
    };
  }

  function drawLegend() {
    legend.replaceChildren();
    for (const r of runs) {
      const li = document.createElement("li");
      const key = document.createElement("span");
      key.className = `key run-${r.slot}`;
      const name = document.createElement("span");
      name.textContent = r.name;
      li.append(key, name);
      legend.appendChild(li);
    }
  }

  function drawTable() {
    table.replaceChildren();
    const shown = runs.filter((r) => r.points.length);
    if (!shown.length) return;
    const t = document.createElement("table");
    const head = t.insertRow();
    for (const text of ["Step", ...shown.map((r) => r.name)]) {
      const th = document.createElement("th");
      th.textContent = text;
      head.appendChild(th);
    }
    const list = allSteps().filter((s, i, all) => s % 100 === 0 || i === all.length - 1);
    for (const s of list) {
      const row = t.insertRow();
      row.insertCell().textContent = steps(s);
      for (const r of shown) {
        const p = r.points.find((q) => q.step === s);
        row.insertCell().textContent = p ? fmt(p.value) : "";
      }
    }
    table.appendChild(t);
  }

  const pointer = { map: () => 0 };
  plot.addEventListener("pointermove", (e) => {
    const box = plot.getBoundingClientRect();
    hover = pointer.map(e.clientX - box.left);
    draw();
  });
  plot.addEventListener("pointerleave", () => { hover = null; draw(); });
  plot.addEventListener("blur", () => { hover = null; draw(); });
  plot.addEventListener("keydown", (e) => {
    const n = allSteps().length;
    if (!n) return;
    if (e.key === "ArrowRight" || e.key === "ArrowLeft") {
      e.preventDefault();
      hover = hover === null ? n - 1 : Math.max(0, Math.min(n - 1, hover + (e.key === "ArrowRight" ? 1 : -1)));
      draw();
    } else if (e.key === "Escape") {
      hover = null;
      draw();
    }
  });
  new ResizeObserver(() => { if (plot.clientWidth !== size.w) draw(); }).observe(plot);

  return {
    set(list) {
      runs = list;
      draw();
      drawLegend();
      drawTable();
    },
  };
}
