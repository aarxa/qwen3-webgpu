// Small chart helpers for the explainer page: a horizontal bar chart with a hover/focus tooltip,
// a table view of the same rows, and nice axis ticks. All text goes in through textContent.

const el = (tag, cls, text) => {
  const e = document.createElement(tag);
  if (cls) e.className = cls;
  if (text != null) e.textContent = text;
  return e;
};

// ---- tooltip ----

const tipEl = () => document.getElementById("tip");

export function showTip(anchor, title, lines, evt) {
  const t = tipEl();
  t.replaceChildren(el("strong", null, title));
  for (const [k, v] of lines) {
    const row = el("div");
    row.append(el("span", null, v + " "), el("span", "k", k));
    t.append(row);
  }
  t.hidden = false;
  const r = anchor.getBoundingClientRect();
  const x = evt?.clientX ?? r.left + r.width / 2;
  const y = evt?.clientY ?? r.top;
  const w = t.offsetWidth, h = t.offsetHeight;
  t.style.left = `${Math.min(window.innerWidth - w - 8, Math.max(8, x + 14))}px`;
  t.style.top = `${y - h - 12 < 8 ? y + 18 : y - h - 12}px`;
}

export function hideTip() {
  tipEl().hidden = true;
}

// ---- ticks ----

export function niceTicks(max, count = 5) {
  if (!(max > 0)) return { ticks: [0], top: 1 };
  const raw = max / count;
  const mag = 10 ** Math.floor(Math.log10(raw));
  const step = [1, 2, 2.5, 5, 10].map((m) => m * mag).find((s) => s >= raw);
  const ticks = [];
  for (let v = 0; v <= max * 1.0001; v += step) ticks.push(+v.toFixed(10));
  return { ticks, top: ticks.at(-1) < max ? ticks.at(-1) + step : ticks.at(-1) };
}

// ---- horizontal bars ----
//
// rows: [{ label, detail?, value, valueText, ghost?, tipTitle?, tip: [[key, value], ...] }]
// opts: { unit, fmtTick, ref? }: ref = { value, label } draws a dashed line across every row,
// e.g. the speed the memory bandwidth allows.

export function barChart(container, rows, { unit = "", fmtTick = (v) => String(v), ref = null } = {}) {
  const max = Math.max(...rows.map((r) => r.value), ref?.value || 0, 1e-9);
  const { ticks, top } = niceTicks(max);
  const refAt = ref ? `${(100 * ref.value) / top}%` : null;
  const list = el("div", "hbar");
  list.setAttribute("role", "list");
  for (const r of rows) {
    const row = el("div", "hbar-row" + (r.dim ? " dim" : ""));
    row.setAttribute("role", "listitem");
    row.tabIndex = 0;
    row.setAttribute("aria-label", `${r.label}: ${r.valueText}`);
    const label = el("div", "hbar-label", r.label);
    if (r.detail) label.append(el("span", "d", r.detail));
    const track = el("div", "hbar-track");
    const fill = el("span", "hbar-fill" + (r.ghost ? " ghost" : ""));
    fill.style.width = `${(100 * r.value) / top}%`;
    track.append(fill, el("span", "hbar-val", r.valueText));
    if (ref) {
      const line = el("span", "hbar-ref");
      line.style.left = refAt;
      track.append(line);
    }
    row.append(label, track);
    const show = (e) => showTip(row, r.tipTitle || r.valueText, r.tip || [], e);
    row.addEventListener("pointermove", show);
    row.addEventListener("pointerleave", hideTip);
    row.addEventListener("focus", () => show());
    row.addEventListener("blur", hideTip);
    list.append(row);
  }
  const axis = el("div", "axis");
  const tickBox = el("div", "ticks");
  for (const t of ticks) {
    const s = el("span", null, fmtTick(t));
    s.style.left = `${(100 * t) / top}%`;
    tickBox.append(s);
  }
  axis.append(el("div", null, unit), tickBox);
  const parts = [list, axis];
  if (ref) {
    const head = el("div", "hbar-refhead");
    const lab = el("div", "lab");
    const text = el("span", null, ref.label);
    text.style.left = refAt;
    lab.append(text);
    head.append(el("div"), lab);
    parts.unshift(head);
  }
  container.replaceChildren(...parts);
}

// ---- table ----
// columns: [{ key, label }], rows: [{ key: text }]

export function tableView(container, columns, rows) {
  const table = el("table", "data");
  const head = el("tr");
  for (const c of columns) head.append(el("th", null, c.label));
  table.append(el("thead"));
  table.tHead.append(head);
  const body = el("tbody");
  for (const r of rows) {
    const tr = el("tr");
    for (const c of columns) tr.append(el("td", null, r[c.key] ?? ""));
    body.append(tr);
  }
  table.append(body);
  container.replaceChildren(table);
}
