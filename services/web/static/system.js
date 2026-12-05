// System page: current values as tiles, the last hour as small line charts.
"use strict";

const SVG = "http://www.w3.org/2000/svg";
const KB = 1024;
let samples = [];
let minutes = 15;
let period = 5;

const fmt = (v, digits = 0, unit = "") => (v == null ? "–" : `${Number(v).toFixed(digits)}${unit}`);
const rate = (v) => (v == null ? "–" : v >= KB * KB ? `${(v / KB / KB).toFixed(1)} MB/s` : `${(v / KB).toFixed(0)} KB/s`);
const GB = 1024 ** 3;
const gb = (v) => (v == null ? "–" : v >= 100 * GB ? (v / GB).toFixed(0) : (v / GB).toFixed(1));
// "6.2 of 58 GB" from the absolute keys of a series (4th element: [used key, total key])
const amount = (s, abs) => {
  if (!abs || !s || s[abs[0]] == null || s[abs[1]] == null) return "";
  return `${gb(s[abs[0]])} of ${gb(s[abs[1]])} GB`;
};
const level = (v, warn, bad, lowIsBad = false) => {
  if (v == null) return "";
  if (lowIsBad) return v <= bad ? "bad" : v <= warn ? "warn" : "ok";
  return v >= bad ? "bad" : v >= warn ? "warn" : "ok";
};

// One chart per measure (one unit, one y-axis).
// series: [label, key, css class, optional [used key, total key] for the GB beside the %]
const CHARTS = [
  { title: "CPU usage", unit: "%", min: 0, max: 100, series: [["CPU", "cpu", "s1"]], digits: 0 },
  { title: "Temperature", unit: "°C", min: 30, series: [["CPU", "cpu_temp", "s1"], ["TPU", "tpu_temp", "s2"]], digits: 1 },
  { title: "Memory used", unit: "%", min: 0, max: 100, series: [["RAM", "mem", "s1", ["mem_used", "mem_total"]]], digits: 0 },
  { title: "Disk used", unit: "%", min: 0, max: 100, digits: 0,
    series: [["SD", "disk_sd", "s1", ["disk_sd_used", "disk_sd_total"]], ["NVMe", "disk_nvme", "s2", ["disk_nvme_used", "disk_nvme_total"]]] },
  { title: "Network", unit: " KB/s", min: 0, scale: 1 / KB, series: [["down", "net_rx", "s1"], ["up", "net_tx", "s2"]], digits: 0 },
  { title: "Battery", unit: " V", series: [["battery", "battery_v", "s1"]], digits: 2, pad: 0.1 },
  { title: "TPU busy", unit: "%", min: 0, max: 100, series: [["busy", "tpu_busy", "s1"]], digits: 0 },
  { title: "Vision inference", unit: " ms", min: 0, series: [["inference", "inference_ms", "s1"]], digits: 1 },
  { title: "Wi-Fi signal", unit: " dBm", series: [["signal", "wifi_dbm", "s1"]], digits: 0, pad: 3 },
  { title: "I2C timeouts (Robot HAT)", unit: "", min: 0, series: [["timeouts", "i2c_errors", "s1"]], digits: 0, minMax: 5 },
];

function disk(s, name) {
  const used = amount(s, [`disk_${name}_used`, `disk_${name}_total`]);
  const free = s[`disk_${name}_free`];
  return used ? `${used}` + (free == null ? "" : ` · ${gb(free)} GB free`) : null;
}

function tile(label, value, lvl, detail) {
  return PC.el("div", { class: "tile" }, PC.el("div", { class: "label" }, label),
    PC.el("div", { class: "value" }, PC.el("span", { class: "dot " + (lvl || "") }), value),
    detail ? PC.el("div", { class: "detail" }, detail) : null);
}

function renderNow(s) {
  const box = document.getElementById("now");
  box.textContent = "";
  if (!s) return;
  const power = s.under_voltage == null ? "–" : s.under_voltage ? "under-voltage now" : "ok";
  box.append(
    tile("Power supply", power, s.under_voltage == null ? "" : s.under_voltage ? "bad" : "ok",
         s.throttled ? "CPU throttled" : null),
    tile("I2C timeouts", s.i2c_errors == null ? "–" : `${s.i2c_errors} / 30 s`, level(s.i2c_errors, 1, 1),
         s.i2c_errors ? "Robot HAT not answering" : null),
    tile("Battery", fmt(s.battery_v, 2, " V"), level(s.battery_v, 7.0, 6.6, true)),
    tile("CPU", fmt(s.cpu, 0, " %"), level(s.cpu, 70, 90), s.load == null ? null : `load ${s.load.toFixed(2)}`),
    tile("CPU temperature", fmt(s.cpu_temp, 1, " °C"), level(s.cpu_temp, 70, 80),
         s.cpu_mhz == null ? null : `${s.cpu_mhz} MHz`),
    tile("TPU temperature", fmt(s.tpu_temp, 1, " °C"), level(s.tpu_temp, 75, 85)),
    tile("TPU busy", fmt(s.tpu_busy, 0, " %"), level(s.tpu_busy, 80, 95),
         s.inferences_hz == null ? null : `${fmt(s.inferences_hz, 0)} inferences/s`),
    tile("Memory", fmt(s.mem, 0, " %"), level(s.mem, 75, 90),
         [amount(s, ["mem_used", "mem_total"]), s.swap_used ? `swap ${PC.size(s.swap_used)}` : ""].filter(Boolean).join(" · ") || null),
    tile("SD card", fmt(s.disk_sd, 0, " %"), level(s.disk_sd, 80, 95), disk(s, "sd")),
    tile("NVMe", s.disk_nvme == null ? "not mounted" : fmt(s.disk_nvme, 0, " %"), s.disk_nvme == null ? "warn" : level(s.disk_nvme, 80, 95),
         disk(s, "nvme")),
    tile("Network", `↓ ${rate(s.net_rx)} ↑ ${rate(s.net_tx)}`, ""),
    tile("Wi-Fi", fmt(s.wifi_dbm, 0, " dBm"), level(s.wifi_dbm, -70, -80, true)),
    tile("Vision", s.vision_fps == null ? "offline" : `${fmt(s.vision_fps, 0)} fps`, s.vision_fps == null ? "warn" : "ok",
         s.inference_ms == null ? null : `${s.inference_ms} ms per frame`),
  );
  const alert = document.getElementById("power-alert");
  alert.classList.toggle("hidden", !s.under_voltage && !s.i2c_errors);
  alert.textContent = s.under_voltage
    ? "⚠ Under-voltage: the power supply or battery is too weak. Servos and the Robot HAT may stop answering."
    : s.i2c_errors ? `⚠ ${s.i2c_errors} I2C timeouts in the last 30 s: the Robot HAT does not answer (check the battery).` : "";
  document.getElementById("sampled").textContent = `last sample ${new Date(s.ts * 1000).toLocaleTimeString()}`;
}

function svg(tag, attrs) {
  const node = document.createElementNS(SVG, tag);
  for (const [k, v] of Object.entries(attrs || {})) node.setAttribute(k, v);
  return node;
}

function niceRange(lo, hi, chart) {
  if (chart.min != null) lo = Math.min(lo, chart.min);
  if (chart.max != null) hi = Math.max(hi, chart.max);
  if (chart.minMax != null) hi = Math.max(hi, chart.minMax);
  if (hi - lo < 1e-9) { lo -= chart.pad || 1; hi += chart.pad || 1; }
  if (chart.min == null) lo -= (hi - lo) * 0.1;
  if (chart.max == null) hi += (hi - lo) * 0.1;
  return [lo, hi];
}

function buildChart(chart, data) {
  const card = PC.el("div", { class: "chart" });
  const head = PC.el("div", { class: "chart-head" }, PC.el("strong", {}, chart.title));
  const scale = chart.scale || 1;
  const last = data.length ? data[data.length - 1] : null;
  // legend with current values: identity is never color-alone
  const legend = PC.el("span", { class: "chart-legend" });
  for (const [label, key, cls, abs] of chart.series) {
    const v = last ? last[key] : null;
    const more = amount(last, abs);
    legend.append(PC.el("span", { class: "legend-item" },
      chart.series.length > 1 ? PC.el("span", { class: "swatch " + cls }) : null,
      chart.series.length > 1 ? `${label} ` : "",
      PC.el("span", { class: "legend-value" }, v == null ? "–" : `${(v * scale).toFixed(chart.digits)}${chart.unit}`),
      more ? PC.el("span", { class: "muted" }, ` (${more})`) : null));
  }
  head.append(legend);
  card.append(head);

  const width = Math.max(260, (document.getElementById("charts").clientWidth || 600) / (innerWidth > 900 ? 2 : 1) - 24);
  const height = 150, left = 44, right = 8, top = 8, bottom = 22;
  const w = width - left - right, h = height - top - bottom;
  const now = Date.now() / 1000, t0 = now - minutes * 60;
  const values = [];
  for (const s of data) for (const [, key] of chart.series) if (s[key] != null) values.push(s[key] * scale);
  const root = svg("svg", { width, height, class: "chart-svg", role: "img", "aria-label": chart.title });
  if (!values.length) {
    const t = svg("text", { x: left + w / 2, y: top + h / 2, "text-anchor": "middle", class: "chart-empty" });
    t.textContent = "no data";
    root.append(t);
    card.append(root);
    return card;
  }
  const [lo, hi] = niceRange(Math.min(...values), Math.max(...values), chart);
  const x = (ts) => left + ((ts - t0) / (now - t0)) * w;
  const y = (v) => top + h - ((v - lo) / (hi - lo)) * h;

  // under-voltage bands behind everything
  for (let i = 0; i < data.length; i++) {
    if (!data[i].under_voltage) continue;
    const x0 = Math.max(left, x(data[i].ts - period / 2));
    const x1 = Math.min(left + w, x(data[i].ts + period / 2));
    if (x1 > x0) root.append(svg("rect", { x: x0, y: top, width: x1 - x0, height: h, class: "band-bad" }));
  }
  // recessive grid and axis labels
  for (let k = 0; k <= 2; k++) {
    const v = lo + ((hi - lo) * k) / 2, yy = y(v);
    root.append(svg("line", { x1: left, x2: left + w, y1: yy, y2: yy, class: "grid" }));
    const t = svg("text", { x: left - 6, y: yy + 4, "text-anchor": "end", class: "axis" });
    t.textContent = Math.abs(hi - lo) < 3 ? v.toFixed(chart.digits || 1) : Math.round(v);
    root.append(t);
  }
  for (const frac of [0, 0.5, 1]) {
    const ts = t0 + (now - t0) * frac;
    const t = svg("text", { x: left + w * frac, y: height - 6, "text-anchor": frac === 0 ? "start" : frac === 1 ? "end" : "middle", class: "axis" });
    t.textContent = frac === 1 ? "now" : `-${+((now - ts) / 60).toFixed(1)} min`;
    root.append(t);
  }
  // one path per series, broken where values are missing
  for (const [, key, cls] of chart.series) {
    let d = "", pen = false;
    for (const s of data) {
      if (s[key] == null) { pen = false; continue; }
      d += `${pen ? "L" : "M"}${x(s.ts).toFixed(1)},${y(s[key] * scale).toFixed(1)}`;
      pen = true;
    }
    if (d) root.append(svg("path", { d, class: "line " + cls }));
  }
  // hover: crosshair, dots and a tooltip with every series at that moment
  const cross = svg("line", { y1: top, y2: top + h, class: "crosshair hidden" });
  const dots = chart.series.map(([, , cls]) => svg("circle", { r: 4, class: "dot-mark hidden " + cls }));
  root.append(cross, ...dots);
  const tip = PC.el("div", { class: "chart-tip hidden" });
  const hit = svg("rect", { x: left, y: top, width: w, height: h, class: "hit" });
  root.append(hit);
  const hide = () => { cross.classList.add("hidden"); tip.classList.add("hidden"); dots.forEach((d) => d.classList.add("hidden")); };
  hit.addEventListener("mouseleave", hide);
  hit.addEventListener("mousemove", (e) => {
    const box = root.getBoundingClientRect();
    const ts = t0 + ((e.clientX - box.left - left) / w) * (now - t0);
    let best = null;
    for (const s of data) if (!best || Math.abs(s.ts - ts) < Math.abs(best.ts - ts)) best = s;
    if (!best) return hide();
    const xx = x(best.ts);
    cross.setAttribute("x1", xx); cross.setAttribute("x2", xx); cross.classList.remove("hidden");
    tip.textContent = "";
    tip.append(PC.el("div", { class: "tip-time" }, new Date(best.ts * 1000).toLocaleTimeString()));
    chart.series.forEach(([label, key, , abs], i) => {
      const v = best[key];
      const more = amount(best, abs);
      dots[i].classList.toggle("hidden", v == null);
      if (v != null) { dots[i].setAttribute("cx", xx); dots[i].setAttribute("cy", y(v * scale)); }
      tip.append(PC.el("div", {}, `${label}: ${v == null ? "–" : (v * scale).toFixed(chart.digits) + chart.unit}` + (more ? ` · ${more}` : "")));
    });
    if (best.under_voltage) tip.append(PC.el("div", { class: "tip-bad" }, "under-voltage"));
    tip.classList.remove("hidden");
    tip.style.left = `${Math.min(xx + 10, width - 150)}px`;
  });
  const plot = PC.el("div", { class: "chart-plot" }, root, tip);
  card.append(plot);
  return card;
}

function renderCharts() {
  const box = document.getElementById("charts");
  const t0 = Date.now() / 1000 - minutes * 60;
  const data = samples.filter((s) => s.ts >= t0);
  box.textContent = "";
  for (const chart of CHARTS) box.append(buildChart(chart, data));
  renderTable();
}

function renderTable() {
  const table = document.getElementById("table");
  table.textContent = "";
  const cols = [["time", (s) => new Date(s.ts * 1000).toLocaleTimeString()], ["CPU %", (s) => fmt(s.cpu)],
    ["CPU °C", (s) => fmt(s.cpu_temp, 1)], ["TPU °C", (s) => fmt(s.tpu_temp, 1)], ["TPU %", (s) => fmt(s.tpu_busy)], ["RAM %", (s) => fmt(s.mem)], ["SD %", (s) => fmt(s.disk_sd)], ["NVMe %", (s) => fmt(s.disk_nvme)],
    ["down", (s) => rate(s.net_rx)], ["up", (s) => rate(s.net_tx)], ["battery V", (s) => fmt(s.battery_v, 2)],
    ["inference ms", (s) => fmt(s.inference_ms, 1)], ["Wi-Fi dBm", (s) => fmt(s.wifi_dbm)],
    ["I2C", (s) => fmt(s.i2c_errors)], ["power", (s) => (s.under_voltage ? "under-voltage" : s.under_voltage == null ? "–" : "ok")]];
  table.append(PC.el("tr", {}, ...cols.map(([name]) => PC.el("th", {}, name))));
  for (const s of samples.slice(-12).reverse()) table.append(PC.el("tr", {}, ...cols.map(([, f]) => PC.el("td", {}, f(s)))));
}

for (const button of document.querySelectorAll("#ranges button")) {
  button.addEventListener("click", () => {
    minutes = Number(button.dataset.minutes);
    for (const b of document.querySelectorAll("#ranges button")) b.classList.toggle("selected", b === button);
    renderCharts();
  });
}

let resizeTimer = null;
addEventListener("resize", () => { clearTimeout(resizeTimer); resizeTimer = setTimeout(renderCharts, 200); });

PC.on("metrics", (s) => {
  samples.push(s);
  const cutoff = Date.now() / 1000 - 3600;
  while (samples.length && samples[0].ts < cutoff) samples.shift();
  renderNow(s);
  renderCharts();
});

PC.init("system").then(async () => {
  try {
    const data = await PC.api("GET", "/api/metrics");
    period = data.period_s || period;
    samples = data.samples.concat(samples.filter((s) => !data.samples.length || s.ts > data.samples[data.samples.length - 1].ts));
  } catch (err) {
    PC.toast("Could not load metrics: " + err.message, true);
  }
  renderNow(samples[samples.length - 1]);
  renderCharts();
});
