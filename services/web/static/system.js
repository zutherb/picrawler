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
// Two per row on wide screens, in the tiles' topic order: computer, power,
// vision/TPU, storage and network, then Wi-Fi and microphone.
const CHARTS = [
  { title: "CPU usage", unit: "%", min: 0, max: 100, series: [["CPU", "cpu", "s1"]], digits: 0 },
  // one busy core (a single-threaded service) hides in the average
  { title: "CPU per core", unit: "%", min: 0, max: 100, digits: 0,
    series: [["core 0", "cpu_core0", "s1"], ["core 1", "cpu_core1", "s2"], ["core 2", "cpu_core2", "s3"], ["core 3", "cpu_core3", "s4"]] },
  { title: "Temperature", unit: "°C", min: 30, series: [["CPU", "cpu_temp", "s1"], ["accelerator", "tpu_temp", "s2"], ["NVMe", "nvme_temp", "s3"]],
    digits: 1 },
  { title: "Memory used", unit: "%", min: 0, max: 100, series: [["RAM", "mem", "s1", ["mem_used", "mem_total"]]], digits: 0 },
  { title: "Battery", unit: " V", series: [["battery", "battery_v", "s1"]], digits: 2, pad: 0.1 },
  // INA226 in the pack's plus wire; below 0 the battery is being charged
  { title: "Battery current", unit: " A", series: [["mean", "battery_a", "s1"], ["peak", "battery_a_max", "s2"]], digits: 2, pad: 0.1 },
  { title: "I2C timeouts (Robot HAT)", unit: "", min: 0, series: [["timeouts", "i2c_errors", "s1"]], digits: 0, minMax: 5 },
  { title: "Vision inference", unit: " ms", min: 0, series: [["inference", "inference_ms", "s1"]], digits: 1 },
  { title: "Accelerator busy", unit: "%", min: 0, max: 100, series: [["busy", "tpu_busy", "s1"]], digits: 0 },
  { title: "Disk used", unit: "%", min: 0, max: 100, digits: 0,
    series: [["SD", "disk_sd", "s1", ["disk_sd_used", "disk_sd_total"]], ["NVMe", "disk_nvme", "s2", ["disk_nvme_used", "disk_nvme_total"]]] },
  { title: "Network", unit: " KB/s", min: 0, scale: 1 / KB, series: [["down", "net_rx", "s1"], ["up", "net_tx", "s2"]], digits: 0 },
  { title: "Wi-Fi signal", unit: " dBm", series: [["signal", "wifi_dbm", "s1"]], digits: 0, pad: 3 },
  { title: "Microphone level", unit: " dBFS", min: -90, max: 0, digits: 0,
    series: [["level", "mic_db", "s1"], ["peak", "mic_peak_db", "s2"], ["speech threshold", "mic_threshold_db", "s3"]] },
];

function disk(s, name) {
  const used = amount(s, [`disk_${name}_used`, `disk_${name}_total`]);
  const free = s[`disk_${name}_free`];
  return used ? `${used}` + (free == null ? "" : ` · ${gb(free)} GB free`) : null;
}

// --- tiles: built once, then only their text and level change ---

// Tiles by topic, in the same order as the charts below: [group, [tiles]]
function tileGroups(s) {
  const power = s.under_voltage == null ? "–" : s.under_voltage ? "under-voltage now" : "ok";
  return [
    ["Computer", [
      ["CPU", fmt(s.cpu, 0, " %"), level(s.cpu, 70, 90), s.load == null ? null : `load ${s.load.toFixed(2)}`],
      ["CPU temperature", fmt(s.cpu_temp, 1, " °C"), level(s.cpu_temp, 70, 80), s.cpu_mhz == null ? null : `${s.cpu_mhz} MHz`],
      fanTile(s),
      ["Memory", fmt(s.mem, 0, " %"), level(s.mem, 75, 90),
       [amount(s, ["mem_used", "mem_total"]), s.swap_used ? `swap ${PC.size(s.swap_used)}` : ""].filter(Boolean).join(" · ") || null],
    ]],
    ["Power", [
      ["Power supply", power, s.under_voltage == null ? "" : s.under_voltage ? "bad" : "ok", s.throttled ? "CPU throttled" : null],
      ["Battery", fmt(s.battery_v, 2, " V"), level(s.battery_v, 7.0, 6.6, true), null],
      currentTile(s),
      ["I2C timeouts", s.i2c_errors == null ? "–" : `${s.i2c_errors} / 30 s`, level(s.i2c_errors, 1, 1),
       s.i2c_errors ? "Robot HAT not answering" : null],
    ]],
    ["Vision and accelerator", [
      ["Vision", s.vision_fps == null ? "offline" : `${fmt(s.vision_fps, 0)} fps`, s.vision_fps == null ? "warn" : "ok",
       s.inference_ms == null ? null : `${s.inference_ms} ms per frame`],
      ["Accelerator", s.accelerator || "–", "", s.tpu_busy == null ? null : "runs the vision models"],
      ["Accelerator busy", fmt(s.tpu_busy, 0, " %"), level(s.tpu_busy, 80, 95),
       s.inferences_hz == null ? null : `${fmt(s.inferences_hz, 0)} inferences/s`],
      ["Accelerator temperature", fmt(s.tpu_temp, 1, " °C"), level(s.tpu_temp, 75, 85), null],
      ["Accelerator memory", s.tpu_mem_total == null ? "–" : amount(s, ["tpu_mem_used", "tpu_mem_total"]),
       s.tpu_mem_total == null ? "" : level(100 * s.tpu_mem_used / s.tpu_mem_total, 80, 95), modelMemory(s)],
    ]],
    ["Storage", [
      ["SD card", fmt(s.disk_sd, 0, " %"), level(s.disk_sd, 80, 95), disk(s, "sd")],
      ["NVMe", s.disk_nvme == null ? "not mounted" : fmt(s.disk_nvme, 0, " %"),
       s.disk_nvme == null ? "warn" : level(s.disk_nvme, 80, 95), disk(s, "nvme")],
      ["NVMe temperature", fmt(s.nvme_temp, 1, " °C"), level(s.nvme_temp, 65, 75), null],
    ]],
    ["Network", [
      ["Wi-Fi", fmt(s.wifi_dbm, 0, " dBm"), level(s.wifi_dbm, -70, -80, true), null],
      ["Traffic", s.net_rx == null && s.net_tx == null ? "–" : `↓ ${rate(s.net_rx)} ↑ ${rate(s.net_tx)}`, "", null],
    ]],
    ["Audio", [microphoneTile(s)]],
  ];
}

// what each vision model added to the card's memory while it loaded; the rest is
// the language model (its server does not tell) and the card's own system
function modelMemory(s) {
  if (!s.tpu_models || !s.tpu_models.length || s.tpu_mem_used == null) return null;
  const known = s.tpu_models.reduce((sum, m) => sum + m.bytes, 0);
  return [...s.tpu_models.map((m) => `${m.name.replace(/\.hef$/, "")} ${PC.size(m.bytes)}`),
    `language model and system ${PC.size(Math.max(0, s.tpu_mem_used - known))}`].join(" · ");
}

// sensor-current (INA226): negative while the battery is being charged
function currentTile(s) {
  if (s.battery_a == null) return ["Battery current", "–", "", null];
  const parts = [s.battery_w == null ? "" : `${fmt(s.battery_w, 1)} W`, `peak ${fmt(s.battery_a_max, 2)} A`,
    s.battery_out_mah == null ? "" : `${fmt(s.battery_out_mah, 0)} mAh used since start`];
  return ["Battery current", fmt(s.battery_a, 2, " A"), "ok", s.battery_a < 0 ? "charging" : parts.filter(Boolean).join(" · ")];
}

// pwmfan on a Pi 5: PWM duty in percent, tachometer in rpm; driven but 0 rpm means a stuck or unplugged fan
function fanTile(s) {
  if (s.fan_pct == null && s.fan_rpm == null) return ["Fan", "–", "", null];
  const stalled = s.fan_pct > 0 && s.fan_rpm === 0;
  const value = s.fan_pct == null ? fmt(s.fan_rpm, 0, " rpm") : s.fan_pct === 0 ? "off" : fmt(s.fan_pct, 0, " %");
  const detail = s.fan_rpm == null || s.fan_pct == null ? null : stalled ? "0 rpm: fan not turning?" : `${s.fan_rpm} rpm`;
  return ["Fan", value, stalled ? "warn" : "ok", detail];
}

// sensor-speech publishes a level every second; none while it is online means the USB microphone hangs
function microphoneTile(s) {
  if (s.mic_stalled) return ["Microphone", "no audio", "bad", "speech sensor online, but the microphone delivers nothing"];
  if (s.mic_db == null) return ["Microphone", "offline", "warn", null];
  const parts = [`peak ${fmt(s.mic_peak_db, 0)}`, s.mic_noise_db == null ? "" : `noise ${fmt(s.mic_noise_db, 0)}`,
    s.mic_threshold_db == null ? "" : `speech above ${fmt(s.mic_threshold_db, 0)} dBFS`];
  return ["Microphone", fmt(s.mic_db, 0, " dBFS"), "ok", parts.filter(Boolean).join(" · ")];
}

// A value that never came is something this robot does not have; one that stops coming stays, as "–".
// Of the crawler's parts, what is offline or not mounted is a fault and shows at once.
let features = {};
PC.on("status", (s) => { features = s.features || {}; });

function missing(label, value) {
  if (value === "–") return true;
  if (label === "I2C timeouts") return features.board === "microduck";      // no servo board of ours
  if (label === "Microphone") return value === "offline" && features.speech === false;
  return ABSENT.includes(value) && features.board === "microduck";
}

const tiles = new Map();      // label -> {dot, text, detail}

const ABSENT = ["–", "offline", "not mounted"];

function renderTile(groupBox, [label, value, lvl, detail]) {
  let t = tiles.get(label);
  if (!t) {
    if (missing(label, value)) return;
    t = { dot: PC.el("span", { class: "dot" }), text: document.createTextNode(""), detail: PC.el("div", { class: "detail" }) };
    groupBox.append(PC.el("div", { class: "tile" }, PC.el("div", { class: "label" }, label),
      PC.el("div", { class: "value" }, t.dot, t.text), t.detail));
    tiles.set(label, t);
  }
  t.dot.className = "dot " + (lvl || "");
  t.text.data = value;
  t.detail.textContent = detail || "";
  t.detail.classList.toggle("hidden", !detail);
}

const groupBoxes = new Map();   // group -> its .tiles element

function renderNow(s) {
  if (!s) return;
  const box = document.getElementById("now");
  for (const [group, specs] of tileGroups(s)) {
    let groupBox = groupBoxes.get(group);
    if (!groupBox) {
      groupBox = PC.el("div", { class: "tiles" });
      box.append(PC.el("div", { class: "tile-group" }, PC.el("div", { class: "group-label" }, group), groupBox));
      groupBoxes.set(group, groupBox);
    }
    for (const spec of specs) renderTile(groupBox, spec);
    groupBox.parentElement.classList.toggle("unavailable", !groupBox.children.length);
  }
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

// --- charts: the elements are made once; an update moves lines, bands,
// labels and legend values, so scrolling and an open tooltip stay put ---

const HEIGHT = 150, LEFT = 44, RIGHT = 8, TOP = 8, BOTTOM = 22;
const charts = [];

function chartWidth() {
  return Math.max(260, (document.getElementById("charts").clientWidth || 600) / (innerWidth > 900 ? 2 : 1) - 24);
}

function makeChart(chart) {
  const scale = chart.scale || 1;
  const c = { chart, scale, data: [], hoverX: null };
  c.legendValues = chart.series.map(([label, , cls]) => {
    const value = PC.el("span", { class: "legend-value" }, "–");
    const more = PC.el("span", { class: "muted" });
    c.legend = c.legend || PC.el("span", { class: "chart-legend" });
    c.legend.append(PC.el("span", { class: "legend-item" },
      chart.series.length > 1 ? PC.el("span", { class: "swatch " + cls }) : null,
      chart.series.length > 1 ? `${label} ` : "", value, more));
    return { value, more };
  });
  c.root = svg("svg", { height: HEIGHT, class: "chart-svg", role: "img", "aria-label": chart.title });
  c.bands = svg("g");
  c.grid = svg("g");
  c.empty = svg("text", { "text-anchor": "middle", class: "chart-empty" });
  c.empty.textContent = "no data";
  c.paths = chart.series.map(([, , cls]) => svg("path", { class: "line " + cls }));
  c.cross = svg("line", { y1: TOP, class: "crosshair hidden" });
  c.dots = chart.series.map(([, , cls]) => svg("circle", { r: 4, class: "dot-mark hidden " + cls }));
  c.hit = svg("rect", { x: LEFT, y: TOP, class: "hit" });
  c.root.append(c.bands, c.grid, c.empty, ...c.paths, c.cross, ...c.dots, c.hit);
  c.tip = PC.el("div", { class: "chart-tip hidden" });
  c.hit.addEventListener("mouseleave", () => { c.hoverX = null; hideTip(c); });
  c.hit.addEventListener("mousemove", (e) => {
    c.hoverX = e.clientX - c.root.getBoundingClientRect().left;
    showTip(c);
  });
  c.card = PC.el("div", { class: "chart" },
    PC.el("div", { class: "chart-head" }, PC.el("strong", {}, chart.title), c.legend),
    PC.el("div", { class: "chart-plot" }, c.root, c.tip));
  return c;
}

function hideTip(c) {
  c.cross.classList.add("hidden");
  c.tip.classList.add("hidden");
  c.dots.forEach((d) => d.classList.add("hidden"));
}

function showTip(c) {
  if (c.hoverX == null || !c.x || !c.data.length) return hideTip(c);
  const { chart, scale } = c;
  const ts = c.t0 + ((c.hoverX - LEFT) / c.w) * (c.now - c.t0);
  let best = null;
  for (const s of c.data) if (!best || Math.abs(s.ts - ts) < Math.abs(best.ts - ts)) best = s;
  const xx = c.x(best.ts);
  c.cross.setAttribute("x1", xx); c.cross.setAttribute("x2", xx); c.cross.classList.remove("hidden");
  c.tip.textContent = "";
  c.tip.append(PC.el("div", { class: "tip-time" }, new Date(best.ts * 1000).toLocaleTimeString()));
  chart.series.forEach(([label, key, , abs], i) => {
    const v = best[key];
    const more = amount(best, abs);
    c.dots[i].classList.toggle("hidden", v == null);
    if (v != null) { c.dots[i].setAttribute("cx", xx); c.dots[i].setAttribute("cy", c.y(v * scale)); }
    c.tip.append(PC.el("div", {}, `${label}: ${v == null ? "–" : (v * scale).toFixed(chart.digits) + chart.unit}` + (more ? ` · ${more}` : "")));
  });
  if (best.under_voltage) c.tip.append(PC.el("div", { class: "tip-bad" }, "under-voltage"));
  c.tip.classList.remove("hidden");
  c.tip.style.left = `${Math.min(xx + 10, c.width - 150)}px`;
}

function updateChart(c, data, width) {
  const { chart, scale } = c;
  const last = data.length ? data[data.length - 1] : null;
  chart.series.forEach(([, key, , abs], i) => {
    const v = last ? last[key] : null;
    c.legendValues[i].value.textContent = v == null ? "–" : `${(v * scale).toFixed(chart.digits)}${chart.unit}`;
    const more = amount(last, abs);
    c.legendValues[i].more.textContent = more ? ` (${more})` : "";
  });

  const w = width - LEFT - RIGHT, h = HEIGHT - TOP - BOTTOM;
  c.root.setAttribute("width", width);
  c.hit.setAttribute("width", w); c.hit.setAttribute("height", h);
  c.cross.setAttribute("y2", TOP + h);
  c.empty.setAttribute("x", LEFT + w / 2); c.empty.setAttribute("y", TOP + h / 2);
  const now = Date.now() / 1000, t0 = now - minutes * 60;
  const values = [];
  for (const s of data) for (const [, key] of chart.series) if (s[key] != null) values.push(s[key] * scale);
  c.data = data;
  c.bands.replaceChildren();
  c.grid.replaceChildren();
  c.empty.classList.toggle("hidden", values.length > 0);
  c.seen = c.seen || values.length > 0;
  c.card.classList.toggle("unavailable", (!c.seen && data.length > 0) || missing(chart.title.replace(/ \(.*/, ""), ""));
  if (!values.length) {
    c.paths.forEach((p) => p.setAttribute("d", ""));
    c.x = null;
    return hideTip(c);
  }
  const [lo, hi] = niceRange(Math.min(...values), Math.max(...values), chart);
  const x = (ts) => LEFT + ((ts - t0) / (now - t0)) * w;
  const y = (v) => TOP + h - ((v - lo) / (hi - lo)) * h;
  Object.assign(c, { x, y, t0, now, w, width });

  // under-voltage bands behind everything
  for (const s of data) {
    if (!s.under_voltage) continue;
    const x0 = Math.max(LEFT, x(s.ts - period / 2)), x1 = Math.min(LEFT + w, x(s.ts + period / 2));
    if (x1 > x0) c.bands.append(svg("rect", { x: x0, y: TOP, width: x1 - x0, height: h, class: "band-bad" }));
  }
  // recessive grid and axis labels
  for (let k = 0; k <= 2; k++) {
    const v = lo + ((hi - lo) * k) / 2, yy = y(v);
    c.grid.append(svg("line", { x1: LEFT, x2: LEFT + w, y1: yy, y2: yy, class: "grid" }));
    const t = svg("text", { x: LEFT - 6, y: yy + 4, "text-anchor": "end", class: "axis" });
    t.textContent = Math.abs(hi - lo) < 3 ? v.toFixed(chart.digits || 1) : Math.round(v);
    c.grid.append(t);
  }
  for (const frac of [0, 0.5, 1]) {
    const ts = t0 + (now - t0) * frac;
    const t = svg("text", { x: LEFT + w * frac, y: HEIGHT - 6, "text-anchor": frac === 0 ? "start" : frac === 1 ? "end" : "middle", class: "axis" });
    t.textContent = frac === 1 ? "now" : `-${+((now - ts) / 60).toFixed(1)} min`;
    c.grid.append(t);
  }
  // one path per series, broken where values are missing
  chart.series.forEach(([, key], i) => {
    let d = "", pen = false;
    for (const s of data) {
      if (s[key] == null) { pen = false; continue; }
      d += `${pen ? "L" : "M"}${x(s.ts).toFixed(1)},${y(s[key] * scale).toFixed(1)}`;
      pen = true;
    }
    c.paths[i].setAttribute("d", d);
  });
  showTip(c);                 // the tooltip follows the new data under the mouse
}

function renderCharts() {
  const box = document.getElementById("charts");
  if (!charts.length) for (const chart of CHARTS) { const c = makeChart(chart); charts.push(c); box.append(c.card); }
  const t0 = Date.now() / 1000 - minutes * 60;
  const data = samples.filter((s) => s.ts >= t0);
  const width = chartWidth();
  for (const c of charts) updateChart(c, data, width);
  renderTable();
}

// --- table: header once, rows replaced ---

const COLS = [["time", (s) => new Date(s.ts * 1000).toLocaleTimeString()], ["CPU %", (s) => fmt(s.cpu)],
  ["CPU °C", (s) => fmt(s.cpu_temp, 1)], ["accel. °C", (s) => fmt(s.tpu_temp, 1)],
  ["NVMe °C", (s) => fmt(s.nvme_temp, 1)], ["fan %", (s) => fmt(s.fan_pct)], ["accel. %", (s) => fmt(s.tpu_busy)],
  ["RAM %", (s) => fmt(s.mem)], ["SD %", (s) => fmt(s.disk_sd)], ["NVMe %", (s) => fmt(s.disk_nvme)],
  ["down", (s) => rate(s.net_rx)], ["up", (s) => rate(s.net_tx)], ["battery V", (s) => fmt(s.battery_v, 2)], ["battery A", (s) => fmt(s.battery_a, 2)],
  ["inference ms", (s) => fmt(s.inference_ms, 1)], ["mic dBFS", (s) => (s.mic_stalled ? "no audio" : fmt(s.mic_db))], ["Wi-Fi dBm", (s) => fmt(s.wifi_dbm)],
  ["I2C", (s) => fmt(s.i2c_errors)], ["power", (s) => (s.under_voltage ? "under-voltage" : s.under_voltage == null ? "–" : "ok")]];
let tableBody = null;

function renderTable() {
  if (!tableBody) {
    const table = document.getElementById("table");
    tableBody = PC.el("tbody");
    table.append(PC.el("thead", {}, PC.el("tr", {}, ...COLS.map(([name]) => PC.el("th", {}, name)))), tableBody);
  }
  tableBody.replaceChildren(...samples.slice(-12).reverse().map((s) => PC.el("tr", {}, ...COLS.map(([, f]) => PC.el("td", {}, f(s))))));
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

// --- hardware check (device nodes + live data from the services) ---

const HW_ORDER = { bad: 0, warn: 1, unknown: 2, ok: 3 };

async function loadHardware(fresh = false) {
  let data;
  try {
    data = await PC.api("GET", "/api/system/hardware" + (fresh ? "?fresh=1" : ""));
  } catch (err) {
    return;
  }
  const box = document.getElementById("hardware");
  box.textContent = "";
  for (const c of data.components) {
    box.append(PC.el("div", { class: "tile" }, PC.el("div", { class: "label" }, c.name),
      PC.el("div", { class: "value" }, PC.el("span", { class: "dot " + (c.status === "unknown" ? "" : c.status) }),
        c.status === "ok" ? "ok" : c.status === "unknown" ? "unknown" : c.status === "warn" ? "check" : "problem"),
      PC.el("div", { class: "detail" }, c.detail)));
  }
  const worst = data.components.reduce((w, c) => HW_ORDER[c.status] < HW_ORDER[w] ? c.status : w, "ok");
  const bad = data.components.filter((c) => c.status === "bad" || c.status === "warn").length;
  document.getElementById("hw-summary").textContent = bad ? `${bad} need attention` : `all ${data.components.length} ok`;
  document.getElementById("hw-summary").className = "muted hw-" + worst;
}

document.getElementById("hw-check").addEventListener("click", () => loadHardware(true));

PC.init("system").then(async () => {
  loadHardware();
  setInterval(loadHardware, 10000);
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
