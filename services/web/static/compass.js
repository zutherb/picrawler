"use strict";

// System tab: how far the IMU's magnetometer can be trusted (sensor/imu/attitude "mag").
// Undisturbed, magnetic north stays at the same place in the gyro frame while the crawler
// turns; servos, currents and steel move it. Two needles: the compass (amber) and where
// north should be by the gyro alone (light). Chart: north's wander and the field, last 60 s.

(() => {
  const KEEP_S = 60, JUDGE_S = 30, EARTH_UT = 49;
  const panel = document.getElementById("compass-panel");
  const rose = document.getElementById("compass-rose");
  const chart = document.getElementById("compass-chart");
  const verdict = document.getElementById("compass-verdict");
  const tilesBox = document.getElementById("compass-tiles");
  const samples = [];            // {t, north, field, dip, heading, yaw, accuracy}
  const tiles = new Map();
  const wrap180 = (d) => ((d + 180) % 360 + 360) % 360 - 180;
  const css = () => getComputedStyle(document.documentElement);

  function reference(list) {
    // circular mean of north over the list: the "true" north in the gyro frame
    let x = 0, y = 0;
    for (const s of list) { x += Math.cos(s.north * Math.PI / 180); y += Math.sin(s.north * Math.PI / 180); }
    return Math.atan2(y, x) * 180 / Math.PI;
  }

  function judge(now) {
    const recent = samples.filter((s) => now - s.t <= JUDGE_S);
    if (!recent.length || now - recent[0].t < 5) return null;
    const ref = reference(recent);
    const dev = recent.map((s) => wrap180(s.north - ref));
    const fields = recent.map((s) => s.field);
    return { ref, spread: Math.max(...dev) - Math.min(...dev),
             fieldOff: Math.max(...fields.map((f) => Math.abs(f - EARTH_UT))),
             fieldMin: Math.min(...fields), fieldMax: Math.max(...fields) };
  }

  function tile(label, value, level, detail) {
    let t = tiles.get(label);
    if (!t) {
      t = { dot: PC.el("span", { class: "dot" }), text: document.createTextNode(""),
            detail: PC.el("div", { class: "detail" }) };
      tilesBox.append(PC.el("div", { class: "tile" }, PC.el("div", { class: "label" }, label),
        PC.el("div", { class: "value" }, t.dot, t.text), t.detail));
      tiles.set(label, t);
    }
    t.dot.className = "dot " + (level || "");
    t.text.data = value;
    t.detail.textContent = detail || "";
  }

  function drawRose(last, j) {
    const ctx = rose.getContext("2d"), c = css(), size = rose.width, mid = size / 2, r = mid - 14;
    ctx.clearRect(0, 0, size, size);
    ctx.strokeStyle = c.getPropertyValue("--border");
    ctx.lineWidth = 2;
    ctx.beginPath(); ctx.arc(mid, mid, r, 0, 2 * Math.PI); ctx.stroke();
    ctx.fillStyle = c.getPropertyValue("--muted");
    ctx.font = "11px " + c.getPropertyValue("--font-mono");
    ctx.textAlign = "center";
    ctx.fillText("ahead", mid, 11);
    const needle = (deg, color, width, len) => {          // deg: clockwise from ahead
      const a = deg * Math.PI / 180;
      ctx.strokeStyle = color; ctx.lineWidth = width; ctx.lineCap = "round";
      ctx.beginPath(); ctx.moveTo(mid, mid);
      ctx.lineTo(mid + Math.sin(a) * r * len, mid - Math.cos(a) * r * len); ctx.stroke();
      ctx.fillStyle = color;
      ctx.fillText("N", mid + Math.sin(a) * (r * len + 9), mid - Math.cos(a) * (r * len + 9) + 4);
    };
    if (j) needle(-((j.ref - last.yaw + 360) % 360), c.getPropertyValue("--muted"), 2, 0.75);   // gyro
    needle(-last.heading, c.getPropertyValue("--accent-1"), 4, 0.9);                          // compass
    ctx.fillStyle = c.getPropertyValue("--text");
    ctx.beginPath(); ctx.arc(mid, mid, 5, 0, 2 * Math.PI); ctx.fill();
  }

  function drawChart(now, j) {
    const ctx = chart.getContext("2d"), c = css(), w = chart.width, h = chart.height;
    ctx.clearRect(0, 0, w, h);
    const left = 54, right = w - 8, half = (h - 30) / 2;
    const x = (t) => left + (1 - (now - t) / KEEP_S) * (right - left);
    ctx.font = "12px " + c.getPropertyValue("--font-mono");
    ctx.fillStyle = c.getPropertyValue("--muted");
    ctx.strokeStyle = c.getPropertyValue("--border");
    ctx.lineWidth = 1;
    const ref = j ? j.ref : samples.length ? samples[samples.length - 1].north : 0;
    const dev = samples.map((s) => wrap180(s.north - ref));
    const span = Math.max(20, ...dev.map(Math.abs));
    const fieldLo = Math.min(EARTH_UT - 10, ...samples.map((s) => s.field)) - 2;
    const fieldHi = Math.max(EARTH_UT + 10, ...samples.map((s) => s.field)) + 2;
    const plots = [
      { top: 6, label: "north", unit: "°", lo: -span, hi: span, zero: 0, values: dev,
        color: c.getPropertyValue("--accent-1") },
      { top: 18 + half, label: "field", unit: " µT", lo: fieldLo, hi: fieldHi, zero: EARTH_UT,
        values: samples.map((s) => s.field), color: c.getPropertyValue("--text") },
    ];
    for (const p of plots) {
      const y = (v) => p.top + half - ((v - p.lo) / (p.hi - p.lo)) * half;
      ctx.strokeStyle = c.getPropertyValue("--border");
      ctx.strokeRect(left, p.top, right - left, half);
      ctx.setLineDash([4, 4]);
      ctx.beginPath(); ctx.moveTo(left, y(p.zero)); ctx.lineTo(right, y(p.zero)); ctx.stroke();
      ctx.setLineDash([]);
      ctx.textAlign = "right";
      ctx.fillText(p.label, left - 6, p.top + 12);
      ctx.fillText(Math.round(p.hi) + p.unit, left - 6, p.top + 26);
      ctx.fillText(Math.round(p.lo) + p.unit, left - 6, p.top + half);
      ctx.strokeStyle = p.color; ctx.lineWidth = 2;
      ctx.beginPath();
      samples.forEach((s, i) => (i ? ctx.lineTo(x(s.t), y(p.values[i])) : ctx.moveTo(x(s.t), y(p.values[i]))));
      ctx.stroke();
    }
    ctx.textAlign = "left";
    ctx.fillStyle = c.getPropertyValue("--muted");
    ctx.fillText("−60 s", left, h - 2);
    ctx.textAlign = "right";
    ctx.fillText("now", right, h - 2);
  }

  function render() {
    if (!samples.length) return;
    const last = samples[samples.length - 1], now = last.t;
    const j = judge(now);
    verdict.textContent = "";
    if (!j) verdict.textContent = "measuring…";
    else {
      const level = j.spread <= 5 && j.fieldOff <= 5 ? "ok"
        : j.spread <= 15 && j.fieldOff <= 10 ? "warn" : "bad";
      verdict.append(PC.el("span", { class: "dot " + level }),
        { ok: "steady", warn: "disturbed", bad: "unusable" }[level] + ` · north wanders ${Math.round(j.spread)}°`);
    }
    const grade = (off, good, fair) => (off <= good ? "ok" : off <= fair ? "warn" : "bad");
    tile("Heading", `${Math.round(last.heading)}°`, null, "of the crawler, clockwise from magnetic north");
    tile("North wanders", j ? `${Math.round(j.spread)}°` : "–", j && grade(j.spread, 5, 15),
      `max − min over ${JUDGE_S} s; undisturbed a few degrees`);
    tile("Field", `${last.field.toFixed(1)} µT`, grade(Math.abs(last.field - EARTH_UT), 5, 10),
      (j ? `${j.fieldMin.toFixed(0)}–${j.fieldMax.toFixed(0)} µT over ${JUDGE_S} s; ` : "") + `earth ≈ ${EARTH_UT}`);
    tile("Dip", `${Math.round(last.dip)}°`, grade(Math.abs(last.dip - 66), 5, 12),
      "angle of the field below horizontal; earth ≈ 66°");
    tile("Calibration", last.accuracy == null ? "–" : `${last.accuracy} / 3`,
      last.accuracy == null ? null : last.accuracy >= 2 ? "ok" : last.accuracy === 1 ? "warn" : "bad",
      "the chip's own estimate");
    drawRose(last, j);
    drawChart(now, j);
  }

  PC.on("imu", (m) => {
    const mag = m && m.mag;
    if (!mag) return;
    panel.hidden = false;
    const t = performance.now() / 1000;
    samples.push({ t, north: mag.north_deg, field: mag.field_ut, dip: mag.dip_deg, heading: mag.heading_deg,
                   yaw: m.yaw, accuracy: mag.accuracy });
    while (samples.length && t - samples[0].t > KEEP_S) samples.shift();
  });
  setInterval(render, 250);
  matchMedia("(prefers-color-scheme: dark)").addEventListener("change", render);
})();
