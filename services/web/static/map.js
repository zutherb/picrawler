"use strict";

// The one map of the web UI, the same on every page: <section id="map-panel"> is filled here.
// It shows the live map (map/world, while the mapper maps), the look-around scan (map/local) or the
// explored room (map/room), each in 2D or 3D, and can be enlarged. Needs app.js and room3d.js.

const MapPanel = (() => {
  const SCAN_RESULT_MS = 30000;        // a finished scan stays in front of the live map this long
  const MODE_KEY = "picrawler-map-3d";
  const NAMES = { live: "live", scan: "scan", room: "room" };
  const maps = { live: null, scan: null, room: null };
  const HOME = { yaw: 0.5, pitch: 0.9, zoom: 1, x: 0, y: 0 };
  const view = { ...HOME };
  let rooms = null, scanShownUntil = 0, scanRequested = false, chosen = "auto", in3d = false;
  try { in3d = localStorage.getItem(MODE_KEY) === "1"; } catch (err) { /* ignore */ }

  const el = PC.el;
  const source = el("select", { "aria-label": "Which map", title: "Which map to show" });
  const tag = el("span", { class: "tag" }, "no map yet");
  const canvas = el("canvas", { class: "local-map", width: 480, height: 480 });
  const info = el("span", { class: "muted small" });
  const scanButton = el("button", { title: "The crawler turns once on the spot and measures around itself" }, "Scan");
  const objButton = el("button", { title: "Download the 3D model as a Wavefront OBJ file" }, ".obj");
  const modes = ["2D", "3D"].map((name) => el("button", { title: name === "3D" ? "3D model, drag to turn" : "Map from above" }, name));
  const zoomOut = el("button", { title: "Zoom out", "aria-label": "Zoom out" }, "−");
  const zoomIn = el("button", { title: "Zoom in (wheel or two fingers)", "aria-label": "Zoom in" }, "+");
  const resetButton = el("button", { title: "Show the whole map again" }, "Reset view");
  const zoomTools = el("span", { class: "segmented", role: "group", "aria-label": "Zoom", hidden: "" }, zoomOut, zoomIn, resetButton);
  const bigButton = el("button", { class: "push-right" });
  const stopButton = el("button", { class: "stop", hidden: "" }, "STOP");
  const swatch = (kind, text) => el("span", {}, el("i", { class: "swatch " + kind }), text);
  const legend2d = el("span", {}, "rings every 50 cm");
  const content = el("div", { class: "map-content" },
    el("div", { class: "row" }, el("h2", {}, "Map"), tag, bigButton, stopButton),
    el("div", { class: "row map-tools" }, el("span", { class: "segmented", role: "group", "aria-label": "View" }, ...modes),
       source, zoomTools, objButton, scanButton),
    canvas, info,
    el("div", { class: "map-legend muted small" }, swatch("free", "free"), swatch("occupied", "obstacle"),
       swatch("unknown", "unknown"), swatch("object", "object"), legend2d));
  const dialog = el("dialog", { class: "log-dialog map-dialog", "aria-label": "Map" });
  const home = document.getElementById("map-panel");
  home.append(content);
  document.body.append(dialog);
  scanButton.hidden = true;

  const usable = (m) => Boolean(m && m.grid && m.grid.length);
  const available = () => ({
    live: usable(maps.live) && maps.live.status === "mapping", scan: Boolean(maps.scan), room: usable(maps.room),
  });

  // A running scan and, for a moment, its result come first, then the live map, then the newer of the others.
  function current() {
    const has = available();
    if (chosen !== "auto" && has[chosen]) return chosen;
    if (has.scan && (maps.scan.status === "scanning" || performance.now() < scanShownUntil)) return "scan";
    if (has.live) return "live";
    if (has.scan && has.room) return (maps.scan.ts || 0) >= (maps.room.ts || 0) ? "scan" : "room";
    return has.room ? "room" : has.scan ? "scan" : null;
  }

  // --- what the map says in words ---

  const labels = (m) => [...new Set((m.objects || []).map((o) => o.label))];
  const describe = {
    live(m) {
      const minutes = m.since ? Math.round((m.ts - m.since) / 60) : 0;
      const c = m.corrections || {};
      const fixes = (c.ultrasonic || 0) + (c.flow || 0) + (c.scan || 0) + (c.loop || 0);
      const held = (c.stuck || 0) + (c.bump || 0);
      return [["live", m.exploring ? "exploring" : null, m.room].filter(Boolean).join(" · "),
              `${Math.round((m.distance_cm || 0) / 10) / 10} m walked in ${minutes} min · step ${m.step_cm} cm (learned) · ${fixes} position fixes (wall ${c.ultrasonic || 0}, floor ${c.flow || 0}, ` +
              `scan ${c.scan || 0}, known place ${c.loop || 0})` + (held ? ` · ${held}× held back or bumped` : "") +
              ` · IMU drift ${m.yaw_bias_deg_s}°/s. Up is where it faced when the map started; the dashed line is its path.`];
    },
    scan(m) {
      const [done, total] = m.progress || [0, 0];
      if (m.status === "scanning") return [`scanning ${done}/${total}`, m.message || "Turning and measuring…"];
      if (m.message || m.status !== "done") return [`scan ${m.status}`, m.message || ""];
      const parts = [PC.time(m.ts)];
      if (m.nearest) parts.push(`nearest ${Math.round(m.nearest[1])} cm at ${Math.round(m.nearest[0])}°`);
      if (m.clearest_deg != null) parts.push(`most room at ${Math.round(m.clearest_deg)}°`);
      if (labels(m).length) parts.push(`seen: ${labels(m).join(", ")}`);
      if (!(m.floor && m.floor.length)) parts.push("ultrasonic only (no camera floor data)");
      if (m.heading_source === "imu") parts.push(`headings from the IMU (${m.turn_deg_measured}° per step)`);
      else if (m.heading_source === "mixed") parts.push("headings partly from the IMU, partly guessed");
      return ["last scan", parts.join(" · ") + ". Only valid where it was scanned."];
    },
    room(m) {
      const names = ((rooms && rooms.rooms) || []).map((r) => (r.name === rooms.current ? `${r.name} (here)` : r.name));
      return [["room", m.name !== "home" ? m.name : null].filter(Boolean).join(" · "),
              `${m.free_m2} m² free` + (m.ts ? `, explored ${PC.dateTime(m.ts)}. ` : ". ") + (names.length ? `Rooms: ${names.join(", ")}. ` : "") + (labels(m).length ? `Seen: ${labels(m).join(", ")}. ` : "") +
              "The centre is where exploring started, up is where the crawler faced when the map started."];
    },
  };

  // --- drawing ---

  function showSources() {
    const has = available();
    const names = Object.keys(NAMES).filter((n) => has[n]);
    if (!has[chosen]) chosen = "auto";
    const values = ["auto", ...names];
    if (values.join() !== [...source.options].map((o) => o.value).join()) {
      source.replaceChildren(...values.map((n) => el("option", { value: n }, NAMES[n] || "auto")));
    }
    source.value = chosen;
    source.hidden = names.length < 2;
  }

  function draw() {
    const name = current(), m = maps[name];
    canvas.setAttribute("aria-label", in3d ? "3D model of the surroundings" : "Map around the crawler");
    if (in3d && usable(m)) Room3D.draw(canvas, Room3D.model(m), view);
    else PC.drawMap(canvas, m, view);
    zoomOut.disabled = view.zoom <= 1;
    zoomIn.disabled = view.zoom >= PC.MAP_ZOOM_MAX;
    resetButton.disabled = Object.keys(HOME).every((k) => view[k] === HOME[k]);
  }

  function update() {
    showSources();
    const name = current(), m = maps[name];
    const [status, text] = m ? describe[name](m) : ["no map yet",
      "Start a scan: the crawler turns once on the spot, the ultrasonic sensor and the camera measure around it."];
    tag.textContent = status;
    tag.classList.toggle("warn", name === "scan" && ["aborted", "refused"].includes(m.status));
    info.textContent = text;
    modes.forEach((b, i) => b.setAttribute("aria-pressed", String(in3d === (i === 1))));
    canvas.classList.toggle("turnable", in3d || dialog.open);
    legend2d.hidden = in3d;
    objButton.disabled = !usable(m);
    scanButton.disabled = Boolean(maps.scan) && maps.scan.status === "scanning";
    draw();
  }

  // as many pixels as the screen shows, so the enlarged map is sharp
  new ResizeObserver(() => {
    const css = canvas.clientWidth;
    if (!css) return;
    const pixels = Math.round(css * (window.devicePixelRatio || 1));
    if (canvas.width === pixels) return;
    canvas.width = canvas.height = pixels;
    canvas.pixelScale = pixels / css;
    draw();
  }).observe(canvas);

  // --- controls ---

  modes.forEach((button, i) => button.addEventListener("click", () => {
    in3d = i === 1;
    try { localStorage.setItem(MODE_KEY, in3d ? "1" : "0"); } catch (err) { /* ignore */ }
    update();
  }));

  // Dragging turns the 3D model and moves the 2D map once it is zoomed in; Shift moves the model too.
  // Two fingers zoom and move. Zooming only in the enlarged map: on the page the wheel scrolls.
  const fingers = new Map();
  const spot = (e) => {                 // from the middle, in parts of the canvas
    const r = canvas.getBoundingClientRect();
    return { x: (e.clientX - r.left) / r.width - 0.5, y: (e.clientY - r.top) / r.height - 0.5 };
  };
  const middle = (a, b) => ({ x: (a.x + b.x) / 2, y: (a.y + b.y) / 2, d: Math.max(0.01, Math.hypot(a.x - b.x, a.y - b.y)) });
  canvas.addEventListener("pointerdown", (e) => {
    fingers.set(e.pointerId, spot(e));
    canvas.setPointerCapture(e.pointerId);
  });
  canvas.addEventListener("pointermove", (e) => {
    const was = fingers.get(e.pointerId);
    if (!was) return;
    const now = spot(e), other = [...fingers].find(([id]) => id !== e.pointerId);
    fingers.set(e.pointerId, now);
    if (other && dialog.open) {
      const a = middle(was, other[1]), b = middle(now, other[1]);
      PC.panMap(view, view.x + b.x - a.x, view.y + b.y - a.y);
      PC.zoomMap(view, b.d / a.d, b.x, b.y);
    } else if (!other && in3d && !e.shiftKey) {
      view.yaw += (now.x - was.x) * canvas.clientWidth * 0.01;
      view.pitch = Math.max(0.25, Math.min(1.5, view.pitch + (now.y - was.y) * canvas.clientHeight * 0.01));
    } else if (!other) {
      PC.panMap(view, view.x + now.x - was.x, view.y + now.y - was.y);
    }
    draw();
  });
  for (const type of ["pointerup", "pointercancel"]) canvas.addEventListener(type, (e) => fingers.delete(e.pointerId));
  canvas.addEventListener("wheel", (e) => {
    if (!dialog.open) return;
    e.preventDefault();
    const at = spot(e);
    PC.zoomMap(view, Math.exp(-e.deltaY * (e.deltaMode ? 0.05 : 0.002)), at.x, at.y);
    draw();
  }, { passive: false });
  zoomIn.addEventListener("click", () => { PC.zoomMap(view, 1.5, 0, 0); draw(); });
  zoomOut.addEventListener("click", () => { PC.zoomMap(view, 1 / 1.5, 0, 0); draw(); });
  resetButton.addEventListener("click", () => { Object.assign(view, HOME); draw(); });

  source.addEventListener("change", () => {
    chosen = source.value;
    source.blur();                     // the arrow keys drive again (remote page)
    update();
  });

  function showSize(big) {
    stopButton.hidden = !big;
    zoomTools.hidden = !big;
    bigButton.textContent = big ? "Close" : "Enlarge";
    bigButton.title = big ? "Back to the page" : "Enlarge the map";
    bigButton.setAttribute("aria-label", bigButton.title);
  }
  bigButton.addEventListener("click", () => {
    if (dialog.open) { dialog.close(); return; }
    home.style.minHeight = `${home.offsetHeight}px`;       // the page behind does not jump
    dialog.append(content);
    showSize(true);
    dialog.showModal();
    update();
  });
  dialog.addEventListener("close", () => {
    home.append(content);
    home.style.minHeight = "";
    showSize(false);
    fingers.clear();
    Object.assign(view, { zoom: 1, x: 0, y: 0 });          // the small map shows everything again
    update();
  });
  dialog.addEventListener("click", (e) => { if (e.target === dialog) dialog.close(); });   // click on the backdrop
  stopButton.addEventListener("click", () => PC.stop(false));

  objButton.addEventListener("click", () => {
    const name = current();
    if (!usable(maps[name])) return;
    const a = document.createElement("a");
    a.href = URL.createObjectURL(new Blob([Room3D.obj(Room3D.model(maps[name]))], { type: "model/obj" }));
    a.download = `picrawler-${name}.obj`;
    a.click();
    setTimeout(() => URL.revokeObjectURL(a.href), 1000);
  });

  scanButton.addEventListener("click", async () => {
    scanButton.disabled = true;        // until the arbiter answers with map/local
    scanRequested = true;
    chosen = "auto";
    try {
      await PC.api("POST", "/api/map/scan", {});
      setTimeout(update, 3000);        // no answer (arbiter offline): allow another try
    } catch (err) {
      scanRequested = false;
      PC.toast("Scan: " + err.message, true);
      update();
    }
  });

  // --- live data ---

  PC.on("status", () => { scanButton.hidden = PC.me.role !== "admin"; });
  PC.on("world", (m) => { maps.live = m; update(); });
  PC.on("room", (m) => { maps.room = m; update(); });
  PC.on("rooms", (r) => { rooms = r; update(); });
  PC.on("map", (m) => {
    const ended = m.status !== "scanning" && (scanRequested || (Boolean(maps.scan) && maps.scan.status === "scanning"));
    if (ended) {
      scanShownUntil = performance.now() + SCAN_RESULT_MS;
      setTimeout(update, SCAN_RESULT_MS + 50);
      if (scanRequested && m.status !== "done") PC.toast(`Scan ${m.status}` + (m.message ? `: ${m.message}` : ""), true);
      scanRequested = false;
    }
    maps.scan = m;
    update();
  });
  matchMedia("(prefers-color-scheme: dark)").addEventListener("change", draw);

  showSize(false);
  update();
  return { update };
})();
