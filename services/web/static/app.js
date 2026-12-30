// Shared by all pages: session, API calls, header, emergency stop, live events.
"use strict";

const PC = {
  me: null,
  handlers: {},

  async init(page) {
    const res = await fetch("/api/me");
    if (res.status === 401) { location.href = "/login"; return; }
    PC.me = await res.json();
    PC.header(page);
    PC.connect();
  },

  async api(method, url, body) {
    const opts = { method, headers: {} };
    if (method !== "GET") {
      opts.headers["X-CSRF-Token"] = PC.me.csrf;
      opts.headers["Content-Type"] = "application/json";
      opts.body = JSON.stringify(body || {});
    }
    const res = await fetch(url, opts);
    if (res.status === 401) { location.href = "/login"; throw new Error("login required"); }
    const type = res.headers.get("Content-Type") || "";
    const data = type.includes("json") ? await res.json() : await res.text();
    if (!res.ok) throw new Error((data && data.error) || data || res.statusText);
    return data;
  },

  on(event, fn) { (PC.handlers[event] = PC.handlers[event] || []).push(fn); },

  connect() {
    const source = new EventSource("/events");
    for (const event of ["status", "history", "detections", "pose", "gesture", "log", "gamepad", "bluetooth", "agent", "display", "map", "world",
                         "depth", "room", "recording", "metrics", "imu", "rooms"]) {
      source.addEventListener(event, (e) => {
        const data = JSON.parse(e.data);
        for (const fn of PC.handlers[event] || []) fn(data);
      });
    }
    source.onerror = () => PC.setLink(false);
    source.onopen = () => PC.setLink(true);
  },

  setLink(ok) {
    const el = document.getElementById("link");
    if (el) {
      el.className = "live-dot " + (ok ? "ok" : "bad");
      el.title = ok ? "live connection" : "connection lost";
    }
  },

  // Light/dark like bernd-zuther.de: explicit choice wins over the system.
  toggleTheme() {
    const root = document.documentElement;
    const dark = root.dataset.theme ? root.dataset.theme === "dark"
                                    : matchMedia("(prefers-color-scheme: dark)").matches;
    root.dataset.theme = dark ? "light" : "dark";
    try { localStorage.setItem("picrawler-theme", root.dataset.theme); } catch (err) { /* ignore */ }
    PC.updateThemeButton();
  },

  updateThemeButton() {
    const button = document.getElementById("theme");
    if (!button) return;
    const root = document.documentElement;
    const dark = root.dataset.theme ? root.dataset.theme === "dark"
                                    : matchMedia("(prefers-color-scheme: dark)").matches;
    button.textContent = dark ? "☾" : "☀";
    button.title = dark ? "Switch to light mode" : "Switch to dark mode";
  },

  header(page) {
    const header = document.createElement("header");
    header.innerHTML = `
      <a class="brand" href="/">
        <img class="brand-mark" src="/static/logo-mark.svg" alt="">
        <span class="name">PiCrawler<span class="sub"><span id="link" class="live-dot"></span>picrawler@robot:~</span></span>
      </a>
      <nav>
        <a href="/" data-page="live">Live</a>
        <a href="/log" data-page="log">Log</a>
        <a href="/remote" data-page="remote" class="admin-only">Remote</a>
        <a href="/videos" data-page="videos" class="admin-only" data-needs="vision">Videos</a>
        <a href="/speech" data-page="speech" class="admin-only" data-needs="speech">Speech</a>
        <a href="/system" data-page="system" class="admin-only">System</a>
        <a href="/admin" data-page="admin" class="admin-only">Admin</a>
        <a href="/mqtt" data-page="mqtt" class="admin-only">MQTT</a>
      </nav>
      <span class="battery hidden" id="battery"></span>
      <span class="user"></span>
      <button id="theme" class="theme-toggle">☀</button>
      <button id="logout">Log out</button>
      <button class="stop" id="stop" title="Stop all motion now">STOP</button>`;
    document.body.prepend(header);
    // the role only when it is not already the name ("admin (admin)")
    header.querySelector(".user").textContent = PC.me.user === PC.me.role ? PC.me.user : `${PC.me.user} (${PC.me.role})`;
    for (const a of header.querySelectorAll("nav a")) {
      if (a.dataset.page === page) a.classList.add("active");
      if (a.classList.contains("admin-only") && PC.me.role !== "admin") a.remove();
    }
    header.querySelector("#stop").addEventListener("click", () => PC.stop(false));
    header.querySelector("#theme").addEventListener("click", PC.toggleTheme);
    PC.on("status", (s) => PC.showBattery(s.battery));
    PC.on("status", (s) => PC.showFeatures(s.features || {}));
    PC.updateThemeButton();
    header.querySelector("#logout").addEventListener("click", async () => {
      await PC.api("POST", "/logout");
      location.href = "/login";
    });
    document.addEventListener("keydown", (e) => {
      // Escape anywhere = emergency stop, unless typing in a field or closing
      // a dialog (dialogs have their own STOP button)
      if (e.key === "Escape" && !document.querySelector("dialog[open]") &&
          !["INPUT", "SELECT", "TEXTAREA"].includes(document.activeElement.tagName)) {
        PC.stop(false);
      }
    });
  },

  // Leave out what this robot does not have: data-needs="gamepad" (services/web/state.py, features).
  // Until the first status such parts keep their place but stay invisible, so nothing flashes up.
  showFeatures(f) {
    for (const el of document.querySelectorAll("[data-needs]")) el.classList.toggle("unavailable", f[el.dataset.needs] === false);
    for (const b of document.querySelectorAll("#actions [data-action]")) {
      b.classList.toggle("unavailable", Array.isArray(f.actions) && !f.actions.includes(b.dataset.action));
    }
    document.body.classList.add("features-known");
  },

  // 75 -> "1:15"
  duration(seconds) {
    const s = Math.max(0, Math.round(seconds || 0));
    return `${Math.floor(s / 60)}:${String(s % 60).padStart(2, "0")}`;
  },

  size(bytes) {
    if (bytes == null) return "–";
    return bytes >= 2 ** 30 ? `${(bytes / 2 ** 30).toFixed(1)} GB` : `${Math.max(0, Math.round(bytes / 2 ** 20))} MB`;
  },

  // Battery pill in the header, on every page.
  showBattery(b) {
    const el = document.getElementById("battery");
    if (!el) return;
    if (!b || !b.present) { el.classList.add("hidden"); return; }
    el.classList.remove("hidden");
    el.className = "battery " + (b.level || "ok");
    el.textContent = "";
    const fill = PC.el("span", { class: "battery-fill" });
    fill.style.width = `${Math.max(0, Math.min(100, b.percent))}%`;
    el.append(PC.el("span", { class: "battery-icon" }, fill), `${b.percent}%`);
    const left = PC.batteryLeft(b);
    el.title = `${b.voltage.toFixed(2)} V, ${b.level}` + (left ? `, ${left}` : "");
  },

  // Learned runtime (state/battery minutes_left, services/body/battery.py), or "".
  batteryLeft(b) {
    const m = b && b.minutes_left;
    if (!m) return "";
    const fmt = (v) => (v >= 90 ? `${Math.round(v / 6) / 10} h` : `${v} min`);
    const parts = [m.walking != null ? `≈ ${fmt(m.walking)} walking` : "",
                   m.standing != null ? `${fmt(m.standing)} standing` : ""];
    return parts.filter(Boolean).join(" · ");
  },

  // Detection boxes over the video; canvas sized like the image (normalized boxes).
  BOX_COLORS: ["#FFB020", "#FFC555", "#FF8A3D", "#FF5F57", "#B3B6C2"],
  boxColor(label) {
    let h = 0;
    for (const c of label) h = (h * 31 + c.charCodeAt(0)) >>> 0;
    return PC.BOX_COLORS[h % PC.BOX_COLORS.length];
  },
  // Not every camera is 16:9: the Microduck's sits upright in its head.
  fitVideo(img) {
    if (!img.naturalWidth || !img.naturalHeight) return;
    img.parentElement.style.setProperty("--video-aspect", (img.naturalWidth / img.naturalHeight).toFixed(4));
  },

  drawBoxes(canvas, objects) {
    const ctx = canvas.getContext("2d");
    const w = canvas.clientWidth, h = canvas.clientHeight;
    if (canvas.width !== w || canvas.height !== h) { canvas.width = w; canvas.height = h; }
    ctx.clearRect(0, 0, w, h);
    ctx.lineWidth = 2;
    ctx.font = "13px system-ui, sans-serif";
    const placed = [];          // label rectangles, stacked so they never overlap
    for (const o of objects) {
      const [x0, y0, x1, y1] = o.box;
      const c = PC.boxColor(o.label);
      ctx.strokeStyle = c;
      ctx.strokeRect(x0 * w, y0 * h, (x1 - x0) * w, (y1 - y0) * h);
      const text = `${o.label} ${o.score.toFixed(2)}` + (o.floor_cm != null ? ` · ${Math.round(o.floor_cm)} cm` : "");
      const tw = ctx.measureText(text).width + 8;
      const x = x0 * w;
      let y = Math.max(0, y0 * h - 18);
      while (placed.some((r) => x < r.x + r.w + 4 && r.x < x + tw + 4 && y < r.y + 20 && r.y < y + 20)) y += 20;
      placed.push({ x, y, w: tw });
      ctx.fillStyle = c;
      ctx.fillRect(x, y, tw, 18);
      ctx.fillStyle = "#000";
      ctx.fillText(text, x + 4, y + 13);
    }
  },

  // The driving tunnel, like the lines of a car's rear camera: the room the walking robot needs
  // straight ahead (it turns on the spot, so there is no curve). Everything inside it is in the way.
  // cam: sensor/vision/status "camera"; block: PC.tunnelBlock(). Pixel maths as services/vision/geometry.py.
  TUNNEL_CM: [20, 30, 45, 60, 90, 130],
  tunnelPixel(cam, right, up, ahead, w, h) {
    const tilt = cam.tilt_deg * Math.PI / 180, down = cam.height_cm - up;
    const z = down * Math.sin(tilt) + ahead * Math.cos(tilt);
    const y = down * Math.cos(tilt) - ahead * Math.sin(tilt);
    return [w / 2 * (1 + right / z / Math.tan(cam.hfov_deg * Math.PI / 360)),
            h / 2 * (1 + y / z / Math.tan(cam.vfov_deg * Math.PI / 360))];
  },
  // Nearest thing in the tunnel in cm, or null: from the echo (straight ahead, a narrow cone) and
  // from the columns of the depth grid. Things beside the tunnel do not count.
  tunnelBlock(cam, echoCm, depth) {
    const half = cam.body_width_cm / 2, far = PC.TUNNEL_CM[PC.TUNNEL_CM.length - 1], found = [];
    if (echoCm != null && echoCm > 0) found.push(echoCm);
    const cols = (depth && depth.status === "ok" && depth.columns) || [];
    for (const c of cols) {
      if (c.cm == null) continue;
      const reach = c.cm * Math.tan(cam.hfov_deg / cols.length / 4 * Math.PI / 180);      // half of the column's own width
      if (Math.abs(c.cm * Math.tan(c.bearing_deg * Math.PI / 180)) - reach < half) found.push(c.cm);
    }
    const near = Math.min(...found, Infinity);
    return near <= far ? near : null;
  },
  drawTunnel(canvas, cam, block) {
    if (!cam || !cam.body_width_cm) return;
    const ctx = canvas.getContext("2d"), css = getComputedStyle(document.documentElement);
    const w = canvas.width, h = canvas.height, half = cam.body_width_cm / 2, top = cam.body_height_cm;
    const color = (cm) => css.getPropertyValue(cm <= 30 ? "--bad" : cm <= 60 ? "--warn" : "--ok").trim();
    const far = PC.TUNNEL_CM[PC.TUNNEL_CM.length - 1], end = block == null ? far : Math.max(block, 12);
    const at = (x, up, cm) => PC.tunnelPixel(cam, x, up, cm, w, h);
    const line = (points, stroke, width) => {
      const path = new Path2D();
      points.forEach((p, i) => (i ? path.lineTo(...p) : path.moveTo(...p)));
      ctx.strokeStyle = "rgba(20, 22, 29, 0.6)";          // dark edge: readable on a bright floor too
      ctx.lineWidth = width + 2;
      ctx.stroke(path);
      ctx.strokeStyle = stroke;
      ctx.lineWidth = width;
      ctx.stroke(path);
    };
    const frame = (cm) => [at(-half, 0, cm), at(-half, top, cm), at(half, top, cm), at(half, 0, cm), at(-half, 0, cm)];
    ctx.save();
    ctx.lineJoin = "round";
    const stops = [12, ...PC.TUNNEL_CM.filter((cm) => cm > 12 && cm < end), end];
    for (let i = stops.length - 1; i > 0; i--) {           // far to near
      const a = stops[i - 1], b = stops[i];
      for (const x of [-half, half]) {
        line([at(x, 0, a), at(x, 0, b)], color(b), 3);
        ctx.globalAlpha = 0.5;
        line([at(x, top, a), at(x, top, b)], color(b), 1);
        ctx.globalAlpha = 1;
      }
    }
    ctx.font = "bold 12px system-ui, sans-serif";
    ctx.textBaseline = "middle";
    let labelY = Infinity;
    for (const cm of stops.slice(1)) {
      const blocked = cm === end && block != null;
      if (blocked) {
        const p = frame(cm);
        ctx.fillStyle = color(0);
        ctx.globalAlpha = 0.25;
        ctx.fill(new Path2D(`M${p.map((q) => q.join(" ")).join("L")}Z`));
        ctx.globalAlpha = 1;
      }
      line(frame(cm), blocked ? color(0) : color(cm), blocked ? 3 : 1.5);
      const [x, y] = at(half, 0, cm);
      if (!blocked && labelY - y < 14) continue;            // far frames lie close together
      labelY = y;
      const text = blocked ? `in the way: ${Math.round(cm)} cm` : `${cm}`;
      const tw = ctx.measureText(text).width + 8, lx = Math.min(w - tw, x + 5), ly = Math.min(h - 9, y);
      ctx.fillStyle = blocked ? color(0) : "rgba(20, 22, 29, 0.75)";
      ctx.fillRect(lx, ly - 8, tw, 16);
      ctx.fillStyle = blocked ? "#14161D" : color(cm);
      ctx.fillText(text, lx + 4, ly + 0.5);
    }
    ctx.restore();
  },
  // Remote page: checkbox, latest camera values, echo and depth grid. Returns draw(), to call after drawBoxes.
  bindTunnel(canvas, box, label) {
    let cam = null, echo = null, depth = null, depthAt = 0;
    try { box.checked = localStorage.getItem("tunnel") !== "off"; } catch (e) { /* no storage: stays on */ }
    box.addEventListener("change", () => { try { localStorage.setItem("tunnel", box.checked ? "on" : "off"); } catch (e) { /* ignore */ } });
    PC.on("depth", (d) => { depth = d; depthAt = performance.now(); });
    PC.on("status", (s) => {
      cam = s.vision && s.vision.status === "online" ? s.vision.camera : null;
      echo = s.distance_cm;
      label.classList.toggle("hidden", !cam);
    });
    return () => {
      if (cam && box.checked) PC.drawTunnel(canvas, cam, PC.tunnelBlock(cam, echo, performance.now() - depthAt < 2000 ? depth : null));
    };
  },

  // The body the pose network sees (services/vision/pose.py), over the boxes: the person's own
  // right arm amber with an R at the hand, the left one off-white with an L. `gesture` is the
  // caption of the last gesture ("" for none). Call after drawBoxes, which clears the canvas.
  POSE_MIN_SCORE: 0.3,         // as in services/arbiter/gestures.py
  POSE_LINES: [["#B3B6C2", [[5, 6], [5, 11], [6, 12], [11, 12], [11, 13], [13, 15], [12, 14], [14, 16]]],
               ["#F4F1EA", [[5, 7], [7, 9]], 9, "L"], ["#FFB020", [[6, 8], [8, 10]], 10, "R"]],
  drawPose(canvas, keypoints, gesture) {
    const ctx = canvas.getContext("2d");
    const w = canvas.width, h = canvas.height;
    const seen = (i) => keypoints[i] && keypoints[i][2] >= PC.POSE_MIN_SCORE;
    const at = (i) => [keypoints[i][0] * w, keypoints[i][1] * h];
    ctx.save();
    ctx.lineCap = "round";
    for (const [color, lines, hand, letter] of keypoints && keypoints.length === 17 ? PC.POSE_LINES : []) {
      const path = new Path2D();
      for (const [a, b] of lines) {
        if (seen(a) && seen(b)) { path.moveTo(...at(a)); path.lineTo(...at(b)); }
      }
      ctx.strokeStyle = "#14161D";            // dark edge: readable on a bright wall too
      ctx.lineWidth = hand ? 7 : 5;
      ctx.stroke(path);
      ctx.strokeStyle = color;
      ctx.lineWidth = hand ? 4 : 2;
      ctx.stroke(path);
      if (!hand || !seen(hand)) continue;
      const [x, y] = at(hand);
      ctx.beginPath();
      ctx.arc(x, y, 9, 0, 2 * Math.PI);
      ctx.fillStyle = color;
      ctx.fill();
      ctx.fillStyle = "#101018";
      ctx.font = "bold 12px system-ui, sans-serif";
      ctx.textAlign = "center";
      ctx.textBaseline = "middle";
      ctx.fillText(letter, x, y + 0.5);
    }
    if (gesture) {
      ctx.font = "bold 18px system-ui, sans-serif";
      ctx.textAlign = "center";
      ctx.textBaseline = "middle";
      const tw = ctx.measureText(gesture).width + 24;
      const y = Math.round(h * 0.78);        // not at the top: the raised hand is there
      ctx.fillStyle = "#FFB020";
      ctx.fillRect((w - tw) / 2, y - 16, tw, 32);
      ctx.fillStyle = "#101018";
      ctx.fillText(gesture, w / 2, y + 1);
    }
    ctx.restore();
  },
  gestureText(g) {
    return g.action ? `${g.gesture} → ${g.action}` : `${g.gesture} (${g.reason || "no action"})`;
  },

  // A depth panel that follows sensor/vision/depth or a ToF sensor (sensor/ultrasonic/grid): shown while grids arrive, hidden 5 s after they stop.
  bindDepth(panel, canvas, status) {
    let last = null, at = 0;
    const redraw = () => PC.drawDepth(canvas, last && last.status === "ok" ? last : null);
    PC.on("depth", (d) => {
      last = d;
      at = performance.now();
      panel.hidden = false;
      redraw();
      const tof = d.sensor === "tof";
      const title = panel.querySelector("h2"), info = panel.querySelector("p");
      title.textContent = tof ? "Distance sensor (ToF)" : "Depth (camera)";
      if (tof) canvas.setAttribute("aria-label", "Distance grid of the ToF sensor");
      if (tof && info) info.textContent = "Measured distances in cm, as the sensor in the head sees them: brighter = nearer, empty = nothing in range.";
      if (status) status.textContent = tof ? `${d.cols} × ${d.rows} zones` : d.status === "ok"
        ? `${d.ms} ms · fit ${Math.round(d.fit_rms * 100)} %` + (d.echo_anchor ? " · echo" : "") +
          (d.drop_cm != null ? ` · edge ${Math.round(d.drop_cm)} cm` : "")
        : "no floor in view";
    });
    setInterval(() => { if (last && performance.now() - at > 5000) panel.hidden = true; }, 1000);
    matchMedia("(prefers-color-scheme: dark)").addEventListener("change", () => { if (last) redraw(); });
  },

  // Camera depth grid (sensor/vision/depth) like a ToF sensor's image: rows x cols cells over the
  // camera's field of view, brighter amber = nearer, red outline = obstacle, cm in each cell.
  drawDepth(canvas, d) {
    const ctx = canvas.getContext("2d");
    const css = getComputedStyle(document.documentElement);
    const w = canvas.width, h = canvas.height;
    ctx.fillStyle = css.getPropertyValue("--bg-deep-2");
    ctx.fillRect(0, 0, w, h);
    if (!d || !d.cm) return;
    const rows = d.rows || d.cm.length, cols = d.cols || (d.cm[0] || []).length;
    const cw = w / cols, ch = h / rows, max = d.max_cm || 150;
    ctx.font = "12px " + css.getPropertyValue("--font-mono");
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    for (let r = 0; r < rows; r++) {
      for (let c = 0; c < cols; c++) {
        const cm = d.cm[r][c];
        const x = c * cw, y = r * ch;
        if (cm != null) {
          const near = Math.max(0, Math.min(1, 1 - cm / max));
          ctx.fillStyle = `rgba(255, 176, 32, ${0.08 + 0.85 * near})`;      // --accent-1 #FFB020
          ctx.fillRect(x + 1, y + 1, cw - 2, ch - 2);
          ctx.fillStyle = near > 0.55 ? "#14161D" : "#C9CCD6";
          ctx.fillText(String(Math.round(cm)), x + cw / 2, y + ch / 2);
        }
        if (d.obstacle && d.obstacle[r][c]) {
          ctx.strokeStyle = css.getPropertyValue("--bad");
          ctx.lineWidth = 2;
          ctx.strokeRect(x + 2, y + 2, cw - 4, ch - 4);
        }
        if (d.drop && d.drop[r] && d.drop[r][c] != null) {           // the floor ends here: hatched
          ctx.save();
          ctx.beginPath();
          ctx.rect(x + 2, y + 2, cw - 4, ch - 4);
          ctx.clip();
          ctx.strokeStyle = css.getPropertyValue("--bad");
          ctx.lineWidth = 1.5;
          for (let k = -ch; k < cw; k += 8) {
            ctx.beginPath();
            ctx.moveTo(x + k, y + ch);
            ctx.lineTo(x + k + ch, y);
            ctx.stroke();
          }
          ctx.restore();
        }
      }
    }
  },

  // Map of the surroundings (map/local): grid, range rings, rays, objects; heading 0 is up.
  // canvas.pixelScale: canvas pixels per CSS pixel (map.js), so text keeps its size on sharp screens.
  // view: see zoomMap; without one the whole map is shown.
  // Zoom of a map view { zoom, x, y } (x, y: shift of its middle, in parts of the canvas) by a
  // factor, the point (px, py), also from the middle, stays where it is. Never empty at the edges.
  MAP_ZOOM_MAX: 8,
  zoomMap(view, factor, px, py) {
    const zoom = Math.max(1, Math.min(PC.MAP_ZOOM_MAX, view.zoom * factor)), f = zoom / view.zoom;
    view.zoom = zoom;
    PC.panMap(view, px - (px - view.x) * f, py - (py - view.y) * f);
  },
  panMap(view, x, y) {
    const most = (view.zoom - 1) / 2, keep = (v) => Math.max(-most, Math.min(most, v)) || 0;
    view.x = keep(x);
    view.y = keep(y);
  },

  drawMap(canvas, m, view) {
    const ctx = canvas.getContext("2d");
    const k = canvas.pixelScale || 1;
    const size = canvas.width / k;
    ctx.setTransform(k, 0, 0, k, 0, 0);
    const css = getComputedStyle(document.documentElement);
    ctx.clearRect(0, 0, size, size);
    ctx.fillStyle = css.getPropertyValue("--bg-deep-2");
    ctx.fillRect(0, 0, size, size);
    const radius = (m && m.radius_cm) || 150;
    const { zoom, x: panX, y: panY } = view || { zoom: 1, x: 0, y: 0 };
    const scale = size * zoom / (2 * radius);       // px per cm
    const cx = size * (0.5 + panX), cy = size * (0.5 + panY);        // where the middle of the map lies
    if (m && m.grid && m.grid.length) {
      const n = m.grid.length;
      const cell = size * zoom / n;
      const left = cx - size * zoom / 2, top = cy - size * zoom / 2;
      const px = (v) => Math.round(v * k) / k;         // whole pixels: no seams between the cells
      m.grid.forEach((row, r) => {
        for (let c = 0; c < row.length; c++) {
          if (row[c] === ".") ctx.fillStyle = "rgba(179, 182, 194, 0.22)";
          else if (row[c] === "#") ctx.fillStyle = css.getPropertyValue("--warn");
          else continue;
          const x = px(left + c * cell), y = px(top + r * cell);
          ctx.fillRect(x, y, px(left + (c + 1) * cell) - x, px(top + (r + 1) * cell) - y);
        }
      });
    }
    // range rings
    ctx.strokeStyle = "rgba(244, 241, 234, 0.12)";
    ctx.fillStyle = "rgba(244, 241, 234, 0.45)";
    ctx.font = "11px " + css.getPropertyValue("--font-mono");
    for (let cm = 50; cm <= radius; cm += 50) {
      ctx.beginPath();
      ctx.arc(cx, cy, cm * scale, 0, 2 * Math.PI);
      ctx.stroke();
      ctx.fillText(cm + " cm", cx + 4, cy - cm * scale + 12);
    }
    // live map (demo replay): rays coloured by sensor, a dot where they hit
    for (const r of (m && m.rays) || []) {
      const a = r.heading_deg * Math.PI / 180;
      const d = Math.min(r.cm, radius) * scale;
      const x = cx - Math.sin(a) * d, y = cy - Math.cos(a) * d;
      const color = r.source === "ultrasonic" ? "255, 176, 32" : "244, 241, 234";
      ctx.strokeStyle = `rgba(${color}, ${r.hit ? 0.6 : 0.2})`;
      ctx.beginPath();
      ctx.moveTo(cx, cy);
      ctx.lineTo(x, y);
      ctx.stroke();
      if (r.hit) {
        ctx.fillStyle = `rgb(${color})`;
        ctx.beginPath();
        ctx.arc(x, y, 2.5, 0, 2 * Math.PI);
        ctx.fill();
      }
    }
    // measurement rays: heading 0 is up, positive turns left (counter-clockwise)
    for (const s of (m && !m.rays && m.samples) || []) {
      const a = s.heading_deg * Math.PI / 180;
      const d = Math.min(s.cm == null ? radius : s.cm, radius) * scale;
      ctx.strokeStyle = s.cm == null ? "rgba(244, 241, 234, 0.15)" : "rgba(255, 197, 85, 0.55)";
      ctx.beginPath();
      ctx.moveTo(cx, cy);
      ctx.lineTo(cx - Math.sin(a) * d, cy - Math.cos(a) * d);
      ctx.stroke();
    }
    // objects the camera recognized; without a distance they sit at the edge
    ctx.font = "12px " + css.getPropertyValue("--font-head");
    for (const o of (m && m.objects) || []) {
      const a = o.heading_deg * Math.PI / 180;
      const d = Math.min(o.cm == null ? radius * 0.92 : o.cm, radius * 0.92) * scale;
      const x = cx - Math.sin(a) * d, y = cy - Math.cos(a) * d;
      ctx.fillStyle = o.cm == null ? "rgba(244, 241, 234, 0.55)" : "#F4F1EA";
      ctx.beginPath();
      ctx.arc(x, y, 5, 0, 2 * Math.PI);
      ctx.fill();
      ctx.strokeStyle = "rgba(13, 15, 20, 0.9)";
      ctx.lineWidth = 3;
      const label = o.cm == null ? o.label : `${o.label} ${Math.round(o.cm)} cm`;
      ctx.strokeText(label, x + 8, y + 4);
      ctx.fillText(label, x + 8, y + 4);
      ctx.lineWidth = 1;
    }
    // live map (map/world): where the crawler walked, relative to it (x right, y ahead)
    const trail = (m && m.trail) || [];
    if (trail.length > 1) {
      ctx.strokeStyle = "rgba(255, 197, 85, 0.5)";
      ctx.setLineDash([4, 4]);
      ctx.beginPath();
      trail.forEach(([dx, dy], i) => {
        const x = cx + dx * scale, y = cy - dy * scale;
        if (i) ctx.lineTo(x, y); else ctx.moveTo(x, y);
      });
      ctx.lineTo(cx, cy);
      ctx.stroke();
      ctx.setLineDash([]);
    }
    // the crawler: facing where it faced when the scan started, or its heading on the live map
    ctx.save();
    ctx.translate(cx, cy);
    ctx.rotate(-((m && m.heading_deg) || 0) * Math.PI / 180);
    ctx.fillStyle = css.getPropertyValue("--accent-1");
    ctx.beginPath();
    ctx.moveTo(0, -11);
    ctx.lineTo(-8, 8);
    ctx.lineTo(8, 8);
    ctx.closePath();
    ctx.fill();
    ctx.restore();
  },

  // OLED mirror: 1-bit frame (8 px per byte, MSB = leftmost, 1 = lit).
  drawOled(canvas, frame) {
    const ctx = canvas.getContext("2d");
    const bytes = Uint8Array.from(atob(frame.data), (c) => c.charCodeAt(0));
    const image = ctx.createImageData(frame.w, frame.h);
    const rowBytes = Math.ceil(frame.w / 8);
    for (let y = 0; y < frame.h; y++) {
      for (let x = 0; x < frame.w; x++) {
        const lit = bytes[y * rowBytes + (x >> 3)] & (0x80 >> (x & 7));
        const i = (y * frame.w + x) * 4;
        image.data[i] = lit ? 232 : 6;
        image.data[i + 1] = lit ? 246 : 8;
        image.data[i + 2] = lit ? 255 : 18;
        image.data[i + 3] = 255;
      }
    }
    canvas.width = frame.w;
    canvas.height = frame.h;
    ctx.putImageData(image, 0, 0);
  },

  async stop(sit) {
    try {
      await PC.api("POST", "/api/stop", { sit });
      PC.toast(sit ? "Stop sent, sitting down" : "Stop sent");
    } catch (err) {
      PC.toast("Stop failed: " + err.message, true);
    }
  },

  toast(message, error) {
    const el = document.createElement("div");
    el.className = "toast" + (error ? " error" : "");
    el.textContent = message;
    (document.querySelector("dialog[open]") || document.body).append(el);    // an open dialog covers the page
    setTimeout(() => el.remove(), error ? 6000 : 2500);
  },

  time(ts) {
    if (ts == null) return "";
    return new Date(ts * 1000).toLocaleTimeString([], { hour: "2-digit", minute: "2-digit", second: "2-digit" });
  },

  dateTime(ts) {
    if (ts == null) return "";
    return new Date(ts * 1000).toLocaleString();
  },

  // "person 14:02:10–14:02:31 · 2× · 0.91" / "stop 14:03:00 · obstacle"
  describe(row) {
    if (row.kind === "sighting") {
      const span = row.end ? `${PC.time(row.start)} – ${PC.time(row.end)}` : `${PC.time(row.start)} – now`;
      const count = row.max_count > 1 ? ` · ${row.max_count}×` : "";
      return { title: row.label, text: `${span}${count} · ${Number(row.max_score).toFixed(2)}` };
    }
    return { title: row.label, text: `${PC.time(row.start)} · ${row.detail || ""}` };
  },

  el(tag, attrs, ...children) {
    const node = document.createElement(tag);
    for (const [k, v] of Object.entries(attrs || {})) {
      if (k === "class") node.className = v;
      else if (k.startsWith("on")) node.addEventListener(k.slice(2), v);
      else node.setAttribute(k, v);
    }
    for (const child of children) {
      if (child != null) node.append(child instanceof Node ? child : String(child));
    }
    return node;
  },
};
