"use strict";

// The page only reports where the stick is; the arbiter turns that into
// steps. While a control is held we send every SEND_MS; on release one
// centered message. If we stop sending, the arbiter centers by itself.
const SEND_MS = 150;
const DEADZONE = 0.2;
const PAD_ACTIONS = { 0: "stand", 1: "sit", 3: "wave", 2: "dance" };   // standard gamepad mapping

const thumb = document.getElementById("thumb");
const joystick = document.getElementById("joystick");
const speedInput = document.getElementById("speed");
const keys = new Set();
let pointer = null;              // {x, y} while dragging
let sentCentered = true;
let padButtons = [];

// --- inputs ---

function keyStick() {
  let x = 0, y = 0;
  if (keys.has("ArrowUp") || keys.has("w")) y -= 1;
  if (keys.has("ArrowDown") || keys.has("s")) y += 1;
  if (keys.has("ArrowLeft") || keys.has("a")) x -= 1;
  if (keys.has("ArrowRight") || keys.has("d")) x += 1;
  return { x, y };
}

function padStick() {
  const pads = navigator.getGamepads ? [...navigator.getGamepads()].filter(Boolean) : [];
  if (!pads.length) return null;
  const pad = pads[0];
  const dz = (v) => (Math.abs(v) < DEADZONE ? 0 : v);
  // one-shot actions on button press
  pad.buttons.forEach((b, i) => {
    if (b.pressed && !padButtons[i] && PAD_ACTIONS[i]) sendAction(PAD_ACTIONS[i]);
    padButtons[i] = b.pressed;
  });
  return { x: dz(pad.axes[0] || 0), y: dz(pad.axes[1] || 0), name: pad.id };
}

function currentStick() {
  if (pointer) return { ...pointer, source: "touch" };
  const k = keyStick();
  if (k.x || k.y) return { ...k, source: "keyboard" };
  const p = padStick();
  if (p && (p.x || p.y)) return { x: p.x, y: p.y, source: "gamepad" };
  return { x: 0, y: 0, source: p ? `gamepad: ${p.name}` : null };
}

// --- joystick widget ---

function pointerToStick(e) {
  const r = joystick.getBoundingClientRect();
  const radius = r.width / 2;
  let x = (e.clientX - r.left - radius) / radius;
  let y = (e.clientY - r.top - radius) / radius;
  const len = Math.hypot(x, y);
  if (len > 1) { x /= len; y /= len; }
  return { x, y };
}

joystick.addEventListener("pointerdown", (e) => {
  joystick.setPointerCapture(e.pointerId);
  pointer = pointerToStick(e);
});
joystick.addEventListener("pointermove", (e) => { if (pointer) pointer = pointerToStick(e); });
for (const type of ["pointerup", "pointercancel", "lostpointercapture"]) {
  joystick.addEventListener(type, () => { pointer = null; });
}

function drawThumb(stick) {
  const r = joystick.clientWidth / 2 - thumb.clientWidth / 2;
  thumb.style.transform = `translate(${stick.x * r}px, ${stick.y * r}px)`;
  joystick.classList.toggle("active", Boolean(stick.x || stick.y));
}

// --- keyboard ---

const DRIVE_KEYS = new Set(["ArrowUp", "ArrowDown", "ArrowLeft", "ArrowRight", "w", "a", "s", "d"]);
document.addEventListener("keydown", (e) => {
  const key = e.key.length === 1 ? e.key.toLowerCase() : e.key;
  if (!DRIVE_KEYS.has(key) || ["INPUT", "SELECT", "TEXTAREA"].includes(document.activeElement.tagName)) return;
  e.preventDefault();
  keys.add(key);
});
document.addEventListener("keyup", (e) => keys.delete(e.key.length === 1 ? e.key.toLowerCase() : e.key));
window.addEventListener("blur", () => { keys.clear(); pointer = null; });

// --- sending ---

function speed() { return Number(speedInput.value); }

async function send(body) {
  try {
    await PC.api("POST", "/api/remote", body);
  } catch (err) {
    PC.toast("Remote: " + err.message, true);
  }
}

function sendAction(action) {
  send({ x: 0, y: 0, action, speed: speed() });
}

let lastSend = 0;
function loop(now) {
  const stick = currentStick();
  drawThumb(stick);
  document.getElementById("source").textContent = stick.source || "drag, WASD / arrows, or a gamepad";
  const moving = Math.hypot(stick.x, stick.y) > DEADZONE;
  if (moving && now - lastSend >= SEND_MS) {
    lastSend = now;
    sentCentered = false;
    send({ x: +stick.x.toFixed(3), y: +stick.y.toFixed(3), speed: speed() });
  } else if (!moving && !sentCentered) {
    sentCentered = true;
    send({ x: 0, y: 0, speed: speed() });
  }
  requestAnimationFrame(loop);
}

speedInput.addEventListener("input", () => { document.getElementById("speed-value").textContent = speedInput.value; });
for (const b of document.querySelectorAll("#actions button")) {
  b.addEventListener("click", () => sendAction(b.dataset.action));
}
document.getElementById("big-stop").addEventListener("click", () => PC.stop(false));

// --- video and status ---

const video = document.getElementById("video");
function startVideo() { video.src = "/stream.mjpg?" + Date.now(); }
video.addEventListener("load", () => document.getElementById("placeholder").classList.add("hidden"));
video.addEventListener("error", () => {
  document.getElementById("placeholder").classList.remove("hidden");
  setTimeout(startVideo, 3000);
});

// detection boxes, as on the live page
const overlay = document.getElementById("overlay");
let detections = { objects: [], at: 0 };
PC.on("detections", (d) => { detections = { objects: d.objects || [], at: performance.now() }; });
(function drawBoxes() {
  PC.drawBoxes(overlay, performance.now() - detections.at < 600 ? detections.objects : []);
  requestAnimationFrame(drawBoxes);
})();

function chip(text, level) {
  return PC.el("span", { class: "chip" }, PC.el("span", { class: "dot " + (level || "") }), text);
}

PC.on("status", (s) => {
  const chips = document.getElementById("chips");
  chips.textContent = "";
  const m = s.motion || {};
  const running = m.status === "running";
  document.getElementById("mode").textContent = running ? `running ${m.name || ""}` : (m.status || "unknown");
  chips.append(chip(s.body && s.body.status === "online" ? "body online" : "body offline",
                    s.body && s.body.status === "online" ? "ok" : "bad"));
  if (s.distance_cm != null) chips.append(chip(`${s.distance_cm} cm ahead`, s.distance_cm < 15 ? "bad" : s.distance_cm < 25 ? "warn" : "ok"));
  const b = s.battery;
  if (b && b.present) chips.append(chip(`battery ${b.percent} %`, b.level === "critical" ? "bad" : b.level === "low" ? "warn" : "ok"));
  if (m.status === "error") chips.append(chip(m.error || "error", "bad"));
});

PC.init("remote").then(() => {
  if (PC.me.role !== "admin") { location.href = "/"; return; }
  startVideo();
  requestAnimationFrame(loop);
});

// --- surroundings (map/local from the arbiter's scan) ---

const mapCanvas = document.getElementById("map");
let lastMap = null;

function drawMap(m) {
  PC.drawMap(mapCanvas, m);
}

function showMap(m) {
  lastMap = m;
  drawMap(m);
  const status = document.getElementById("map-status");
  const info = document.getElementById("map-info");
  const button = document.getElementById("map-scan");
  const [done, total] = m.progress || [0, 0];
  const scanning = m.status === "scanning";
  status.textContent = scanning ? `scanning ${done}/${total}` : m.status;
  status.classList.toggle("warn", m.status === "aborted" || m.status === "refused");
  button.disabled = scanning;
  if (m.message) {
    info.textContent = m.message;
  } else if (m.status === "done") {
    const parts = [new Date(m.ts * 1000).toLocaleTimeString()];
    if (m.nearest) parts.push(`nearest ${Math.round(m.nearest[1])} cm at ${Math.round(m.nearest[0])}°`);
    if (m.clearest_deg != null) parts.push(`most room at ${Math.round(m.clearest_deg)}°`);
    if (m.objects && m.objects.length) parts.push(`seen: ${[...new Set(m.objects.map((o) => o.label))].join(", ")}`);
    if (!(m.floor && m.floor.length)) parts.push("ultrasonic only (no camera floor data)");
    if (m.heading_source === "imu") parts.push(`headings from the IMU (${m.turn_deg_measured}° per step)`);
    else if (m.heading_source === "mixed") parts.push("headings partly from the IMU, partly guessed");
    info.textContent = parts.join(" · ") + ". Only valid where it was scanned.";
  } else if (scanning) {
    info.textContent = "Turning and measuring…";
  }
}

PC.on("map", showMap);
document.getElementById("map-scan").addEventListener("click", async () => {
  try {
    await PC.api("POST", "/api/map/scan", {});
  } catch (err) {
    PC.toast("Scan: " + err.message, true);
  }
});
// --- depth grid (sensor/vision/depth) ---
PC.bindDepth(document.getElementById("depth-panel"), document.getElementById("depth"),
             document.getElementById("depth-status"));

// --- explored room (map/room, retained) ---
const roomPanel = document.getElementById("room-panel");
const roomCanvas = document.getElementById("room");
let lastRoom = null, roomModel = null;
const room3dButton = document.getElementById("room-3d");
const roomView = { yaw: 0.5, pitch: 0.9 };
function drawRoom() {
  if (!lastRoom || roomPanel.hidden) return;
  if (room3dButton.getAttribute("aria-pressed") === "true") Room3D.draw(roomCanvas, roomModel, roomView);
  else PC.drawMap(roomCanvas, lastRoom);
}
room3dButton.addEventListener("click", () => {
  room3dButton.setAttribute("aria-pressed", String(room3dButton.getAttribute("aria-pressed") !== "true"));
  drawRoom();
});
Room3D.bind(roomCanvas, () => { if (room3dButton.getAttribute("aria-pressed") === "true") drawRoom(); }, roomView);
document.getElementById("room-obj").addEventListener("click", () => {
  if (!roomModel) return;
  const a = document.createElement("a");
  a.href = URL.createObjectURL(new Blob([Room3D.obj(roomModel)], { type: "model/obj" }));
  a.download = "picrawler-room.obj";
  a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 1000);
});
PC.on("room", (m) => {
  lastRoom = m;
  roomPanel.hidden = !(m && m.grid && m.grid.length);
  if (roomPanel.hidden) return;
  roomModel = Room3D.model(m);
  drawRoom();
  const when = m.ts ? new Date(m.ts * 1000).toLocaleString() : "";
  document.getElementById("room-status").textContent = `${String(m.free_m2).replace(".", ",")} m² free · ${when}`;
  if (m.name && m.name !== "home") document.getElementById("room-status").textContent += ` · ${m.name}`;
  showRoomInfo();
});

// --- named rooms (map/rooms): "das ist die Küche", "geh in die Küche" ---
let lastRooms = null;
function showRoomInfo() {
  if (!lastRoom) return;
  const labels = [...new Set((lastRoom.objects || []).map((o) => o.label))];
  const names = ((lastRooms && lastRooms.rooms) || [])
    .map((r) => (r.name === lastRooms.current ? `${r.name} (here)` : r.name));
  document.getElementById("room-info").textContent = (names.length ? `Rooms: ${names.join(", ")}. ` : "") +
    (labels.length ? `Seen: ${labels.join(", ")}. ` : "") +
    "The centre is where exploring started, up is where the crawler faced when the map started.";
}
PC.on("rooms", (r) => {
  lastRooms = r;
  showRoomInfo();
});

// --- live map (map/world from the mapper, only with an IMU) ---
const worldPanel = document.getElementById("world-panel");
const worldCanvas = document.getElementById("world");
let lastWorld = null;

PC.on("world", (m) => {
  lastWorld = m;
  const mapping = m.status === "mapping";
  worldPanel.hidden = !mapping;
  if (!mapping) return;
  PC.drawMap(worldCanvas, m);
  const minutes = m.since ? Math.round((m.ts - m.since) / 60) : 0;
  document.getElementById("world-status").textContent =
    `${Math.round(m.distance_cm / 10) / 10} m walked · ${minutes} min` + (m.exploring ? " · exploring" : "") +
    (m.room ? ` · ${m.room}` : "");
  const c = m.corrections || {};
  const fixes = (c.ultrasonic || 0) + (c.flow || 0) + (c.scan || 0) + (c.loop || 0);
  const held = (c.stuck || 0) + (c.bump || 0);
  document.getElementById("world-info").textContent =
    `Step ${m.step_cm} cm (learned) · ${fixes} position fixes (wall ${c.ultrasonic || 0}, floor ${c.flow || 0}, ` +
    `scan ${c.scan || 0}, known place ${c.loop || 0})` + (held ? ` · ${held}× held back or bumped` : "") +
    ` · IMU drift ${m.yaw_bias_deg_s}°/s. Up is where it faced when the map started; ` +
    "the dashed line is its path.";
});

drawMap(null);
matchMedia("(prefers-color-scheme: dark)").addEventListener("change", () => {
  drawMap(lastMap);
  if (lastWorld && lastWorld.status === "mapping") PC.drawMap(worldCanvas, lastWorld);
  drawRoom();
});
