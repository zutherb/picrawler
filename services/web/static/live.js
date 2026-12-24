"use strict";

const video = document.getElementById("video");
const canvas = document.getElementById("overlay");
const showBoxes = document.getElementById("boxes");
const feed = document.getElementById("feed");
const FEED_MAX = 6;          // compact list; the dialog shows everything
const BOX_TTL_MS = 600;
const showPoses = document.getElementById("poses");
const GESTURE_TTL_MS = 2000;
let lastDetections = { objects: [], at: 0 };
let lastPose = { keypoints: [], at: 0 };
let lastGesture = { text: "", at: -GESTURE_TTL_MS };
const feedRows = new Map();

// --- video ---

function startVideo() {
  video.src = "/stream.mjpg?" + Date.now();
}
video.addEventListener("load", () => document.getElementById("placeholder").classList.add("hidden"));
video.addEventListener("error", () => {
  document.getElementById("placeholder").classList.remove("hidden");
  setTimeout(startVideo, 3000);
});

// --- boxes ---

function draw() {
  const fresh = performance.now() - lastDetections.at < BOX_TTL_MS;
  PC.drawBoxes(canvas, showBoxes.checked && fresh ? lastDetections.objects : []);
  if (showPoses.checked) {
    const now = performance.now();
    PC.drawPose(canvas, now - lastPose.at < BOX_TTL_MS ? lastPose.keypoints : [],
                now - lastGesture.at < GESTURE_TTL_MS ? lastGesture.text : "");
  }
  requestAnimationFrame(draw);
}

PC.on("pose", (p) => { lastPose = { keypoints: p.keypoints || [], at: performance.now() }; });
PC.on("gesture", (g) => { lastGesture = { text: PC.gestureText(g), at: performance.now() }; });
PC.on("detections", (d) => {
  lastDetections = { objects: d.objects || [], at: performance.now() };
  const labels = (d.objects || []).map((o) => o.label);
  document.getElementById("objects").textContent = labels.length ? labels.join(", ") : "";
});

// --- map and depth next to the camera ---
// The live map while the mapper maps (IMU), else the last look-around scan.
// A running scan and, for a moment, its result come before the live map.
const mapCanvas = document.getElementById("map");
const mapSource = document.getElementById("map-source");
const scanButton = document.getElementById("map-scan");
const SCAN_RESULT_MS = 30000;
let worldMap = null, scanMap = null, scanShownUntil = 0, scanRequested = false;
function drawSideMap() {
  const scanning = !!scanMap && scanMap.status === "scanning";
  const failed = !!scanMap && (scanMap.status === "aborted" || scanMap.status === "refused");
  const live = !!worldMap && worldMap.status === "mapping" && !scanning && performance.now() >= scanShownUntil;
  const [done, total] = (scanMap && scanMap.progress) || [0, 0];
  PC.drawMap(mapCanvas, live ? worldMap : scanMap);
  mapSource.textContent = live ? "live" + (worldMap.room ? ` · ${worldMap.room}` : "")
    : !scanMap ? "no map yet" : scanning ? `scanning ${done}/${total}` : failed ? `scan ${scanMap.status}` : "last scan";
  mapSource.classList.toggle("warn", !live && failed);
  scanButton.disabled = scanning;
}
PC.on("world", (m) => { worldMap = m; drawSideMap(); });
PC.on("map", (m) => {
  const ended = m.status !== "scanning" && (scanRequested || (!!scanMap && scanMap.status === "scanning"));
  if (ended) scanShownUntil = performance.now() + SCAN_RESULT_MS;
  if (ended && scanRequested && m.status !== "done") PC.toast(`Scan ${m.status}` + (m.message ? `: ${m.message}` : ""), true);
  if (ended) scanRequested = false;
  scanMap = m;
  drawSideMap();
});
scanButton.addEventListener("click", async () => {
  scanButton.disabled = true;          // until the arbiter answers with map/local
  scanRequested = true;
  try {
    await PC.api("POST", "/api/map/scan", {});
    setTimeout(drawSideMap, 3000);     // no answer (arbiter offline): allow another try
  } catch (err) {
    scanRequested = false;
    PC.toast("Scan: " + err.message, true);
    drawSideMap();
  }
});
drawSideMap();
matchMedia("(prefers-color-scheme: dark)").addEventListener("change", drawSideMap);
PC.bindDepth(document.getElementById("depth-panel"), document.getElementById("depth"),
             document.getElementById("depth-status"));

// --- face blurring (done in the vision service, before the stream leaves the robot) ---

const blur = document.getElementById("blur");
const blurLabel = document.getElementById("blur-label");
let blurPending = false;

blur.addEventListener("change", async () => {
  blurPending = true;
  blur.disabled = true;
  try {
    await PC.api("POST", "/api/vision/privacy", { blur_faces: blur.checked });
  } catch (err) {
    blur.checked = !blur.checked;
    PC.toast("Face blurring: " + err.message, true);
  }
  blurPending = false;
});

function showBlur(v) {
  if (blurPending) return;
  const on = online(v) && v.blur_faces !== false;
  const admin = PC.me && PC.me.role === "admin";
  blur.checked = on;
  // switching off is for admins; everyone may switch it on
  blur.disabled = !online(v) || (on && !admin);
  blurLabel.title = !online(v) ? "vision service offline"
    : on && !admin ? "only admins can switch face blurring off"
    : on ? `faces in view: ${v.faces ?? 0}` : "faces are NOT blurred";
}

// --- recording (everyone sees that it runs, admins start and stop it) ---

const recButton = document.getElementById("record");
const recIndicator = document.getElementById("rec-indicator");
let recording = { active: false };

function showRecording(r) {
  recording = r || { active: false };
  recIndicator.classList.toggle("hidden", !recording.active);
  recButton.classList.toggle("recording", !!recording.active);
  if (recording.active) {
    recIndicator.textContent = `● REC ${PC.duration(recording.elapsed_s)}`;
    recIndicator.title = `recording by ${recording.user}, ${PC.size(recording.size)}`;
    recButton.textContent = "■ Stop recording";
  } else {
    recButton.textContent = "● Record";
  }
}
PC.on("recording", (r) => {
  const ended = recording.active && !r.active;
  showRecording(r);
  if (ended && r.last && PC.me.role === "admin") {
    PC.toast(`Recording saved (${PC.duration(r.last.duration_s)}, ${r.last.reason}). See Videos.`, r.last.reason === "error");
  }
});

recButton.addEventListener("click", async () => {
  recButton.disabled = true;
  try {
    await PC.api("POST", recording.active ? "/api/recording/stop" : "/api/recording/start", {});
  } catch (err) {
    PC.toast("Recording: " + err.message, true);
  }
  recButton.disabled = false;
});

// --- OLED mirror ---

const oled = document.getElementById("oled");
// the panel only appears once the display service sends a picture
function showOled(frame) {
  document.getElementById("oled-panel").hidden = false;
  PC.drawOled(oled, frame);
  document.getElementById("oled-note").textContent = "mirror, " + PC.time(frame.ts);
}
PC.on("display", showOled);

async function loadOled() {
  try {
    showOled(await PC.api("GET", "/api/display"));
  } catch (err) {
    document.getElementById("oled-panel").hidden = true;
  }
}

// --- recent log ---

function feedItem(row) {
  const { title, text } = PC.describe(row);
  return PC.el("li", {}, PC.el("strong", {}, title), " ",
               PC.el("span", { class: "muted" }, text), " ",
               row.kind === "event" ? PC.el("span", { class: "tag" }, "event") : null);
}

function addFeed(row) {
  const key = row.id != null ? row.id : `${row.label}-${row.start}`;
  const item = feedItem(row);
  if (feedRows.has(key)) {
    feedRows.get(key).replaceWith(item);
  } else {
    feed.prepend(item);
    while (feed.children.length > FEED_MAX) feed.lastChild.remove();
  }
  feedRows.set(key, item);
}
PC.on("history", (rows) => { feed.textContent = ""; feedRows.clear(); rows.forEach(addFeed); });
PC.on("log", addFeed);

// --- dialog with all entries ---

const dialog = document.getElementById("log-dialog");
const dialogRows = document.getElementById("log-rows");
const dialogFilter = document.getElementById("log-filter");
const dialogById = new Map();

function logRow(row) {
  const score = row.max_score != null ? Number(row.max_score).toFixed(2) : "";
  const tr = PC.el("tr", {},
    PC.el("td", { class: "num" }, PC.dateTime(row.start)),
    PC.el("td", { class: "num" }, row.kind === "sighting" ? (row.end ? PC.time(row.end) : "now") : ""),
    PC.el("td", {}, PC.el("strong", {}, row.label), row.kind === "event" ? " " : null,
          row.kind === "event" ? PC.el("span", { class: "tag" }, "event") : null),
    PC.el("td", { class: "num" }, score),
    PC.el("td", { class: "num" }, row.max_count || ""),
    PC.el("td", { class: "muted" }, row.detail || row.mode || ""));
  tr.dataset.search = `${row.label} ${row.detail || ""} ${row.mode || ""}`.toLowerCase();
  return tr;
}

function applyFilter() {
  const q = dialogFilter.value.trim().toLowerCase();
  let shown = 0;
  for (const tr of dialogRows.children) {
    const match = !q || tr.dataset.search.includes(q);
    tr.classList.toggle("hidden", !match);
    shown += match ? 1 : 0;
  }
  document.getElementById("log-count").textContent = `${shown} entries`;
}

function upsertDialog(row, prepend) {
  if (row.id == null) return;
  const tr = logRow(row);
  if (dialogById.has(row.id)) dialogById.get(row.id).replaceWith(tr);
  else if (prepend) dialogRows.prepend(tr);
  else dialogRows.append(tr);
  dialogById.set(row.id, tr);
}

async function openDialog() {
  dialogRows.textContent = "";
  dialogById.clear();
  dialog.showModal();
  try {
    (await PC.api("GET", "/api/log?limit=500")).forEach((r) => upsertDialog(r, false));
  } catch (err) {
    PC.toast("Log: " + err.message, true);
  }
  applyFilter();
}

const recent = document.getElementById("recent");
recent.addEventListener("click", openDialog);
recent.addEventListener("keydown", (e) => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); openDialog(); } });
document.getElementById("log-close").addEventListener("click", () => dialog.close());
document.getElementById("dialog-stop").addEventListener("click", () => PC.stop(false));
dialog.addEventListener("click", (e) => { if (e.target === dialog) dialog.close(); });   // click on the backdrop
dialogFilter.addEventListener("input", applyFilter);
PC.on("log", (row) => {
  if (!dialog.open) return;
  upsertDialog(row, true);
  applyFilter();
});

// --- status tiles ---

function tile(label, value, level) {
  return PC.el("div", { class: "tile" }, PC.el("div", { class: "label" }, label),
               PC.el("div", { class: "value" }, PC.el("span", { class: "dot " + (level || "") }), value));
}

function online(x) { return x && x.status === "online"; }

PC.on("status", (s) => {
  const tiles = document.getElementById("tiles");
  tiles.textContent = "";
  tiles.append(tile("Body", online(s.body) ? "online" : "offline", online(s.body) ? "ok" : "bad"));
  const b = s.battery;
  if (b && b.present) {
    tiles.append(tile("Battery", `${b.percent} % · ${b.voltage.toFixed(2)} V`,
                      b.level === "critical" ? "bad" : b.level === "low" ? "warn" : "ok"));
    const left = PC.batteryLeft(b);
    if (left) tiles.append(tile("Runtime", left, "ok"));
  }
  const m = s.motion || {};
  const motion = m.status === "running" ? `running ${m.name || ""}` : (m.status || "unknown");
  tiles.append(tile("Motion", motion, m.status === "error" ? "bad" : m.status === "running" ? "warn" : "ok"));
  tiles.append(tile("Arbiter", online(s.arbiter) ? "online" : "offline", online(s.arbiter) ? "ok" : "bad"));
  const v = s.vision || {};
  showBlur(v);
  const vtext = online(v) ? `${v.mode}${v.tpu ? "" : ", no accelerator"} · ${v.fps ?? "?"} fps` : "offline";
  tiles.append(tile("Vision", vtext, !online(v) ? "bad" : (v.error || !v.tpu) ? "warn" : "ok"));
  if (online(v) && v.inference_ms != null) tiles.append(tile("Inference", `${v.inference_ms} ms`, "ok"));
  tiles.append(tile("Distance", s.distance_cm != null ? `${s.distance_cm} cm` : "–",
                    s.distance_cm != null && s.distance_cm < 15 ? "bad" : s.distance_cm != null ? "ok" : ""));
  const pad = (s.sensors || {}).gamepad;
  const padText = pad && pad.connected ? (pad.name || "connected") : "not connected";
  tiles.append(tile("Gamepad", padText, pad && pad.connected ? "ok" : ""));
  if (v.error) tiles.append(tile("Vision note", v.error, "warn"));
  const speech = (s.sensors || {}).speech;
  if (speech) tiles.append(tile("Microphone", online(speech) ? (speech.error ? "ASR error" : "listening") : "offline",
                                !online(speech) ? "bad" : speech.error ? "warn" : "ok"));
  const a = s.agent;
  if (a) {
    const text = online(a) ? (a.busy ? "thinking…" : "ready") : "offline";
    tiles.append(tile("Agent", text, !online(a) ? "bad" : a.busy ? "warn" : "ok"));
    document.getElementById("agent-state").textContent = online(a) ? `${text} · ${(a.brains || []).join(" → ")}` : "agent offline";
    showLanguage(a);
    showBrain(a);
  }
});

document.getElementById("stop-sit").addEventListener("click", () => PC.stop(true));

// --- agent ---

const agentReplies = document.getElementById("agent-replies");
PC.on("agent", (r) => {
  const meta = [r.source, r.brain, r.seconds != null ? `${r.seconds} s` : null].filter(Boolean).join(" · ");
  agentReplies.prepend(PC.el("li", {}, PC.el("span", { class: "time" }, PC.time(r.ts)),
    PC.el("span", { class: "muted" }, `${r.request} → `), PC.el("strong", {}, r.text), " ",
    PC.el("span", { class: "tag" }, meta)));
  while (agentReplies.children.length > 20) agentReplies.lastChild.remove();
});
// speech language: agent, recognizer and voice switch together (config/language)
const language = document.getElementById("agent-language");
let languagePending = false;
language.addEventListener("change", async () => {
  languagePending = true;
  language.disabled = true;
  try {
    await PC.api("POST", "/api/language", { language: language.value });
  } catch (err) {
    PC.toast("Language: " + err.message, true);
  }
  languagePending = false;
});

function showLanguage(a) {
  if (languagePending) return;
  const ok = online(a) && a.language;
  const choices = (a.languages || []);
  for (const option of language.options) option.disabled = !choices.includes(option.value);
  if (ok) language.value = a.language;
  language.disabled = !ok || choices.length < 2;
  document.getElementById("agent-language-label").title = !ok ? "agent offline"
    : `preset (Ansible): ${a.preset || "?"}; switching loads the other models, a few seconds`;
}

// who talks: FunctionGemma keeps the commands, the chosen brain gets the rest (config/brain)
const brain = document.getElementById("agent-brain");
const BRAIN_NAMES = {
  auto: "automatic",
  functiongemma: "FunctionGemma only (fast)",
  chat: "chat: Qwen3 on the Hailo",
  "litert-lm": "chat: Gemma 4 (slow)",
  claude: "chat: Claude (internet)",
  "openai-compatible": "chat: server in the LAN",
};
let brainPending = false;
brain.addEventListener("change", async () => {
  brainPending = true;
  brain.disabled = true;
  try {
    await PC.api("POST", "/api/brain", { brain: brain.value });
  } catch (err) {
    PC.toast("Brain: " + err.message, true);
  }
  brainPending = false;
});

function showBrain(a) {
  if (brainPending) return;
  const choices = a.brain_choices || [];
  if (choices.join() !== [...brain.options].map((o) => o.value).join()) {
    brain.textContent = "";
    for (const name of choices) brain.append(PC.el("option", { value: name }, BRAIN_NAMES[name] || name));
  }
  if (a.brain_mode) brain.value = a.brain_mode;
  brain.disabled = !online(a) || choices.length < 2;
  document.getElementById("agent-brain-label").title = online(a)
    ? "who answers what is no command; commands and stop work the same with every choice" : "agent offline";
}

document.getElementById("agent-form").addEventListener("submit", async (e) => {
  e.preventDefault();
  const input = document.getElementById("agent-text");
  if (!input.value.trim()) return;
  try {
    await PC.api("POST", "/api/agent/ask", { text: input.value });
    input.value = "";
  } catch (err) {
    PC.toast("Agent: " + err.message, true);
  }
});

PC.init("live").then(() => {
  if (PC.me.role === "admin") {
    document.getElementById("agent-panel").classList.remove("hidden");
    recButton.classList.remove("hidden");
    scanButton.classList.remove("hidden");
    document.getElementById("gait-label").classList.remove("hidden");
  }
  startVideo();
  loadOled();
  requestAnimationFrame(draw);
});

// walking gait: SunFounder's frames or the RL policy (config/gait, answered by state/gait)
const gait = document.getElementById("gait");
let gaitPending = false;
gait.addEventListener("change", async () => {
  gaitPending = true;
  gait.disabled = true;
  try {
    await PC.api("POST", "/api/gait", { gait: gait.value });
  } catch (err) {
    PC.toast("Gait: " + err.message, true);
  }
  gaitPending = false;
});

PC.on("status", (s) => {
  if (gaitPending) return;
  const g = s.gait;
  const ok = online(s.body) && g && g.gait;
  if (ok) gait.value = g.gait;
  gait.disabled = !ok;
  document.getElementById("gait-label").title = !ok ? "body offline or without policy gait"
    : g.error ? `policy unavailable: ${g.error}` : `policy model ${g.model}; walks: ${(g.actions || []).join(", ")}`;
});
