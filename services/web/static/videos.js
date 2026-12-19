"use strict";

const grid = document.getElementById("videos");
const playerBox = document.getElementById("player-box");
const player = document.getElementById("player");
const recButton = document.getElementById("record");
const recIndicator = document.getElementById("rec-indicator");
let recording = { active: false };

// --- boxes: the detections recorded with the video, drawn like on the Live page ---

const overlay = document.getElementById("player-overlay");
const showBoxes = document.getElementById("player-boxes");
const boxesLabel = document.getElementById("player-boxes-label");
const BOX_TTL_S = 0.6;       // as on the Live page: a box without fresh detections fades
let track = [];              // [{t: video seconds, objects}], sorted by t
let trackFor = null;

async function loadBoxes(v) {
  track = [];
  trackFor = v.id;
  boxesLabel.classList.add("hidden");
  if (!v.has_boxes) return;
  try {
    const data = await PC.api("GET", `/api/recordings/${encodeURIComponent(v.id)}/boxes`);
    if (trackFor !== v.id) return;          // another video was opened meanwhile
    track = data.track;
    boxesLabel.classList.remove("hidden");
  } catch (err) {
    PC.toast("Boxes: " + err.message, true);
  }
}

// Index of the last entry with entry.t <= t, or -1.
function entryAt(list, t) {
  let lo = 0, hi = list.length - 1, found = -1;
  while (lo <= hi) {
    const mid = (lo + hi) >> 1;
    if (list[mid].t <= t) { found = mid; lo = mid + 1; } else hi = mid - 1;
  }
  return found;
}

function objectsAt(t) {
  const found = entryAt(track, t);
  return found >= 0 && t - track[found].t < BOX_TTL_S ? track[found].objects : [];
}

// --- poses: body keypoints and gestures recorded with the video ---

const showPoses = document.getElementById("player-poses");
const posesLabel = document.getElementById("player-poses-label");
const GESTURE_TTL_S = 2;
let poseTrack = [];          // [{t, keypoints}]
let gestureTrack = [];       // [{t, gesture, action}]
let posesFor = null;

async function loadPoses(v) {
  poseTrack = [];
  gestureTrack = [];
  posesFor = v.id;
  posesLabel.classList.add("hidden");
  if (!v.has_poses) return;
  try {
    const data = await PC.api("GET", `/api/recordings/${encodeURIComponent(v.id)}/poses`);
    if (posesFor !== v.id) return;
    poseTrack = data.track.filter((e) => e.keypoints);
    gestureTrack = data.track.filter((e) => e.gesture);
    posesLabel.classList.remove("hidden");
  } catch (err) {
    PC.toast("Poses: " + err.message, true);
  }
}

// The entry shown at video time t, or null when it is older than ttl.
function freshAt(list, t, ttl) {
  const i = entryAt(list, t);
  return i >= 0 && t - list[i].t < ttl ? list[i] : null;
}

// --- map: the surroundings (map/local) recorded with the video, drawn like on the Remote page ---

const mapBox = document.getElementById("player-map-box");
const mapCanvas = document.getElementById("player-map");
const mapInfo = document.getElementById("player-map-info");
const showMap = document.getElementById("player-map-show");
const mapLabel = document.getElementById("player-map-label");
let mapTrack = [];           // [{t: video seconds, map}], sorted by t
let mapFor = null;
let mapShown = null;         // index drawn last (null: nothing drawn yet)

async function loadMap(v) {
  mapTrack = [];
  mapFor = v.id;
  mapShown = null;
  mapLabel.classList.add("hidden");
  mapBox.classList.add("hidden");
  if (!v.has_map) return;
  try {
    const data = await PC.api("GET", `/api/recordings/${encodeURIComponent(v.id)}/map`);
    if (mapFor !== v.id) return;
    mapTrack = data.track;
    mapLabel.classList.remove("hidden");
  } catch (err) {
    PC.toast("Map: " + err.message, true);
  }
}

function mapCaption(m) {
  if (!m) return "No map yet at this point of the video.";
  if (m.message) return m.message;
  const parts = [m.status];
  if (m.ts) parts.push(new Date(m.ts * 1000).toLocaleTimeString());
  if (m.nearest) parts.push(`nearest ${Math.round(m.nearest[1])} cm at ${Math.round(m.nearest[0])}°`);
  return parts.join(" · ");
}

function drawRecordedMap() {
  const on = showMap.checked && mapTrack.length > 0;
  mapBox.classList.toggle("hidden", !on);
  if (!on) return;
  const i = entryAt(mapTrack, player.currentTime);
  if (i === mapShown) return;              // only redraw when the map changes
  mapShown = i;
  const m = i >= 0 ? mapTrack[i].map : null;
  PC.drawMap(mapCanvas, m);
  mapInfo.textContent = mapCaption(m);
}
matchMedia("(prefers-color-scheme: dark)").addEventListener("change", () => { mapShown = null; });

// The video keeps its aspect ratio inside the element: lay the canvas over the picture only.
function placeOverlay() {
  const vw = player.videoWidth, vh = player.videoHeight;
  const cw = player.clientWidth, ch = player.clientHeight;
  if (!vw || !vh || !cw || !ch) return false;
  const scale = Math.min(cw / vw, ch / vh);
  const w = Math.round(vw * scale), h = Math.round(vh * scale);
  Object.assign(overlay.style, { left: `${Math.round((cw - w) / 2)}px`, top: `${Math.round((ch - h) / 2)}px`,
                                 width: `${w}px`, height: `${h}px` });
  return true;
}

function drawOverlay() {
  if (!playerBox.classList.contains("hidden")) {
    const placed = placeOverlay(), t = player.currentTime;
    PC.drawBoxes(overlay, placed && showBoxes.checked ? objectsAt(t) : []);
    if (placed && showPoses.checked) {
      const pose = freshAt(poseTrack, t, BOX_TTL_S), gesture = freshAt(gestureTrack, t, GESTURE_TTL_S);
      PC.drawPose(overlay, pose ? pose.keypoints : [], gesture ? PC.gestureText(gesture) : "");
    }
    drawRecordedMap();
  }
  requestAnimationFrame(drawOverlay);
}
requestAnimationFrame(drawOverlay);

function title(v) {
  return PC.dateTime(v.started);
}

function meta(v) {
  return [PC.duration(v.duration_s), PC.size(v.size), v.user].filter(Boolean).join(" · ");
}

function play(v) {
  player.src = `/recordings/${v.id}.mp4`;
  loadBoxes(v);
  loadPoses(v);
  loadMap(v);
  player.poster = v.poster ? `/recordings/${v.id}.jpg` : "";
  document.getElementById("player-title").textContent = title(v);
  document.getElementById("player-meta").textContent = meta(v);
  document.getElementById("player-download").href = `/recordings/${v.id}.mp4?download=1`;
  playerBox.classList.remove("hidden");
  playerBox.scrollIntoView({ behavior: "smooth", block: "nearest" });
  player.play().catch(() => { /* autoplay blocked: the controls are there */ });
}

function closePlayer() {
  player.pause();
  player.removeAttribute("src");
  player.load();
  playerBox.classList.add("hidden");
  track = [];
  trackFor = null;
  poseTrack = [];
  gestureTrack = [];
  posesFor = null;
  mapTrack = [];
  mapFor = null;
  mapBox.classList.add("hidden");
}
document.getElementById("player-close").addEventListener("click", closePlayer);

async function remove(v) {
  if (!confirm(`Delete the video from ${title(v)}?`)) return;
  try {
    await PC.api("POST", `/api/recordings/${encodeURIComponent(v.id)}/delete`, {});
    if (player.src.includes(v.id)) closePlayer();
    load();
  } catch (err) {
    PC.toast("Delete failed: " + err.message, true);
  }
}

function card(v) {
  const thumb = PC.el("button", { class: "thumb", title: "Play" },
    v.poster ? PC.el("img", { src: `/recordings/${v.id}.jpg`, alt: "", loading: "lazy" }) : PC.el("span", {}, "▶"),
    PC.el("span", { class: "length" }, PC.duration(v.duration_s)));
  thumb.addEventListener("click", () => play(v));
  const del = PC.el("button", { class: "danger" }, "Delete");
  del.addEventListener("click", () => remove(v));
  const tags = [];
  if (v.blur_faces === false) tags.push(PC.el("span", { class: "tag warn", title: "recorded with face blurring off" }, "faces visible"));
  if (v.reason && !String(v.reason).startsWith("stopped by")) tags.push(PC.el("span", { class: "tag" }, v.reason));
  return PC.el("div", { class: "video-card" }, thumb,
    PC.el("div", { class: "info" }, PC.el("strong", {}, title(v)), " ", ...tags,
          PC.el("div", { class: "muted" }, meta(v))),
    PC.el("div", { class: "row" }, PC.el("a", { class: "button", href: `/recordings/${v.id}.mp4?download=1` }, "Download"), del));
}

async function load() {
  try {
    const data = await PC.api("GET", "/api/recordings");
    grid.textContent = "";
    data.recordings.forEach((v) => grid.append(card(v)));
    document.getElementById("empty").classList.toggle("hidden", data.recordings.length > 0);
    const u = data.usage;
    document.getElementById("usage").textContent =
      `${data.recordings.length} videos · ${PC.size(u.total)} of ${PC.size(u.max_total)}` + (u.free != null ? ` · ${PC.size(u.free)} free on disk` : "");
  } catch (err) {
    PC.toast("Videos: " + err.message, true);
  }
}

function showRecording(r) {
  const ended = recording.active && !r.active;
  recording = r;
  recIndicator.classList.toggle("hidden", !r.active);
  recButton.classList.toggle("recording", !!r.active);
  recButton.textContent = r.active ? "■ Stop recording" : "● Record";
  if (r.active) recIndicator.textContent = `● REC ${PC.duration(r.elapsed_s)} · ${PC.size(r.size)}`;
  if (ended) load();
}
PC.on("recording", showRecording);

recButton.addEventListener("click", async () => {
  recButton.disabled = true;
  try {
    await PC.api("POST", recording.active ? "/api/recording/stop" : "/api/recording/start", {});
  } catch (err) {
    PC.toast("Recording: " + err.message, true);
  }
  recButton.disabled = false;
});

PC.init("videos").then(load);
