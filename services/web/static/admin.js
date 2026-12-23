"use strict";

// --- bluetooth ---

const devicesBody = document.getElementById("devices");
const scanButton = document.getElementById("scan");
const busy = new Set();

function deviceState(d) {
  if (busy.has(d.mac)) return "working…";
  if (d.connected) return "connected";
  if (d.paired) return "paired";
  return "found";
}

// Phones, watches and trackers nearby advertise without a name; BlueZ then
// shows only the address. Fold those away so the controller stands out.
let showNameless = false;

function renderDevices(devices) {
  devicesBody.textContent = "";
  if (!devices.length) {
    devicesBody.append(PC.el("tr", {}, PC.el("td", { colspan: "5", class: "muted" }, "No devices yet. Search first.")));
    return;
  }
  const nameless = devices.filter((d) => d.named === false && !d.paired);
  const shown = showNameless ? devices : devices.filter((d) => !nameless.includes(d));
  if (!shown.length) {
    devicesBody.append(PC.el("tr", {}, PC.el("td", { colspan: "5", class: "muted" },
      "No device with a name found. Is the device in pairing mode?")));
  }
  for (const d of shown) {
    const kind = d.gamepad ? "gamepad" : /^audio/.test(d.icon || "") ? "speaker" : null;
    const actions = PC.el("td", { class: "row" });
    const add = (label, action, cls) => actions.append(
      PC.el("button", { class: cls || "", onclick: () => btAction(action, d), ...(busy.has(d.mac) ? { disabled: "" } : {}) }, label));
    if (!d.paired) add("Pair", "pair", "primary");
    else if (!d.connected) add("Connect", "connect", "primary");
    else add("Disconnect", "disconnect");
    if (d.paired) add("Remove", "remove", "danger");
    devicesBody.append(PC.el("tr", {},
      PC.el("td", {}, PC.el("strong", {}, d.name), kind ? " " : null, kind ? PC.el("span", { class: "tag" }, kind) : null),
      PC.el("td", { class: "num muted" }, d.mac),
      PC.el("td", {}, PC.el("span", { class: "dot " + (d.connected ? "ok" : d.paired ? "warn" : "") }), deviceState(d)),
      PC.el("td", { class: "num" }, d.battery != null ? `${d.battery} %` : ""),
      actions));
  }
  if (nameless.length) {
    const label = showNameless
      ? "Hide devices without a name"
      : `${nameless.length} device${nameless.length === 1 ? "" : "s"} without a name (phones, trackers …): show`;
    devicesBody.append(PC.el("tr", {}, PC.el("td", { colspan: "5", class: "muted" },
      PC.el("button", { onclick: () => { showNameless = !showNameless; renderDevices(lastDevices); } }, label))));
  }
}

let lastDevices = [];
async function loadDevices() {
  try {
    const data = await PC.api("GET", "/api/bluetooth");
    lastDevices = data.devices;
    scanButton.disabled = data.scanning;
    renderDevices(lastDevices);
  } catch (err) {
    document.getElementById("bt-note").textContent = "Bluetooth: " + err.message;
  }
}

async function btAction(action, d) {
  if (action === "remove" && !confirm(`Remove ${d.name}? It has to be paired again.`)) return;
  busy.add(d.mac);
  renderDevices(lastDevices);
  try {
    const result = await PC.api("POST", `/api/bluetooth/${action}`, { mac: d.mac });
    if (!result.pending) { busy.delete(d.mac); await loadDevices(); }
    else PC.toast(action === "pair" ? "Pairing… keep the device in pairing mode" : "Connecting…");
  } catch (err) {
    busy.delete(d.mac);
    PC.toast(`${action} failed: ${err.message}`, true);
    renderDevices(lastDevices);
  }
}

scanButton.addEventListener("click", async () => {
  try {
    await PC.api("POST", "/api/bluetooth/scan", { seconds: 20 });
    scanButton.disabled = true;
    document.getElementById("bt-note").textContent = "Searching for 20 s…";
  } catch (err) {
    PC.toast("Search failed: " + err.message, true);
  }
});

PC.on("bluetooth", (msg) => {
  if (msg.mac) busy.delete(msg.mac);
  if (msg.action === "scan") {
    scanButton.disabled = false;
    document.getElementById("bt-note").textContent = "Search finished.";
  } else if (msg.result && !msg.result.ok) {
    PC.toast(`${msg.action} failed: ${msg.result.error || "unknown error"}`, true);
  } else {
    PC.toast(`${msg.action}: done`);
  }
  if (msg.devices) { lastDevices = msg.devices; renderDevices(lastDevices); } else loadDevices();
});

// --- gamepad input ---

PC.on("gamepad", (s) => {
  const pair = (x, y) => `${Number(x || 0).toFixed(2)} / ${Number(y || 0).toFixed(2)}`;
  document.getElementById("pad-xy").textContent = pair(s.x, s.y);
  document.getElementById("pad-right").textContent = pair(s.rx, s.ry);
  const [dx, dy] = Array.isArray(s.dpad) ? s.dpad : [0, 0];
  const dirs = [dy < 0 ? "up" : dy > 0 ? "down" : "", dx < 0 ? "left" : dx > 0 ? "right" : ""].filter(Boolean);
  document.getElementById("pad-dpad").textContent = dirs.length ? dirs.join(" + ") : "–";
  const pressed = s.buttons || [];
  document.getElementById("pad-buttons").textContent = pressed.length ? pressed.join(", ") : "–";
  if (pressed.length) document.getElementById("pad-last").textContent = pressed[pressed.length - 1];
});

// --- vision mode ---

for (const button of document.querySelectorAll("#modes button")) {
  button.addEventListener("click", async () => {
    try {
      await PC.api("POST", "/api/vision/mode", { mode: button.dataset.mode });
    } catch (err) {
      PC.toast("Mode change failed: " + err.message, true);
    }
  });
}

PC.on("status", (s) => {
  const v = s.vision || {};
  for (const b of document.querySelectorAll("#modes button")) b.classList.toggle("selected", b.dataset.mode === v.mode);
  const note = v.status !== "online" ? "vision service offline" : (v.error || (v.tpu ? `${v.accelerator || "TPU"} ready` : "no accelerator"));
  document.getElementById("vision-note").textContent = note;
});

// --- learned objects (sensor/vision/imprint) ---

const imprintName = document.getElementById("imprint-name");
const imprintView = document.getElementById("imprint-view");
const imprintCamera = document.getElementById("imprint-camera");

async function imprint(action, name) {
  try {
    await PC.api("POST", "/api/vision/imprint", { action, name });
  } catch (err) {
    PC.toast("Learned objects: " + err.message, true);
  }
}

function showImprintCamera(on) {
  const video = document.getElementById("imprint-video");
  imprintView.classList.toggle("hidden", !on);
  imprintCamera.textContent = on ? "Hide camera" : "Show camera";
  if (on) video.src = "/stream.mjpg?" + Date.now();
  else video.removeAttribute("src");              // ends the stream
}

imprintCamera.addEventListener("click", () => showImprintCamera(imprintView.classList.contains("hidden")));

document.getElementById("imprint-form").addEventListener("submit", (e) => {
  e.preventDefault();
  if (imprintName.value.trim()) imprint("learn", imprintName.value.trim());
});

let imprintShown = "";
PC.on("status", (s) => {
  const i = s.imprint || {};
  const online = (s.vision || {}).status === "online";
  document.getElementById("imprint-learn").disabled = !online || !i.available || Boolean(i.learning);
  document.getElementById("imprint-note").textContent = !online ? "vision service offline"
    : i.error ? i.error
    : !i.available ? "needs a Hailo-10H and its model"
    : i.learning ? `learning ${i.learning}: ${Math.round((i.progress || 0) * 100)} %` : "ready";
  const objects = i.objects || [];
  const key = JSON.stringify(objects);
  if (key === imprintShown) return;
  imprintShown = key;
  const list = document.getElementById("imprint-list");
  list.textContent = "";
  for (const o of objects) {
    const forget = PC.el("button", {}, "Forget");
    forget.addEventListener("click", () => {
      if (confirm(`Forget ${o.name}?`)) imprint("forget", o.name);
    });
    list.append(PC.el("li", {}, PC.el("strong", {}, o.name), " ",
      PC.el("span", { class: "muted" }, `${o.views} views`), " ", forget));
  }
});

// --- services ---

const journal = document.getElementById("journal");

const MB = 2 ** 20, GB = 2 ** 30;
const size = (bytes) => bytes == null ? "–" : bytes >= GB ? `${(bytes / GB).toFixed(1)} GB` : `${Math.round(bytes / MB)} MB`;

async function loadSystem(withServices = true) {  // the services table
  let data;
  try {
    data = await PC.api("GET", "/api/system");
  } catch (err) {
    return;
  }
  if (withServices) renderServices(data.services);
}

function renderServices(services) {
  const body = document.getElementById("services");
  body.textContent = "";
  for (const s of services) {
    const state = s.active === "active" ? "ok" : s.active === "failed" ? "bad" : "warn";
    body.append(PC.el("tr", {},
      PC.el("td", {}, s.unit),
      PC.el("td", {}, PC.el("span", { class: "dot " + state }), `${s.active} (${s.sub})`),
      PC.el("td", { class: "num" }, size(s.memory)),
      PC.el("td", { class: "muted" }, s.since),
      PC.el("td", { class: "row" },
        PC.el("button", { onclick: () => showJournal(s.unit) }, "Log"),
        PC.el("button", { onclick: () => unitAction(s.unit, "restart") }, "Restart"),
        s.active === "active" || s.active === "activating"
          ? (s.unit === "picrawler-web.service" ? ""
            : PC.el("button", { class: "danger", onclick: () => unitAction(s.unit, "stop") }, "Stop"))
          : PC.el("button", { class: "primary", onclick: () => unitAction(s.unit, "start") }, "Start"))));
  }
}

// live log: journalctl -f over server-sent events, one line per event
let journalUnit = null;
let follower = null;
const followButton = document.getElementById("journal-follow");
const MAX_JOURNAL_LINES = 2000;

function stopFollow() {
  if (follower) follower.close();
  follower = null;
  followButton.textContent = "Follow";
  followButton.classList.remove("selected");
}

function startFollow() {
  stopFollow();
  if (!journalUnit) return;
  document.getElementById("journal-title").textContent = `journalctl -u ${journalUnit} -f`;
  journal.textContent = "";
  follower = new EventSource("/api/system/journal/follow?unit=" + encodeURIComponent(journalUnit));
  follower.onmessage = (e) => {
    const atBottom = journal.scrollTop + journal.clientHeight >= journal.scrollHeight - 20;
    journal.append(e.data + "\n");
    while (journal.childNodes.length > MAX_JOURNAL_LINES) journal.firstChild.remove();
    if (atBottom) journal.scrollTop = journal.scrollHeight;
  };
  follower.onerror = () => {
    if (follower && follower.readyState === EventSource.CLOSED) {
      stopFollow();
      PC.toast("Live log ended", true);
    }
  };
  followButton.textContent = "Stop following";
  followButton.classList.add("selected");
}

followButton.addEventListener("click", () => (follower ? stopFollow() : startFollow()));
window.addEventListener("pagehide", stopFollow);

async function showJournal(unit) {
  stopFollow();
  journalUnit = unit;
  document.getElementById("journal-card").classList.remove("hidden");
  document.getElementById("journal-title").textContent = `journalctl -u ${unit} -n 100`;
  journal.textContent = "Loading…";
  try {
    journal.textContent = await PC.api("GET", "/api/system/journal?unit=" + encodeURIComponent(unit));
    journal.scrollTop = journal.scrollHeight;
  } catch (err) {
    journal.textContent = err.message;
  }
}

// stopped units stay stopped (also across systemd's Restart=always) until started or the Pi reboots
async function unitAction(unit, action) {
  if (action !== "start" && !confirm(`${action[0].toUpperCase() + action.slice(1)} ${unit}?`)) return;
  try {
    await PC.api("POST", "/api/system/unit", { unit, action });
    PC.toast(`${unit}: ${action} done`);
    loadSystem();
  } catch (err) {
    PC.toast(`${action} failed: ${err.message}`, true);
  }
}

async function power(action) {
  const text = action === "poweroff" ? "Shut down the robot?" : "Reboot the robot?";
  if (!confirm(text)) return;
  try {
    PC.toast("Sitting down, then " + (action === "poweroff" ? "shutting down…" : "rebooting…"));
    await PC.api("POST", "/api/system/power", { action });
  } catch (err) {
    PC.toast(`${action} failed: ${err.message}`, true);
  }
}

document.getElementById("refresh").addEventListener("click", () => loadSystem(true));
document.getElementById("reboot").addEventListener("click", () => power("reboot"));
document.getElementById("poweroff").addEventListener("click", () => power("poweroff"));

PC.init("admin").then(() => {
  loadDevices();
  loadSystem(true);
  setInterval(() => loadSystem(true), 10000);
});
