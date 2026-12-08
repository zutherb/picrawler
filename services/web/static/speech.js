// Speech page: archived utterances of the speech sensor, played back and labeled for training.
"use strict";

const PAGE = 50;
const VERDICT_TEXT = { ok: "correct", fixed: "corrected", noise: "noise", unclear: "unclear" };
const list = document.getElementById("list");
const audio = document.getElementById("audio");
const more = document.getElementById("more");
let filter = "unlabeled";
let offset = 0;
let rows = [];               // [{item, node, input, badge, play}]
let playing = null;          // row whose audio is loaded

const norm = (t) => String(t || "").trim().toLowerCase().replace(/[.,!?;:]+/g, "").replace(/\s+/g, " ");
const urlFor = (item) => `/utterances/${item.id}.wav`;
const apiFor = (item, action) => `/api/utterances/${item.id}/${action}`;

function setPlaying(row) {
  for (const r of rows) r.play.textContent = r === row && !audio.paused ? "❚❚" : "▶";
}

function play(row) {
  if (playing === row && !audio.paused) { audio.pause(); return; }
  if (playing !== row) { audio.src = urlFor(row.item); playing = row; }
  audio.currentTime = 0;
  // AbortError: another recording was started before this one began playing
  audio.play().catch((err) => { if (err.name !== "AbortError") PC.toast("Playback: " + err.message, true); });
}
for (const ev of ["play", "pause", "ended"]) audio.addEventListener(ev, () => setPlaying(playing));

function showLabel(row) {
  const label = row.item.label;
  row.badge.className = "tag" + (label ? ` verdict-${label.verdict}` : " hidden");
  row.badge.textContent = label ? VERDICT_TEXT[label.verdict] || label.verdict : "";
  row.badge.title = label ? `by ${label.user}, ${PC.dateTime(label.ts)}` : "";
  row.node.classList.toggle("labeled", !!label);
  row.clear.classList.toggle("hidden", !label);
}

async function save(row, verdict, text) {
  try {
    const data = await PC.api("POST", apiFor(row.item, "label"), { verdict, text });
    row.item.label = data.label;
    if (data.label && data.label.text) row.input.value = data.label.text;
    showLabel(row);
    updateCounts();
    if (verdict) next(row);
  } catch (err) {
    PC.toast("Label: " + err.message, true);
  }
}

function accept(row) {
  const text = row.input.value.trim();
  if (!text) { PC.toast("Empty transcript: mark it as noise or unclear instead.", true); return; }
  save(row, norm(text) === norm(row.item.text) ? "ok" : "fixed", text);
}

// After a label: the next row without one gets the focus and plays.
function next(row) {
  const start = rows.indexOf(row);
  const following = rows.slice(start + 1).find((r) => !r.item.label);
  if (!following) return;
  following.input.focus();
  following.node.scrollIntoView({ behavior: "smooth", block: "center" });
  play(following);
}

async function remove(row) {
  if (!confirm(`Delete the recording from ${PC.dateTime(row.item.ts)}?`)) return;
  try {
    await PC.api("POST", apiFor(row.item, "delete"), {});
    if (playing === row) { audio.pause(); audio.removeAttribute("src"); playing = null; }
    row.node.remove();
    rows = rows.filter((r) => r !== row);
    stats.total -= 1;
    if (labeledAtLoad.delete(row.item.id)) stats.labeled -= 1;
    updateCounts();
  } catch (err) {
    PC.toast("Delete failed: " + err.message, true);
  }
}

function meta(item) {
  return [PC.dateTime(item.ts), item.duration_s == null ? null : `${item.duration_s.toFixed(1)} s`,
    item.peak_db == null ? null : `peak ${Math.round(item.peak_db)} dBFS`, item.asr].filter(Boolean).join(" · ");
}

function makeRow(item) {
  const row = { item };
  row.play = PC.el("button", { class: "play", title: "Play (Alt+P)" }, "▶");
  row.play.addEventListener("click", () => play(row));
  row.badge = PC.el("span", { class: "tag hidden" });
  row.input = PC.el("input", { type: "text", class: "transcript", maxlength: "500", spellcheck: "false",
                               "aria-label": "What was said" });
  row.input.value = (item.label && item.label.text) || item.text || "";
  row.input.addEventListener("focus", () => { if (playing !== row) play(row); });
  row.input.addEventListener("keydown", (e) => {
    if (e.key === "Enter") { e.preventDefault(); accept(row); }
    else if (e.altKey && e.code === "KeyP") { e.preventDefault(); play(row); }
    else if (e.altKey && e.code === "KeyN") { e.preventDefault(); save(row, "noise", ""); }
    else if (e.altKey && e.code === "KeyU") { e.preventDefault(); save(row, "unclear", ""); }
  });
  const button = (text, cls, title, fn) => { const b = PC.el("button", { class: cls, title }, text); b.addEventListener("click", fn); return b; };
  row.clear = button("Clear label", "", "Remove the label", () => save(row, null, ""));
  const recognized = item.text
    ? PC.el("div", { class: "muted small" }, "recognized: ", PC.el("q", {}, item.text))
    : PC.el("div", { class: "muted small" }, "recognized nothing");
  row.node = PC.el("div", { class: "utterance" },
    row.play,
    PC.el("div", { class: "body" },
      PC.el("div", { class: "row" }, PC.el("span", { class: "muted small" }, meta(item)), row.badge),
      recognized,
      row.input,
      PC.el("div", { class: "row" },
        button("✓ Save", "primary", "Transcript is right (as typed) – Enter", () => accept(row)),
        button("Noise", "", "No speech, or the robot's own voice – Alt+N", () => save(row, "noise", "")),
        button("Unclear", "", "Speech, but not understandable – Alt+U", () => save(row, "unclear", "")),
        row.clear,
        PC.el("a", { class: "button", href: urlFor(item) + "?download=1" }, "WAV"),
        button("Delete", "danger", "Delete the recording", () => remove(row)))));
  showLabel(row);
  return row;
}

const stats = { total: 0, labeled: 0 };     // server counts at the last load
let labeledAtLoad = new Set();             // ids that had a label at the last load

// server counts plus what was labeled or cleared on this page since
function updateCounts() {
  const delta = rows.filter((r) => !!r.item.label !== labeledAtLoad.has(r.item.id))
    .reduce((sum, r) => sum + (r.item.label ? 1 : -1), 0);
  document.getElementById("counts").textContent = `${stats.total} recordings · ${stats.labeled + delta} labeled`;
}

function notice(data) {
  const box = document.getElementById("notice");
  let text = "";
  if (!data.enabled) text = "The speech archive is not configured: set picrawler_speech_record: true in Ansible and deploy.";
  else if (data.sensor !== "online") text = "The speech sensor is offline, nothing is being recorded right now.";
  else if (data.recording === false) text = "The speech sensor runs without record_dir: new utterances are not archived.";
  box.textContent = text;
  box.classList.toggle("hidden", !text);
}

async function load(append = false) {
  if (!append) offset = 0;
  try {
    const data = await PC.api("GET", `/api/utterances?filter=${filter}&offset=${offset}&limit=${PAGE}`);
    notice(data);
    if (!append) {
      list.textContent = "";
      rows = [];
      labeledAtLoad = new Set();
      Object.assign(stats, { total: data.total, labeled: data.labeled });
    }
    for (const item of data.items) {
      if (item.label) labeledAtLoad.add(item.id);
      const row = makeRow(item);
      rows.push(row);
      list.append(row.node);
    }
    offset += data.items.length;
    more.classList.toggle("hidden", offset >= data.matching);
    const empty = document.getElementById("empty");
    empty.textContent = filter === "unlabeled" && data.total ? "Everything is labeled." : "No recordings.";
    empty.classList.toggle("hidden", rows.length > 0);
    updateCounts();
  } catch (err) {
    PC.toast("Speech: " + err.message, true);
  }
}

more.addEventListener("click", () => load(true));
for (const b of document.querySelectorAll("#filters button")) {
  b.addEventListener("click", () => {
    filter = b.dataset.filter;
    for (const o of document.querySelectorAll("#filters button")) o.classList.toggle("selected", o === b);
    load();
  });
}

PC.init("speech").then(() => load());
