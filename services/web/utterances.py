"""Archived utterances of the speech sensor, for listening and labelling.

The speech sensor writes <root>/<YYYY-MM-DD>/<HHMMSS-mmm>.wav + .json
(services/sensor_speech/monitor.py, with record_dir set); with several
microphones also <HHMMSS-mmm>.<mic>.wav per microphone, and the JSON lists
what each one heard ("mics": [{mic, text, conf, snr_db}], "mic": the one
chosen). mic_stats() compares them against the labels. This page adds
<HHMMSS-mmm>.label.json with what was really said:

    {"verdict": "ok" | "fixed" | "noise" | "unclear", "text", "user", "ts"}

ok: the transcript was right, fixed: `text` is the corrected transcript,
noise: no speech (or the robot's own voice), unclear: not even a human
can tell. The files stay together, so copying the folder (or the ZIP from
export()) carries audio, transcript and label.

No networking here; the web user reads and writes through its membership
in the speech sensor's group (the folders are setgid 2770).
"""
import json
import os
import re
import time
import zipfile

ID = re.compile(r"^(\d{4}-\d{2}-\d{2})/(\d{6}-\d{3})$")
DAY = re.compile(r"^\d{4}-\d{2}-\d{2}$")
NAME = re.compile(r"^(\d{6}-\d{3})\.wav$")
MIC = re.compile(r"^[a-z0-9_-]{1,16}$")
VERDICTS = ("ok", "fixed", "noise", "unclear")
FILTERS = ("all", "unlabeled", "labeled")
MAX_TEXT = 500
FILE_MODE = 0o660


def norm(text):
    """Words only, lower case: how transcripts and labels are compared."""
    return " ".join(re.findall(r"[\w']+", str(text or "").lower()))


class UtteranceError(Exception):

    def __init__(self, status, message):
        super().__init__(message)
        self.status = status


def read_json(path):
    try:
        with open(path, encoding="utf-8") as fh:
            data = json.load(fh)
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


class UtteranceStore:

    def __init__(self, root, wall=time.time):
        self.root = root
        self.wall = wall

    @property
    def enabled(self):
        return bool(self.root)

    def _base(self, utt_id):
        m = ID.match(utt_id or "")
        if not self.root or not m:
            raise UtteranceError(404, "no such utterance")
        return os.path.join(self.root, m.group(1), m.group(2))

    def _ids(self):
        """[(id, labeled)] newest first, from directory listings only."""
        if not self.root or not os.path.isdir(self.root):
            return []
        found = []
        try:
            days = os.listdir(self.root)
        except PermissionError:
            raise UtteranceError(503, "the web service may not read %s (it needs the speech "
                                      "sensor's group, base role)" % self.root) from None
        for day in sorted((d for d in days if DAY.match(d)), reverse=True):
            folder = os.path.join(self.root, day)
            try:
                names = set(os.listdir(folder))
            except OSError:
                continue
            for name in sorted(names, reverse=True):
                m = NAME.match(name)
                if m and self._nonempty(os.path.join(folder, name)):
                    found.append(("%s/%s" % (day, m.group(1)), m.group(1) + ".label.json" in names))
        return found

    @staticmethod
    def _nonempty(path):
        """False for a WAV cut off by a crash (0 bytes or just a header)."""
        try:
            return os.path.getsize(path) > 44
        except OSError:
            return False

    def list(self, which="all", offset=0, limit=50):
        """One page of utterances plus counts; `which` filters on the label."""
        if which not in FILTERS:
            raise UtteranceError(400, "filter must be one of %s" % ", ".join(FILTERS))
        ids = self._ids()
        labeled = sum(1 for _, has in ids if has)
        chosen = [i for i, has in ids if which == "all" or has == (which == "labeled")]
        page = chosen[max(0, offset):max(0, offset) + max(1, min(limit, 200))]
        return {"items": [self.get(i) for i in page], "total": len(ids), "labeled": labeled,
                "matching": len(chosen), "offset": offset}

    def get(self, utt_id):
        base = self._base(utt_id)
        if not os.path.isfile(base + ".wav"):
            raise UtteranceError(404, "no such utterance")
        meta = read_json(base + ".json") or {}
        try:
            size = os.path.getsize(base + ".wav")
        except OSError:
            size = None
        keys = ("text", "asr", "language", "duration_s", "asr_s", "ts", "peak_db", "noise_db", "mic", "mode", "agree")
        item = {k: meta.get(k) for k in keys}
        mics = meta.get("mics") if isinstance(meta.get("mics"), list) else []
        item["mics"] = [{k: m.get(k) for k in ("mic", "text", "conf", "snr_db")} for m in mics if isinstance(m, dict)]
        item["audio"] = [m["mic"] for m in item["mics"]
                         if isinstance(m["mic"], str) and MIC.match(m["mic"]) and os.path.isfile("%s.%s.wav" % (base, m["mic"]))]
        item.update(id=utt_id, size=size, label=read_json(base + ".label.json"))
        return item

    def wav_path(self, utt_id, mic=None):
        """The chosen recording, or with `mic` that microphone's track."""
        if mic is not None and not MIC.match(mic):
            raise UtteranceError(404, "no such microphone")
        path = self._base(utt_id) + (".%s.wav" % mic if mic else ".wav")
        if not os.path.isfile(path):
            raise UtteranceError(404, "no such utterance")
        return path

    def set_label(self, utt_id, verdict, text, user):
        """Write the label; verdict None removes it. Returns the label."""
        base = self._base(utt_id)
        if not os.path.isfile(base + ".wav"):
            raise UtteranceError(404, "no such utterance")
        path = base + ".label.json"
        if verdict is None:
            try:
                os.remove(path)
            except FileNotFoundError:
                pass
            except OSError as e:
                raise UtteranceError(500, "cannot remove the label: %s" % e)
            return None
        if verdict not in VERDICTS:
            raise UtteranceError(400, "verdict must be one of %s" % ", ".join(VERDICTS))
        text = " ".join(str(text or "").split())[:MAX_TEXT]
        if verdict in ("ok", "fixed") and not text:
            raise UtteranceError(400, "a transcript is needed for %s" % verdict)
        if verdict in ("noise", "unclear"):
            text = ""
        label = {"verdict": verdict, "text": text, "user": str(user)[:64], "ts": round(self.wall(), 3)}
        tmp = path + ".tmp"
        try:
            fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, FILE_MODE)
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                os.fchmod(fh.fileno(), FILE_MODE)
                json.dump(label, fh, ensure_ascii=False, sort_keys=True)
            os.replace(tmp, path)
        except OSError as e:
            raise UtteranceError(500, "cannot write the label: %s" % e)
        return label

    def delete(self, utt_id):
        base = self._base(utt_id)
        if not os.path.isfile(base + ".wav"):
            raise UtteranceError(404, "no such utterance")
        folder, stem = os.path.split(base)
        tracks = [name[len(stem):] for name in os.listdir(folder)
                  if name.startswith(stem + ".") and name.endswith(".wav") and name.count(".") == 2]
        for ext in [".wav", ".json", ".label.json"] + tracks:
            try:
                os.remove(base + ext)
            except FileNotFoundError:
                pass
            except OSError as e:
                raise UtteranceError(500, "cannot delete: %s" % e)
        folder = os.path.dirname(base)
        try:
            if not os.listdir(folder):
                os.rmdir(folder)
        except OSError:
            pass

    def mic_stats(self):
        """How each microphone and the automatic choice did on the labeled
        utterances that have several tracks. A track counts as right when its
        words equal the label's (noise: when it heard nothing); unclear ones
        are left out. oracle: at least one microphone was right."""
        mics, policy = {}, {"n": 0, "right": 0, "oracle": 0, "agree": 0, "agree_right": 0}
        for utt_id, labeled in self._ids():
            if not labeled:
                continue
            item = self.get(utt_id)
            label = item["label"] or {}
            if len(item["mics"]) < 2 or label.get("verdict") not in ("ok", "fixed", "noise"):
                continue
            truth = "" if label["verdict"] == "noise" else norm(label.get("text") or item.get("text"))
            right = {m["mic"]: norm(m["text"]) == truth for m in item["mics"]}
            for m in item["mics"]:
                s = mics.setdefault(m["mic"], {"n": 0, "right": 0, "chosen": 0, "chosen_right": 0,
                                               "snr": [], "conf": []})
                s["n"] += 1
                s["right"] += right[m["mic"]]
                if m["mic"] == item.get("mic"):
                    s["chosen"] += 1
                    s["chosen_right"] += right[m["mic"]]
                for key, value in (("snr", m.get("snr_db")), ("conf", m.get("conf"))):
                    if isinstance(value, (int, float)):
                        s[key].append(value)
            policy["n"] += 1
            policy["right"] += right.get(item.get("mic"), False)
            policy["oracle"] += any(right.values())
            if item.get("agree"):
                policy["agree"] += 1
                policy["agree_right"] += right.get(item.get("mic"), False)
        for s in mics.values():
            for key in ("snr", "conf"):
                values = s.pop(key)
                s["mean_" + key] = round(sum(values) / len(values), 2) if values else None
        return {"mics": mics, "choice": policy}

    def export(self, fileobj):
        """ZIP of every labelled utterance: <id>.wav plus manifest.jsonl
        (one line per file: audio, transcript, verdict, recognizer text).
        Returns the number of utterances."""
        count = 0
        with zipfile.ZipFile(fileobj, "w", zipfile.ZIP_DEFLATED) as zf:
            lines = []
            for utt_id, labeled in reversed(self._ids()):      # oldest first
                if not labeled:
                    continue
                item = self.get(utt_id)
                label = item["label"] or {}
                if label.get("verdict") not in VERDICTS:
                    continue
                audio = utt_id + ".wav"
                zf.write(self._base(utt_id) + ".wav", audio, compress_type=zipfile.ZIP_STORED)
                tracks = {}
                for mic in item["audio"]:
                    tracks[mic] = "%s.%s.wav" % (utt_id, mic)
                    zf.write(self.wav_path(utt_id, mic), tracks[mic], compress_type=zipfile.ZIP_STORED)
                lines.append(json.dumps({"audio": audio, "text": label.get("text", ""), "verdict": label["verdict"],
                                         "mic": item.get("mic"), "tracks": tracks, "mics": item["mics"],
                                         "asr_text": item.get("text"), "asr": item.get("asr"),
                                         "language": item.get("language"), "duration_s": item.get("duration_s"),
                                         "ts": item.get("ts")}, ensure_ascii=False))
                count += 1
            zf.writestr("manifest.jsonl", "".join(line + "\n" for line in lines))
        return count


def make_demo(root, wall=time.time):
    """A few synthetic utterances (tones) for --fake, so the page has content."""
    import array
    import io
    import math
    import wave
    phrases = [("krabbler steh auf", None), ("krabbler geh zwei schritte vor", None), ("hallo zusammen", None),
               ("krabbler wink mal", {"verdict": "ok", "text": "krabbler wink mal"}),
               ("", None), ("krabbler such die katze", {"verdict": "fixed", "text": "krabbler such die tasse"})]
    # what the second microphone ("hat") heard, for the two-microphone view
    other = {0: ("krabbler steh auf", 0.92, 0.95, 18.0, 12.5), 1: ("krabbler geh drei schritte vor", 0.81, 0.64, 14.0, 6.0),
             3: ("roboter wink", 0.88, 0.71, 16.5, 9.0), 5: ("krabbler such die tasse", 0.62, 0.9, 8.5, 15.0)}
    now = wall()
    for i, (text, label) in enumerate(phrases):
        ts = now - 3600 * i - 17.25
        local = time.localtime(ts)
        day = os.path.join(root, time.strftime("%Y-%m-%d", local))
        os.makedirs(day, exist_ok=True)
        base = os.path.join(day, "%s-%03d" % (time.strftime("%H%M%S", local), int(ts * 1000) % 1000))
        samples = array.array("h", (int(3000 * math.sin(2 * math.pi * (220 + 40 * i) * n / 16000))
                                    for n in range(16000 + 4000 * i)))
        out = io.BytesIO()
        with wave.open(out, "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(16000)
            w.writeframes(samples.tobytes())
        meta = {"text": text, "asr": "fake", "language": "de", "duration_s": round(len(samples) / 16000, 2),
                "asr_s": 0.2, "ts": ts, "peak_db": -21.0, "noise_db": -60.0}
        if i in other:
            hat_text, usb_conf, hat_conf, usb_snr, hat_snr = other[i]
            mics = [{"mic": "usb", "text": text, "conf": usb_conf, "snr_db": usb_snr},
                    {"mic": "hat", "text": hat_text, "conf": hat_conf, "snr_db": hat_snr}]
            chosen = max(mics, key=lambda m: m["conf"])
            meta.update(mics=mics, mic=chosen["mic"], text=chosen["text"], mode="auto",
                        agree=norm(text) == norm(hat_text))
            for m in mics:
                with open("%s.%s.wav" % (base, m["mic"]), "wb") as fh:
                    fh.write(out.getvalue())
        with open(base + ".wav", "wb") as fh:
            fh.write(out.getvalue())
        with open(base + ".json", "w", encoding="utf-8") as fh:
            json.dump(meta, fh)
        if label:
            with open(base + ".label.json", "w", encoding="utf-8") as fh:
                json.dump(dict(label, user="demo", ts=ts + 60), fh)
