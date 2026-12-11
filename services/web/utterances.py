"""Archived utterances of the speech sensor, for listening and labelling.

The speech sensor writes <root>/<YYYY-MM-DD>/<HHMMSS-mmm>.wav + .json
(services/sensor_speech/monitor.py, with record_dir set). This page adds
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
VERDICTS = ("ok", "fixed", "noise", "unclear")
FILTERS = ("all", "unlabeled", "labeled")
MAX_TEXT = 500
FILE_MODE = 0o660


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
        keys = ("text", "asr", "language", "duration_s", "asr_s", "ts", "peak_db", "noise_db")
        item = {k: meta.get(k) for k in keys}
        item.update(id=utt_id, size=size, label=read_json(base + ".label.json"))
        return item

    def wav_path(self, utt_id):
        path = self._base(utt_id) + ".wav"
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
        for ext in (".wav", ".json", ".label.json"):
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
                lines.append(json.dumps({"audio": audio, "text": label.get("text", ""), "verdict": label["verdict"],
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
        with open(base + ".wav", "wb") as fh:
            fh.write(out.getvalue())
        with open(base + ".json", "w", encoding="utf-8") as fh:
            json.dump({"text": text, "asr": "fake", "language": "de", "duration_s": round(len(samples) / 16000, 2),
                       "asr_s": 0.2, "ts": ts, "peak_db": -21.0, "noise_db": -60.0}, fh)
        if label:
            with open(base + ".label.json", "w", encoding="utf-8") as fh:
                json.dump(dict(label, user="demo", ts=ts + 60), fh)
