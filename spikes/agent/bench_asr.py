#!/usr/bin/env python3
"""Spike M-A1b: whisper.cpp "base" vs "small" for German, and Piper timing.

Test audio is synthesized with the robot's own Piper voice (thorsten, de_DE),
resampled to 16 kHz mono with ffmpeg, and optionally mixed with white noise
(stands in for servo noise; real voices and a real room are harder, so read
the error rates as a lower bound). Each clip goes to one or more
whisper-server URLs exactly like services/sensor_speech/asr.py sends it.

Output: one JSON line per server with word error rate and latency, plus one
line with Piper's synthesis time per reply.
"""
import argparse
import io
import json
import os
import re
import subprocess
import sys
import tempfile
import time
import wave

sys.path.insert(0, os.environ.get("PICRAWLER_SRC", "/opt/picrawler/src"))

from services.sensor_speech.asr import WhisperServer  # noqa: E402

COMMANDS = [
    "Krabbler, lauf zwei Schritte nach vorne.",
    "Roboter, dreh dich nach links.",
    "Setz dich hin.",
    "Such die Katze.",
    "Was siehst du gerade?",
    "Wie weit ist das nächste Hindernis?",
    "Stopp!",
    "Mach ein paar Liegestütze.",
    "Geh drei Schritte zurück und wink dann.",
    "Krabbler, finde einen Ball im Wohnzimmer.",
]
# typical agent replies, for Piper's synthesis time
REPLIES = [
    "Okay.",
    "Ich bin zwei Schritte nach vorne gelaufen.",
    "Ich sehe eine Katze links von mir, mittelweit entfernt, und eine Person weiter hinten.",
]


NUMBERS = {"eins": "1", "zwei": "2", "drei": "3", "vier": "4", "fünf": "5"}
SAME = {"stop": "stopp", "crawler": "krabbler"}     # spellings that mean the same command


def words(text):
    text = text.lower().replace("ß", "ss")
    out = []
    for w in re.findall(r"[a-zäöü0-9]+", text):
        w = SAME.get(w, w)
        out.append(NUMBERS.get(w, w))
    return out


def wer(ref, hyp):
    r, h = words(ref), words(hyp)
    d = list(range(len(h) + 1))
    for i in range(1, len(r) + 1):
        prev, d[0] = d[0], i
        for j in range(1, len(h) + 1):
            cur = d[j]
            d[j] = min(d[j] + 1, d[j - 1] + 1, prev + (r[i - 1] != h[j - 1]))
            prev = cur
    return d[len(h)], len(r)


def piper(binary, model, text, path):
    t0 = time.monotonic()
    subprocess.run([binary, "--model", model, "--output_file", path], input=text.encode(),
                   check=True, capture_output=True, timeout=60)
    return time.monotonic() - t0


def to_16k(src, noise_db):
    """ffmpeg: 16 kHz mono s16 WAV bytes; with noise_db, white noise at that
    level below full scale is mixed in."""
    cmd = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-i", src]
    if noise_db is not None:
        amp = 10 ** (-noise_db / 20)
        cmd += ["-filter_complex",
                "anoisesrc=color=white:amplitude=%f:sample_rate=16000[n];[0:a]aresample=16000[s];"
                "[s][n]amix=inputs=2:duration=first:normalize=0" % amp]
    # to a file, not a pipe: a piped WAV has no length in its header and
    # whisper.cpp then reads zero samples
    out = src[:-4] + "-16k.wav"
    cmd += ["-ar", "16000", "-ac", "1", "-sample_fmt", "s16", "-y", out]
    subprocess.run(cmd, check=True, capture_output=True, timeout=30)
    with open(out, "rb") as f:
        return f.read()


def duration_s(wav_bytes):
    with wave.open(io.BytesIO(wav_bytes)) as w:
        return w.getnframes() / w.getframerate()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--server", action="append", required=True, metavar="NAME=URL",
                        help="whisper-server, e.g. base=http://127.0.0.1:8082/inference (repeatable)")
    parser.add_argument("--piper", default="/opt/picrawler/piper/piper")
    parser.add_argument("--voice", default="/var/lib/picrawler/speech/de_DE-thorsten-medium.onnx")
    parser.add_argument("--noise-db", type=float, action="append", default=None,
                        help="also test with white noise this many dB below full scale (repeatable)")
    args = parser.parse_args()

    servers = [s.split("=", 1) for s in args.server]
    noise_levels = [None] + (args.noise_db or [])
    tmp = tempfile.mkdtemp(prefix="asr-")
    clips = []
    for i, text in enumerate(COMMANDS):
        path = os.path.join(tmp, "c%02d.wav" % i)
        piper(args.piper, args.voice, text, path)
        for noise in noise_levels:
            clips.append((text, noise, to_16k(path, noise)))

    tts = []
    for text in REPLIES:
        path = os.path.join(tmp, "reply.wav")
        seconds = piper(args.piper, args.voice, text, path)
        with wave.open(path) as w:
            audio_s = w.getnframes() / w.getframerate()
        tts.append({"text": text, "synth_s": round(seconds, 2), "audio_s": round(audio_s, 2)})
    print(json.dumps({"piper": tts}, ensure_ascii=False))

    for name, url in servers:
        asr = WhisperServer(url, "de", timeout=120)
        asr.transcribe(clips[0][2])                       # warm-up
        for noise in noise_levels:
            errors = total = 0
            latencies, rows = [], []
            for text, n, wav in clips:
                if n != noise:
                    continue
                t0 = time.monotonic()
                hyp = asr.transcribe(wav)
                latencies.append(time.monotonic() - t0)
                e, t = wer(text, hyp)
                errors, total = errors + e, total + t
                rows.append({"ref": text, "hyp": hyp, "errors": e, "audio_s": round(duration_s(wav), 2),
                             "latency_s": round(latencies[-1], 2)})
            latencies.sort()
            print(json.dumps({
                "server": name, "noise_db": noise, "wer": round(errors / total, 3),
                "sentences_perfect": "%d/%d" % (sum(r["errors"] == 0 for r in rows), len(rows)),
                "median_latency_s": round(latencies[len(latencies) // 2], 2),
                "max_latency_s": round(latencies[-1], 2), "rows": rows,
            }, ensure_ascii=False))


if __name__ == "__main__":
    main()
