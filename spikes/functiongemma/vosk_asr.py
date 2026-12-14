#!/usr/bin/env python3
"""Vosk (Kaldi) instead of whisper for the recorded commands.

whisper base on the Pi mishears command words ("Preischritte" for "drei
Schritte"); whisper small hears them but takes several seconds. Vosk's
small German model (~45 MB) is fast, and it can be limited to a word list,
so it can only hear words the command model knows.

    python vosk_asr.py vocab        # word list -> services/sensor_speech/vosk_words_de.json
    python vosk_asr.py transcribe --model vosk-model-small-de-0.15 \\
        --cases work/voice/<stamp>.jsonl --words ../../services/sensor_speech/vosk_words_de.json \
        --out work/voice/<stamp>-vosk.jsonl

`vocab` takes the user turns of gen_data.py with the second-author phrasings
but without the whisper transcripts (their mishearings would become words).
`transcribe` re-runs every recorded clip of a record_commands.py file and
writes the same format with "heard" and "command" replaced, for
bench_brain.py --cases. Needs `pip install vosk` and a model from
https://alphacephei.com/vosk/models.
"""
import argparse
import json
import os
import re
import subprocess
import sys
import tempfile
import time
import wave

HERE = os.path.dirname(os.path.abspath(__file__))
WAKE_WORDS = ["krabbler", "krabbeler", "picrawler", "roboter"]


def vocab(args):
    with tempfile.TemporaryDirectory() as tmp:
        data = os.path.join(tmp, "data.jsonl")
        subprocess.run([sys.executable, os.path.join(HERE, "gen_data.py"), "--n", str(args.n),
                        "--llm", os.path.join(HERE, "data", "llm_phrases.jsonl"), "--out", data], check=True,
                       stdout=subprocess.DEVNULL)
        # questions the keyword brain answers that the training phrases lack
        words = set(WAKE_WORDS) | {"uhrzeit"}
        with open(data, encoding="utf-8") as fh:
            for line in fh:
                for m in json.loads(line)["messages"]:
                    if m["role"] == "user":
                        words.update(re.findall(r"[a-zäöüß]+", m["content"].lower()))
    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump(sorted(words), fh, ensure_ascii=False, indent=0)
    print("%d words -> %s" % (len(words), args.out))


def recognize(model, path, grammar=None):
    from vosk import KaldiRecognizer
    with wave.open(path, "rb") as w:
        rec = KaldiRecognizer(model, w.getframerate(), grammar) if grammar else KaldiRecognizer(model, w.getframerate())
        while True:
            data = w.readframes(4000)
            if not data:
                break
            rec.AcceptWaveform(data)
    return json.loads(rec.FinalResult())["text"].replace("[unk]", " ").split()


def transcribe(args):
    from vosk import Model, SetLogLevel
    SetLogLevel(-1)
    sys.path.insert(0, os.environ.get("PICRAWLER_SRC", os.path.join(HERE, "..", "..")))
    from services.agent.agent import Agent
    agent = Agent(lambda *a: None, [], world=object())
    t = time.monotonic()
    model = Model(args.model)
    print("model loaded in %.1f s" % (time.monotonic() - t), file=sys.stderr)
    grammar = None
    if args.words:
        with open(args.words, encoding="utf-8") as fh:
            grammar = json.dumps(json.load(fh) + ["[unk]"], ensure_ascii=False)
    base = os.path.dirname(os.path.abspath(args.cases))
    rows = [json.loads(line) for line in open(args.cases, encoding="utf-8")]
    times = []
    with open(args.out, "w", encoding="utf-8") as out:
        for row in rows:
            wav = row["wav"] if os.path.isabs(row["wav"]) else os.path.join(args.wav_root or HERE, row["wav"])
            if not os.path.exists(wav):
                wav = os.path.join(base, os.path.basename(os.path.dirname(row["wav"])), os.path.basename(row["wav"]))
            t = time.monotonic()
            heard = " ".join(recognize(model, wav, grammar))
            times.append(time.monotonic() - t)
            command = agent.strip_wake_word(heard)
            print("%.2fs  %-45s | %s" % (times[-1], row["heard"][:45], heard), file=sys.stderr, flush=True)
            out.write(json.dumps(dict(row, heard=heard, command=command or None, asr="vosk"),
                                 ensure_ascii=False) + "\n")
    times.sort()
    found = sum(1 for line in open(args.out, encoding="utf-8") if json.loads(line)["command"])
    print(json.dumps({"clips": len(times), "median_s": round(times[len(times) // 2], 3),
                      "max_s": round(times[-1], 3), "wake_word_found": found, "grammar": bool(grammar)}))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("vocab")
    p.add_argument("--out", default=os.path.join(HERE, "..", "..", "services", "sensor_speech", "vosk_words_de.json"))
    p.add_argument("--n", type=int, default=7000)
    p = sub.add_parser("transcribe")
    p.add_argument("--model", required=True)
    p.add_argument("--cases", required=True, help="record_commands.py output")
    p.add_argument("--words", help="word list from `vocab`; without it Vosk recognizes freely")
    p.add_argument("--wav-root", help="folder the WAV paths are relative to (default: this folder)")
    p.add_argument("--out", required=True)
    args = parser.parse_args()
    vocab(args) if args.cmd == "vocab" else transcribe(args)


if __name__ == "__main__":
    main()
