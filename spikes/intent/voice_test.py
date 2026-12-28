#!/usr/bin/env python3
"""The test commands spoken by a Piper voice (e.g. the clone of
spikes/voiceclone) and heard by the robot's Vosk with its sentence grammar.

    V=../functiongemma/.venv-voice/bin/python; L=../functiongemma/.venv-litert/bin/python
    $V voice_test.py speak --lang de --voice <voice>.onnx --out work/spoken/de
    $L voice_test.py hear --lang de --out work/spoken/de     # writes work/spoken/de/heard.jsonl
    $L evaluate.py --heard work/spoken/*/heard.jsonl ...      # both models on the same transcripts

"Roboter, " / "Robot, " is said first, as to the robot; without it (Vosk did
not hear it) the agent does not react. Synthetic speech finds weak spots;
decisions between models need real recordings (../voiceclone/README.md).
Work files only: neither the voice nor the audio is published.
"""
import argparse
import json
import os
import sys
import wave

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..", "..")
WAKE = {"de": "Roboter", "en": "Robot"}
VOSK = {"de": "vosk-model-small-de-0.15", "en": "vosk-model-small-en-us-0.15"}


def rows(lang):
    """Test commands; the voice and chatter sets have their own recordings."""
    for line in open(os.path.join(HERE, "work", "tests.jsonl"), encoding="utf-8"):
        row = json.loads(line)
        if row["lang"] == lang and not row["set"].startswith(("voice", "chatter")):
            yield row


def speak(args):
    from piper_tts import PiperVoice
    voice = PiperVoice.load(args.voice)
    os.makedirs(args.out, exist_ok=True)
    n = 0
    for row in rows(args.lang):
        with wave.open(os.path.join(args.out, "%s-%03d.wav" % (row["set"], row["i"])), "wb") as f:
            voice.synthesize_wav("%s, %s" % (WAKE[args.lang], row["text"]), f)
        n += 1
    print("%d sentences -> %s" % (n, args.out))


def hear(args):
    sys.path.insert(0, ROOT)
    from services.agent.agent import Agent
    from services.sensor_speech.asr import VoskAsr, load_words
    agent = Agent(lambda *a: None, [], {"language": args.lang})
    asr = VoskAsr(os.path.join(HERE, "..", "functiongemma", "work", "vosk", VOSK[args.lang]),
                  load_words(os.path.join(ROOT, "services", "sensor_speech", "vosk_grammar_%s.json" % args.lang)))
    n = woke = 0
    with open(os.path.join(args.out, "heard.jsonl"), "w", encoding="utf-8") as out:
        for row in rows(args.lang):
            with open(os.path.join(args.out, "%s-%03d.wav" % (row["set"], row["i"])), "rb") as f:
                heard = asr.transcribe(f.read())
            command = agent.strip_wake_word(heard)
            out.write(json.dumps(dict(row, heard=heard, command=command), ensure_ascii=False) + "\n")
            n += 1
            woke += command is not None
    print("%d sentences, wake word heard in %d -> %s" % (n, woke, args.out))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("step", choices=["speak", "hear"])
    parser.add_argument("--lang", required=True, choices=["de", "en"])
    parser.add_argument("--voice", help="speak: Piper .onnx")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    (speak if args.step == "speak" else hear)(args)


if __name__ == "__main__":
    main()
