#!/usr/bin/env python3
"""Room talk through the speech path: does it wake or move the robot?

    python chatter_test.py --model vosk-model-small-de-0.15 \\
        --grammar ../../services/sensor_speech/vosk_grammar_de.json --out work/chatter/grammar.jsonl

Speaks every line of data/chatter_de.txt with the macOS German voices in
turn (`say`, 16 kHz WAV under work/chatter/), transcribes it with the
speech sensor's VoskAsr and the agent's wake word check, and writes rows
in record_commands.py's format with no expected calls, so
`bench_brain.py --cases` counts every call the model makes as wrong.
Prints how many lines woke the robot, per section.
"""
import argparse
import json
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.environ.get("PICRAWLER_SRC", os.path.join(HERE, "..", "..")))
VOICES = ["Anna", "Eddy (German (Germany))", "Flo (German (Germany))", "Grandma (German (Germany))",
          "Grandpa (German (Germany))", "Reed (German (Germany))", "Rocko (German (Germany))",
          "Sandy (German (Germany))", "Shelley (German (Germany))"]


def lines(path):
    section = None
    for line in open(path, encoding="utf-8"):
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("["):
            section = line.strip("[]")
            continue
        yield section, line


def speak(text, voice, wav):
    if os.path.exists(wav):
        return
    aiff = wav + ".aiff"
    subprocess.run(["say", "-v", voice, "-o", aiff, text], check=True)
    subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-i", aiff, "-ar", "16000", "-ac", "1", wav], check=True)
    os.remove(aiff)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", required=True, help="Vosk model folder")
    parser.add_argument("--grammar", help="vosk_words file (words or sentences); none = free recognition")
    parser.add_argument("--lines", default=os.path.join(HERE, "data", "chatter_de.txt"))
    parser.add_argument("--wav-dir", default=os.path.join(HERE, "work", "chatter"))
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    from services.agent.agent import Agent
    from services.sensor_speech.asr import VoskAsr, load_words
    agent = Agent(lambda *a: None, [], world=object())
    asr = VoskAsr(args.model, load_words(args.grammar) if args.grammar else None)
    os.makedirs(args.wav_dir, exist_ok=True)
    woke = {}
    with open(args.out, "w", encoding="utf-8") as out:
        for i, (section, text) in enumerate(lines(args.lines)):
            wav = os.path.join(args.wav_dir, "%03d.wav" % i)
            speak(text, VOICES[i % len(VOICES)], wav)
            heard = asr.transcribe(open(wav, "rb").read())
            command = agent.strip_wake_word(heard)
            n, total = woke.get(section, (0, 0))
            woke[section] = (n + bool(command), total + 1)
            if command:
                print("%-6s woke: %-45s | %s" % (section, text[:45], heard), file=sys.stderr)
            out.write(json.dumps({"task": "[%s] %s" % (section, text), "expected": [], "heard": heard,
                                  "command": command or None, "wav": os.path.relpath(wav, HERE),
                                  "section": section}, ensure_ascii=False) + "\n")
    print(json.dumps({s: "%d/%d woke" % v for s, v in woke.items()}))


if __name__ == "__main__":
    main()
