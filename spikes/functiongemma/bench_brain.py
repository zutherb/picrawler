#!/usr/bin/env python3
"""The agent's FunctionGemmaBrain (services/agent/functiongemma.py) on the Pi.

Runs the real brain code (cached prefix, fixed replies, second pass only
for results that need words) against bench_agent.FakeWorld, so the robot
does not move. Two test sets: the 20 bench commands (close to the training
templates) and the 50 fresh ones (fresh_cases.py, worded differently).

With --whisper, every command is spoken by the robot's Piper voice with
the wake word in front ("Krabbler, ..."), transcribed by whisper-server
through services/sensor_speech/asr.py (padding, prompt) and the wake word
is stripped by the agent's own code; the brain gets the rest, as from the
microphone. A clean synthetic voice, so read the errors as a lower bound.

    PICRAWLER_SRC=<repo> python bench_brain.py --model fg.litertlm --cache-dir /tmp/fg-cache \
        [--whisper http://127.0.0.1:8082/inference]
"""
import argparse
import json
import os
import sys
import tempfile
import time

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.environ.get("PICRAWLER_SRC", os.path.join(HERE, "..", ".."))
sys.path.insert(0, SRC)
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "agent"))

from bench_agent import CASES, FakeWorld, score  # noqa: E402
from fresh_cases import FRESH, FRESH2  # noqa: E402
from services.agent.agent import Agent  # noqa: E402
from services.agent.functiongemma import NOT_SURE, FunctionGemmaBrain  # noqa: E402
from services.agent.tools import build_tools  # noqa: E402


def recording(tools, calls):
    out = []
    for fn in tools:
        def wrapper(*args, _fn=fn, **kwargs):
            calls.append((_fn.__name__, kwargs))
            return _fn(*args, **kwargs)
        wrapper.__name__ = fn.__name__
        out.append(wrapper)
    return out


def transcriber(url, piper, voice, prompt, wake_word):
    from bench_asr import piper as speak, to_16k
    from services.sensor_speech.asr import WhisperServer
    asr = WhisperServer(url, "de", timeout=120, prompt=prompt)
    agent = Agent(lambda *a: None, [], world=FakeWorld())
    tmp = tempfile.mkdtemp(prefix="fg-asr-")

    def transcribe(text):
        """(whisper's text, command after the wake word or None)"""
        path = os.path.join(tmp, "c.wav")
        speak(piper, voice, "%s, %s" % (wake_word, text), path)
        heard = asr.transcribe(to_16k(path, None)).strip()
        return heard, agent.strip_wake_word(heard)
    return transcribe


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", required=True)
    parser.add_argument("--cache-dir")
    parser.add_argument("--chat", default="self", choices=["self", "next"])
    parser.add_argument("--min-score", type=float, default=-0.3, help="confidence check before movements")
    parser.add_argument("--no-check", action="store_true", help="never check confidence")
    parser.add_argument("--whisper", help="whisper-server URL; speak each command with Piper first")
    parser.add_argument("--piper", default="/opt/picrawler/piper/piper")
    parser.add_argument("--voice", default="/var/lib/picrawler/speech/de_DE-thorsten-medium.onnx")
    parser.add_argument("--prompt", default="Krabbler, PiCrawler, Roboter.", help="whisper prompt ('' for none)")
    parser.add_argument("--wake-word", default="Krabbler")
    args = parser.parse_args()

    calls = []
    t0 = time.monotonic()
    brain = FunctionGemmaBrain(args.model, recording(build_tools(FakeWorld()), calls), cache_dir=args.cache_dir,
                               chat=args.chat, min_score=None if args.no_check else args.min_score)
    load_s = time.monotonic() - t0
    transcribe = transcriber(args.whisper, args.piper, args.voice, args.prompt, args.wake_word) if args.whisper else None

    report = {"model": os.path.basename(args.model), "load_s": round(load_s, 2), "whisper": bool(transcribe),
              "prompt": args.prompt if transcribe else None, "sets": {}}
    for set_name, cases in (("bench", CASES), ("fresh", FRESH), ("fresh2", FRESH2)):
        rows = []
        for text, expected in cases:
            heard, command = transcribe(text) if transcribe else (text, text)
            del calls[:]
            t = time.monotonic()
            if command is None:
                reply = "<wake word not heard>"
            else:
                try:
                    reply = brain.ask(command)
                except Exception as e:      # BrainUnavailable with chat="next"
                    reply = "<%s>" % e
            seconds = time.monotonic() - t
            row = {"request": text, "heard": heard, "command": command, "calls": list(calls), "reply": reply,
                   "seconds": round(seconds, 2), "score": brain.last_score, "held_back": reply == NOT_SURE}
            row.update(score(expected, row["calls"]))
            rows.append(row)
            print(json.dumps(row, ensure_ascii=False), file=sys.stderr, flush=True)
        tool = [r for r, (_, e) in zip(rows, cases) if e]
        chat = [r for r, (_, e) in zip(rows, cases) if not e]
        times = sorted(r["seconds"] for r in rows)
        report["sets"][set_name] = {
            "wake_word_missed": sum(r["command"] is None for r in rows),
            "held_back": sum(r["held_back"] for r in rows),
            "wrong_calls_run": sum(bool(r["calls"]) and not r["hit"] for r in rows),
            "tool_cases_hit": "%d/%d" % (sum(r["hit"] for r in tool), len(tool)),
            "no_tool_cases_hit": "%d/%d" % (sum(r["hit"] for r in chat), len(chat)),
            "exact": "%d/%d" % (sum(r["exact"] for r in rows), len(rows)),
            "median_s": times[len(times) // 2], "max_s": times[-1], "rows": rows}
    brain.close()
    print(json.dumps(report, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
