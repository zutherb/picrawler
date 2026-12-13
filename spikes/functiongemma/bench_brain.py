#!/usr/bin/env python3
"""The agent's FunctionGemmaBrain (services/agent/functiongemma.py) on the Pi.

Runs the real brain code (cached prefix, fixed replies, second pass only
for results that need words) against bench_agent.FakeWorld, so the robot
does not move. Test sets: the 20 bench commands (close to the training
templates) and the fresh ones (fresh_cases.py, worded differently).

With --missions (a round 5 model): the mission tools are in the prompt as
on the robot with missions = true, missions are started on a stub that
only records them, and FRESH3 (missions in other words) is run too. load_s
then includes prefilling the ~850-token prompt once; median_s per set is
what a command costs. Compare with a run of the round 4 model without
--missions for the price of the longer prompt.

With --whisper, every command is spoken by the robot's Piper voice with
the wake word in front ("Krabbler, ..."), transcribed by whisper-server
through services/sensor_speech/asr.py (padding, prompt) and the wake word
is stripped by the agent's own code; the brain gets the rest, as from the
microphone. A clean synthetic voice, so read the errors as a lower bound.

With --cases, the commands a real person spoke (record_commands.py, whisper
already done) are used instead of the built-in sets.

    PICRAWLER_SRC=<repo> python bench_brain.py --model fg.litertlm --cache-dir /tmp/fg-cache \
        [--whisper http://127.0.0.1:8082/inference] [--missions] > report.json
"""
import argparse
import json
import os
import sys
import tempfile
import time
import types

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.environ.get("PICRAWLER_SRC", os.path.join(HERE, "..", ".."))
sys.path.insert(0, SRC)
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "agent"))

from bench_agent import CASES, FakeWorld, score  # noqa: E402
from fresh_cases import FRESH, FRESH2, FRESH3  # noqa: E402
from services.agent.agent import Agent  # noqa: E402
from services.agent.functiongemma import REPLIES, FunctionGemmaBrain  # noqa: E402
from services.agent.tools import build_tools  # noqa: E402


ROOMS = ["Küche", "Wohnzimmer", "Schlafzimmer", "Bad", "Flur", "Büro", "Kinderzimmer", "Esszimmer"]


class MissionWorld(FakeWorld):
    """FakeWorld with what the mission tools ask: a snapshot and known rooms."""

    rooms = {"rooms": [{"name": n} for n in ROOMS], "current": "Flur", "usable": True}

    def snapshot(self):
        return types.SimpleNamespace(now=time.monotonic())

    def room_names(self):
        return list(ROOMS)

    def name_room(self, name):
        pass


class StubRunner:
    """Accepts every mission and runs none (the robot does not move)."""

    name = None

    def start(self, mission, world, now):
        self.name = mission.name
        return None

    def cancel(self, reason="cancelled"):
        return True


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


def load_voice(paths):
    """record_commands.py rows -> (task, expected, heard, command); lists of allowed values become sets."""
    cases = []
    for path in paths:
        with open(path, encoding="utf-8") as fh:
            for line in fh:
                row = json.loads(line)
                expected = [(tool, {k: set(v) for k, v in args.items()}) for tool, args in row["expected"]]
                cases.append((row["task"], expected, row["heard"], row["command"] or None))
    return cases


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
    parser.add_argument("--cases", nargs="+", help="voice files from record_commands.py instead of the built-in sets")
    parser.add_argument("--missions", action="store_true", help="mission tools in the prompt (round 5 models)")
    parser.add_argument("--info", action="store_true",
                        help="calculate/current_time/weather in the prompt (de-round6, en-round2): info test set")
    parser.add_argument("--lang", default="de", choices=["de", "en"], help="prompt, replies and test sets")
    args = parser.parse_args()

    calls = []
    t0 = time.monotonic()
    tools = build_tools(MissionWorld(), runner=StubRunner()) if args.missions else build_tools(FakeWorld())
    brain = FunctionGemmaBrain(args.model, recording(tools, calls), cache_dir=args.cache_dir, chat=args.chat,
                               min_score=None if args.no_check else args.min_score, missions=args.missions,
                               info=args.info, language=args.lang)
    not_sure = REPLIES[args.lang]["not_sure"]
    load_s = time.monotonic() - t0
    transcribe = transcriber(args.whisper, args.piper, args.voice, args.prompt, args.wake_word) if args.whisper else None

    report = {"model": os.path.basename(args.model), "load_s": round(load_s, 2), "whisper": bool(transcribe),
              "missions": args.missions, "info": args.info, "lang": args.lang,
              "prompt": args.prompt if transcribe else None, "sets": {}}
    from evaluate import comparable, remapped
    if args.cases:
        sets = [("voice", load_voice(args.cases))]
    elif args.lang == "en":
        from fresh_cases_en import BENCH_EN, FRESH2_EN, FRESH_EN, INFO_EN, INFO_REMAP, MISSIONS_EN
        remap = INFO_REMAP if args.info else {}
        sets = [("bench_en", remapped(BENCH_EN, remap)), ("fresh_en", remapped(FRESH_EN, remap)),
                ("fresh2_en", FRESH2_EN)] + ([("missions_en", MISSIONS_EN)] if args.missions else []) \
            + ([("info_en", INFO_EN)] if args.info else [])
    else:
        from fresh_cases import INFO_DE, INFO_REMAP
        remap = INFO_REMAP if args.info else {}
        sets = [("bench", remapped(CASES, remap)), ("fresh", FRESH), ("fresh2", FRESH2)] \
            + ([("fresh3", FRESH3)] if args.missions else []) + ([("info", INFO_DE)] if args.info else [])
    for set_name, cases in sets:
        rows = []
        for case in cases:
            text, expected = case[:2]
            if len(case) > 2:               # recorded: whisper already ran on the Mac
                heard, command = case[2:]
            else:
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
                   "seconds": round(seconds, 2), "score": brain.last_score, "held_back": reply == not_sure}
            row.update(score(expected, comparable(row["calls"])))
            rows.append(row)
            print(json.dumps(row, ensure_ascii=False), file=sys.stderr, flush=True)
        tool = [r for r, c in zip(rows, cases) if c[1]]
        chat = [r for r, c in zip(rows, cases) if not c[1]]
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
