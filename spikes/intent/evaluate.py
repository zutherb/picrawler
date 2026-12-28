#!/usr/bin/env python3
"""KeywordBrain vs IntentBrain on commands they were not built from.

Sets: the fresh cases (worded unlike the generator templates, de + en,
missions and info questions), the real-voice recordings through Vosk
(data/voice1_*.jsonl, the command after the wake word) and room talk
(data/chatter_de.txt as written and as Vosk heard it, every call wrong).
Each request goes the agent's way: the mission rules first, then ask().
Tools run against bench_agent.FakeWorld and a stub mission runner, the
robot does not move.

    .venv/bin/python evaluate.py --model work/intent.npz [--threshold 0.6] [--rows] > work/eval.json
"""
import argparse
import glob
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
FG = os.path.join(HERE, "..", "functiongemma")
sys.path[:0] = [os.path.join(HERE, "..", ".."), FG, os.path.join(HERE, "..", "agent")]

from bench_agent import CASES, score  # noqa: E402
from bench_brain import MissionWorld, StubRunner, load_voice  # noqa: E402
from evaluate import comparable, remapped  # noqa: E402  (spikes/functiongemma/evaluate.py)
from fresh_cases import FRESH, FRESH2, FRESH3, FRESH4, FRESH5, INFO_DE, INFO_REMAP  # noqa: E402
from fresh_cases_en import BENCH_EN, FRESH2_EN, FRESH4_EN, FRESH_EN, INFO_EN, MISSIONS_EN  # noqa: E402
from fresh_cases_en import INFO_REMAP as INFO_REMAP_EN  # noqa: E402
from services.agent.brains import KeywordBrain  # noqa: E402
from services.agent.intent import IntentBrain, IntentModel  # noqa: E402
from services.agent.tools import build_tools  # noqa: E402


def recording(tools, calls):
    """Tools that note (name, kwargs) of each call, positional arguments
    named too (the keyword rules call search_object("cat"))."""
    import inspect
    out = []
    for fn in tools:
        def wrapper(*args, _fn=fn, **kwargs):
            bound = inspect.signature(_fn).bind_partial(*args, **kwargs)
            calls.append((_fn.__name__, dict(bound.arguments)))
            return _fn(*args, **kwargs)
        wrapper.__name__ = fn.__name__
        for attr in ("known_rooms",):
            if hasattr(fn, attr):
                setattr(wrapper, attr, getattr(fn, attr))
        out.append(wrapper)
    return out


def chatter():
    written, heard = [], []
    for line in open(os.path.join(FG, "data", "chatter_de.txt"), encoding="utf-8"):
        line = line.strip()
        if line and not line.startswith("#") and not line.startswith("["):
            written.append((line, []))
    for path in glob.glob(os.path.join(FG, "work", "chatter", "*.jsonl")):
        for line in open(path, encoding="utf-8"):
            row = json.loads(line)
            heard.append((row["task"], [], row["heard"], row["heard"]))
    return written, heard


def sets():
    written, heard = chatter()
    de = [("bench", remapped(CASES, INFO_REMAP)), ("fresh", FRESH), ("fresh2", FRESH2), ("fresh3", FRESH3),
          ("info", INFO_DE), ("fresh4", FRESH4), ("fresh5", FRESH5), ("voice", load_voice(sorted(glob.glob(os.path.join(FG, "data", "voice1_*.jsonl"))))),
          ("chatter", written), ("chatter_vosk", heard)]
    en = [("bench_en", remapped(BENCH_EN, INFO_REMAP_EN)), ("fresh_en", FRESH_EN), ("fresh2_en", FRESH2_EN),
          ("missions_en", MISSIONS_EN), ("info_en", INFO_EN), ("fresh4_en", FRESH4_EN)]
    return [(n, c, "de") for n, c in de] + [(n, c, "en") for n, c in en]


def run(brain, calls, cases):
    rows = []
    for case in cases:
        text, expected = case[:2]
        command = case[3] if len(case) > 2 else text
        del calls[:]
        brain.last = None
        if command is None:
            reply = "<wake word not heard>"
        else:
            reply = brain.mission(command) or brain.ask(command)
        row = {"request": text, "command": command, "calls": list(calls), "reply": reply,
               "intent": getattr(brain, "last", None)}
        row.update(score(expected, comparable(row["calls"])))
        rows.append(row)
    return rows


def summary(rows, cases):
    tool = [r for r, c in zip(rows, cases) if c[1]]
    chat = [r for r, c in zip(rows, cases) if not c[1]]
    return {"hit": "%d/%d" % (sum(r["hit"] for r in tool), len(tool)) if tool else "-",
            "wrong_moves": sum(bool(r["calls"]) and not r["hit"] for r in rows),
            "chat_quiet": "%d/%d" % (sum(r["hit"] for r in chat), len(chat)) if chat else "-"}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", default=os.path.join(HERE, "work", "intent.npz"))
    parser.add_argument("--threshold", type=float, default=0.6)
    parser.add_argument("--no-fallback", action="store_true", help="unsure: not understood, no keyword guess")
    parser.add_argument("--rows", action="store_true", help="every request in the report, not only the misses")
    args = parser.parse_args()
    model = IntentModel(args.model)
    report = {}
    total = {"keywords": [0, 0, 0], "intent": [0, 0, 0]}
    for name, cases, lang in sets():
        report[name] = {}
        for brain_name in ("keywords", "intent"):
            calls = []
            tools = recording(build_tools(MissionWorld(), runner=StubRunner(), language=lang), calls)
            brain = KeywordBrain(tools, lang) if brain_name == "keywords" else \
                IntentBrain(tools, model, lang, threshold=args.threshold, fallback=not args.no_fallback)
            rows = run(brain, calls, cases)
            s = summary(rows, cases)
            t = total[brain_name]
            t[0] += sum(r["hit"] for r, c in zip(rows, cases) if c[1])
            t[1] += sum(1 for c in cases if c[1])
            t[2] += s["wrong_moves"]
            s["misses"] = rows if args.rows else [r for r in rows if not r["hit"]]
            report[name][brain_name] = s
        k, i = report[name]["keywords"], report[name]["intent"]
        print("%-13s keywords hit %-7s wrong %-3d | intent hit %-7s wrong %-3d | chat quiet %s -> %s" % (
            name, k["hit"], k["wrong_moves"], i["hit"], i["wrong_moves"], k["chat_quiet"], i["chat_quiet"]),
            file=sys.stderr)
    for b, (hit, n, wrong) in total.items():
        print("TOTAL %-9s hit %d/%d (%.0f%%), wrong moves %d" % (b, hit, n, 100 * hit / n, wrong), file=sys.stderr)
    print(json.dumps(report, ensure_ascii=False, indent=1, default=str))


if __name__ == "__main__":
    main()
