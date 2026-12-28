#!/usr/bin/env python3
"""Teacher and students on the same requests, typed and as the robot heard them.

    ../functiongemma/.venv-litert/bin/python compare.py --lang de \
        --intent old=../../services/agent/intent.npz new=work/mixed.npz \
        --functiongemma ../functiongemma/work/de-small9/litertlm/fg-small_q8_ekv512.litertlm --no-tools \
        --heard work/spoken/de/heard.jsonl

"typed" are the sentences themselves, every --heard file (voice_test.py)
the same sentences through a voice and Vosk. FunctionGemma runs as in the
agent (stop words and mission phrases first, confidence check -0.3), the
classifier as in evaluate.py. Counted: commands hit, and calls that were
wrong (also for sentences that need none).
"""
import argparse
import importlib.util
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location("intent_evaluate", os.path.join(HERE, "evaluate.py"))
sys.path[:] = [p for p in sys.path if os.path.abspath(p or ".") != HERE]      # ../functiongemma has an evaluate.py too
ev = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ev)
from services.agent.agent import STOP_WORDS  # noqa: E402
from services.agent.brains import KeywordBrain  # noqa: E402
from services.agent.intent import IntentBrain, IntentModel  # noqa: E402
from services.agent.tools import build_tools  # noqa: E402


CACHE = os.path.join(HERE, "work", "fg-cache")


class Teacher:
    """FunctionGemma behind the agent's fast paths."""

    def __init__(self, path, tools, lang, no_tools):
        from services.agent.functiongemma import FunctionGemmaBrain
        os.makedirs(CACHE, exist_ok=True)
        self.keywords = KeywordBrain(tools, lang)
        self.brain = FunctionGemmaBrain(path, tools, cache_dir=CACHE, missions=True, info=True,
                                        language=lang, tools_in_prompt=not no_tools)
        self.stop = next(t for t in tools if t.__name__ == "stop")

    def mission(self, text):
        if STOP_WORDS.search(text):
            return self.stop() or "stopped"
        return self.keywords.mission(text)

    def ask(self, text):
        return self.brain.ask(text)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--lang", required=True, choices=["de", "en"])
    parser.add_argument("--intent", nargs="*", default=[], metavar="NAME=NPZ")
    parser.add_argument("--functiongemma", metavar="LITERTLM")
    parser.add_argument("--no-tools", action="store_true", help="FunctionGemma without tool list (small vocabulary)")
    parser.add_argument("--heard", nargs="*", default=[])
    parser.add_argument("--rows", help="write every request to this file")
    args = parser.parse_args()
    cases = {(name, i): case for name, group, lang in ev.sets() if lang == args.lang
             and not name.startswith(("voice", "chatter")) for i, case in enumerate(group)}
    inputs = {"typed": [(c[0], c[1]) for c in cases.values()]}
    for path in args.heard:
        rows = [json.loads(line) for line in open(path, encoding="utf-8")]
        name = os.path.basename(os.path.dirname(os.path.abspath(path)))
        inputs[name] = [(r["text"], cases[r["set"], r["i"]][1], r["heard"], r["command"]) for r in rows]
    calls, brains = [], {}
    tools = ev.recording(build_tools(ev.MissionWorld(), runner=ev.StubRunner(), language=args.lang), calls)
    for item in args.intent:
        name, path = item.split("=", 1)
        brains[name] = IntentBrain(tools, IntentModel(path), args.lang)
    if args.functiongemma:
        brains["functiongemma"] = Teacher(args.functiongemma, tools, args.lang, args.no_tools)
    report = {}
    for source, group in inputs.items():
        for name, brain in brains.items():
            began = time.time()
            rows = ev.run(brain, calls, group)
            s = ev.summary(rows, group)
            print("%s %-16s %-14s commands %-8s quiet %-6s wrong calls %-3d %6.1f ms/request" % (
                args.lang, source, name, s["hit"], s["chat_quiet"], s["wrong_moves"],
                1000 * (time.time() - began) / len(rows)), flush=True)
            report["%s/%s" % (source, name)] = rows
    if args.rows:
        with open(args.rows, "w", encoding="utf-8") as out:
            json.dump(report, out, ensure_ascii=False, indent=1, default=str)


if __name__ == "__main__":
    main()
