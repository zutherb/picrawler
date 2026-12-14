#!/usr/bin/env python3
"""Training rows for the intent classifier from the FunctionGemma generators.

Runs spikes/functiongemma/gen_data.py (German, with the LLM phrasings and the
ASR transcripts of synthetic voices) and gen_data_en.py, and turns every
conversation into (text, class, language). The class is the tool call with
its discrete argument (walk_forward, turn_left, action:sit, time_date, ...);
free arguments (search label, room, expression) are left to rules in
services/agent/intent.py. Conversations without a call are class "none";
sequences ("geh vor und dann dreh dich") are dropped, the brain splits them.

The real-voice recordings (data/voice1_*.jsonl) and the fresh test cases are
not used here: they are the test sets of evaluate.py.

    .venv/bin/python make_data.py --out work/rows.jsonl
"""
import argparse
import json
import os
import random
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
FG = os.path.join(HERE, "..", "functiongemma")


def label(calls):
    """Class of a list of tool calls, or None for a sequence."""
    names = set()
    for call in calls:
        fn = call["function"]
        name, args = fn["name"], fn.get("arguments") or {}
        if name in ("walk", "turn"):
            name = "%s_%s" % (name, args.get("direction", "any"))
        elif name == "do_action":
            name = "action:" + args.get("name", "")
        elif name == "current_time":
            name = "time_" + args.get("what", "time")
        names.add(name)
    if not names:
        return "none"
    return names.pop() if len(names) == 1 else None


def rows(path, lang):
    for line in open(path, encoding="utf-8"):
        messages = json.loads(line)["messages"]
        text = next(m["content"] for m in messages if m["role"] == "user")
        reply = next(m for m in messages if m["role"] == "assistant")
        cls = label(reply.get("tool_calls") or [])
        if cls:
            yield {"text": text, "label": cls, "lang": lang}


def negatives(path, lang, copies, rng):
    """Hand-written everyday sentences (data/none_*.txt) as class "none": each
    as written, plus ASR-like copies (lower case, no punctuation, a word lost)."""
    for line in open(path, encoding="utf-8"):
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        yield {"text": line, "label": "none", "lang": lang}
        ws = line.lower().replace(",", "").replace(".", "").replace("?", "").replace("!", "").split()
        for _ in range(copies):
            kept = [w for w in ws if len(ws) < 4 or rng.random() > 0.2]
            yield {"text": " ".join(kept), "label": "none", "lang": lang}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", default=os.path.join(HERE, "work", "rows.jsonl"))
    parser.add_argument("--n-de", type=int, default=20000)
    parser.add_argument("--n-en", type=int, default=12000)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--negatives", type=int, default=5, help="ASR-like copies of each data/none_*.txt line")
    args = parser.parse_args()
    work = os.path.dirname(os.path.abspath(args.out))
    os.makedirs(work, exist_ok=True)
    de, en = os.path.join(work, "gen_de.jsonl"), os.path.join(work, "gen_en.jsonl")
    data = os.path.join(FG, "data")
    subprocess.run([sys.executable, os.path.join(FG, "gen_data.py"), "--out", de, "--n", str(args.n_de),
                    "--seed", str(args.seed), "--llm", os.path.join(data, "llm_phrases.jsonl"),
                    "--asr", os.path.join(data, "asr_heard.jsonl"), os.path.join(data, "vosk_heard_piper.jsonl"),
                    os.path.join(data, "vosk_heard_say.jsonl")], check=True, cwd=FG)
    subprocess.run([sys.executable, os.path.join(FG, "gen_data_en.py"), "--out", en, "--n", str(args.n_en),
                    "--seed", str(args.seed)], check=True, cwd=FG)
    n = 0
    with open(args.out, "w", encoding="utf-8") as out:
        for path, lang in ((de, "de"), (en, "en")):
            for row in rows(path, lang):
                out.write(json.dumps(row, ensure_ascii=False) + "\n")
                n += 1
        rng = random.Random(args.seed)
        for lang in ("de", "en"):
            for row in negatives(os.path.join(HERE, "data", "none_%s.txt" % lang), lang, args.negatives, rng):
                out.write(json.dumps(row, ensure_ascii=False) + "\n")
                n += 1
    print("%d rows -> %s" % (n, args.out))


if __name__ == "__main__":
    main()
