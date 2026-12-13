#!/usr/bin/env python3
"""Fixed command sentences for Vosk, with FunctionGemma as fallback.

A Vosk grammar of whole sentences can only return one of those sentences,
so "such die katze" cannot come out as "sorge katze". A sentence that
comes back with high word confidence is mapped straight to its tool calls
(no model); anything else goes the usual way (word-list Vosk ->
FunctionGemma).

    python phrase_asr.py phrases                     # -> data/vosk_phrases_de.json
    python phrase_asr.py grammar --model vosk-model-small-de-0.15   # -> services/sensor_speech/vosk_grammar_de.json
    python phrase_asr.py --lang en phrases                          # -> data/vosk_phrases_en.json (gen_data_en.py)
    python phrase_asr.py --lang en grammar --model vosk-model-small-en-us-0.15   # -> .../vosk_grammar_en.json
    python phrase_asr.py run --model vosk-model-small-de-0.15 \\
        --cases work/voice/<stamp>.jsonl --fallback results/brain-r3/vkpi-clean-r3.json \\
        --out results/phrases/<name>.json [--min-conf 0.8]

The sentences come from gen_data.py's templates (no LLM phrasings, no
speech transcripts, never the test sets): the user turn without wake
word, politeness and punctuation, lower case, digits as words, only
turns with tool calls, and only sentences that always mean the same calls;
plus the chat questions, which map to no calls (the model answers them).
`run` scores against the recorded cases like bench_brain.py; for cases
the sentences do not cover it takes the row of a bench_brain.py report
on the word-list transcripts of the same recordings (`--fallback`).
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
sys.path.insert(0, os.environ.get("PICRAWLER_SRC", os.path.join(HERE, "..", "..")))
sys.path.insert(0, os.path.join(HERE, "..", "agent"))
LANGS = {
    "de": {"digits": {"1": "eins", "2": "zwei", "3": "drei", "4": "vier", "5": "fünf"},
           "wake": ["krabbler", "krabbeler", "krabble", "krabbel", "picrawler", "crawler", "roboter"],
           "prefix": ["roboter", "krabbler", "crawler"], "word": r"[a-zäöüß]+", "gen": "gen_data"},
    "en": {"digits": {"1": "one", "2": "two", "3": "three", "4": "four", "5": "five"},
           "wake": ["crawler", "picrawler", "robot"],
           "prefix": ["robot", "crawler"], "word": r"[a-z]+(?:'[a-z]+)?", "gen": "gen_data_en"},
}
# Stop words always in the grammar, also those the data holds back as test
# sentences ("Warte!" is in FRESH2): with "warte" missing, Vosk heard
# "wackel" and the robot walked (real voice, 2026-12-12).
LANGS["de"]["always"] = ["warte", "stopp", "halt", "stop", "anhalten", "hör auf", "aufhören", "moment", "nicht bewegen"]
LANGS["en"]["always"] = ["wait", "stop", "halt", "hold on", "freeze", "don't move", "stop it", "pack it in"]
LANG = LANGS["de"]
WAKE_WORDS = LANG["wake"]


def use_language(language):
    global LANG, WAKE_WORDS
    LANG = LANGS[language]
    WAKE_WORDS = LANG["wake"]


def gen():
    import importlib
    return importlib.import_module(LANG["gen"])


def normalize(text):
    text = text.lower().replace("-", " ")
    text = re.sub(r"\b([1-5])\b", lambda m: LANG["digits"][m.group(1)], text)
    return " ".join(re.findall(LANG["word"], text))


def phrases(args):
    gen_data = gen()
    with tempfile.TemporaryDirectory() as tmp:
        data = os.path.join(tmp, "data.jsonl")
        # fixed hash seed: gen_data.py draws from sets, so the output is only
        # reproducible with it
        subprocess.run([sys.executable, os.path.join(HERE, LANG["gen"] + ".py"), "--n", str(args.n), "--out", data],
                       check=True, stdout=subprocess.DEVNULL, env=dict(os.environ, PYTHONHASHSEED="0"))
        table, conflict = {}, set()
        for line in open(data, encoding="utf-8"):
            msgs = json.loads(line)["messages"]
            # turns without calls (chat, refusals, knowledge questions) go in as [] like
            # the chat questions: else Vosk forces "saug den boden" into a command
            calls = next((m["tool_calls"] for m in msgs if m.get("tool_calls")), [])
            text = normalize(gen_data.strip_wrapping(msgs[1]["content"]))
            calls = [[c["function"]["name"], c["function"]["arguments"]] for c in calls]
            if any(name == "calculate" for name, _ in calls):
                continue      # numbers vary: the grammar gets their pieces instead (calc_pieces)
            if not text or text in conflict:
                continue
            if text in table and table[text] != calls:
                conflict.add(text)
                del table[text]
                continue
            table[text] = calls
    # every room with every room template (sampling misses many of them)
    for core, tool, room in gen_data.room_sentences():
        text = normalize(core)
        if text not in conflict and not gen_data.held_out(core):
            table.setdefault(text, [[tool, {"name": room}]])
    # chat questions are in the grammar too (else Vosk forces them into a
    # command); [] = no direct calls, the model answers them
    chat = {normalize(q) for questions, _ in gen_data.CHAT for q in questions if not gen_data.held_out(q)}
    for q in chat - set(table):
        table[q] = []
    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump(table, fh, ensure_ascii=False, indent=0, sort_keys=True)
    print("%d sentences (%d dropped as ambiguous) -> %s" % (len(table), len(conflict), args.out))


def unknown_words(model_path, entries):
    """Words of `entries` the Vosk model does not know. Vosk drops them with a
    warning on every recognizer it builds, so they are removed up front."""
    code = ("import json, sys\nfrom vosk import Model, KaldiRecognizer\n"
            "KaldiRecognizer(Model(sys.argv[1]), 16000, sys.stdin.read())\n")
    out = subprocess.run([sys.executable, "-c", code, model_path], input=json.dumps(entries, ensure_ascii=False),
                         capture_output=True, text=True, check=True).stderr
    # greedy to the line end: "that'll" has an apostrophe of its own
    return set(re.findall(r"Ignoring word missing in vocabulary: '(.+)'$", out, re.M))


def calc_templates():
    """Calculation templates with "{x}" for the whole term, and the round 7
    ones with "{a}"/"{b}" in reverse order ("zieh {b} von {a} ab")."""
    g = gen()
    order = getattr(g, "ORDER_DE", None) or getattr(g, "ORDER_EN", None) or []
    return (getattr(g, "CALC_DE", None) or getattr(g, "CALC_EN", None) or []) + [t for t, _ in order]


def template_parts(template):
    return re.split(r"\{[xab]\}", template)


def calc_pieces():
    """Arithmetic as grammar pieces: number words, operators, the words of
    the question around the numbers. Vosk chains grammar entries ("was ist"
    + "siebzehn" + "mal" + "drei" was recognized as the whole sentence,
    2026-12-12), so every calculation does not need its own sentence."""
    g = gen()
    if not hasattr(g, "CALC_WORDS"):
        return []
    ops = g.OPS_DE if hasattr(g, "OPS_DE") else g.OPS_EN
    templates = calc_templates()
    pieces = list(g.NUMBER_WORDS) + [w for words in ops.values() for w in words] + list(g.CALC_WORDS)
    pieces += [part for t in templates for part in template_parts(t)]
    out = []
    for piece in pieces:
        piece = normalize(piece)
        if piece and piece not in out:
            out.append(piece)
    return out


def grammar(args):
    """Wake words + sentences + each sentence behind each --wake-prefix word as
    the speech sensor's Vosk grammar (vosk_words), without sentences with
    words the model does not know. The bench commands
    (spikes/agent/bench_agent.py: "steh auf", "such die katze") are added
    unless --no-bench: the data leaves them out to keep the tests clean, but
    the robot must understand them."""
    table = json.load(open(args.phrases, encoding="utf-8"))
    entries = WAKE_WORDS + sorted(table)
    entries += [w for w in LANG["always"] if w not in table]
    entries += [p for p in calc_pieces() if p not in table]
    if not args.no_bench:
        if LANG is LANGS["en"]:
            from fresh_cases_en import BENCH_EN as CASES
        else:
            from bench_agent import CASES
        entries += sorted({normalize(text) for text, _ in CASES} - set(table))
    oov = unknown_words(args.model, entries)
    cleaned = []
    for entry in entries:
        # a sentence with an unknown word is left out, not shortened: "kartier den raum"
        # as "den raum" would catch other sentences
        if not set(entry.split()) & oov and entry not in cleaned:
            cleaned.append(entry)
    entries = cleaned
    print("dropped unknown words: %s" % " ".join(sorted(oov)))
    # every sentence again behind each wake word the agent listens for: with the
    # wake words only as single entries Vosk does not expect one at the start
    # and turned a soft "roboter" into "vor" or dropped it (2026-12-11, real mic)
    prefixes = [w for w in (args.wake_prefix if args.wake_prefix is not None else LANG["prefix"]) if w not in oov]
    # numbers and operators only ever follow a question start, never a wake word
    middle = set(calc_pieces()) - {normalize(template_parts(t)[0]) for t in calc_templates()}
    sentences = [e for e in entries if e not in WAKE_WORDS and e not in middle]
    entries += ["%s %s" % (w, e) for w in prefixes for e in sentences]
    # phrases that already start with a wake word ("roboter aufrichten") would come twice
    entries = list(dict.fromkeys(entries))
    print("wake word prefixes: %s" % " ".join(prefixes))
    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump(entries, fh, ensure_ascii=False, indent=0)
    print("%d entries -> %s" % (len(entries), args.out))


def recognize(model, grammar, path):
    from vosk import KaldiRecognizer
    with wave.open(path, "rb") as w:
        rec = KaldiRecognizer(model, w.getframerate(), grammar)
        rec.SetWords(True)
        while True:
            data = w.readframes(4000)
            if not data:
                break
            rec.AcceptWaveform(data)
    result = json.loads(rec.FinalResult())
    words = [w for w in result.get("result", []) if w["word"] != "[unk]"]
    return " ".join(w["word"] for w in words), min((w["conf"] for w in words), default=0.0), \
        "[unk]" in result.get("text", "")


def run(args):
    from vosk import Model, SetLogLevel
    from bench_agent import score
    from services.agent.agent import Agent
    SetLogLevel(-1)
    agent = Agent(lambda *a: None, [], world=object())
    table = json.load(open(args.phrases, encoding="utf-8"))
    grammar = json.dumps(WAKE_WORDS + sorted(table) + ["[unk]"], ensure_ascii=False)
    model = Model(args.model)
    fallback = {r["request"]: r for r in json.load(open(args.fallback))["sets"]["voice"]["rows"]}
    rows_in = [json.loads(line) for line in open(args.cases, encoding="utf-8")]
    rows, times = [], []
    for row in rows_in:
        wav = os.path.join(args.wav_root or HERE, row["wav"])
        t = time.monotonic()
        heard, conf, unk = recognize(model, grammar, wav)
        times.append(time.monotonic() - t)
        command = agent.strip_wake_word(heard)
        direct = bool(table.get(command)) and conf >= args.min_conf and not unk
        expected = [(tool, {k: set(v) for k, v in a.items()}) for tool, a in row["expected"]]
        if direct:
            calls = [(name, a) for name, a in table[command]]
            how = "phrase"
        else:
            fb = fallback[row["task"]]
            calls = [tuple(c) for c in fb["calls"]]
            how = "fallback"
        out = {"request": row["task"], "phrase_heard": heard, "conf": round(conf, 2), "unk": unk, "how": how,
               "calls": calls}
        out.update(score(expected, calls))
        rows.append((out, bool(expected)))
        print("%-8s %s conf %.2f %-38s | %s" % (how, "ok " if out["hit"] else "BAD", conf, row["task"][:38], heard),
              file=sys.stderr)
    tool = [r for r, e in rows if e]
    chat = [r for r, e in rows if not e]
    times.sort()
    report = {"min_conf": args.min_conf, "sentences": len(table), "fallback": os.path.basename(args.fallback),
              "tool_cases_hit": "%d/%d" % (sum(r["hit"] for r in tool), len(tool)),
              "no_tool_cases_hit": "%d/%d" % (sum(r["hit"] for r in chat), len(chat)),
              "wrong_calls_run": sum(bool(r["calls"]) and not r["hit"] for r, _ in rows),
              "direct": sum(r["how"] == "phrase" for r, _ in rows),
              "direct_wrong": sum(r["how"] == "phrase" and not r["hit"] for r, _ in rows),
              "phrase_asr_median_s": round(times[len(times) // 2], 3), "rows": [r for r, _ in rows]}
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump(report, fh, ensure_ascii=False, indent=1)
    print(json.dumps({k: v for k, v in report.items() if k != "rows"}))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--lang", default="de", choices=sorted(LANGS))
    sub = parser.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("phrases")
    p.add_argument("--n", type=int, default=7000)
    p.add_argument("--out")
    p = sub.add_parser("grammar")
    p.add_argument("--phrases")
    p.add_argument("--model", required=True, help="Vosk model, to drop words it does not know")
    p.add_argument("--no-bench", action="store_true", help="leave the bench commands out (clean voice tests)")
    p.add_argument("--wake-prefix", nargs="*",
                   help="wake words put in front of every sentence (the agent's wake_words); none to skip")
    p.add_argument("--out")
    p = sub.add_parser("run")
    p.add_argument("--model", required=True)
    p.add_argument("--phrases", default=os.path.join(HERE, "data", "vosk_phrases_de.json"))
    p.add_argument("--cases", required=True)
    p.add_argument("--fallback", required=True, help="bench_brain.py report on the word-list transcripts")
    p.add_argument("--wav-root")
    p.add_argument("--min-conf", type=float, default=0.8)
    p.add_argument("--out", required=True)
    args = parser.parse_args()
    use_language(args.lang)
    phrases_file = os.path.join(HERE, "data", "vosk_phrases_%s.json" % args.lang)
    if args.cmd in ("phrases", "grammar") and not args.out:
        args.out = phrases_file if args.cmd == "phrases" else os.path.join(
            HERE, "..", "..", "services", "sensor_speech", "vosk_grammar_%s.json" % args.lang)
    if getattr(args, "phrases", "x") is None:
        args.phrases = phrases_file
    {"phrases": phrases, "grammar": grammar, "run": run}[args.cmd](args)


if __name__ == "__main__":
    main()
