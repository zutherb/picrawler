#!/usr/bin/env python3
"""FunctionGemma (CPU) and a chat LLM (hailo-ollama on the Hailo-10H) as one
chain, run in parallel or one after the other.

FunctionGemma decides alone what moves the robot (FunctionGemmaBrain with
chat="next", as deployed). The LLM only talks: it never gets tools, and its
text is used only when FunctionGemma hands the request on (no tool call,
invalid or unsure call).

- parallel:   the LLM starts with FunctionGemma; when FunctionGemma calls a
              tool, the LLM's stream is closed (abort).
- sequential: the LLM starts only after FunctionGemma handed the request on.
- speculative: the intent classifier (services/agent/intent.py, milliseconds)
              guesses first; only when its best class is "none" (no command)
              does the LLM start with FunctionGemma, and it is aborted when
              FunctionGemma calls a tool after all.

--cpus pins this process (FunctionGemma) to some cores, so that hailo-ollama,
pinned to the rest by the caller (taskset), does not wait for the CPU.

Per request: what ran, the calls (scored like bench_brain.py), when the
answer was decided, when the LLM's first sentence and its whole answer were
there, and how long the LLM took to start (a stream that was not really
aborted would hold the card and delay the next one). The LLM's answer is
cut after MAX_SENTENCES sentences or MAX_PIECES pieces, by closing the
stream too.

    PICRAWLER_SRC=<repo> python bench_pipeline.py --fg fg.litertlm --cache-dir /tmp/fg \\
        --llm qwen3:1.7b --mode parallel > report.json
"""
import argparse
import http.client
import json
import os
import re
import sys
import threading
import time

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.environ.get("PICRAWLER_SRC", os.path.join(HERE, "..", ".."))
sys.path.insert(0, SRC)
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "agent"))

from bench_agent import CASES, score  # noqa: E402
from bench_brain import MissionWorld, StubRunner, recording  # noqa: E402
from evaluate import comparable, remapped  # noqa: E402
from fresh_cases import FRESH, FRESH2, FRESH3, INFO_DE, INFO_REMAP  # noqa: E402
from services.agent.brains import BrainUnavailable  # noqa: E402
from services.agent.functiongemma import FunctionGemmaBrain  # noqa: E402
from services.agent.tools import build_tools  # noqa: E402

# Things people say to the robot that are no command: FunctionGemma must hand them on.
SMALLTALK = [
    "Wie heißt du?", "Wie geht es dir?", "Erzähl mir einen Witz.", "Was ist die Hauptstadt von Frankreich?",
    "Magst du Katzen?", "Wer hat dich gebaut?", "Was kannst du alles?", "Bist du ein Hund?",
    "Danke, das war toll.", "Gute Nacht, kleiner Roboter.", "Was ist dein Lieblingsessen?",
    "Warum ist der Himmel blau?", "Kannst du singen?", "Wie alt bist du?", "Hast du Angst im Dunkeln?",
    "Was ist größer, ein Elefant oder eine Maus?", "Erzähl mir etwas über Spinnen.",
    "Wie viele Beine hast du?", "Bist du müde?", "Was machst du den ganzen Tag?",
]
SYSTEM = ("Du bist PiCrawler, ein kleiner vierbeiniger Roboter. Antworte freundlich auf Deutsch "
          "in höchstens zwei kurzen Sätzen. Erfinde nichts über deine Umgebung.")
MAX_SENTENCES = 2
MAX_PIECES = 60
SENTENCE_END = re.compile(r"[.!?](\s|$)")


class Talk(threading.Thread):
    """One streamed answer from hailo-ollama; abort() closes the stream."""

    def __init__(self, host, port, model, text, suffix):
        super().__init__(daemon=True)
        content = (text + suffix).replace("\n", "\\n")      # hailo-ollama 5.3.0: unescaped control characters
        self.body = json.dumps({"model": model, "stream": True, "options": {"temperature": 0},
                                "messages": [{"role": "system", "content": SYSTEM},
                                             {"role": "user", "content": content}]})
        self.host, self.port = host, port
        self.t0 = time.monotonic()
        self.first_piece = self.first_sentence = self.done_at = None
        self.text, self.pieces, self.aborted, self.cut, self.error = "", 0, False, False, None
        self._conn = None
        self.finished = threading.Event()

    def run(self):
        try:
            self._conn = http.client.HTTPConnection(self.host, self.port, timeout=120)
            self._conn.request("POST", "/api/chat", self.body, {"Content-Type": "application/json"})
            response = self._conn.getresponse()
            if response.status != 200:
                raise RuntimeError("HTTP %d: %s" % (response.status, response.read()[:200]))
            for line in response:
                if self.aborted:
                    break
                line = line.strip()
                if not line:
                    continue
                part = json.loads(line)
                piece = part.get("message", {}).get("content", "")
                if piece:
                    now = time.monotonic()
                    self.first_piece = self.first_piece or now
                    self.text += piece
                    self.pieces += 1
                    if self.first_sentence is None and SENTENCE_END.search(re.sub(r"<think>.*?</think>", "",
                                                                                   self.text, flags=re.S)):
                        self.first_sentence = now
                    if len(SENTENCE_END.findall(self.text)) >= MAX_SENTENCES or self.pieces >= MAX_PIECES:
                        self.cut = True
                        break
                if part.get("done"):
                    break
        except Exception as e:  # noqa: BLE001 - reported per row
            if not self.aborted:
                self.error = str(e)
        finally:
            self.done_at = time.monotonic()
            if self._conn:
                self._conn.close()
            self.finished.set()

    def abort(self):
        self.aborted = True
        if self._conn and self._conn.sock:
            try:
                self._conn.sock.shutdown(2)
            except OSError:
                pass

    def since(self, t):
        return None if t is None else round(t - self.t0, 2)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--fg", required=True, help="FunctionGemma .litertlm (missions and info, as deployed)")
    parser.add_argument("--cache-dir")
    parser.add_argument("--llm", default="qwen3:1.7b")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--mode", choices=["parallel", "sequential", "speculative"], default="parallel")
    parser.add_argument("--cpus", help="cores for this process, e.g. 0-2")
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    suffix = " /no_think" if args.llm.startswith("qwen3") else ""
    if args.cpus:
        first, _, last = args.cpus.partition("-")
        os.sched_setaffinity(0, range(int(first), int(last or first) + 1))
    intent = None
    if args.mode == "speculative":
        from services.agent.intent import DEFAULT_MODEL, IntentModel
        intent = IntentModel(DEFAULT_MODEL)

    calls = []
    tools = build_tools(MissionWorld(), runner=StubRunner())
    t = time.monotonic()
    brain = FunctionGemmaBrain(args.fg, recording(tools, calls), cache_dir=args.cache_dir, chat="next",
                               missions=True, info=True, language="de")
    warm = Talk(args.host, args.port, args.llm, "Hallo", suffix)
    warm.start()
    warm.finished.wait(300)
    report = {"mode": args.mode, "cpus": args.cpus, "llm": args.llm, "fg": os.path.basename(args.fg),
              "load_s": round(time.monotonic() - t, 2), "sets": {}}

    sets = [("bench", remapped(CASES, INFO_REMAP)), ("fresh", FRESH), ("fresh2", FRESH2), ("fresh3", FRESH3),
            ("info", INFO_DE), ("smalltalk", [(s, []) for s in SMALLTALK])]
    for set_name, cases in sets:
        rows = []
        for text, expected in [c[:2] for c in cases][:args.limit]:
            del calls[:]
            t0 = time.monotonic()
            talk, guess = None, None
            if intent is not None:
                guess = intent.predict(text, top=1)[0]
            if args.mode == "parallel" or (guess is not None and guess[0] == "none"):
                talk = Talk(args.host, args.port, args.llm, text, suffix)
                talk.start()
            try:
                reply, by = brain.ask(text), "functiongemma"
            except BrainUnavailable as e:
                reply, by = None, "llm (%s)" % e
            decided = time.monotonic()
            if by == "functiongemma":
                if talk:
                    talk.abort()
                    talk.finished.wait(30)
            else:
                if talk is None:
                    talk = Talk(args.host, args.port, args.llm, text, suffix)
                    talk.start()
                talk.finished.wait(300)
                reply = talk.text.strip()
            row = {"request": text, "by": by, "reply": reply, "calls": list(calls),
                   "decided_s": round(decided - t0, 2)}
            if guess is not None:
                row["intent"] = [guess[0], round(guess[1], 2)]
                row["speculated"] = guess[0] == "none"
            if talk is not None:
                row.update({"llm_started_s": round(talk.t0 - t0, 2),
                            "llm_first_piece_s": None if talk.first_piece is None else round(talk.first_piece - t0, 2),
                            "llm_first_sentence_s": None if talk.first_sentence is None
                            else round(talk.first_sentence - t0, 2),
                            "llm_done_s": round(talk.done_at - t0, 2), "llm_aborted": talk.aborted,
                            "llm_cut": talk.cut, "llm_error": talk.error})
            # what the user waits for: FunctionGemma's reply, or the LLM's first sentence (spoken while it goes on)
            row["answer_s"] = row["decided_s"] if by == "functiongemma" else (
                row.get("llm_first_sentence_s") or row.get("llm_done_s"))
            row.update(score(expected, comparable(row["calls"])))
            rows.append(row)
            print(json.dumps(row, ensure_ascii=False), file=sys.stderr, flush=True)

        def median(key, subset):
            values = sorted(r[key] for r in subset if r.get(key) is not None)
            return values[len(values) // 2] if values else None
        tool = [r for r, c in zip(rows, cases) if c[1]]
        no_tool = [r for r, c in zip(rows, cases) if not c[1]]
        handed = [r for r in rows if r["by"] != "functiongemma"]
        report["sets"][set_name] = {
            "tool_cases_hit": "%d/%d" % (sum(r["hit"] for r in tool), len(tool)),
            "no_tool_cases_hit": "%d/%d" % (sum(r["hit"] for r in no_tool), len(no_tool)),
            "wrong_calls_run": sum(bool(r["calls"]) and not r["hit"] for r in rows),
            "handed_to_llm": len(handed),
            "median_answer_s": median("answer_s", rows),
            "median_answer_s_functiongemma": median("answer_s", [r for r in rows if r["by"] == "functiongemma"]),
            "median_answer_s_llm": median("answer_s", handed),
            "median_llm_done_s": median("llm_done_s", handed),
            "median_llm_first_piece_s": median("llm_first_piece_s", rows),
            "llm_errors": sum(bool(r.get("llm_error")) for r in rows),
            "llm_started_early": sum(bool(r.get("speculated")) for r in rows) if intent else None,
            "llm_started_early_wasted": sum(bool(r.get("speculated")) and r["by"] == "functiongemma"
                                            for r in rows) if intent else None,
            "llm_started_late": sum(not r.get("speculated") and r["by"] != "functiongemma"
                                    for r in rows) if intent else None,
            "rows": rows}
    brain.close()
    print(json.dumps(report, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
