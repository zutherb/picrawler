#!/usr/bin/env python3
"""A tool-calling LLM behind an Ollama API (hailo-ollama on the Hailo-10H)
against the same test sets and score as bench_brain.py (FunctionGemma).

The model gets the deployed FunctionGemma's declarations (movement, missions,
info) as JSON schema in Qwen's tool format (<tools> in the system prompt,
<tool_call>{"name": ..., "arguments": ...}</tool_call> back). Calls are
checked like FunctionGemmaBrain does (functiongemma.invalid: unknown tool,
missing parameter, value outside the choices) and only valid ones run, on
MissionWorld/StubRunner, so the robot does not move. One request per command:
the tool decision, no second pass for a spoken reply.

    PICRAWLER_SRC=<repo> python bench_llm.py --model qwen3:1.7b [--url http://127.0.0.1:8000] > report.json
"""
import argparse
import json
import os
import re
import sys
import time
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.environ.get("PICRAWLER_SRC", os.path.join(HERE, "..", ".."))
sys.path.insert(0, SRC)
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "agent"))

from bench_agent import CASES, score  # noqa: E402
from bench_brain import MissionWorld, StubRunner, recording  # noqa: E402
from evaluate import comparable, remapped  # noqa: E402
from fresh_cases import FRESH, FRESH2, FRESH3, INFO_DE, INFO_REMAP  # noqa: E402
from services.agent.functiongemma import (CHOICES, DECLARATIONS, INFO_DECLARATIONS,  # noqa: E402
                                          MISSION_DECLARATIONS, PROMPT, declared, invalid)
from services.agent.tools import build_tools  # noqa: E402

TOOL_CALL = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", re.S)
THINK = re.compile(r"<think>.*?</think>", re.S)


def schema(name, description, params):
    """One declaration as an OpenAI/Qwen function schema, with the enum choices."""
    props = {}
    for p in params:
        prop = {"type": "integer" if p[2] == "INTEGER" else "string", "description": p[1]}
        if (name, p[0]) in CHOICES:
            prop["enum"] = list(CHOICES[(name, p[0])])
        props[p[0]] = prop
    required = [p[0] for p in params if len(p) < 4 or not p[3]]
    return {"type": "function", "function": {"name": name, "description": description,
                                             "parameters": {"type": "object", "properties": props,
                                                            "required": required}}}


def compact(name, description, params):
    """One declaration in few tokens: Qwen3-1.7B on the Hailo-10H fails (HTTP 500) above ~4800
    characters of system prompt, and the full schemas of all our tools are ~5500."""
    args = {}
    for p in params:
        kind = list(CHOICES[(name, p[0])]) if (name, p[0]) in CHOICES else (
            "int" if p[2] == "INTEGER" else "str")
        args[p[0] + ("?" if len(p) >= 4 and p[3] else "")] = kind
    return {"name": name, "description": description.split(". ")[0].rstrip("."), "arguments": args}


def system_prompt(declarations, short=False):
    tools = "\n".join(json.dumps(compact(*d) if short else schema(*d), ensure_ascii=False, separators=(",", ":"))
                      for d in declarations)
    return (PROMPT + " If no tool fits, answer without one.\n\n# Tools\n\nYou may call one or more functions to "
            "assist with the user query.\n\nYou are provided with function signatures within <tools></tools> "
            "XML tags:\n<tools>\n" + tools + "\n</tools>\n\nFor each function call, return a json object with "
            "function name and arguments within <tool_call></tool_call> XML tags:\n<tool_call>\n"
            '{"name": <function-name>, "arguments": <args-json-object>}\n</tool_call>')


def objects(text):
    """Every top-level {...} in text that parses as JSON."""
    found, depth, start = [], 0, None
    for i, ch in enumerate(text):
        if ch == "{":
            depth, start = depth + 1, i if depth == 0 else start
        elif ch == "}" and depth:
            depth -= 1
            if depth == 0:
                try:
                    found.append(json.loads(text[start:i + 1]))
                except ValueError:
                    pass
    return found


def parse(output):
    """Model output -> [(tool, {arg: value})]: <tool_call> blocks, else bare {"name", "arguments"} objects."""
    output = THINK.sub("", output)
    blocks = TOOL_CALL.findall(output)
    candidates = [o for b in blocks for o in objects(b)] if blocks else objects(output)
    calls = []
    for o in candidates:
        if isinstance(o, dict) and isinstance(o.get("name"), str):
            args = o.get("arguments", o.get("parameters", {}))
            if isinstance(args, str):
                try:
                    args = json.loads(args)
                except ValueError:
                    args = {}
            calls.append((o["name"], args if isinstance(args, dict) else {}))
    return calls


def chat(url, model, system, text, suffix, timeout):
    # hailo-ollama 5.3.0 puts the contents into JSON without escaping control
    # characters ("invalid string: control character U+000A"): send "\\n"
    messages = [{"role": "system", "content": system}, {"role": "user", "content": text + suffix}]
    for m in messages:
        m["content"] = m["content"].replace("\n", "\\n")
    body = json.dumps({"model": model, "stream": False, "options": {"temperature": 0},
                       "messages": messages}).encode()
    request = urllib.request.Request(url + "/api/chat", body, {"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.load(response)["message"]["content"]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", required=True)
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    parser.add_argument("--suffix", default=None, help="appended to every command (default: ' /no_think' for qwen3)")
    parser.add_argument("--timeout", type=float, default=120)
    parser.add_argument("--compact", action="store_true",
                        help="short tool list (name, first sentence, arguments) for models with a small context")
    parser.add_argument("--limit", type=int, help="only the first N cases of each set (a quick look)")
    args = parser.parse_args()
    suffix = args.suffix if args.suffix is not None else (" /no_think" if args.model.startswith("qwen3") else "")

    declarations = DECLARATIONS + MISSION_DECLARATIONS + INFO_DECLARATIONS
    system = system_prompt(declarations, args.compact)
    allowed = declared(missions=True, info=True)
    calls = []
    tools = {fn.__name__: fn for fn in recording(build_tools(MissionWorld(), runner=StubRunner()), calls)}

    t0 = time.monotonic()
    for attempt in range(5):        # loads the model; the server failed the first request after a model switch once
        try:
            chat(args.url, args.model, system, "Hallo", suffix, args.timeout)
            break
        except Exception as e:      # noqa: BLE001
            print("warm-up %d: %s" % (attempt + 1, e), file=sys.stderr, flush=True)
            time.sleep(10)
    report = {"model": args.model, "load_s": round(time.monotonic() - t0, 2), "sets": {}}
    sets = [("bench", remapped(CASES, INFO_REMAP)), ("fresh", FRESH), ("fresh2", FRESH2), ("fresh3", FRESH3),
            ("info", INFO_DE)]
    for set_name, cases in sets:
        rows = []
        for text, expected in [c[:2] for c in cases][:args.limit]:
            del calls[:]
            t = time.monotonic()
            try:
                output = chat(args.url, args.model, system, text, suffix, args.timeout)
            except Exception as e:     # noqa: BLE001 - a failed request is a miss, the run goes on
                output = "<%s>" % e
            seconds = time.monotonic() - t
            wanted = parse(output)
            why = invalid(wanted, allowed) if wanted else None
            if not why:
                for name, kwargs in wanted:
                    try:
                        tools[name](**kwargs)
                    except Exception as e:  # noqa: BLE001
                        why = "%s: %s" % (name, e)
            row = {"request": text, "output": output, "proposed": wanted, "rejected": why,
                   "calls": list(calls), "seconds": round(seconds, 2)}
            row.update(score(expected, comparable(row["calls"])))
            rows.append(row)
            print(json.dumps(row, ensure_ascii=False), file=sys.stderr, flush=True)
        tool = [r for r, c in zip(rows, cases) if c[1]]
        no_tool = [r for r, c in zip(rows, cases) if not c[1]]
        times = sorted(r["seconds"] for r in rows)
        report["sets"][set_name] = {
            "rejected": sum(bool(r["rejected"]) for r in rows),
            "wrong_calls_run": sum(bool(r["calls"]) and not r["hit"] for r in rows),
            "tool_cases_hit": "%d/%d" % (sum(r["hit"] for r in tool), len(tool)),
            "no_tool_cases_hit": "%d/%d" % (sum(r["hit"] for r in no_tool), len(no_tool)),
            "exact": "%d/%d" % (sum(r["exact"] for r in rows), len(rows)),
            "median_s": times[len(times) // 2], "max_s": times[-1], "rows": rows}
    print(json.dumps(report, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
