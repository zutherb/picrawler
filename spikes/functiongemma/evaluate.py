#!/usr/bin/env python3
"""Tool-call accuracy of a FunctionGemma checkpoint on the Mac (transformers).

Test sets, scored with bench_agent.score like the Pi runs:
- bench: the 20 commands of spikes/agent/bench_agent.py;
- fresh, fresh2: fresh_cases.py, worded unlike the templates (fresh2 is the
  clean one, see there); fresh3: the mission tools (round 5) and old tools
  they must not swallow;
- the held-out conversations train.py wrote to <model>/eval_conversations.jsonl.
FRESH2 on text input is the number to compare between rounds.

Only the first model turn is generated (up to <start_function_response>),
which is what decides the tool call.

    .venv-train/bin/python evaluate.py --model work/model
    .venv-train/bin/python evaluate.py --model work/base      # untrained, for comparison
    .venv-train/bin/python evaluate.py --model work/en1/model --lang en   # English: bench_en, fresh_en, missions_en
"""
import argparse
import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", ".."))
sys.path.insert(0, os.path.join(HERE, "..", "agent"))

from bench_agent import CASES, score  # noqa: E402
from fresh_cases import FRESH, FRESH2, FRESH3, FRESH4, FRESH5, INFO_DE, INFO_REMAP  # noqa: E402
from gen_data import PROMPT  # noqa: E402
from gen_data_en import PROMPT as PROMPT_EN  # noqa: E402
from fresh_cases_en import BENCH_EN, FRESH2_EN, FRESH4_EN, FRESH_EN, INFO_EN, MISSIONS_EN  # noqa: E402
from fresh_cases_en import INFO_REMAP as INFO_REMAP_EN  # noqa: E402

from services.agent.numwords import math_digits  # noqa: E402

ARITHMETIC = re.compile(r"^[\d\s.+\-*/^()]+$")


def comparable(calls):
    """Calls with arithmetic written without spaces ("17 * 3" == "17*3")."""
    return [(name, {k: re.sub(r"\s+", "", v) if isinstance(v, str) and ARITHMETIC.match(v) else v
                    for k, v in args.items()}) for name, args in calls]


def remapped(cases, remap):
    """Cases with the expectations the information tools change."""
    return [(text, remap.get(text, expected)) for text, expected in cases]


def pick_device(torch, wanted="auto"):
    """cuda (also AMD ROCm builds of PyTorch), then Apple mps, then cpu."""
    if wanted != "auto":
        return wanted
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"

CALL = re.compile(r"<start_function_call>call:(\w+)\{(.*?)\}<end_function_call>", re.S)
ARG = re.compile(r"(\w+):(?:<escape>(.*?)<escape>|([^,}]*))", re.S)


def parse_calls(text):
    calls = []
    for name, body in CALL.findall(text):
        args = {}
        for key, quoted, plain in ARG.findall(body):
            value = quoted if quoted or plain == "" else plain.strip()
            if isinstance(value, str) and re.fullmatch(r"-?\d+", value):
                value = int(value)
            args[key] = value
        calls.append((name, args))
    return calls


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", default=os.path.join(HERE, "work", "model"))
    parser.add_argument("--tools", default=os.path.join(HERE, "work", "tools.json"))
    parser.add_argument("--held-out", type=int, default=200, help="how many held-out conversations to score")
    parser.add_argument("--show", action="store_true", help="print every test case")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--no-tools", action="store_true",
                        help="leave the tool declarations out of the prompt (short prompt, e.g. for a Hailo HEF)")
    parser.add_argument("--lang", default="de", choices=["de", "en"], help="prompt and test sets")
    parser.add_argument("--digits", action="store_true",
                        help="number words of calculations as digits first, as the robot's agent does with info")
    parser.add_argument("--info", action="store_true",
                        help="model trained on calculate/current_time/weather: their test set, remapped bench cases")
    args = parser.parse_args()
    system_prompt = PROMPT_EN if args.lang == "en" else PROMPT
    if args.lang == "en":
        remap = INFO_REMAP_EN if args.info else {}
        test_sets = [("bench_en", remapped(BENCH_EN, remap)), ("fresh_en", remapped(FRESH_EN, remap)),
                     ("missions_en", MISSIONS_EN), ("fresh2_en", FRESH2_EN)] + ([("info_en", INFO_EN), ("fresh4_en", FRESH4_EN)] if args.info else [])
    else:
        remap = INFO_REMAP if args.info else {}
        test_sets = [("bench", remapped(CASES, remap)), ("fresh", FRESH), ("fresh2", FRESH2), ("fresh3", FRESH3)] \
            + ([("info", INFO_DE), ("fresh4", FRESH4), ("fresh5", FRESH5)] if args.info else [])

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    device = pick_device(torch, args.device)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.float32).to(device).eval()
    tools = None if args.no_tools else json.load(open(args.tools))
    stop_ids = [tokenizer.convert_tokens_to_ids(t) for t in ("<start_function_response>", "<end_of_turn>")]

    def first_turn(text):
        messages = [{"role": "developer", "content": system_prompt}, {"role": "user", "content": text}]
        prompt = tokenizer.apply_chat_template(messages, tools=tools, tokenize=False, add_generation_prompt=True)
        ids = tokenizer(prompt, return_tensors="pt", add_special_tokens=False).to(device)
        with torch.no_grad():
            out = model.generate(**ids, max_new_tokens=96, do_sample=False, eos_token_id=stop_ids)
        return tokenizer.decode(out[0][ids["input_ids"].shape[1]:], skip_special_tokens=False)

    sets = {}
    for set_name, cases in test_sets:
        rows = []
        for text, expected in cases:
            output = first_turn(math_digits(text, args.lang) if args.digits else text)
            calls = parse_calls(output)
            row = {"request": text, "calls": calls, **score(expected, comparable(calls))}
            if not calls:
                row["text"] = re.sub(r"<[^>]+>", "", output).strip()[:80]
            rows.append(row)
            if args.show:
                print(("OK  " if row["hit"] else "BAD ") + set_name, text, calls, row.get("text", ""))
        tool = [r for r, (_, exp) in zip(rows, cases) if exp]
        chat = [r for r, (_, exp) in zip(rows, cases) if not exp]
        sets[set_name] = {"tool_cases_hit": "%d/%d" % (sum(r["hit"] for r in tool), len(tool)),
                          "no_tool_cases_hit": "%d/%d" % (sum(r["hit"] for r in chat), len(chat)),
                          "exact": "%d/%d" % (sum(r["exact"] for r in rows), len(rows)), "rows": rows}

    held = []
    path = os.path.join(args.model, "eval_conversations.jsonl")
    if os.path.exists(path):
        rows = [json.loads(line) for line in open(path, encoding="utf-8")][:args.held_out]
        for row in rows:
            messages = row["messages"]
            want = [(c["function"]["name"], c["function"]["arguments"]) for c in messages[2].get("tool_calls") or []]
            got = parse_calls(first_turn(messages[1]["content"]))
            held.append(got == want)

    for set_name, v in sets.items():
        print(set_name, {k: x for k, x in v.items() if k != "rows"}, file=sys.stderr)
    print(json.dumps({"model": args.model, "device": device,
                      "held_out_exact": "%d/%d" % (sum(held), len(held)) if held else None,
                      "sets": sets}, ensure_ascii=False))


if __name__ == "__main__":
    main()
