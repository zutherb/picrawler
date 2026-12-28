#!/usr/bin/env python3
"""The teacher of the distillation: FunctionGemma labels sentences.

Every sentence is answered `--samples` times by sampling at temperature 1;
the share of each class is the soft label ({"turn_left": 0.75, "none": 0.25}),
so the student also learns where the teacher is unsure. Only the tool call is
generated. A sequence of different calls counts as class "sequence" (train.py
drops those rows, the brain splits sequences by rule).

    P=../functiongemma/.venv-train/bin/python; W=../functiongemma/work
    $P label.py --lang de --model $W/de-small9/model --no-tools
    $P label.py --lang en --model $W/en-round4-lr4/model
"""
import argparse
import collections
import copy
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
FG = os.path.join(HERE, "..", "functiongemma")
sys.path[:0] = [os.path.join(HERE, "..", ".."), os.path.join(HERE, "..", "agent"), FG]
sys.path[:] = [p for p in sys.path if os.path.abspath(p or ".") != HERE]   # FG's evaluate.py, not ours

from evaluate import parse_calls, pick_device  # noqa: E402
from gen_data import PROMPT  # noqa: E402
from gen_data_en import PROMPT as PROMPT_EN  # noqa: E402
from services.agent.numwords import math_digits  # noqa: E402


def class_of(calls):
    """Class of parsed calls [(name, args)], named as in make_data.label()."""
    names = set()
    for name, args in calls:
        if name in ("walk", "turn"):
            name = "%s_%s" % (name, args.get("direction", "any"))
        elif name == "do_action":
            name = "action:%s" % args.get("name", "")
        elif name == "current_time":
            name = "time_%s" % args.get("what", "time")
        names.add(name)
    return "none" if not names else names.pop() if len(names) == 1 else "sequence"


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--rows", default=os.path.join(HERE, "work", "unlabeled.jsonl"))
    parser.add_argument("--out", help="default work/labels_<lang>.jsonl")
    parser.add_argument("--lang", required=True, choices=["de", "en"])
    parser.add_argument("--model", required=True)
    parser.add_argument("--tools", default=os.path.join(FG, "work", "tools-info.json"))
    parser.add_argument("--no-tools", action="store_true", help="model trained without tool declarations")
    parser.add_argument("--samples", type=int, default=8)
    parser.add_argument("--batch", type=int, default=32, help="sentences per batch")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    torch.manual_seed(0)
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    device = pick_device(torch, args.device)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.float32).to(device).eval()
    tools = None if args.no_tools else json.load(open(args.tools))
    call, response, turn = (tokenizer.convert_tokens_to_ids(t) for t in (
        "<start_function_call>", "<start_function_response>", "<end_of_turn>"))

    def sample(prefix, prompts):
        """Token lists of `--samples` answers for each prompt (all of one length). The
        prompt is computed once per sentence and the common start (`prefix`, a KV cache) once
        per run; an answer that does not start with a call is class none and ends at once."""
        n = len(prompts)
        cache = copy.deepcopy(prefix)
        cache.batch_repeat_interleave(n)
        ids = torch.tensor(prompts, device=device)
        out = [[] for _ in range(n * args.samples)]
        active = torch.arange(n * args.samples)
        with torch.no_grad():
            logits = model(input_ids=ids, past_key_values=cache, use_cache=True, logits_to_keep=1).logits[:, -1]
            logits = logits.repeat_interleave(args.samples, 0)
            cache.batch_repeat_interleave(args.samples)
            for step in range(64):
                token = torch.multinomial(torch.softmax(logits.float(), -1), 1)
                values = token[:, 0].tolist()
                for row, t in zip(active.tolist(), values):
                    out[row].append(t)
                keep = [i for i, t in enumerate(values) if (t == call if step == 0 else t not in (response, turn))]
                if not keep:
                    break
                if len(keep) < len(values):
                    index = torch.tensor(keep)
                    active, token = active[index], token[index.to(device)]
                    cache.batch_select_indices(index.to(device))
                logits = model(input_ids=token, past_key_values=cache, use_cache=True).logits[:, -1]
        return out

    def prompt(text):
        messages = [{"role": "developer", "content": PROMPT_EN if args.lang == "en" else PROMPT},
                    {"role": "user", "content": math_digits(text, args.lang)}]
        return tokenizer.apply_chat_template(messages, tools=tools, tokenize=False, add_generation_prompt=True)

    rows = [r for r in map(json.loads, open(args.rows, encoding="utf-8")) if r["lang"] == args.lang][:args.limit]
    encoded = [tokenizer(prompt(r["text"]), add_special_tokens=False)["input_ids"] for r in rows]
    # tokens before the sentence are the same in every prompt
    common = next(i for i, column in enumerate(zip(*encoded)) if len(set(column)) > 1)
    with torch.no_grad():
        prefix = model(input_ids=torch.tensor([encoded[0][:common]], device=device), use_cache=True,
                       logits_to_keep=1).past_key_values
    groups = collections.defaultdict(list)           # same length together: no padding
    for row, ids in zip(rows, encoded):
        groups[len(ids)].append((row, ids[common:]))
    batches = [g[i:i + args.batch] for g in groups.values() for i in range(0, len(g), args.batch)]
    out_path = args.out or os.path.join(HERE, "work", "labels_%s.jsonl" % args.lang)
    began, done = time.time(), 0
    with open(out_path, "w", encoding="utf-8") as out:
        for number, batch in enumerate(batches):
            part = [row for row, _ in batch]
            texts = tokenizer.batch_decode(sample(prefix, [ids for _, ids in batch]), skip_special_tokens=False)
            for i, row in enumerate(part):
                mine = texts[i * args.samples:(i + 1) * args.samples]
                counts = collections.Counter(class_of(parse_calls(t)) for t in mine)
                row["teacher"] = {c: n / args.samples for c, n in counts.most_common()}
                out.write(json.dumps(row, ensure_ascii=False) + "\n")
            if device == "mps":
                torch.mps.empty_cache()
            done += len(part)
            if number % 40 == 0:
                print("%d/%d, %.1f sentences/s" % (done, len(rows), done / (time.time() - began)), file=sys.stderr,
                      flush=True)
    top = [(max(r["teacher"], key=r["teacher"].get), r.get("topic", "")) for r in rows]
    same = sum(c == t or (c == "none" and t.startswith("none")) for c, t in top)
    print("%d sentences, teacher and topic agree on %d -> %s" % (len(rows), same, out_path))


if __name__ == "__main__":
    main()
