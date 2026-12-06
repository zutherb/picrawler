#!/usr/bin/env python3
"""Fine-tune FunctionGemma 270M on work/data.jsonl (from gen_data.py).

Follows Google's "Finetune FunctionGemma 270M for Mobile Actions" notebook
(full fine-tune, loss on the completion only), but with a plain PyTorch
loop instead of TRL: logits are computed for the completion tokens only,
which makes training ~10x faster on the Mac. Each conversation becomes up
to two prompt/completion pairs, cut where the runtime takes over:

  A  prompt ... <start_of_turn>model\\n  ->  <start_function_call>...<start_function_response>
     (LiteRT-LM stops at <start_function_response>, runs the tool and appends its result)
  B  prompt ... <end_function_response>  ->  German reply<end_of_turn>

so the model never learns to predict tool results itself. Chat examples
have only the reply.

    .venv-train/bin/python train.py            # writes work/model
"""
import argparse
import json
import os
import random

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL_TURN = "<start_of_turn>model\n"
RESP_START = "<start_function_response>"
RESP_END = "<end_function_response>"


def pairs(tokenizer, tools, messages):
    full = tokenizer.apply_chat_template(messages, tools=tools, tokenize=False)
    start = full.rindex(MODEL_TURN) + len(MODEL_TURN)
    if RESP_START not in full[start:]:
        return [(full[:start], full[start:])]
    cut = full.index(RESP_START, start) + len(RESP_START)
    last = full.rindex(RESP_END) + len(RESP_END)
    return [(full[:start], full[start:cut]), (full[:last], full[last:])]


def load(tokenizer, tools, path, eval_share, seed):
    rows = [json.loads(line) for line in open(path, encoding="utf-8")]
    random.Random(seed).shuffle(rows)
    n_eval = int(len(rows) * eval_share)
    split = {"eval": rows[:n_eval], "train": rows[n_eval:]}
    out = {}
    for name, part in split.items():
        out[name] = [{"prompt": p, "completion": c} for row in part for p, c in pairs(tokenizer, tools, row["messages"])]
    return out, split


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--base", default=os.path.join(HERE, "work", "base"))
    parser.add_argument("--data", default=os.path.join(HERE, "work", "data.jsonl"))
    parser.add_argument("--tools", default=os.path.join(HERE, "work", "tools.json"))
    parser.add_argument("--out", default=os.path.join(HERE, "work", "model"))
    parser.add_argument("--epochs", type=float, default=1)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--batch", type=int, default=8, help="examples per forward pass")
    parser.add_argument("--accum", type=int, default=2, help="forward passes per optimizer step")
    parser.add_argument("--eval-share", type=float, default=0.05)
    parser.add_argument("--eval-every", type=int, default=50, help="optimizer steps")
    parser.add_argument("--bf16", action="store_true", help="bf16 autocast (weights and optimizer stay fp32)")
    parser.add_argument("--max-steps", type=int, default=0, help="stop after N optimizer steps (speed test)")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--device", default="auto", help="auto: cuda (also ROCm), then mps, then cpu")
    args = parser.parse_args()

    import math
    import time
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, get_cosine_schedule_with_warmup

    torch.manual_seed(args.seed)
    tokenizer = AutoTokenizer.from_pretrained(args.base)
    tools = json.load(open(args.tools))
    data, split = load(tokenizer, tools, args.data, args.eval_share, args.seed)
    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "eval_conversations.jsonl"), "w", encoding="utf-8") as f:
        for row in split["eval"]:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    def encode(pair):
        p = tokenizer(pair["prompt"], add_special_tokens=False)["input_ids"]
        c = tokenizer(pair["completion"], add_special_tokens=False)["input_ids"]
        return p + c, len(c)

    train = [encode(d) for d in data["train"]]
    evals = [encode(d) for d in data["eval"]][:200]
    print("train pairs %d, eval pairs %d, longest %d tokens" % (len(train), len(evals), max(len(t) for t, _ in train)))

    from evaluate import pick_device
    device = pick_device(torch, args.device)
    print("device", device, torch.cuda.get_device_name(0) if device == "cuda" else "", flush=True)
    model = AutoModelForCausalLM.from_pretrained(args.base, dtype=torch.float32, attn_implementation="eager").to(device)
    model.config.pad_token_id = tokenizer.pad_token_id

    pad = tokenizer.pad_token_id

    def loss_of(batch):
        """Mean token loss of a batch of (ids, n_completion), left-padded so all
        completions end at the last position. Logits only for the completion:
        the 262k-word output layer over ~500 prompt tokens is most of the
        cost and contributes no loss."""
        # round shapes up to multiples of 32: MPS caches one compiled graph per
        # shape, and unbounded shape variety filled memory until it swapped
        length = -(-max(len(ids) for ids, _ in batch) // 32) * 32
        keep = -(-max(n for _, n in batch) // 32) * 32
        x = torch.full((len(batch), length), pad, dtype=torch.long)
        mask = torch.zeros((len(batch), length), dtype=torch.long)
        target = torch.full((len(batch), keep), -100, dtype=torch.long)
        for i, (ids, n) in enumerate(batch):
            x[i, length - len(ids):] = torch.tensor(ids)
            mask[i, length - len(ids):] = 1
            target[i, keep - n:] = torch.tensor(ids[-n:])
        positions = (mask.cumsum(-1) - 1).clamp(min=0)
        x, mask, positions, target = x.to(device), mask.to(device), positions.to(device), target.to(device)
        with torch.autocast(device_type=device.split(":")[0], dtype=torch.bfloat16, enabled=args.bf16):
            logits = model(input_ids=x, attention_mask=mask, position_ids=positions, logits_to_keep=keep + 1).logits[:, :-1]
        return torch.nn.functional.cross_entropy(logits.reshape(-1, logits.shape[-1]).float(), target.reshape(-1),
                                                 ignore_index=-100)

    def eval_loss():
        model.eval()
        with torch.no_grad():
            chunks = [evals[i:i + args.batch] for i in range(0, len(evals), args.batch)]
            value = sum(loss_of(c).item() * len(c) for c in chunks) / len(evals)
        model.train()
        return value

    steps = math.ceil(len(train) * args.epochs / (args.batch * args.accum))
    if args.max_steps:
        steps = min(steps, args.max_steps)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.0)
    scheduler = get_cosine_schedule_with_warmup(optimizer, max(1, steps // 30), steps)
    history = [{"step": 0, "eval_loss": eval_loss()}]
    print(json.dumps(history[-1]), flush=True)

    order, rng, cursor, t0 = [], random.Random(args.seed), 0, time.monotonic()
    model.train()
    for step in range(1, steps + 1):
        total = 0.0
        for _ in range(args.accum):
            batch = []
            while len(batch) < args.batch:
                if cursor >= len(order):
                    order, cursor = list(range(len(train))), 0
                    rng.shuffle(order)
                batch.append(train[order[cursor]])
                cursor += 1
            loss = loss_of(batch) / args.accum
            loss.backward()
            total += loss.item()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        scheduler.step()
        optimizer.zero_grad(set_to_none=True)
        row = {"step": step, "of": steps, "loss": round(total, 4), "s_per_step": round((time.monotonic() - t0) / step, 2)}
        if device == "mps":
            torch.mps.empty_cache()
        if step % args.eval_every == 0 or step == steps:
            row["eval_loss"] = round(eval_loss(), 4)
            model.save_pretrained(args.out)  # checkpoint, in case the run is stopped
        history.append(row)
        if step % 10 == 0 or "eval_loss" in row:
            print(json.dumps(row), flush=True)

    model.save_pretrained(args.out)
    tokenizer.save_pretrained(args.out)
    json.dump(history, open(os.path.join(args.out, "log_history.json"), "w"), indent=1)
    print("saved to", args.out)


if __name__ == "__main__":
    main()
