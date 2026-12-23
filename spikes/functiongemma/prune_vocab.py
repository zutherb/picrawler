#!/usr/bin/env python3
"""FunctionGemma with only the tokens our robot needs, for the Hailo-10H.

The output layer over 262144 tokens is what Hailo's compiler fails on. Kept:
every token of the given conversations and phrases, the tokens in between while
they are merged, single characters, bytes and the control tokens in use. Token ids change;
tokenizer.json, the embedding (tied output layer) and the config change with
them. Every text is tokenized with both versions at the end: they must agree.

    python prune_vocab.py --model work/base --out work/base-small work/*/data.jsonl
"""
import argparse
import glob
import json
import os
import re
import shutil

import torch
from safetensors.torch import load_file, save_file
from transformers import AutoTokenizer

HERE = os.path.dirname(os.path.abspath(__file__))
CONTROL = ("<pad>", "<eos>", "<bos>", "<unk>", "<start_of_turn>", "<end_of_turn>", "<escape>",
           "<start_function_declaration>", "<end_function_declaration>", "<start_function_call>",
           "<end_function_call>", "<start_function_response>", "<end_function_response>")


def strings(node):
    if isinstance(node, str):
        yield node
    elif isinstance(node, dict):
        for k, v in node.items():
            yield from strings(k)
            yield from strings(v)
    elif isinstance(node, list):
        for v in node:
            yield from strings(v)


def texts(tokenizer, paths):
    for path in paths:
        for line in open(path, encoding="utf-8"):
            yield tokenizer.apply_chat_template(json.loads(line)["messages"], tokenize=False)
    for path in sorted(glob.glob(os.path.join(HERE, "data", "*"))):
        raw = open(path, encoding="utf-8").read()
        if path.endswith(".json"):
            yield from strings(json.loads(raw))
        elif path.endswith(".jsonl"):
            for line in raw.splitlines():
                yield from strings(json.loads(line))
        else:
            yield from raw.splitlines()


def merged(word, ranks):
    """All tokens that byte-pair merging makes on the way to the final ones."""
    parts, seen = list(word), set(word)
    while len(parts) > 1:
        rank, i = min((ranks.get(pair, 1 << 30), i) for i, pair in enumerate(zip(parts, parts[1:])))
        if rank == 1 << 30:
            break
        parts[i:i + 2] = [parts[i] + parts[i + 1]]
        seen.add(parts[i])
    return seen


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("data", nargs="+", help="data.jsonl files (from gen_data.py)")
    args = p.parse_args()

    old = AutoTokenizer.from_pretrained(args.model)
    corpus = sorted(set(texts(old, args.data)))
    spec = json.load(open(os.path.join(args.model, "tokenizer.json"), encoding="utf-8"))
    vocab = spec["model"]["vocab"]
    names = {i: t for t, i in vocab.items()}
    names.update({t["id"]: t["content"] for t in spec["added_tokens"]})
    ids = {t: i for i, t in names.items()}

    keep = {ids[t] for t in CONTROL if t in ids}
    for i in range(0, len(corpus), 2000):
        for row in old(corpus[i:i + 2000], add_special_tokens=False)["input_ids"]:
            keep.update(row)
    used = len(keep)
    keep.update(i for t, i in vocab.items() if (len(t) == 1 and ord(t) < 0x250) or (t.startswith("<0x") and len(t) == 6))
    # every intermediate token of the merges that really happen in these texts
    ranks = {}
    for r, (a, b) in enumerate(spec["model"]["merges"]):
        ranks.setdefault((a, b), r)
    controls = re.compile("|".join(re.escape(t["content"]) for t in
                                   sorted(spec["added_tokens"], key=lambda t: -len(t["content"]))))
    words = set()
    for text in corpus:
        for part in controls.split(text):
            words.update(re.findall("\u2581*[^\u2581]+|\u2581+", part.replace(" ", "\u2581")))
    for word in words:
        keep.update(ids[t] for t in merged(word, ranks) if t in ids)
    order = sorted(keep)
    new = {o: n for n, o in enumerate(order)}
    print("%d texts use %d tokens, %d kept of %d" % (len(corpus), used, len(order), len(names)))

    os.makedirs(args.out, exist_ok=True)
    for name in ("chat_template.jinja", "special_tokens_map.json"):
        shutil.copy(os.path.join(args.model, name), args.out)
    spec["model"]["vocab"] = {t: new[i] for t, i in sorted(vocab.items(), key=lambda x: x[1]) if i in new}
    kept = spec["model"]["vocab"]
    spec["model"]["merges"] = [[a, b] for a, b in spec["model"]["merges"] if a in kept and b in kept and a + b in kept]
    spec["added_tokens"] = [dict(t, id=new[t["id"]]) for t in spec["added_tokens"] if t["id"] in new]
    post = json.dumps(spec.get("post_processor"))
    if spec.get("post_processor") and "special_tokens" in spec["post_processor"]:
        for t in spec["post_processor"]["special_tokens"].values():
            t["ids"] = [new[i] for i in t["ids"]]
    json.dump(spec, open(os.path.join(args.out, "tokenizer.json"), "w", encoding="utf-8"), ensure_ascii=False)
    cfg = json.load(open(os.path.join(args.model, "tokenizer_config.json"), encoding="utf-8"))
    cfg["added_tokens_decoder"] = {str(new[int(i)]): t for i, t in cfg.get("added_tokens_decoder", {}).items() if int(i) in new}
    json.dump(cfg, open(os.path.join(args.out, "tokenizer_config.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)

    for name in ("config.json", "generation_config.json"):
        c = json.load(open(os.path.join(args.model, name)))
        for key in ("bos_token_id", "eos_token_id", "pad_token_id"):
            if key in c and c[key] is not None:
                c[key] = [new[i] for i in c[key] if i in new] if isinstance(c[key], list) else new[c[key]]
        if "vocab_size" in c:
            c["vocab_size"] = len(order)
        json.dump(c, open(os.path.join(args.out, name), "w"), indent=1)
    weights = load_file(os.path.join(args.model, "model.safetensors"))
    for name, w in list(weights.items()):
        if w.shape[0] == 262144:
            weights[name] = w[torch.tensor(order)].clone()
            print("cut", name, tuple(w.shape), "->", tuple(weights[name].shape))
    save_file(weights, os.path.join(args.out, "model.safetensors"), metadata={"format": "pt"})

    small, wrong = AutoTokenizer.from_pretrained(args.out), 0
    for i in range(0, len(corpus), 2000):
        part = corpus[i:i + 2000]
        for text, a, b in zip(part, old(part)["input_ids"], small(part)["input_ids"]):
            if [new.get(t) for t in a] != b:
                wrong += 1
                if wrong < 4:
                    print("differs:", repr(text[:120]), old.convert_ids_to_tokens(a)[:12], small.convert_ids_to_tokens(b)[:12])
    print("tokenized differently: %d of %d; post processor %s" % (wrong, len(corpus), post[:80]))


if __name__ == "__main__":
    main()
