#!/usr/bin/env python3
"""Train the intent classifier (services/agent/intent.py) with scikit-learn.

Features come from intent.hashed(), the same code the robot runs; the
result is a .npz the robot loads with numpy only.

    .venv/bin/python train.py --rows work/rows.jsonl --out work/intent.npz [--bits 16] [--c 10]
"""
import argparse
import json
import os
import random
import sys

import numpy as np
from scipy.sparse import csr_matrix
from sklearn.linear_model import LogisticRegression

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", ".."))
from services.agent.intent import IntentModel, hashed  # noqa: E402


def matrix(texts, bits):
    data, idx, ptr = [], [], [0]
    for text in texts:
        counts = hashed(text, bits)
        v = np.array(list(counts.values()), dtype=np.float64)
        v /= np.sqrt((v * v).sum()) if len(v) else 1.0
        idx += list(counts.keys())
        data += list(v)
        ptr.append(len(idx))
    return csr_matrix((data, idx, ptr), shape=(len(texts), 1 << bits))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--rows", default=os.path.join(HERE, "work", "rows.jsonl"))
    parser.add_argument("--out", default=os.path.join(HERE, "work", "intent.npz"))
    parser.add_argument("--bits", type=int, default=16)
    parser.add_argument("--c", type=float, default=10.0)
    parser.add_argument("--holdout", type=float, default=0.1, help="random share kept out for a sanity check")
    args = parser.parse_args()

    rows = [json.loads(line) for line in open(args.rows, encoding="utf-8")]
    random.Random(1).shuffle(rows)
    cut = int(len(rows) * args.holdout)
    test, train = rows[:cut], rows[cut:]
    classes = sorted({r["label"] for r in rows})
    index = {c: i for i, c in enumerate(classes)}
    x = matrix([r["text"] for r in train], args.bits)
    y = np.array([index[r["label"]] for r in train])
    clf = LogisticRegression(C=args.c, max_iter=2000)
    clf.fit(x, y)
    np.savez_compressed(args.out, weights=clf.coef_.T.astype(np.float16), bias=clf.intercept_.astype(np.float32),
                        classes=np.array(classes), bits=np.array(args.bits))

    model = IntentModel(args.out)       # the robot's code path, float16 weights included
    wrong = [(r, model.predict(r["text"], 1)[0]) for r in test]
    wrong = [(r, p) for r, p in wrong if p[0] != r["label"]]
    print("%d classes, %d train, holdout %d/%d right, %.1f MB" % (
        len(classes), len(train), len(test) - len(wrong), len(test), os.path.getsize(args.out) / 1e6))
    for r, (c, p) in wrong[:15]:
        print("  %-45s %-18s -> %s %.2f" % (r["text"][:45], r["label"], c, p))


if __name__ == "__main__":
    main()
