#!/usr/bin/env python3
"""Train the intent classifier (services/agent/intent.py) with scikit-learn.

Features come from intent.hashed(), the same code the robot runs; the
result is a .npz the robot loads with numpy only.

With --distill the sentences of gen_unlabeled.py join the training rows, with
the labels of FunctionGemma (label.py). --labels says which labels they get:
  teacher   soft labels of the teacher for all of them
  topic     what the sentence was written for, teacher not used
  mixed     (default) sentences not meant for the robot are "none" by topic
            (the teacher is bad at room talk), commands get the teacher's soft
            label, but only where its first choice is the topic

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


def distilled(paths, how, known):
    """[(text, class, weight)] of the teacher's rows; a soft label gives one row per class."""
    out, dropped = [], 0
    for path in paths:
        for row in map(json.loads, open(path, encoding="utf-8")):
            teacher = row.get("teacher", {})     # --labels topic also takes gen_unlabeled.py's file
            topic = "none" if row["topic"].startswith("none") else row["topic"]
            if how == "topic" or (how == "mixed" and topic == "none"):
                soft = {topic: 1.0}
            elif how == "mixed" and max(teacher, key=teacher.get) != topic:
                dropped += 1
                continue
            else:
                soft = {c: p for c, p in teacher.items() if c in known}
            out += [(row["text"], c, p) for c, p in soft.items()]
    print("%d rows from the teacher's sentences, %d sentences dropped" % (len(out), dropped))
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--rows", default=os.path.join(HERE, "work", "rows.jsonl"))
    parser.add_argument("--out", default=os.path.join(HERE, "work", "intent.npz"))
    parser.add_argument("--bits", type=int, default=16)
    parser.add_argument("--c", type=float, default=10.0)
    parser.add_argument("--holdout", type=float, default=0.1, help="random share kept out for a sanity check")
    parser.add_argument("--distill", nargs="*", default=[], help="files of label.py, for --labels topic also of gen_unlabeled.py")
    parser.add_argument("--labels", choices=["mixed", "teacher", "topic"], default="mixed")
    parser.add_argument("--weight", type=float, default=2.0, help="weight of a distilled sentence (generated: 1)")
    args = parser.parse_args()

    rows = [json.loads(line) for line in open(args.rows, encoding="utf-8")]
    random.Random(1).shuffle(rows)
    cut = int(len(rows) * args.holdout)
    test, train = rows[:cut], rows[cut:]
    classes = sorted({r["label"] for r in rows})
    index = {c: i for i, c in enumerate(classes)}
    extra = distilled(args.distill, args.labels, index)
    x = matrix([r["text"] for r in train] + [t for t, _, _ in extra], args.bits)
    y = np.array([index[r["label"]] for r in train] + [index[c] for _, c, _ in extra])
    weight = np.array([1.0] * len(train) + [args.weight * p for _, _, p in extra])
    clf = LogisticRegression(C=args.c, max_iter=2000)
    clf.fit(x, y, sample_weight=weight)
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
