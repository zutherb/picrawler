"""PiCrawler intent classifier, standalone: python intent_model.py "geh zwei Schritte vor"

Needs numpy only. The same text splitting and scoring as services/agent/intent.py
in https://github.com/zutherb/picrawler, where the robot's rules around it live.
"""
import re
import sys
import zlib

import numpy as np

WORD = re.compile(r"[a-zäöüß0-9]+")


def features(text):
    """Words, word pairs and the 2- to 5-character pieces of every word."""
    ws = WORD.findall(text.lower())
    out = ["w:" + w for w in ws] + ["b:%s_%s" % pair for pair in zip(ws, ws[1:])]
    for w in ("<%s>" % w for w in ws):
        out += ["c:" + w[i:i + n] for n in range(2, 6) for i in range(len(w) - n + 1)]
    return out


class IntentModel:

    def __init__(self, path="intent.npz"):
        data = np.load(path, allow_pickle=False)
        self.weights, self.bias = data["weights"].astype(np.float32), data["bias"]
        self.classes, self.bits = [str(c) for c in data["classes"]], int(data["bits"])

    def predict(self, text, top=3):
        """[(class, probability), ...], best first. The robot acts from 0.6 on."""
        counts = {}
        for f in features(text):
            bucket = zlib.crc32(f.encode("utf-8")) & ((1 << self.bits) - 1)
            counts[bucket] = counts.get(bucket, 0) + 1
        s = self.bias.copy()
        if counts:
            values = np.array(list(counts.values()), dtype=np.float32)
            s += values / np.sqrt((values * values).sum()) @ self.weights[list(counts)]
        p = np.exp(s - s.max())
        p /= p.sum()
        return [(self.classes[i], float(p[i])) for i in np.argsort(-p)[:top]]


if __name__ == "__main__":
    model = IntentModel()
    for name, probability in model.predict(" ".join(sys.argv[1:])):
        print("%-20s %.2f" % (name, probability))
