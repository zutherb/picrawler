#!/usr/bin/env python3
"""Training commands as whisper hears them.

    Mac:  python asr_noise.py export --n 600            # work/asr_src.jsonl
    Pi:   python asr_noise.py transcribe asr_src.jsonl asr_heard.jsonl
    Mac:  python gen_data.py --asr work/asr_heard.jsonl  # mixes them in

export writes generated conversations (gen_data.py, another seed) with the
wake word removed from the command. transcribe speaks "Krabbler, <command>"
with the robot's Piper voice, sends it through services/sensor_speech/asr.py
(padding, prompt) to whisper-server and strips the wake word with the
agent's own code, exactly like the microphone path. The conversation keeps
its tool calls, so the model learns "kred ich nach rechts" -> turn right.
Commands whose wake word whisper lost are dropped (the agent would ignore
them too).
"""
import argparse
import json
import os
import random
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))


def export(args):
    sys.path.insert(0, HERE)
    import gen_data
    r = random.Random(args.seed)
    with open(args.out, "w", encoding="utf-8") as f:
        n = 0
        while n < args.n:
            ex = gen_data.example(r)
            text = ex["messages"][1]["content"]
            for w in sorted(set(gen_data.WAKE), key=len, reverse=True):
                if w and text.startswith(w):
                    text = text[len(w):]
                    break
            ex["speak"] = text[0].upper() + text[1:]
            f.write(json.dumps(ex, ensure_ascii=False) + "\n")
            n += 1
    print("wrote", args.n, "to", args.out)


def transcribe(args):
    src = os.environ.get("PICRAWLER_SRC", "/opt/picrawler/src")
    sys.path.insert(0, src)
    sys.path.insert(0, os.path.join(HERE, "..", "agent"))
    from bench_asr import piper, to_16k
    from services.agent.agent import Agent
    from services.sensor_speech.asr import WhisperServer
    asr = WhisperServer(args.whisper, "de", timeout=120, prompt=args.prompt)
    agent = Agent(lambda *a: None, [], world=object())
    tmp = tempfile.mkdtemp(prefix="asr-noise-")
    path = os.path.join(tmp, "c.wav")
    done = 0
    if os.path.exists(args.dst):
        done = sum(1 for _ in open(args.dst, encoding="utf-8"))
    with open(args.src, encoding="utf-8") as fin, open(args.dst, "a", encoding="utf-8") as fout:
        for i, line in enumerate(fin):
            if i < done:
                continue        # resume
            ex = json.loads(line)
            piper(args.piper, args.voice, "%s, %s" % (args.wake_word, ex["speak"]), path)
            heard = asr.transcribe(to_16k(path, None)).strip()
            ex["heard"] = heard
            ex["command"] = agent.strip_wake_word(heard)
            fout.write(json.dumps(ex, ensure_ascii=False) + "\n")
            fout.flush()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("export")
    e.add_argument("--n", type=int, default=600)
    e.add_argument("--seed", type=int, default=11)
    e.add_argument("--out", default=os.path.join(HERE, "work", "asr_src.jsonl"))
    t = sub.add_parser("transcribe")
    t.add_argument("src")
    t.add_argument("dst")
    t.add_argument("--whisper", default="http://127.0.0.1:8082/inference")
    t.add_argument("--prompt", default="Krabbler, PiCrawler, Roboter.")
    t.add_argument("--wake-word", default="Krabbler")
    t.add_argument("--piper", default="/opt/picrawler/piper/piper")
    t.add_argument("--voice", default="/var/lib/picrawler/speech/de_DE-thorsten-medium.onnx")
    args = parser.parse_args()
    export(args) if args.cmd == "export" else transcribe(args)


if __name__ == "__main__":
    main()
