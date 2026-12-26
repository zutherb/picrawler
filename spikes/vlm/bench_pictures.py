"""How well a vision language model answers the agent's questions about pictures.

    python -m spikes.vlm.bench_pictures --url http://127.0.0.1:8000 --model qwen3-vl:2b [--chat]

Asks the server the agent uses (services/llm on the robot) or, for a test
beforehand, an Ollama on another machine, with the prompts of
services/agent/see.py, about public COCO pictures (downloaded to --images).
Prints how often a yes/no question was right, the descriptions, and times.
"""
import argparse
import concurrent.futures
import os
import re
import statistics
import time
import urllib.request

from services.agent import see
from services.agent.chat import ChatBrain, Stream, chat_body

COCO = "http://images.cocodataset.org/val2017/000000%s.jpg"
ROOMS = ("000139", "000632", "000802", "001503", "001675", "001993", "005060", "006763", "007574", "010363",
         "013729", "039769")
# German, English, the pictures it is in (judged by eye)
THINGS = (
    ("eine Katze", "a cat", "001675 010363 039769"), ("ein Bett", "a bed", "000632 001993"),
    ("eine Flasche", "a bottle", "007574 013729"), ("einen Kühlschrank", "a refrigerator", "000139 000802 007574"),
    ("einen Schlüssel", "a key", ""), ("eine Brille", "glasses", "006763"),
    ("eine Fernbedienung", "a remote control", "039769"), ("einen Spiegel", "a mirror", "000632 005060"),
    ("einen Korb", "a basket", "000632"), ("eine Socke", "a sock", ""),
    ("eine Person", "a person", "000139 005060 006763 013729"), ("einen Hund", "a dog", ""))
CHAT = {"de": ("Wie geht es dir?", "Was kannst du alles?", "Erzähl mir einen Witz.", "Warum ist der Himmel blau?",
               "Was ist die Hauptstadt von Frankreich?", "Magst du Katzen?"),
        "en": ("How are you?", "Tell me a joke.", "Why is the sky blue?")}


def pictures(folder):
    os.makedirs(folder, exist_ok=True)
    found = {}
    for name in ROOMS:
        path = os.path.join(folder, name + ".jpg")
        if not os.path.exists(path):
            urllib.request.urlretrieve(COCO % name, path)
        with open(path, "rb") as f:
            found[name] = f.read()
    return found


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--url", default="http://127.0.0.1:8000")
    p.add_argument("--model", default="qwen3-vl:2b")
    p.add_argument("--images", default=os.path.expanduser("~/vlm-pictures"))
    p.add_argument("--languages", nargs="+", default=["de", "en"])
    p.add_argument("--question", help="another yes/no question with %%s for the thing")
    p.add_argument("--parallel", type=int, default=1, help="1 on the Hailo")
    p.add_argument("--chat", action="store_true", help="small talk only")
    args = p.parse_args()

    if args.chat:
        for language in args.languages:
            brain = ChatBrain(args.url, args.model, language, timeout=60)
            for text in CHAT[language]:
                t = time.monotonic()
                print("%s: %s -> %s (%.1f s)" % (language, text, brain.ask(text), time.monotonic() - t), flush=True)
        return

    shown = pictures(args.images)
    client = ChatBrain(args.url, args.model, timeout=60)

    def ask(question, picture, language, max_tokens=None):
        body = chat_body(args.model, see.SYSTEM[language], question, shown[picture], temperature=0.0, max_tokens=max_tokens)
        stream = Stream(client.host, client.port, body, client.timeout)
        t = time.monotonic()
        stream.start()
        return client.read(stream), time.monotonic() - t

    for language in args.languages:
        asked = [(thing[1], picture, picture in thing[2].split(),
                  (args.question or see.YES_NO[language]) % thing[0 if language == "de" else 1])
                 for thing in THINGS for picture in ROOMS]
        with concurrent.futures.ThreadPoolExecutor(args.parallel) as pool:
            answers = list(pool.map(lambda a: ask(a[3], a[1], language, 4), asked))
        said = [bool(see.YES.search(text)) for text, _ in answers]
        there = [s for s, a in zip(said, asked) if a[2]]
        absent = [s for s, a in zip(said, asked) if not a[2]]
        print("%s: there %d/%d yes, not there %d/%d no, median %.1f s" % (
            language, sum(there), len(there), len(absent) - sum(absent), len(absent),
            statistics.median(s for _, s in answers)))
        print("   wrong:", ", ".join("%s %s %r" % (a[0], a[1], text) for s, a, (text, _) in zip(said, asked, answers)
                                    if s != a[2] or not (see.YES.search(text) or see.NO.search(text))), flush=True)
    if args.question:
        return
    for picture in ROOMS:
        for language, question in (("de", "Was siehst du?"), ("en", "What do you see?")):
            if language in args.languages:
                text, seconds = ask(question, picture, language)
                print("%s %s %.1f s: %s" % (picture, language, seconds, re.sub(r"\s+", " ", text)), flush=True)


if __name__ == "__main__":
    main()
