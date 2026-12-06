#!/usr/bin/env python3
"""Freely worded German commands from a second author: a fresh Claude
session via the Claude Code CLI (`claude -p`, no tools, no knowledge of
the templates or the test sets).

Round 2 showed that a 270M model trained on templates learns their
phrasings, not the meaning: unseen wordings barely improved. This script
asks for many phrasings per intent in different speaking styles; gen_data.py
--llm mixes them in, with the same tool results and replies as the
templates. Phrasings equal to a test command are dropped there.

    python gen_llm.py            # work/llm_phrases.jsonl, ~70 requests, a few minutes
"""
import argparse
import concurrent.futures
import json
import os
import random
import subprocess

HERE = os.path.dirname(os.path.abspath(__file__))

STYLES = ["locker und umgangssprachlich", "kurz und knapp wie ein Zuruf", "sehr höflich", "wie ein Kind spricht",
          "mit Füllwörtern wie ähm, also, na", "ungeduldig", "spielerisch, wie zu einem Haustier",
          "wie ein älterer Mensch", "mit ungewöhnlicher Satzstellung", "als Frage formuliert"]
NUM = {1: "einen", 2: "zwei", 3: "drei", 4: "vier", 5: "fünf"}

# German object name -> label of the robot's object detector (COCO)
OBJECTS = {"Katze": "cat", "Hund": "dog", "Person": "person", "Ball": "ball", "Stuhl": "chair", "Flasche": "bottle",
           "Tasse": "cup", "Sofa": "couch", "Pflanze": "potted plant", "Fernseher": "tv", "Laptop": "laptop",
           "Buch": "book", "Teddybär": "teddy bear", "Vogel": "bird", "Tisch": "dining table", "Rucksack": "backpack",
           "Handy": "cell phone", "Fernbedienung": "remote", "Banane": "banana", "Apfel": "apple",
           "Regenschirm": "umbrella", "Schere": "scissors", "Tastatur": "keyboard", "Uhr": "clock", "Vase": "vase",
           "Bett": "bed", "Fahrrad": "bicycle", "Koffer": "suitcase", "Kuchen": "cake", "Pizza": "pizza",
           "Schüssel": "bowl", "Weinglas": "wine glass", "Maus": "mouse", "Orange": "orange", "Auto": "car"}

ACTIONS = {"sit": "sich hinsetzen (oder hinlegen, ausruhen)", "stand": "aufstehen und sich hinstellen",
           "wave": "winken (zur Begrüßung oder zum Abschied, Hallo oder Tschüss sagen)",
           "push up": "Liegestütze machen (Sport, Kraft zeigen)", "dance": "tanzen",
           "look left": "den Kopf/Blick nach links drehen, ohne zu laufen",
           "look right": "den Kopf/Blick nach rechts drehen, ohne zu laufen",
           "look up": "nach oben schauen (zur Decke, in den Himmel)",
           "look down": "nach unten schauen (auf den Boden)"}


def call(tool, **args):
    return {"name": tool, "arguments": args}


def jobs():
    """(intent key, calls, instruction, n) for every request."""
    out = []
    for d, de in (("forward", "nach vorne laufen/gehen"), ("backward", "rückwärts/zurück laufen")):
        out.append(("walk %s" % d, [call("walk", direction=d, steps=1)],
                    "soll ein Stück %s (ohne Anzahl Schritte zu nennen)" % de, 30))
        out.append(("walk %s" % d, [call("walk", direction=d, steps=1)],
                    "soll ein Stück %s (ohne Anzahl Schritte zu nennen)" % de, 30))
        for n in range(1, 6):
            out.append(("walk %s %d" % (d, n), [call("walk", direction=d, steps=n)],
                        "soll genau %s Schritt%s %s (die Zahl als Wort oder Ziffer)" % (NUM[n], "" if n == 1 else "e", de), 20))
    for d, de in (("left", "links"), ("right", "rechts")):
        for i in range(2):
            out.append(("turn %s" % d, [call("turn", direction=d, steps=1)],
                        "soll sich auf der Stelle nach %s drehen (ohne Anzahl zu nennen)" % de, 30))
        for n in range(2, 6):
            out.append(("turn %s %d" % (d, n), [call("turn", direction=d, steps=n)],
                        "soll sich %s Schritte (oder %s Mal) nach %s drehen" % (NUM[n], NUM[n], de), 20))
    for name, de in ACTIONS.items():
        for i in range(2):
            out.append(("action %s" % name, [call("do_action", name=name)], "soll %s" % de, 30))
    for i in range(3):
        out.append(("stop", [call("stop")], "soll sofort stehen bleiben und jede Bewegung stoppen", 30))
    for i in range(3):
        out.append(("look", [call("look")], "soll sagen, was oder wen er gerade mit seiner Kamera sieht", 30))
    for i in range(3):
        out.append(("distance", [call("distance")],
                    "soll sagen, wie weit das nächste Hindernis oder die Wand vor ihm entfernt ist bzw. ob vorne frei ist", 30))
    for word, label in OBJECTS.items():
        out.append(("search %s" % label, [call("search", label=label)],
                    "soll sich umsehen und nach folgendem Ding suchen: %s" % word, 10))
    return out


def ask(instruction, n, style, timeout=180):
    prompt = ("Schreibe %d verschiedene, natürliche deutsche Sätze, mit denen jemand einem kleinen vierbeinigen "
              "Laufroboter mündlich sagt: er %s. Stil: %s. Sprich den Roboter nicht mit Namen an. Variiere Verben, "
              "Wortwahl und Satzbau stark. Ein Satz pro Zeile, keine Nummerierung, keine Anführungszeichen, sonst "
              "nichts." % (n, instruction, style))
    run = subprocess.run(["claude", "-p", "--model", "sonnet", "--output-format", "text", prompt],
                         capture_output=True, text=True, timeout=timeout)
    return [line.strip(" -•\t") for line in run.stdout.splitlines() if line.strip() and len(line) < 160]


def ask_chat(style, timeout=180):
    prompt = ("Ein kleiner vierbeiniger Laufroboter (er kann laufen, sich drehen, sitzen, winken, tanzen, schauen, "
              "Dinge suchen, aber sonst nichts) wird mündlich angesprochen. Schreibe 30 verschiedene Fragen, "
              "Bemerkungen oder Bitten, die KEINE Bewegung und kein Hinsehen verlangen (Smalltalk, Wissensfragen, "
              "Gefühle, Dinge die er nicht kann wie kochen oder singen). Stil: %s. Zu jeder eine kurze freundliche "
              "Antwort des Roboters auf Deutsch, ein Satz. Format pro Zeile: Frage | Antwort. Sonst nichts." % style)
    run = subprocess.run(["claude", "-p", "--model", "sonnet", "--output-format", "text", prompt],
                         capture_output=True, text=True, timeout=timeout)
    rows = []
    for line in run.stdout.splitlines():
        if line.count("|") == 1:
            q, a = (x.strip() for x in line.split("|"))
            if q and a:
                rows.append((q, a))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", default=os.path.join(HERE, "work", "llm_phrases.jsonl"))
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=3)
    args = parser.parse_args()
    r = random.Random(args.seed)
    work = [(key, calls, instr, n, r.choice(STYLES)) for key, calls, instr, n in jobs()]
    chat_styles = r.sample(STYLES, 5)
    rows, seen = [], set()
    with concurrent.futures.ThreadPoolExecutor(args.workers) as pool:
        futures = {pool.submit(ask, instr, n, style): (key, calls) for key, calls, instr, n, style in work}
        chat = [pool.submit(ask_chat, style) for style in chat_styles]
        for f in concurrent.futures.as_completed(futures):
            key, calls = futures[f]
            try:
                texts = f.result()
            except Exception as e:  # one failed request is not fatal
                print("failed:", key, e)
                continue
            for text in texts:
                if text.lower() not in seen:
                    seen.add(text.lower())
                    rows.append({"intent": key, "calls": calls, "text": text})
        for f in chat:
            for q, a in f.result():
                if q.lower() not in seen:
                    seen.add(q.lower())
                    rows.append({"intent": "chat", "calls": [], "text": q, "reply": a})
    with open(args.out, "w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    print("wrote %d phrasings from %d requests to %s" % (len(rows), len(work) + len(chat_styles), args.out))


if __name__ == "__main__":
    main()
