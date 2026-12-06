#!/usr/bin/env python3
"""Synthetic German training data for FunctionGemma 270M and the robot's tools.

Every example is a full conversation in Hugging Face chat format:

    developer prompt -> user command -> tool call(s) -> tool result(s) -> short German reply

or, for chat questions, developer prompt -> user -> German text reply. The
tool results are the exact English strings services/agent/tools.py returns,
so the model learns to turn them into a German sentence.

The 20 commands of spikes/agent/bench_agent.py are never generated
verbatim; they stay a test set.

    python gen_data.py --out work/data.jsonl --n 4000
"""
import argparse
import json
import os
import random
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", ".."))
sys.path.insert(0, os.path.join(HERE, "..", "agent"))

# Short developer prompt: the 270M model learns the task from the data, the
# prompt only has to be identical at training and run time.
PROMPT = ("You control PiCrawler, a small four-legged robot. Commands come in German. "
          "Call the matching tool, then answer in one short German sentence.")

WAKE = ["", "", "", "", "Krabbler, ", "Krabbler ", "Krabble, ", "Roboter, ", "Robote ", "Crawler, ",
        "Hey Krabbler, ", "Hallo Roboter, "]
PLEASE_PRE = ["", "", "", "Bitte ", "Kannst du bitte ", "Könntest du ", "Würdest du bitte ", "Jetzt "]
PLEASE_POST = ["", "", "", " bitte", " mal", " jetzt", " sofort"]
END = [".", ".", "!", "", "?"]

NUM_WORDS = {1: ["einen", "ein", "1"], 2: ["zwei", "2"], 3: ["drei", "3"], 4: ["vier", "4"],
             5: ["fünf", "5"]}
NUM_SPOKEN = {1: "einen Schritt", 2: "zwei Schritte", 3: "drei Schritte", 4: "vier Schritte",
              5: "fünf Schritte"}

LABELS = {  # German word (with article forms) -> COCO label the detector uses
    "Katze": ("cat", "die", "eine"), "Hund": ("dog", "den", "einen"), "Person": ("person", "die", "eine"),
    "Mensch": ("person", "den", "einen"), "Ball": ("ball", "den", "einen"), "Stuhl": ("chair", "den", "einen"),
    "Flasche": ("bottle", "die", "eine"), "Tasse": ("cup", "die", "eine"), "Becher": ("cup", "den", "einen"),
    "Sofa": ("couch", "das", "ein"), "Couch": ("couch", "die", "eine"), "Pflanze": ("potted plant", "die", "eine"),
    "Fernseher": ("tv", "den", "einen"), "Laptop": ("laptop", "den", "einen"), "Buch": ("book", "das", "ein"),
    "Teddy": ("teddy bear", "den", "einen"), "Vogel": ("bird", "den", "einen"), "Tisch": ("dining table", "den", "einen"),
    "Rucksack": ("backpack", "den", "einen"), "Handy": ("cell phone", "das", "ein"),
}
LABEL_DE = {"cat": "Katze", "dog": "Hund", "person": "Person", "sports ball": "Ball", "ball": "Ball",
            "chair": "Stuhl", "bottle": "Flasche", "cup": "Tasse", "couch": "Sofa", "potted plant": "Pflanze",
            "tv": "Fernseher", "laptop": "Laptop", "book": "Buch", "teddy bear": "Teddy", "bird": "Vogel",
            "dining table": "Tisch", "backpack": "Rucksack", "cell phone": "Handy"}
INDEF = {"Katze": "eine", "Person": "eine", "Flasche": "eine", "Tasse": "eine", "Pflanze": "eine"}
SIDE_DE = {"left": "links", "center": "in der Mitte", "right": "rechts"}
NEAR_DE = {"close": "ganz nah", "at medium distance": "mittelweit entfernt", "far away": "weit weg"}

# the bench cases (spikes/agent/bench_agent.py) must not appear in the data
try:
    from bench_agent import CASES  # noqa: E402
    HELD_OUT = {text.strip().lower().rstrip(".!?") for text, _ in CASES}
except Exception:  # bench_agent imports services.*; fine to run without
    HELD_OUT = set()


def call(tool, **args):
    return {"type": "function", "function": {"name": tool, "arguments": args}}


def phrase(r, core, question=False):
    """Wrap a command core ("lauf zwei Schritte nach vorne") with wake word,
    politeness (commands only) and punctuation, with random casing like
    whisper output."""
    pre = "" if question else r.choice(PLEASE_PRE)
    post = "" if question else r.choice(PLEASE_POST)
    text = r.choice(WAKE) + (pre + core if pre else core[0].upper() + core[1:]) + post
    text = text.replace("  ", " ").strip()
    if question:
        text += r.choice(["?", "?", "?", ""])
    elif pre.startswith(("Kannst", "Könntest", "Würdest")):
        text += "?"
    else:
        text += r.choice(END)
    if r.random() < 0.1:
        text = text.lower()
    return text


# --- tool results (exact strings of services/agent/tools.py) and German replies

def result_walk(r, direction, n):
    if direction == "forward" and r.random() < 0.12:
        cm = r.randint(5, 19)
        return ("Not walking forward: obstacle %d cm ahead." % cm,
                r.choice(["Ich laufe nicht los, vor mir ist ein Hindernis in %d Zentimetern." % cm,
                          "Da ist ein Hindernis %d Zentimeter vor mir, ich bleibe stehen." % cm]))
    failure = maybe_failure(r)
    if failure:
        return failure
    where = "nach vorne" if direction == "forward" else "zurück"
    return ("Walked %s %d step(s)." % (direction, n),
            r.choice(["Ich bin %s %s gelaufen." % (NUM_SPOKEN[n], where), "Okay, %s %s." % (NUM_SPOKEN[n], where),
                      "Erledigt, %s %s." % (NUM_SPOKEN[n], where)]))


def result_turn(r, direction, n):
    failure = maybe_failure(r)
    if failure:
        return failure
    side = "links" if direction == "left" else "rechts"
    steps = NUM_SPOKEN[n].replace("Schritt", "Schritt")
    return ("Turned %s %d step(s)." % (direction, n),
            r.choice(["Ich habe mich %s nach %s gedreht." % (steps, side), "Okay, ich habe mich nach %s gedreht." % side,
                      "Erledigt, %s nach %s." % (steps, side)]))


ACTION_DE = {"stand": ["Ich stehe.", "Okay, ich bin aufgestanden."], "sit": ["Ich sitze.", "Okay, ich habe mich hingesetzt."],
             "wave": ["Hallo! Ich habe gewinkt.", "Ich winke dir zu."], "push up": ["Ich habe Liegestütze gemacht.", "Puh, Liegestütze erledigt."],
             "dance": ["Ich habe getanzt.", "Das war mein Tanz."], "look left": ["Ich schaue nach links."],
             "look right": ["Ich schaue nach rechts."], "look up": ["Ich schaue nach oben."], "look down": ["Ich schaue nach unten."]}


def result_action(r, name):
    failure = maybe_failure(r)
    if failure:
        return failure
    return "Did %s." % name, r.choice(ACTION_DE[name])


def maybe_failure(r):
    x = r.random()
    if x < 0.04:
        return "Failed: the body service is offline.", "Ich kann mich gerade nicht bewegen, mein Körper ist nicht erreichbar."
    if x < 0.07:
        return "Stopped (obstacle).", "Ich habe wegen eines Hindernisses angehalten."
    if x < 0.09:
        return "The body refused: manual control active.", "Das geht gerade nicht, ich werde manuell gesteuert."
    return None


def random_scene(r, must=None):
    labels = [l for l in set(LABEL_DE) - {"ball"}]
    objs = []
    if must:
        objs.append(must)
    for _ in range(r.choice([0, 0, 1, 1, 2])):
        objs.append(r.choice(labels))
    out = []
    for label in dict.fromkeys(objs):
        out.append((label, r.choice(list(SIDE_DE)), r.choice(list(NEAR_DE)), round(r.uniform(0.5, 0.95), 2)))
    return out


def scene_text(scene):
    if not scene:
        return "Nothing recognized in view."
    return "I see: " + "; ".join("%s on the %s, %s (score %.2f)" % o for o in scene) + "."


def scene_german(scene):
    if not scene:
        return "Ich sehe gerade nichts, was ich erkenne."
    parts = []
    for label, side, near, _ in scene:
        word = LABEL_DE[label]
        parts.append("%s %s %s, %s" % (INDEF.get(word, "einen" if word in ("Hund", "Ball", "Stuhl", "Fernseher", "Laptop",
                                                                            "Teddy", "Vogel", "Tisch", "Rucksack") else "ein"),
                                        word, SIDE_DE[side], NEAR_DE[near]))
    return "Ich sehe " + " und ".join(parts) + "."


# --- command families: each returns (user text, [calls], [(tool name, result)], reply)

def gen_walk(r):
    direction = r.choice(["forward", "backward"])
    n = r.choice([None, 1, 2, 2, 3, 3, 4, 5])
    verb = r.choice(["lauf", "geh", "krabbel", "beweg dich", "mach", "lauf mal", "geh mal", "läuft"])
    where = r.choice(["nach vorne", "vorwärts", "geradeaus", "vor"] if direction == "forward"
                     else ["zurück", "rückwärts", "nach hinten"])
    if n is None:
        core = "%s %s" % (verb if verb != "mach" else "geh", where)
        steps = 1
    else:
        steps = n
        count = r.choice(NUM_WORDS[n])
        unit = "Schritt" if n == 1 else "Schritte"
        core = r.choice(["%s %s %s %s" % (verb, count, unit, where), "%s %s %s" % (verb, where, count + " " + unit)])
    res, reply = result_walk(r, direction, steps)
    return phrase(r, core), [call("walk", direction=direction, steps=steps)], [("walk", res)], reply


def gen_turn(r):
    direction = r.choice(["left", "right"])
    side = "links" if direction == "left" else "rechts"
    n = r.choice([None, None, 1, 2, 3, 4, 5])
    verb = r.choice(["dreh dich", "dreh dich mal", "wende dich", "drehe dich", "dreh"])
    if n is None:
        core = r.choice(["%s nach %s" % (verb, side), "%s %s" % (verb, side), "%s %s herum" % (verb, side)])
        steps = 1
    else:
        steps = n
        unit = "Schritt" if n == 1 else "Schritte"
        core = r.choice(["%s %s %s nach %s" % (verb, r.choice(NUM_WORDS[n]), unit, side),
                         "%s um %s %s nach %s" % (verb, r.choice(NUM_WORDS[n]), unit, side)])
    res, reply = result_turn(r, direction, steps)
    return phrase(r, core), [call("turn", direction=direction, steps=steps)], [("turn", res)], reply


ACTION_PHRASES = {
    "sit": ["setz dich", "setz dich hin", "sitz", "hinsetzen", "Platz", "setzt dich hin", "setz dich bitte hin"],
    "stand": ["steh auf", "aufstehen", "stell dich hin", "stell dich auf", "hoch mit dir"],
    "wave": ["wink", "winke", "wink mir zu", "sag hallo", "begrüß mich", "wink doch mal"],
    "push up": ["mach Liegestütze", "mach ein paar Liegestützen", "zeig mir Liegestütze", "Liegestütze"],
    "dance": ["tanz", "tanz mal", "tanze für uns", "zeig mir einen Tanz", "kannst du tanzen"],
    "look left": ["schau nach links", "guck nach links", "blick nach links", "schau links"],
    "look right": ["schau nach rechts", "guck nach rechts", "blick nach rechts", "schau rechts"],
    "look up": ["schau nach oben", "guck nach oben", "schau hoch", "blick nach oben", "guck hoch"],
    "look down": ["schau nach unten", "guck nach unten", "schau runter", "blick nach unten"],
}


def gen_action(r):
    # look-* actions are weighted up: the untrained models confused them with the look tool
    name = r.choice(list(ACTION_PHRASES) + ["look left", "look right", "look up", "look down"])
    res, reply = result_action(r, name)
    return phrase(r, r.choice(ACTION_PHRASES[name])), [call("do_action", name=name)], [("do_action", res)], reply


def gen_stop(r):
    core = r.choice(["stopp", "stop", "halt", "hör auf", "anhalten", "bleib stehen", "sofort stehen bleiben", "aus", "genug"])
    return phrase(r, core), [call("stop")], [("stop", "Stopped.")], r.choice(["Ich stoppe.", "Okay, ich halte an."])


def gen_look(r):
    core = r.choice(["was siehst du", "was siehst du gerade", "was ist vor dir", "beschreib was du siehst",
                     "was kannst du sehen", "siehst du jemanden", "was ist um dich herum", "was ist da",
                     "schau dich um und sag mir was du siehst", "erkennst du etwas"])
    scene = random_scene(r)
    if r.random() < 0.05:
        return phrase(r, core, question=True), [call("look")], [("look", "The camera reports nothing (vision service offline or detection off).")], \
            "Meine Kamera liefert gerade nichts."
    return phrase(r, core, question=True), [call("look")], [("look", scene_text(scene))], scene_german(scene)


def gen_distance(r):
    core = r.choice(["wie weit ist das nächste Hindernis", "wie weit ist die Wand weg", "wie viel Platz hast du vorne",
                     "wie groß ist der Abstand nach vorne", "ist vor dir frei", "miss den Abstand",
                     "wie weit ist es bis zur Wand", "wie nah ist das Hindernis", "wie viel Platz ist vor dir"])
    if r.random() < 0.08:
        return phrase(r, core, question=True), [call("distance")], [("distance", "No distance reading.")], \
            "Ich kann den Abstand gerade nicht messen."
    cm = r.randint(8, 250)
    return phrase(r, core, question=True), [call("distance")], [("distance", "Obstacle %d cm ahead." % cm)], \
        r.choice(["Das nächste Hindernis ist %d Zentimeter entfernt." % cm, "Vor mir sind %d Zentimeter Platz." % cm])


def gen_search(r):
    word = r.choice(list(LABELS))
    label, def_art, indef_art = LABELS[word]
    core = r.choice(["such %s %s" % (def_art, word), "finde %s %s" % (indef_art, word), "wo ist %s %s" % (def_art, word),
                     "suche %s %s" % (indef_art, word), "such mal nach %s %s" % ({"die": "der", "den": "dem", "das": "dem"}[def_art], word),
                     "kannst du %s %s finden" % (def_art, word), "halte Ausschau nach %s %s" % (
                         {"eine": "einer", "einen": "einem", "ein": "einem"}[indef_art], word)])
    found_label = "sports ball" if label == "ball" else label
    if r.random() < 0.6:
        turns = r.randint(0, 8)
        scene = random_scene(r, must=found_label)
        res = "Found %s after %d turn(s). %s" % (found_label, turns, scene_text(scene))
        reply = r.choice(["Ich habe %s %s gefunden." % (def_art if def_art != "die" else "die", word),
                          "Gefunden! " + scene_german(scene)])
    else:
        res = "Did not find %s after a full turn." % found_label
        reply = "Ich habe %s %s gefunden." % ({"eine": "keine", "einen": "keinen", "ein": "kein"}[indef_art], word)
    return phrase(r, core), [call("search", label=label)], [("search", res)], reply


def gen_two(r):
    """Two movements in one sentence -> two calls in order."""
    parts = []
    for fam in r.sample([gen_walk, gen_turn, gen_action], 2):
        parts.append(fam(r))
    joiner = r.choice([" und dann ", " und ", ", danach ", " und anschließend "])
    core1 = strip_wrapping(parts[0][0])
    core2 = strip_wrapping(parts[1][0])
    text = phrase(r, core1 + joiner + core2[0].lower() + core2[1:])
    calls = parts[0][1] + parts[1][1]
    results = parts[0][2] + parts[1][2]
    reply = r.choice(["Erledigt.", "Okay, beides gemacht.", parts[1][3]])
    return text, calls, results, reply


def strip_wrapping(text):
    for w in sorted(set(WAKE) | set(PLEASE_PRE), key=len, reverse=True):
        if w and text.startswith(w):
            text = text[len(w):]
    for w in sorted(PLEASE_POST, key=len, reverse=True):
        if w and text.rstrip(".!?").endswith(w):
            text = text.rstrip(".!?")[:-len(w)]
    return text.rstrip(".!? ")


CHAT = [
    (["wie heißt du", "wer bist du", "wie ist dein Name", "stell dich vor"],
     ["Ich bin PiCrawler, ein kleiner Roboter mit vier Beinen.", "Ich heiße PiCrawler."]),
    (["erzähl mir einen Witz", "erzähl einen kurzen Witz", "kennst du einen Witz", "sag was Lustiges"],
     ["Warum laufen Roboter nie weg? Sie haben keine Lust auf Kurzschluss.", "Was macht ein Roboter am Strand? Er sammelt Mikrochips."]),
    (["wie spät ist es", "wie viel Uhr ist es", "welcher Tag ist heute", "welches Datum haben wir"],
     ["Das weiß ich leider nicht, ich habe keine Uhr.", "Eine Uhr habe ich leider nicht."]),
    (["wie geht es dir", "alles gut bei dir", "wie fühlst du dich"],
     ["Mir geht es gut, danke!", "Alles bestens, meine Servos sind bereit."]),
    (["danke", "vielen Dank", "super gemacht", "gut gemacht", "toll"],
     ["Gern geschehen!", "Danke!"]),
    (["was kannst du", "was kannst du alles", "hilfe", "was kann ich dir sagen"],
     ["Ich kann laufen, mich drehen, sitzen, winken, tanzen, Dinge suchen und sagen, was ich sehe.",
      "Sag mir zum Beispiel: lauf zwei Schritte nach vorne, dreh dich nach links oder such die Katze."]),
    (["gute Nacht", "tschüss", "bis später", "auf Wiedersehen"],
     ["Gute Nacht!", "Tschüss, bis bald!"]),
    (["wie ist das Wetter", "regnet es draußen", "wie warm ist es"],
     ["Das kann ich von hier nicht sehen.", "Dafür habe ich leider keinen Sensor."]),
    (["fliege zum Mond", "spring über den Tisch", "koch mir einen Kaffee", "mach das Licht an"],
     ["Das kann ich leider nicht.", "Dafür bin ich nicht gebaut."]),
]


def gen_chat(r):
    questions, answers = r.choice(CHAT)
    return phrase(r, r.choice(questions), question=True), [], [], r.choice(answers)


FAMILIES = [(gen_walk, 16), (gen_turn, 14), (gen_action, 22), (gen_stop, 5), (gen_look, 8), (gen_distance, 7),
            (gen_search, 12), (gen_two, 6), (gen_chat, 10)]


def example(r):
    fams, weights = zip(*FAMILIES)
    while True:
        text, calls, results, reply = r.choices(fams, weights)[0](r)
        if text.strip().lower().rstrip(".!?") not in HELD_OUT:
            break
    messages = [{"role": "developer", "content": PROMPT}, {"role": "user", "content": text}]
    if calls:
        messages.append({"role": "assistant", "tool_calls": calls})
        for name, res in results:
            messages.append({"role": "tool", "name": name, "content": res})
    messages.append({"role": "assistant", "content": reply})
    return {"messages": messages}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", default=os.path.join(HERE, "work", "data.jsonl"))
    parser.add_argument("--n", type=int, default=4000)
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()
    r = random.Random(args.seed)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    seen = set()
    with open(args.out, "w", encoding="utf-8") as f:
        while len(seen) < args.n:
            ex = example(r)
            key = json.dumps(ex, ensure_ascii=False, sort_keys=True)
            if key in seen:
                continue
            seen.add(key)
            f.write(key + "\n")
    print("wrote %d examples to %s" % (len(seen), args.out))


if __name__ == "__main__":
    main()
