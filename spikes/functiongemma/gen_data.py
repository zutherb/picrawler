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
import re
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
sys.path.insert(0, HERE)
from fresh_cases import FRESH, FRESH2, FRESH3  # noqa: E402
HELD_OUT |= {text.strip().lower().rstrip(".!?") for text, _ in FRESH + FRESH2 + FRESH3}


def norm(text):
    return " ".join(text.lower().replace(",", " ").split()).rstrip(".!? ")


HELD_OUT_NORM = {norm(t) for t in HELD_OUT}


def held_out(text):
    """A test command, also behind a wake word, filler or politeness word."""
    return norm(text) in HELD_OUT_NORM or norm(strip_wrapping(text)) in HELD_OUT_NORM


def call(tool, **args):
    return {"type": "function", "function": {"name": tool, "arguments": args}}


def phrase(r, core, question=False, plain=False):
    """Wrap a command core ("lauf zwei Schritte nach vorne") with wake word,
    politeness (commands only, not plain statements) and punctuation, with
    random casing like whisper output."""
    pre = "" if question or plain else r.choice(PLEASE_PRE)
    post = "" if question or plain else r.choice(PLEASE_POST)
    filler = r.choice(FILLER)
    body = pre + core if pre else core
    if not filler:
        body = body[0].upper() + body[1:]
    text = r.choice(WAKE) + filler + body + post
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

FILLER = ["", "", "", "", "", "", "ähm, ", "äh ", "also, ", "na los, ", "okay, ", "so, ", "und jetzt ", "hey, "]


def count_phrase(r, n):
    """'zwei Schritte' in its spoken variants."""
    unit = "Schritt" if n == 1 else "Schritte"
    word = r.choice(NUM_WORDS[n])
    return r.choice(["%s %s" % (word, unit), "%s %s" % (word, unit), "%s %s weit" % (word, unit),
                     "um %s %s" % (word, unit), "so %s %s" % (word, unit)])


WALK_VERBS = ["lauf", "geh", "krabbel", "beweg dich", "lauf mal", "geh mal", "läuft", "marschier", "stapf",
              "tapp", "fahr", "rück", "wackel", "schreite", "lauf bitte", "beweg dich mal", "krabbel mal", "komm"]
WALK_WHERE = {"forward": ["nach vorne", "nach vorn", "vorwärts", "geradeaus", "vor", "nach vorne raus",
                          "näher"],
              "backward": ["zurück", "rückwärts", "nach hinten", "weg", "von mir weg", "retour", "ein Stück zurück"]}
WALK_FREE = {"forward": ["vorwärts marsch", "los, vorwärts", "komm näher", "weiter geht's", "ein Stück vor", "ein bisschen vor", "ein Stückchen nach vorn",
                         "etwas nach vorne", "auf geht's, nach vorne"],
             "backward": ["zurück mit dir", "weg da", "tritt zurück", "zieh dich zurück",
                          "ein Stück zurück", "ein bisschen rückwärts", "etwas nach hinten", "mach einen Schritt zurück", "nicht so nah, zurück"]}


def gen_walk(r):
    direction = r.choice(["forward", "backward"])
    n = r.choice([None, None, 1, 2, 2, 3, 3, 4, 5])
    verb = r.choice(WALK_VERBS)
    where = r.choice(WALK_WHERE[direction])
    if n is None:
        steps = 1
        core = r.choice(["%s %s" % (verb, where)] * 2 + WALK_FREE[direction])
    else:
        steps = n
        count = count_phrase(r, n)
        core = r.choice(["%s %s %s" % (verb, count, where), "%s %s %s" % (verb, where, count),
                         "%s %s" % (count, where), "%s %s, %s" % (where, r.choice(NUM_WORDS[n]), "Schritt" if n == 1 else "Schritte"),
                         "%s %s %s" % (count, where, r.choice(["gehen", "laufen", "marschieren", "krabbeln"]))])
    res, reply = result_walk(r, direction, steps)
    return phrase(r, core), [call("walk", direction=direction, steps=steps)], [("walk", res)], reply


TURN_VERBS = ["dreh dich", "dreh dich mal", "wende dich", "drehe dich", "dreh", "wende", "dreh dich bitte", "kreisel"]


def gen_turn(r):
    direction = r.choice(["left", "right"])
    side = "links" if direction == "left" else "rechts"
    n = r.choice([None, None, None, 1, 2, 3, 4, 5])
    verb = r.choice(TURN_VERBS)
    if n is None:
        steps = 1
        core = r.choice(["%s nach %s" % (verb, side), "%s %s" % (verb, side), "%s %s herum" % (verb, side),
                         "%s %srum" % (verb, side), "%s %sherum" % (verb, side), "nach %s drehen" % side,
                         "%s abbiegen" % side, "%s abbiegen" % side, "biege nach %s ab" % side,
                         "%s ein wenig nach %s" % (verb, side), "%s um die Kurve" % side,
                         "%s zur %s Seite" % (verb, "linken" if side == "links" else "rechten")])
        if r.random() < 0.08:
            steps, core = 5, r.choice(["dreh dich um", "umdrehen", "kehrt", "dreh dich einmal um", "kehrtwende"])
    else:
        steps = n
        core = r.choice(["%s %s nach %s" % (verb, count_phrase(r, n), side),
                         "%s %s %s" % (count_phrase(r, n), side + "rum", "drehen"),
                         "%s %s, %s" % (verb, side, count_phrase(r, n))])
    res, reply = result_turn(r, direction, steps)
    return phrase(r, core), [call("turn", direction=direction, steps=steps)], [("turn", res)], reply


ACTION_PHRASES = {
    "sit": ["setz dich", "setz dich hin", "sitz", "hinsetzen", "Platz", "setzt dich hin", "setz dich bitte hin",
            "mach Sitz", "leg dich hin", "hinlegen", "mach Pause und setz dich",
            "ab auf den Boden", "geh in die Hocke", "setzen"],
    "stand": ["steh auf", "aufstehen", "stell dich hin", "stell dich auf", "hoch mit dir", "stell dich auf deine Beine", "erheb dich", "steh gerade", "auf die Beine", "hoch mit dir, aufstehen"],
    "wave": ["wink", "winke", "wink mir zu", "sag hallo", "begrüß mich", "wink doch mal", "begrüße unseren Gast",
             "sag tschüss", "wink zum Abschied", "gib Pfötchen",
             "heb das Bein zum Gruß", "begrüß die Leute", "sag servus", "sag tschüss mit dem Bein", "grüß mal"],
    "push up": ["mach Liegestütze", "mach ein paar Liegestützen", "zeig mir Liegestütze", "Liegestütze",
                "zeig wie stark du bist", "trainier mal", "ein paar Liegestützen, los",
                "zeig deine Muskeln", "mach Fitness", "pump mal"],
    "dance": ["tanz", "tanz mal", "tanze für uns", "zeig mir einen Tanz", "kannst du tanzen", "leg einen Tanz hin",
              "zeig uns deine Moves", "tanz eine Runde", "Party", "beweg dich zur Musik", "mach einen Tanz", "shake mal"],
    "look left": ["schau nach links", "guck nach links", "blick nach links", "schau links", "guck mal links rüber",
                  "blick mal nach links rüber", "schau zur linken Seite"],
    "look right": ["schau nach rechts", "guck nach rechts", "blick nach rechts", "schau rechts",
                   "guck mal rechts rüber", "blick mal nach rechts rüber", "schau zur rechten Seite"],
    "look up": ["schau nach oben", "guck nach oben", "schau hoch", "blick nach oben", "guck hoch",
                "guck mal zur Decke", "schau zur Decke", "schau in den Himmel", "blick hoch"],
    "look down": ["schau nach unten", "guck nach unten", "schau runter", "blick nach unten", "schau auf den Boden",
                  "guck auf den Boden", "blick zum Boden"],
}


def gen_action(r):
    # look-* actions are weighted up: the untrained models confused them with the look tool
    name = r.choice(list(ACTION_PHRASES) + ["look left", "look right", "look up", "look down"])
    res, reply = result_action(r, name)
    return phrase(r, r.choice(ACTION_PHRASES[name])), [call("do_action", name=name)], [("do_action", res)], reply


def gen_stop(r):
    core = r.choice(["stopp", "stop", "halt", "hör auf", "anhalten", "bleib stehen", "sofort stehen bleiben", "aus",
                     "genug", "keine Bewegung mehr", "nicht weiter", "halt stopp", "sofort aufhören",
                     "Ende", "bleib wo du bist", "still halten",
                     "halt an", "Stillstand", "nicht weiterlaufen", "Pause"])
    return phrase(r, core), [call("stop")], [("stop", "Stopped.")], r.choice(["Ich stoppe.", "Okay, ich halte an."])


def gen_look(r):
    core = r.choice(["was siehst du", "was siehst du gerade", "was ist vor dir", "beschreib was du siehst",
                     "was kannst du sehen", "siehst du jemanden", "was ist da",
                     "erkennst du etwas", "was ist da vor dir",
                     "siehst du irgendwas", "siehst du was Interessantes", "ist jemand im Raum", "ist jemand da",
                     "was gibt es zu sehen",
                     "was erkennst du", "ist da was", "was hast du vor der Kamera", "siehst du mich",
                     "was ist los vor dir"])
    scene = random_scene(r)
    if r.random() < 0.05:
        return phrase(r, core, question=True), [call("look")], [("look", "The camera reports nothing (vision service offline or detection off).")], \
            "Meine Kamera liefert gerade nichts."
    return phrase(r, core, question=True), [call("look")], [("look", scene_text(scene))], scene_german(scene)


def gen_distance(r):
    core = r.choice(["wie weit ist das nächste Hindernis", "wie weit ist die Wand weg", "wie viel Platz hast du vorne",
                     "wie groß ist der Abstand nach vorne", "ist vor dir frei", "miss den Abstand",
                     "wie weit ist es bis zur Wand", "wie nah ist das Hindernis", "wie viel Platz ist vor dir",
                     "ist was im Weg", "kommst du da vorne durch", "miss mal die Entfernung", "wie weit kannst du geradeaus laufen", "stößt du gleich irgendwo an",
                     "ist da vorne Platz", "wie viel Abstand hast du", "miss die Entfernung zur Wand",
                     "hast du vorne genug Platz"])
    if r.random() < 0.08:
        return phrase(r, core, question=True), [call("distance")], [("distance", "No distance reading.")], \
            "Ich kann den Abstand gerade nicht messen."
    cm = r.randint(8, 250)
    return phrase(r, core, question=True), [call("distance")], [("distance", "Obstacle %d cm ahead." % cm)], \
        r.choice(["Das nächste Hindernis ist %d Zentimeter entfernt." % cm, "Vor mir sind %d Zentimeter Platz." % cm])


DAT = {"die": "der", "den": "dem", "das": "dem"}
POSS = {"die": "meine", "den": "meinen", "das": "mein"}


def gen_search(r):
    word = r.choice(list(LABELS))
    label, def_art, indef_art = LABELS[word]
    core = r.choice(["such %s %s" % (def_art, word), "finde %s %s" % (indef_art, word), "wo ist %s %s" % (def_art, word),
                     "suche %s %s" % (indef_art, word), "such mal nach %s %s" % (DAT[def_art], word),
                     "kannst du %s %s finden" % (def_art, word), "halte Ausschau nach %s %s" % (
                         {"eine": "einer", "einen": "einem", "ein": "einem"}[indef_art], word),
                     "wo ist %s %s hin" % (def_art, word), "find %s %s" % (def_art, word),
                     "such mal %s %s" % (POSS[def_art], word), "kannst du %s %s finden" % (POSS[def_art], word),
                     "schau ob du %s %s findest" % (indef_art, word), "such nach %s %s" % (DAT[def_art], word),
                     "geh %s %s suchen" % (def_art, word), "find mir %s %s" % (def_art, word)])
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
    core1 = strip_wrapping(parts[0][0])
    core2 = strip_wrapping(parts[1][0])
    core2 = core2[0].lower() + core2[1:]
    text = phrase(r, r.choice(["%s und dann %s", "%s und %s", "%s, danach %s", "%s und anschließend %s",
                               "erst %s, dann %s", "zuerst %s und dann %s", "%s, dann %s"]) % (core1[0].lower() + core1[1:]
                                                                                              if r.random() < 0.5 else core1, core2))
    calls = parts[0][1] + parts[1][1]
    results = parts[0][2] + parts[1][2]
    # the reply must not claim success for a part that failed
    failed = [p for p in parts if not p[2][0][1].startswith(("Walked ", "Turned ", "Did "))]
    reply = failed[0][3] if failed else r.choice(["Erledigt.", "Okay, beides gemacht.", parts[1][3]])
    return text, calls, results, reply


def strip_wrapping(text):
    for w in sorted(set(WAKE) | set(PLEASE_PRE) | set(FILLER), key=lambda w: (-len(w), w)):  # ties: stable
        if w and text.lower().startswith(w.lower()):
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
    (["wie geht es dir", "alles gut bei dir", "wie fühlst du dich", "bist du müde", "hast du Hunger", "bist du glücklich"],
     ["Mir geht es gut, danke!", "Alles bestens, meine Servos sind bereit."]),
    (["danke", "vielen Dank", "super gemacht", "gut gemacht", "toll", "braver Roboter"],
     ["Gern geschehen!", "Danke!"]),
    (["was kannst du", "was kannst du alles", "hilfe", "was kann ich dir sagen"],
     ["Ich kann laufen, mich drehen, sitzen, winken, tanzen, Dinge suchen und sagen, was ich sehe.",
      "Sag mir zum Beispiel: lauf zwei Schritte nach vorne, dreh dich nach links oder such die Katze."]),
    (["gute Nacht", "tschüss", "bis später", "auf Wiedersehen", "hallo", "guten Morgen"],
     ["Hallo!", "Tschüss, bis bald!"]),
    (["wie ist das Wetter", "regnet es draußen", "wie warm ist es"],
     ["Das kann ich von hier nicht sehen.", "Dafür habe ich leider keinen Sensor."]),
    (["fliege zum Mond", "spring über den Tisch", "koch mir einen Kaffee", "mach das Licht an", "sing ein Lied",
      "putz die Küche"],
     ["Das kann ich leider nicht.", "Dafür bin ich nicht gebaut."]),
    (["was ist deine Lieblingsfarbe", "was ist dein Lieblingsessen", "was ist der Sinn des Lebens",
      "was ist zwei plus zwei", "was ist dein Hobby"],
     ["Darauf habe ich keine gute Antwort, ich bin nur ein kleiner Laufroboter.",
      "Das weiß ich nicht so genau, frag mich lieber, ob ich laufen soll."]),
    (["du bist super", "ich mag dich", "du bist toll", "du bist echt süß", "das finde ich gut", "du bist klasse",
      "ich hab dich gern", "du bist lustig"],
     ["Danke, das freut mich!", "Oh, danke!"]),
    (["was ist eine Küche", "was macht man im Bad", "wozu ist ein Flur da", "was ist ein Wohnzimmer",
      "wie sieht ein Schlafzimmer aus", "was ist eine Wohnung"],
     ["Das weiß ich nicht so genau, frag mich lieber, ob ich laufen soll.",
      "Darauf habe ich keine gute Antwort, ich bin nur ein kleiner Laufroboter."]),
    (["wer hat dich gebaut", "woher kommst du", "bist du ein Hund", "magst du Katzen", "kannst du sprechen", "hast du Freunde"],
     ["Ich bin PiCrawler, ein kleiner Roboter auf einem Raspberry Pi.",
      "Ich bin ein Roboter mit vier Beinen und laufe gern herum."]),
]


# round 5b: standing up and sitting down, side by side (round 5 turned "Steh auf" into sit)
POSTURE = {"stand": ["steh auf", "steh wieder auf", "steh mal auf", "auf mit dir", "aufrichten", "stell dich gerade hin",
                     "komm hoch", "erheb dich bitte", "auf die Füße", "los, aufstehen", "steh bitte wieder auf",
                     "hoch", "stell dich wieder hin", "jetzt aufstehen"],
           "sit": ["setz dich", "setz dich wieder", "setz dich wieder hin", "runter", "hinsetzen bitte", "mach Platz",
                   "sitz still", "setz dich auf den Boden", "jetzt hinsetzen", "setz dich mal", "Sitz machen",
                   "geh runter auf den Boden"]}


def gen_posture(r):
    name = r.choice(["stand", "stand", "sit"])
    res, reply = result_action(r, name)
    return phrase(r, r.choice(POSTURE[name])), [call("do_action", name=name)], [("do_action", res)], reply


# round 5c: greeting and dancing for someone (round 5b took "Tanz für mich!" and
# "Sag Hallo zu ..." for chat and did nothing)
GREET = {"wave": ["sag Hallo zu Opa", "sag hallo zu Mama", "sag Hallo zu den Kindern", "sag Hallo zu unserem Besuch",
                  "sag hallo zu Papa", "sag Hallo zu Lisa", "begrüß Papa", "begrüße die Kinder", "begrüß unseren Besuch",
                  "begrüße die Nachbarin", "begrüß Tom", "wink Opa zu", "wink den Kindern zu", "wink uns zu",
                  "sag Tschüss zu Mama", "verabschiede dich von Papa", "grüß die Nachbarin", "sag guten Tag zu Opa",
                  "sag Hallo zu allen", "begrüße alle", "wink mal unserem Besuch zu", "sag den Kindern Hallo"],
         "dance": ["tanz für uns", "tanz mal für mich", "tanz was für Mama", "tanz eine Runde für Papa",
                   "tanz mal eine Runde", "tanz mal für die Kinder", "tanz für unseren Besuch", "zeig uns einen Tanz",
                   "tanz mal was für uns", "tanz noch eine Runde", "tanz bitte für mich", "mach einen Tanz für Opa",
                   "tanz mal eine Runde für Mama", "tanz für Lisa", "führ uns einen Tanz vor"]}


def gen_greet(r):
    name = r.choice(list(GREET))
    res, reply = result_action(r, name)
    return phrase(r, r.choice(GREET[name])), [call("do_action", name=name)], [("do_action", res)], reply


def gen_chat(r):
    questions, answers = r.choice(CHAT)
    return phrase(r, r.choice(questions), question=True), [], [], r.choice(answers)


FAMILIES = [(gen_walk, 16), (gen_turn, 14), (gen_action, 22), (gen_stop, 5), (gen_look, 8), (gen_distance, 7),
            (gen_search, 12), (gen_two, 6), (gen_chat, 10), (gen_posture, 6), (gen_greet, 6)]
MISSION_WEIGHT = 50          # all mission families together (round 5); --no-missions leaves them out


# --- mission macro tools (round 5): the tool starts a mission and returns at
# once; results are TEXTS["en"] of services/agent/missions.py, replies the
# German TEXTS entry. The outcome is spoken later by the mission runner.

from services.agent.missions import texts  # noqa: E402

EN, DE = texts("en"), texts("de")


def started(r, key, spoken=None, **fmt):
    """(result, reply) for a mission start, sometimes refused. spoken: the
    German reply if it differs from DE[key] % fmt (labels said in German)."""
    x = r.random()
    if x < 0.05:
        return EN["refused_battery"], DE["refused_battery"]
    if x < 0.09:
        return EN["refused_offline"], DE["refused_offline"]
    return EN[key] % fmt, spoken or DE[key] % fmt


def mission(r, core, tool, result, question=False, **args):
    res, reply = result
    return phrase(r, core, question), [call(tool, **args)], [(tool, res)], reply


SCAN = ["schau dich um", "sieh dich um", "guck dich um", "schau dich mal um", "sieh dich mal um", "guck dich mal um",
        "schau dich um und sag mir was du siehst", "sieh dich um und erzähl was da ist", "schau mal rundherum",
        "guck mal rundherum", "dreh dich einmal und sag was du siehst", "dreh dich einmal im Kreis und schau",
        "mach einen Rundumblick", "schau einmal in alle Richtungen", "sieh dich im Raum um", "umschauen", "umsehen",
        "guck dich im Zimmer um", "was ist alles um dich herum", "was ist um dich herum",
        "beschreib mir die Umgebung", "schau ringsherum was es gibt"]


def gen_scan(r):
    return mission(r, r.choice(SCAN), "scan_surroundings", started(r, "scan_surroundings_started"))


def gen_search_object(r):
    word = r.choice(list(LABELS))
    label, def_art, indef_art = LABELS[word]
    dat = "%s %s" % (DAT[def_art], word)
    core = r.choice(["durchsuch das Zimmer nach %s" % dat, "durchsuch den Raum nach %s" % dat,
                     "such im ganzen Raum nach %s" % dat, "such überall nach %s" % dat,
                     "lauf herum und such %s %s" % (def_art, word), "geh auf die Suche nach %s" % dat,
                     "such %s %s im ganzen Zimmer" % (def_art, word), "such %s %s gründlich" % (def_art, word),
                     "such den ganzen Raum nach %s ab" % dat, "lauf durchs Zimmer und finde %s %s" % (def_art, word),
                     "schau überall nach %s" % dat, "such die ganze Wohnung nach %s ab" % dat,
                     "lauf rum bis du %s %s findest" % (indef_art, word)])
    found = "sports ball" if label == "ball" else label
    res, reply = started(r, "search_object_started", "Ich suche %s %s." % (indef_art, word), label=found)
    return phrase(r, core), [call("search_object", label=label)], [("search_object", res)], reply


PATROL = ["dreh eine Runde", "mach eine Runde", "lauf eine Runde", "patrouillier", "patrouillier mal",
          "patrouilliere durch den Raum", "geh auf Streife", "mach einen Rundgang", "lauf durch den Raum",
          "lauf mal durchs Zimmer", "dreh mal eine Runde durchs Zimmer", "mach deine Runde", "dreh deine Runden",
          "geh Streife laufen", "kontrollier mal den Raum", "lauf ein bisschen herum", "spazier mal durchs Zimmer",
          "wander herum", "lauf frei herum", "dreh eine Runde durch die Wohnung"]


def gen_patrol(r):
    return mission(r, r.choice(PATROL), "patrol", started(r, "patrol_started"))


FOLLOW_ME = ["folge mir", "folg mir", "komm mit", "komm mit mir", "lauf mir nach", "lauf mir hinterher", "geh mir nach",
             "bleib bei mir", "folge mir überallhin", "begleite mich", "lauf hinter mir her", "komm hinter mir her"]
FOLLOW_LABELS = {"Katze": "cat", "Hund": "dog", "Ball": "ball", "Person": "person", "Mensch": "person"}


def gen_follow(r):
    if r.random() < 0.6:
        res, reply = started(r, "follow_started_person")
        return phrase(r, r.choice(FOLLOW_ME)), [call("follow", label="person")], [("follow", res)], reply
    word = r.choice(list(FOLLOW_LABELS))
    label, def_art, indef_art = LABELS[word]
    dat = "%s %s" % (DAT[def_art], word)
    core = r.choice(["folge %s" % dat, "lauf %s hinterher" % dat, "lauf %s nach" % dat,
                     "verfolge %s %s" % (def_art, word),
                     "bleib an %s dran" % dat, "geh %s nach" % dat, "lauf hinter %s her" % dat])
    found = "sports ball" if label == "ball" else label
    res, reply = started(r, "follow_started", "Ich behalte %s %s im Blick und laufe hinterher." % (indef_art, word),
                         label=found)
    return phrase(r, core), [call("follow", label=label)], [("follow", res)], reply


COME = ["komm her", "komm zu mir", "komm mal her", "komm hierher", "komm mal zu mir", "komm hier rüber", "lauf zu mir",
        "komm rüber zu mir", "komm mal bitte her", "hierher zu mir", "komm schnell her", "lauf mal her zu mir"]


def gen_come(r):
    return mission(r, r.choice(COME), "come_here", started(r, "come_here_started"))


CALIBRATE = ["kalibrier dich", "kalibrier deine Schritte", "miss deine Schrittlänge", "kalibrieren",
             "Schrittlänge messen", "mach eine Kalibrierung", "lern deine Schrittlänge", "vermiss deine Schritte",
             "eich deine Schritte", "miss nach wie lang deine Schritte sind", "kalibrier mal die Schrittweite"]


def gen_calibrate(r):
    return mission(r, r.choice(CALIBRATE), "calibrate_step", started(r, "calibrate_step_started"))


# room name -> (accusative article, dative article, "in"+article for go_to)
ROOMS = {"Küche": ("die", "der", "in die"), "Wohnzimmer": ("das", "dem", "ins"), "Schlafzimmer": ("das", "dem", "ins"),
         "Bad": ("das", "dem", "ins"), "Badezimmer": ("das", "dem", "ins"), "Flur": ("den", "dem", "in den"),
         "Büro": ("das", "dem", "ins"), "Kinderzimmer": ("das", "dem", "ins"), "Esszimmer": ("das", "dem", "ins"),
         "Keller": ("den", "dem", "in den"), "Gästezimmer": ("das", "dem", "ins"), "Diele": ("die", "der", "in die"),
         "Werkstatt": ("die", "der", "in die"), "Waschküche": ("die", "der", "in die"),
         "Abstellraum": ("den", "dem", "in den"), "Hobbyraum": ("den", "dem", "in den")}
TO = {"die": "zur", "das": "zum", "den": "zum"}
UNNAMED_ROOM = ["erkunde den Raum", "erkunde das Zimmer", "kartier den Raum", "mach eine Karte vom Zimmer",
                "erforsch den Raum", "vermiss das Zimmer", "kartografier das Zimmer", "erkunde die Umgebung",
                "lern den Raum kennen", "mach eine Karte von diesem Raum", "erkunde mal das Zimmer hier",
                "schau dir den ganzen Raum an und merk ihn dir"]


def room_phrase(r, word):
    """A room name as said: sometimes lower case (whisper)."""
    return word.lower() if r.random() < 0.2 else word


def gen_explore_room(r):
    if r.random() < 0.4:
        return mission(r, r.choice(UNNAMED_ROOM), "explore_room", started(r, "explore_room_started"))
    word = r.choice(list(ROOMS))
    core = r.choice(EXPLORE_ROOM).format(**room_words(word, room_phrase(r, word)))
    return mission(r, core, "explore_room", started(r, "explore_named_started", label=word), name=word)


HOME = ["erkunde die Wohnung", "erkunde die ganze Wohnung", "kartier die Wohnung", "erkunde alle Räume",
        "mach eine Karte von der ganzen Wohnung", "erforsch das ganze Haus", "lern die Wohnung kennen",
        "erkunde das Haus", "schau dir alle Zimmer an", "erkunde unsere Wohnung", "kartier alle Zimmer",
        "erkunde jeden Raum", "mach eine Karte von allen Räumen",
        "kartier jeden Raum", "erkunde jedes Zimmer", "schau in jedes Zimmer", "mach eine Karte von jedem Zimmer"]


def gen_explore_home(r):
    return mission(r, r.choice(HOME), "explore_home", started(r, "explore_home_started"))


GO_ROOM = ["geh {into} {room}", "lauf {into} {room}", "krabbel {into} {room}", "ab {into} {room}", "geh {to} {room}",
           "lauf rüber {into} {room}", "geh mal {into} {room}", "lauf zurück {into} {room}",
           "finde den Weg {to} {room}", "bring dich {into} {room}", "marschier {into} {room}"]
NAME_ROOM = ["das hier ist {nom} {room}", "das ist {nom} {room}", "hier ist {nom} {room}", "dieser Raum heißt {room}",
             "merk dir das ist {nom} {room}", "nenn den Raum {room}", "wir sind jetzt {in} {room}",
             "du bist gerade {in} {room}", "wir stehen jetzt {in} {room}", "wir sind hier {in} {room}",
             "hier sind wir {in} {room}", "du stehst gerade {in} {room}", "wir befinden uns {in} {room}", "das Zimmer hier ist {nom} {room}", "merk dir diesen Raum als {room}"]
EXPLORE_ROOM = ["erkunde {acc} {room}", "kartier {acc} {room}", "erforsch {acc} {room}", "mach eine Karte von {dat} {room}",
                "lern {acc} {room} kennen", "erkunde mal {acc} {room}", "vermiss {acc} {room}"]


def room_words(word, said):
    acc, dat, into = ROOMS[word]
    return {"room": said, "acc": acc, "dat": dat, "into": into, "to": TO[acc], "in": "im" if dat == "dem" else "in " + dat, "nom": {"den": "der"}.get(acc, acc)}


def room_sentences():
    """Every room template with every room: (core, tool, room name), for the Vosk grammar."""
    for word in ROOMS:
        for tool, templates in (("go_to_room", GO_ROOM), ("name_room", NAME_ROOM), ("explore_room", EXPLORE_ROOM)):
            for t in templates:
                yield t.format(**room_words(word, word)), tool, word


def gen_go_room(r):
    word = r.choice(list(ROOMS))
    core = r.choice(GO_ROOM).format(**room_words(word, room_phrase(r, word)))
    if r.random() < 0.2:
        res, reply = EN["go_room_unknown"] % {"room": word}, DE["go_room_unknown"] % {"room": word}
    else:
        res, reply = started(r, "go_to_room_started", label=word)
    return phrase(r, core), [call("go_to_room", name=word)], [("go_to_room", res)], reply


def gen_name_room(r):
    word = r.choice(list(ROOMS))
    core = r.choice(NAME_ROOM).format(**room_words(word, room_phrase(r, word)))
    if r.random() < 0.15:
        res, reply = EN["room_not_named"], DE["room_not_named"]
    else:
        res, reply = EN["room_named"] % {"room": word}, DE["room_named"] % {"room": word}
    return phrase(r, core, plain=True), [call("name_room", name=word)], [("name_room", res)], reply


LIST_ROOMS = ["welche Räume kennst du", "welche Zimmer kennst du", "in welchem Raum bist du", "wo bist du gerade",
              "welche Räume hast du auf der Karte", "kennst du schon Räume", "zähl die Räume auf",
              "in welchem Zimmer sind wir", "welche Zimmer hast du schon erkundet", "welche Räume gibt es"]


def gen_list_rooms(r):
    names = r.sample(list(ROOMS), r.choice([0, 1, 2, 2, 3, 4]))
    if not names:
        res, reply = EN["rooms_none"], DE["rooms_none"]
    else:
        en = names[0] if len(names) == 1 else ", ".join(names[:-1]) + " and " + names[-1]
        de = names[0] if len(names) == 1 else ", ".join(names[:-1]) + " und " + names[-1]
        if r.random() < 0.6:
            here = r.choice(names)
            res = EN["rooms_known_here"] % {"rooms": en, "room": here}
            reply = DE["rooms_known_here"] % {"rooms": de, "room": here}
        else:
            res, reply = EN["rooms_known"] % {"rooms": en}, DE["rooms_known"] % {"rooms": de}
    return phrase(r, r.choice(LIST_ROOMS), question=True), [call("list_rooms")], [("list_rooms", res)], reply


CANCEL = ["brich ab", "brich die Mission ab", "Mission abbrechen", "hör mit dem Suchen auf", "lass das Suchen",
          "hör auf zu folgen", "du musst mir nicht mehr folgen", "vergiss die Suche", "lass die Runde",
          "abbrechen", "beende die Mission", "hör auf zu erkunden", "brich die Erkundung ab", "lass das Erkunden",
          "brich die Suche ab", "keine Mission mehr"]


def gen_cancel(r):
    if r.random() < 0.2:
        res, reply = EN["no_mission"], DE["no_mission"]
    else:
        res, reply = EN["cancelled"], DE["cancelled"]
    return phrase(r, r.choice(CANCEL)), [call("cancel_mission")], [("cancel_mission", res)], reply


MISSION_FAMILIES = [(gen_scan, 4), (gen_search_object, 4), (gen_patrol, 3), (gen_follow, 4), (gen_come, 3),
                    (gen_calibrate, 1.5), (gen_explore_room, 4), (gen_explore_home, 2), (gen_go_room, 4),
                    (gen_name_room, 3), (gen_list_rooms, 1.5), (gen_cancel, 2)]

# rows of the older data sources that round 5 maps elsewhere: "komm her" is
# come_here now, "schau dich um" without an object is scan_surroundings
COME_HERE = re.compile(r"\bkomm\w*\s+(?:\w+\s+)?(?:her|hier|zu mir)\b", re.I)
LOOK_AROUND = re.compile(r"\b(?:schau|sieh|guck)\w*\s+dich\s+(?:\w+\s+)?um\b", re.I)


def remapped(text, calls):
    """True if a row of the old data contradicts the round 5 meaning."""
    names = [c["name"] if "name" in c else c["function"]["name"] for c in calls]
    if names == ["walk"] and COME_HERE.search(text):
        return True
    return names == ["look"] and bool(LOOK_AROUND.search(text))


# --- phrasings from a second author (gen_llm.py) and whisper's transcripts (asr_noise.py)

LLM_ROWS = []
MISSIONS = True
# Regenschirm and Apfel were added to gen_llm.py's object list after FRESH2
# (which searches for both) was written; they stay out to keep FRESH2 clean.
LLM_SKIP_LABELS = {"umbrella", "apple"}


def load_llm(path):
    for line in open(path, encoding="utf-8"):
        row = json.loads(line)
        labels = {c["arguments"].get("label") for c in row["calls"]}
        if labels & LLM_SKIP_LABELS or held_out(row["text"]) or (MISSIONS and remapped(row["text"], row["calls"])):
            continue
        LLM_ROWS.append(row)


def llm_text(r, text):
    """A written sentence as it might arrive from whisper: sometimes a wake
    word in front, sometimes lower case or without the final punctuation."""
    if r.random() < 0.3:
        text = r.choice([w for w in WAKE if w]) + text[0].lower() + text[1:]
    if r.random() < 0.1:
        text = text.lower()
    if r.random() < 0.15:
        text = text.rstrip(".!")
    return text


def gen_llm(r):
    row = r.choice(LLM_ROWS)
    text = llm_text(r, row["text"])
    if not row["calls"]:
        return text, [], [], row["reply"]
    c = row["calls"][0]
    name, a = c["name"], c["arguments"]
    tool_call = call(name, **a)
    if name == "walk":
        res, reply = result_walk(r, a["direction"], a["steps"])
    elif name == "turn":
        res, reply = result_turn(r, a["direction"], a["steps"])
    elif name == "do_action":
        res, reply = result_action(r, a["name"])
    elif name == "stop":
        res, reply = "Stopped.", r.choice(["Ich stoppe.", "Okay, ich halte an."])
    elif name == "look":
        scene = random_scene(r)
        res, reply = scene_text(scene), scene_german(scene)
    elif name == "distance":
        cm = r.randint(8, 250)
        res, reply = "Obstacle %d cm ahead." % cm, "Vor mir sind %d Zentimeter Platz." % cm
    else:  # search
        label = "sports ball" if a["label"] == "ball" else a["label"]
        if r.random() < 0.6:
            scene = random_scene(r, must=label)
            res = "Found %s after %d turn(s). %s" % (label, r.randint(0, 8), scene_text(scene))
            reply = r.choice(["Gefunden!", "Ich habe es gefunden."])
        else:
            res, reply = "Did not find %s after a full turn." % label, "Ich habe es leider nicht gefunden."
    return text, [tool_call], [(name, res)], reply


def asr_examples(path):
    """Conversations from asr_noise.py with the user turn replaced by what
    whisper or Vosk heard (wake word already stripped by the agent's code)."""
    out = []
    for line in open(path, encoding="utf-8"):
        row = json.loads(line)
        command = row.get("command")
        if not command or held_out(command) or held_out(row["messages"][1]["content"]):
            continue
        if MISSIONS and remapped(command, row["messages"][2].get("tool_calls") or []):
            continue
        messages = [dict(m) for m in row["messages"]]
        messages[1]["content"] = command
        out.append({"messages": messages})
    return out


def example(r):
    fams, weights = zip(*FAMILIES)
    while True:
        text, calls, results, reply = r.choices(fams, weights)[0](r)
        if not held_out(text):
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
    parser.add_argument("--llm", help="phrasings from gen_llm.py, mixed in as one more family")
    parser.add_argument("--llm-weight", type=float, default=70)
    parser.add_argument("--asr", nargs="+", help="transcripts from asr_noise.py (whisper, Vosk), each added once")
    parser.add_argument("--no-missions", action="store_true", help="the seven tools only (rounds 1-4)")
    args = parser.parse_args()
    r = random.Random(args.seed)
    global MISSIONS
    MISSIONS = not args.no_missions
    if MISSIONS:
        total = sum(w for _, w in MISSION_FAMILIES)
        FAMILIES.extend((f, w * MISSION_WEIGHT / total) for f, w in MISSION_FAMILIES)
    if args.llm:
        load_llm(args.llm)
        FAMILIES.append((gen_llm, args.llm_weight))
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
        extra = [ex for path in args.asr or [] for ex in asr_examples(path)]
        for ex in extra:
            f.write(json.dumps(ex, ensure_ascii=False, sort_keys=True) + "\n")
    print("wrote %d examples (%d from speech transcripts) to %s" % (len(seen) + len(extra), len(extra), args.out))


if __name__ == "__main__":
    main()
