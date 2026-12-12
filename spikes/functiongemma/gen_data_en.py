#!/usr/bin/env python3
"""Synthetic English training data for FunctionGemma 270M and the robot's tools.

The English twin of gen_data.py (German): same tools, same tool results
(the exact English strings of services/agent/tools.py and missions.py),
English commands and short English replies. Mission replies are the
spoken English texts the robot uses (missions.spoken_texts("en")).

The test sets in fresh_cases_en.py are never generated; their verbs
("scoot", "rotate", "freeze", "take a seat", ...) are kept out of the
templates on purpose, so FRESH_EN measures generalization.

    python gen_data_en.py --out work/data_en.jsonl --n 9000
"""
import argparse
import json
import os
import random
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", ".."))
sys.path.insert(0, HERE)

from fresh_cases_en import BENCH_EN, FRESH_EN, MISSIONS_EN  # noqa: E402
from services.agent.missions import spoken_texts, texts  # noqa: E402

# must equal services/agent/functiongemma.PROMPT_EN
PROMPT = ("You control PiCrawler, a small four-legged robot. Commands come in English. "
          "Call the matching tool, then answer in one short English sentence.")

WAKE = ["", "", "", "", "", "Crawler, ", "Hey Crawler, ", "Robot, ", "Hey robot, ", "PiCrawler, ", "Okay crawler, "]
PLEASE_PRE = ["", "", "", "", "Please ", "Can you ", "Could you ", "Would you ", "Can you please ", "Now ",
              "Go ahead and ", "I want you to "]
PLEASE_POST = ["", "", "", "", " please", " now", " for me", " right now"]
FILLER = ["", "", "", "", "", "", "um, ", "uh ", "so, ", "okay, ", "alright, ", "hey, ", "come on, ", "and now "]
END = [".", ".", "!", "", "?"]

NUM_WORDS = {1: ["one", "1", "a"], 2: ["two", "2"], 3: ["three", "3"], 4: ["four", "4"], 5: ["five", "5"]}
NUM_SPOKEN = {1: "one step", 2: "two steps", 3: "three steps", 4: "four steps", 5: "five steps"}

# word said -> COCO label the detector uses
LABELS = {"cat": "cat", "dog": "dog", "person": "person", "ball": "ball", "chair": "chair", "bottle": "bottle",
          "cup": "cup", "mug": "cup", "couch": "couch", "sofa": "couch", "plant": "potted plant", "TV": "tv",
          "television": "tv", "laptop": "laptop", "book": "book", "teddy bear": "teddy bear", "bird": "bird",
          "table": "dining table", "backpack": "backpack", "phone": "cell phone"}
WORD = {"cat": "cat", "dog": "dog", "person": "person", "sports ball": "ball", "chair": "chair", "bottle": "bottle",
        "cup": "cup", "couch": "couch", "potted plant": "plant", "tv": "TV", "laptop": "laptop", "book": "book",
        "teddy bear": "teddy bear", "bird": "bird", "dining table": "table", "backpack": "backpack",
        "cell phone": "phone"}
SIDE = {"left": "on the left", "center": "in the middle", "right": "on the right"}
NEAR = {"close": "close by", "at medium distance": "a bit further away", "far away": "far away"}

EN, SAY = texts("en"), spoken_texts("en")


def norm(text):
    return " ".join(text.lower().replace(",", " ").split()).rstrip(".!? ")


HELD_OUT_NORM = {norm(t) for t, _ in BENCH_EN + FRESH_EN + MISSIONS_EN}


def strip_wrapping(text):
    for w in sorted(set(WAKE) | set(PLEASE_PRE) | set(FILLER), key=lambda w: (-len(w), w)):
        if w and text.lower().startswith(w.lower()):
            text = text[len(w):]
    for w in sorted(PLEASE_POST, key=len, reverse=True):
        if w and text.rstrip(".!?").endswith(w):
            text = text.rstrip(".!?")[:-len(w)]
    return text.rstrip(".!? ")


def held_out(text):
    return norm(text) in HELD_OUT_NORM or norm(strip_wrapping(text)) in HELD_OUT_NORM


def call(tool, **args):
    return {"type": "function", "function": {"name": tool, "arguments": args}}


def a_word(word):
    return ("an " if word[0].lower() in "aeiou" else "a ") + word


# cores that are questions or statements: no "Can you ..." in front
QUESTION_START = ("what", "who", "where", "how", "is ", "are ", "do ", "does ", "can you", "which", "tell me")
# fragments without a verb ("two steps forward", "enough"): at most "please"/"now"
FRAGMENT_START = ("one", "two", "three", "four", "five", "1", "2", "3", "4", "5", "a ", "by ", "about ", "forward",
                  "back", "away", "on ", "onwards", "up", "down", "not ", "party", "push", "enough", "no ", "that's",
                  "don't", "first ", "you ", "this", "we", "here", "straight", "to the", "left", "right", "off ")


def phrase(r, core, question=False, plain=False):
    """Wrap a command core with wake word, politeness, filler and
    punctuation, with random casing like whisper output (a capital only at
    the very start)."""
    lower = core.lower()
    question = question or lower.startswith(QUESTION_START)
    if question or plain:
        pre = post = ""
    else:
        pre = r.choice(PLEASE_PRE)
        if lower.startswith(FRAGMENT_START) and pre not in ("", "Please ", "Now "):
            pre = ""
        post = r.choice(PLEASE_POST)
        if post.strip() and lower.endswith(post.strip()):
            post = ""
    text = r.choice(WAKE) + r.choice(FILLER)
    text = (text + (pre[0].lower() + pre[1:] if text and pre and not pre.startswith("I ") else pre) + core + post).replace("  ", " ").strip()
    text = text[0].upper() + text[1:]
    if question or pre.startswith(("Can", "Could", "Would")):
        text += r.choice(["?", "?", "?", ""])
    else:
        text += r.choice(END)
    if r.random() < 0.1:
        text = text.lower()
    return text


# --- tool results and English replies

def maybe_failure(r):
    x = r.random()
    if x < 0.04:
        return "Failed: the body service is offline.", "I can't move right now, my body isn't responding."
    if x < 0.07:
        return "Stopped (obstacle).", "I stopped because of an obstacle."
    if x < 0.09:
        return "The body refused: manual control active.", "I can't right now, I'm under manual control."
    return None


def result_walk(r, direction, n):
    if direction == "forward" and r.random() < 0.12:
        cm = r.randint(5, 19)
        return ("Not walking forward: obstacle %d cm ahead." % cm,
                r.choice(["I'm not walking, there's an obstacle %d centimetres ahead." % cm,
                          "There's something %d centimetres in front of me, so I'm staying put." % cm]))
    failure = maybe_failure(r)
    if failure:
        return failure
    where = "forward" if direction == "forward" else "back"
    return ("Walked %s %d step(s)." % (direction, n),
            r.choice(["I walked %s %s." % (NUM_SPOKEN[n], where), "Okay, %s %s." % (NUM_SPOKEN[n], where),
                      "Done, %s %s." % (NUM_SPOKEN[n], where)]))


def result_turn(r, direction, n):
    failure = maybe_failure(r)
    if failure:
        return failure
    return ("Turned %s %d step(s)." % (direction, n),
            r.choice(["I turned %s to the %s." % (NUM_SPOKEN[n], direction), "Okay, I turned %s." % direction,
                      "Done, %s to the %s." % (NUM_SPOKEN[n], direction)]))


ACTION_REPLY = {"stand": ["I'm standing.", "Okay, I'm up."], "sit": ["I'm sitting.", "Okay, I sat down."],
                "wave": ["Hello! I waved.", "I'm waving at you."], "push up": ["I did some push-ups.", "Phew, push-ups done."],
                "dance": ["I danced.", "That was my dance."], "look left": ["I'm looking left."],
                "look right": ["I'm looking right."], "look up": ["I'm looking up."], "look down": ["I'm looking down."]}


def result_action(r, name):
    failure = maybe_failure(r)
    if failure:
        return failure
    return "Did %s." % name, r.choice(ACTION_REPLY[name])


def random_scene(r, must=None):
    labels = sorted(set(WORD) - {"person"}) + ["person"]
    objs = [must] if must else []
    for _ in range(r.choice([0, 0, 1, 1, 2])):
        objs.append(r.choice(labels))
    return [(label, r.choice(list(SIDE)), r.choice(list(NEAR)), round(r.uniform(0.5, 0.95), 2))
            for label in dict.fromkeys(objs)]


def scene_text(scene):
    """Exactly what services/agent/tools.py's look returns."""
    if not scene:
        return "Nothing recognized in view."
    return "I see: " + "; ".join("%s on the %s, %s (score %.2f)" % o for o in scene) + "."


def scene_reply(scene):
    if not scene:
        return "I don't see anything I recognize right now."
    return "I see " + " and ".join("%s %s, %s" % (a_word(WORD[label]), SIDE[side], NEAR[near])
                                   for label, side, near, _ in scene) + "."


# --- command families: each returns (user text, [calls], [(tool, result)], reply)

def count_phrase(r, n):
    unit = "step" if n == 1 else "steps"
    word = r.choice(NUM_WORDS[n])
    return r.choice(["%s %s" % (word, unit), "%s %s" % (word, unit), "by %s %s" % (word, unit),
                     "about %s %s" % (word, unit)])


WALK_VERBS = ["walk", "go", "move", "crawl", "step", "march", "creep", "walk on", "go on", "move yourself",
              "walk a bit", "trot", "come"]
WALK_WHERE = {"forward": ["forward", "forwards", "ahead", "straight ahead", "to the front", "straight", "on"],
              "backward": ["back", "backward", "backwards", "away", "away from me", "to the back"]}
WALK_FREE = {"forward": ["forward march", "go forward", "keep going", "a bit forward", "a little forward",
                         "move up a bit", "onwards", "a few steps forward"],
             "backward": ["step back", "move back", "go back a bit", "a little back", "a bit backwards",
                          "not so close, go back", "back off", "get away from me", "move away a bit"]}


def gen_walk(r):
    direction = r.choice(["forward", "backward"])
    n = r.choice([None, None, 1, 2, 2, 3, 3, 4, 5])
    verb = r.choice(WALK_VERBS[:-1] if direction == "backward" else WALK_VERBS)
    where = r.choice(WALK_WHERE[direction])
    if n is None:
        steps = 1
        core = r.choice(["%s %s" % (verb, where)] * 2 + WALK_FREE[direction])
    else:
        steps = n
        count = count_phrase(r, n)
        core = r.choice(["%s %s %s" % (verb, count, where), "%s %s %s" % (verb, where, count),
                         "%s %s" % (count, where), "%s, %s" % (where, count),
                         "%s %s for %s %s" % (verb, where, r.choice(NUM_WORDS[n]), "step" if n == 1 else "steps")])
    res, reply = result_walk(r, direction, steps)
    return phrase(r, core), [call("walk", direction=direction, steps=steps)], [("walk", res)], reply


TURN_VERBS = ["turn", "turn yourself", "turn your body", "pivot", "turn a bit", "go ahead and turn"]


def gen_turn(r):
    direction = r.choice(["left", "right"])
    n = r.choice([None, None, None, 1, 2, 3, 4, 5])
    verb = r.choice(TURN_VERBS)
    if n is None:
        steps = 1
        core = r.choice(["%s %s" % (verb, direction), "%s to the %s" % (verb, direction),
                         "%s to your %s" % (verb, direction), "%s towards the %s" % (verb, direction),
                         "take a %s turn" % direction, "make a %s turn" % direction, "%s turn" % direction,
                         "turn %s a little" % direction, "turn to the %s side" % direction])
        if r.random() < 0.08:
            steps, core = 5, r.choice(["turn all the way around", "do a u-turn", "about face",
                                       "turn round once", "make a full turn"])
    else:
        steps = n
        count = count_phrase(r, n)
        core = r.choice(["%s %s to the %s" % (verb, count, direction), "%s %s %s" % (verb, direction, count),
                         "%s to the %s, %s" % (verb, direction, count)])
    res, reply = result_turn(r, direction, steps)
    return phrase(r, core), [call("turn", direction=direction, steps=steps)], [("turn", res)], reply


ACTION_PHRASES = {
    "sit": ["sit", "sit down", "sit down now", "get down", "down", "lie down", "sit on the floor", "crouch",
            "squat down", "rest and sit down", "sit yourself down"],
    "stand": ["stand up", "get up", "stand", "rise", "stand tall", "up you get", "on your feet", "stand up straight",
              "get up again"],
    "wave": ["wave", "wave at me", "say hello", "say hi", "greet me", "wave goodbye", "say goodbye", "give me a paw",
             "lift a leg to say hi", "greet our guest", "say bye", "wave hello"],
    "push up": ["do push-ups", "do a few push ups", "show me push-ups", "push-ups", "pushups", "work out",
                "show your muscles", "exercise a bit", "pump some iron", "do your push-ups"],
    "dance": ["dance", "dance for us", "show me a dance", "can you dance", "do a dance", "dance a little",
              "party time", "move to the music", "boogie", "do a little dance", "shake it"],
    "look left": ["look left", "look to the left", "turn your head left", "look over to the left",
                  "look to your left", "look leftwards"],
    "look right": ["look right", "look to the right", "turn your head right", "look over to the right",
                   "look to your right", "look rightwards"],
    "look up": ["look up", "look upward", "look at the sky", "raise your head", "look up high", "look upwards"],
    "look down": ["look down", "look at the ground", "look downward", "lower your head", "look downwards",
                  "look down at your feet"],
}


def gen_action(r):
    name = r.choice(list(ACTION_PHRASES) + ["look left", "look right", "look up", "look down"])
    res, reply = result_action(r, name)
    return phrase(r, r.choice(ACTION_PHRASES[name])), [call("do_action", name=name)], [("do_action", res)], reply


POSTURE = {"stand": ["stand back up", "get back up", "up", "come on, get up", "stand up again", "rise up",
                     "back on your feet", "get up now", "stand up please"],
           "sit": ["sit back down", "sit down again", "back down", "sit still", "sit on the ground", "sit now",
                   "go down to the floor", "down you go"]}


def gen_posture(r):
    name = r.choice(["stand", "stand", "sit"])
    res, reply = result_action(r, name)
    return phrase(r, r.choice(POSTURE[name])), [call("do_action", name=name)], [("do_action", res)], reply


PEOPLE = ["grandpa", "grandma", "mom", "dad", "the kids", "our visitor", "our guests", "Lisa", "Tom", "the neighbour",
          "everyone", "Anna"]
GREET = {"wave": ["say hello to {p}", "say hi to {p}", "greet {p}", "wave to {p}", "wave at {p}",
                  "say goodbye to {p}", "say good morning to {p}", "wave hello to {p}"],
         "dance": ["dance for {p}", "do a dance for {p}", "show {p} a dance", "dance a round for {p}",
                   "dance a little for {p}"]}


def gen_greet(r):
    name = r.choice(list(GREET))
    res, reply = result_action(r, name)
    core = r.choice(GREET[name]).format(p=r.choice(PEOPLE + (["us", "me"] if name == "dance" else [])))
    return phrase(r, core), [call("do_action", name=name)], [("do_action", res)], reply


def gen_stop(r):
    core = r.choice(["stop", "halt", "stop it", "stop right there", "stop moving", "stay where you are", "don't move",
                     "that's enough", "stop now", "no further", "hold on", "wait", "pause", "enough", "stand still",
                     "quit moving", "stop stop", "stop immediately"])
    return phrase(r, core), [call("stop")], [("stop", "Stopped.")], r.choice(["Stopping.", "Okay, I'm stopping."])


def gen_look(r):
    core = r.choice(["what do you see", "what can you see right now", "what's in front of you",
                     "describe what you see", "do you see anyone", "what's there", "do you recognize anything",
                     "is anyone here", "is someone in the room", "what's going on in front of you", "can you see me",
                     "what's on your camera", "do you see something", "tell me what you see",
                     "what are you looking at", "is there anything in front of you"])
    if r.random() < 0.05:
        return phrase(r, core, question=True), [call("look")], \
            [("look", "The camera reports nothing (vision service offline or detection off).")], \
            "My camera isn't giving me anything right now."
    scene = random_scene(r)
    return phrase(r, core, question=True), [call("look")], [("look", scene_text(scene))], scene_reply(scene)


def gen_distance(r):
    core = r.choice(["how far is the next obstacle", "how far away is the wall", "how much space do you have in front",
                     "is it free ahead", "measure the distance", "how far is it to the wall",
                     "how near is the obstacle", "is anything in the way", "can you get through there",
                     "how far can you walk straight", "are you about to bump into something",
                     "check the distance ahead", "how much distance do you have", "measure the distance to the wall",
                     "do you have enough space in front"])
    if r.random() < 0.08:
        return phrase(r, core, question=True), [call("distance")], [("distance", "No distance reading.")], \
            "I can't measure the distance right now."
    cm = r.randint(8, 250)
    return phrase(r, core, question=True), [call("distance")], [("distance", "Obstacle %d cm ahead." % cm)], \
        r.choice(["The nearest obstacle is %d centimetres away." % cm, "I have %d centimetres of space ahead." % cm])


def gen_search(r):
    word = r.choice(list(LABELS))
    label = LABELS[word]
    core = r.choice(["find the {w}", "find a {w}", "find my {w}", "where is the {w}", "where's my {w}",
                     "search for the {w}", "search for a {w}", "look for the {w}", "look for a {w}",
                     "can you find the {w}", "keep an eye out for a {w}", "see if you can find a {w}",
                     "help me find the {w}", "where is my {w}", "search for my {w}"]).format(w=word)
    found = "sports ball" if label == "ball" else label
    if r.random() < 0.6:
        scene = random_scene(r, must=found)
        res = "Found %s after %d turn(s). %s" % (found, r.randint(0, 8), scene_text(scene))
        reply = r.choice(["I found the %s." % word, "Found it! " + scene_reply(scene)])
    else:
        res = "Did not find %s after a full turn." % found
        reply = "I didn't find %s." % a_word(word)
    return phrase(r, core), [call("search", label=label)], [("search", res)], reply


def gen_two(r):
    """Two movements in one sentence -> two calls in order."""
    parts = [fam(r) for fam in r.sample([gen_walk, gen_turn, gen_action], 2)]
    core1, core2 = strip_wrapping(parts[0][0]), strip_wrapping(parts[1][0])
    core1, core2 = core1[0].lower() + core1[1:], core2[0].lower() + core2[1:]
    text = phrase(r, r.choice(["%s and then %s", "%s and %s", "%s, then %s", "first %s, then %s",
                               "%s and afterwards %s", "%s, and then %s"]) % (core1, core2))
    failed = [p for p in parts if not p[2][0][1].startswith(("Walked ", "Turned ", "Did "))]
    reply = failed[0][3] if failed else r.choice(["Done.", "Okay, did both.", parts[1][3]])
    return text, parts[0][1] + parts[1][1], parts[0][2] + parts[1][2], reply


CHAT = [
    (["what's your name", "who are you", "introduce yourself", "what are you called"],
     ["I'm PiCrawler, a small robot with four legs.", "My name is PiCrawler."]),
    (["tell me a joke", "do you know a joke", "say something funny", "make me laugh"],
     ["Why don't robots panic? They have nerves of steel.", "What does a robot do at the beach? It collects microchips."]),
    (["what time is it", "what's the date today", "what day is it", "what's the time"],
     ["I don't know, I don't have a clock.", "Sorry, I have no clock."]),
    (["how are you", "are you okay", "how do you feel", "are you tired", "are you hungry", "are you happy"],
     ["I'm fine, thanks!", "All good, my servos are ready."]),
    (["thank you", "thanks", "well done", "good job", "great", "good robot", "nice work"],
     ["You're welcome!", "Thanks!"]),
    (["what can you do", "help", "what can I tell you", "what are your skills"],
     ["I can walk, turn, sit, wave, dance, look for things and tell you what I see.",
      "Try saying: walk two steps forward, turn left or find the cat."]),
    (["good night", "goodbye", "see you later", "hello", "good morning", "hi there"],
     ["Hello!", "Bye, see you soon!"]),
    (["how's the weather", "is it raining outside", "how warm is it"],
     ["I can't see that from here.", "I don't have a sensor for that."]),
    (["fly to the moon", "jump over the table", "cook dinner", "turn on the light", "sing a song", "clean the kitchen"],
     ["Sorry, I can't do that.", "I'm not built for that."]),
    (["what's your favourite colour", "what's your favourite food", "what's the meaning of life",
      "what's two plus two", "what's your hobby"],
     ["I don't have a good answer for that, I'm just a small walking robot.",
      "I'm not sure, ask me to walk somewhere instead."]),
    (["you're great", "I like you", "you're awesome", "you're so cute", "you're funny", "I love you"],
     ["Thanks, that's nice to hear!", "Oh, thank you!"]),
    (["what is a kitchen", "what do you do in a bathroom", "what's a hallway for", "what is a living room"],
     ["I'm not sure, ask me to walk somewhere instead.",
      "I don't have a good answer for that, I'm just a small walking robot."]),
    (["where do you come from", "do you like cats", "can you talk", "do you have friends", "are you alive"],
     ["I'm PiCrawler, a small robot on a Raspberry Pi.", "I'm a robot with four legs and I like walking around."]),
]


def gen_chat(r):
    questions, answers = r.choice(CHAT)
    return phrase(r, r.choice(questions), question=True), [], [], r.choice(answers)


FAMILIES = [(gen_walk, 16), (gen_turn, 14), (gen_action, 22), (gen_stop, 5), (gen_look, 8), (gen_distance, 7),
            (gen_search, 12), (gen_two, 6), (gen_chat, 10), (gen_posture, 6), (gen_greet, 6)]
MISSION_WEIGHT = 50


# --- mission macro tools: the tool starts a mission and returns at once

def started(r, key, **fmt):
    """(result, reply) for a mission start, sometimes refused. fmt label is
    the COCO label in the result; the reply says it with an article."""
    x = r.random()
    if x < 0.05:
        return EN["refused_battery"], SAY["refused_battery"]
    if x < 0.09:
        return EN["refused_offline"], SAY["refused_offline"]
    spoken = dict(fmt)
    if key in ("search_object_started", "follow_started"):
        spoken["label"] = a_word(WORD.get(fmt["label"], fmt["label"]))
    return EN[key] % fmt, SAY[key] % spoken


def mission(r, core, tool, result, question=False, **args):
    res, reply = result
    return phrase(r, core, question), [call(tool, **args)], [(tool, res)], reply


SCAN = ["look around", "look all around", "look around you", "look around and tell me what you see",
        "do a full circle and tell me what you see", "what's around you", "describe your surroundings",
        "give me a 360 view", "look in every direction", "scan your surroundings", "look around the room",
        "tell me what's around you", "look all around and say what's there"]


def gen_scan(r):
    return mission(r, r.choice(SCAN), "scan_surroundings", started(r, "scan_surroundings_started"))


def gen_search_object(r):
    word = r.choice(list(LABELS))
    label = LABELS[word]
    core = r.choice(["search the room for the {w}", "search everywhere for the {w}", "search the whole room for a {w}",
                     "go looking for the {w}", "walk around and find the {w}", "search the whole apartment for the {w}",
                     "look everywhere for the {w}", "go on a search for the {w}", "keep walking until you find a {w}",
                     "search high and low for the {w}", "search the house for my {w}",
                     "walk through the room and look for the {w}"]).format(w=word)
    found = "sports ball" if label == "ball" else label
    return mission(r, core, "search_object", started(r, "search_object_started", label=found), label=label)


PATROL = ["patrol", "do a round", "walk a round", "do your rounds", "patrol the room", "wander around",
          "walk around the room", "roam around", "go for a walk around the room", "make a round through the room",
          "walk around freely", "patrol the apartment", "go walk around a bit"]


def gen_patrol(r):
    return mission(r, r.choice(PATROL), "patrol", started(r, "patrol_started"))


FOLLOW_ME = ["follow me", "come with me", "walk behind me", "stay with me", "keep up with me", "follow me around",
             "walk with me", "come along", "follow me everywhere", "walk after me"]
FOLLOW_LABELS = ["cat", "dog", "ball", "person"]


def gen_follow(r):
    if r.random() < 0.6:
        return mission(r, r.choice(FOLLOW_ME), "follow", started(r, "follow_started_person"), label="person")
    word = r.choice(FOLLOW_LABELS)
    core = r.choice(["follow the {w}", "go after the {w}", "walk after the {w}", "stay with the {w}",
                     "keep following the {w}", "walk behind the {w}"]).format(w=word)
    found = "sports ball" if word == "ball" else word
    return mission(r, core, "follow", started(r, "follow_started", label=found), label=word)


COME = ["come here", "come to me", "come over to me", "get over here", "walk over to me", "come back to me",
        "come here please", "come to me now", "come over", "walk to me"]


def gen_come(r):
    return mission(r, r.choice(COME), "come_here", started(r, "come_here_started"))


CALIBRATE = ["calibrate yourself", "calibrate your steps", "measure your step length", "calibrate",
             "measure how long your steps are", "learn your step length", "do a calibration",
             "recalibrate your steps", "calibrate your step length"]


def gen_calibrate(r):
    return mission(r, r.choice(CALIBRATE), "calibrate_step", started(r, "calibrate_step_started"))


ROOMS = ["kitchen", "living room", "bedroom", "bathroom", "hallway", "hall", "office", "nursery", "dining room",
         "basement", "guest room", "workshop", "laundry room", "storage room", "study", "garage", "attic"]
UNNAMED_ROOM = ["explore the room", "explore this room", "map this room", "map the room", "make a map of this room",
                "get to know this room", "survey the room", "explore around here", "learn this room",
                "explore the area", "map out this room"]
EXPLORE_ROOM = ["explore the {room}", "map the {room}", "make a map of the {room}", "get to know the {room}",
                "survey the {room}", "explore our {room}", "map out the {room}"]
HOME = ["explore the whole home", "explore the apartment", "map the whole flat", "explore every room",
        "map all the rooms", "explore the house", "make a map of the whole house", "explore all rooms",
        "learn the whole apartment", "map the entire home", "explore our home", "visit every room and map it"]
GO_ROOM = ["go to the {room}", "walk to the {room}", "go into the {room}", "crawl to the {room}", "get to the {room}",
           "make your way to the {room}", "go back to the {room}", "off to the {room}", "find your way to the {room}",
           "walk over to the {room}"]
NAME_ROOM = ["this is the {room}", "this room is the {room}", "we're in the {room}", "we are in the {room} now",
             "you're in the {room}", "remember this as the {room}", "call this room the {room}",
             "this room is called the {room}", "here is the {room}", "we're standing in the {room}",
             "you are in the {room} right now"]


def room_sentences():
    """Every room template with every room: (core, tool, room name)."""
    for room in ROOMS:
        for tool, templates in (("go_to_room", GO_ROOM), ("name_room", NAME_ROOM), ("explore_room", EXPLORE_ROOM)):
            for t in templates:
                yield t.format(room=room), tool, room


def gen_explore_room(r):
    if r.random() < 0.4:
        return mission(r, r.choice(UNNAMED_ROOM), "explore_room", started(r, "explore_room_started"))
    room = r.choice(ROOMS)
    return mission(r, r.choice(EXPLORE_ROOM).format(room=room), "explore_room",
                   started(r, "explore_named_started", label=room), name=room)


def gen_explore_home(r):
    return mission(r, r.choice(HOME), "explore_home", started(r, "explore_home_started"))


def gen_go_room(r):
    room = r.choice(ROOMS)
    if r.random() < 0.2:
        result = EN["go_room_unknown"] % {"room": room}, SAY["go_room_unknown"] % {"room": room}
    else:
        result = started(r, "go_to_room_started", label=room)
    return mission(r, r.choice(GO_ROOM).format(room=room), "go_to_room", result, name=room)


def gen_name_room(r):
    room = r.choice(ROOMS)
    if r.random() < 0.15:
        res, reply = EN["room_not_named"], SAY["room_not_named"]
    else:
        res, reply = EN["room_named"] % {"room": room}, SAY["room_named"] % {"room": room}
    core = r.choice(NAME_ROOM).format(room=room)
    return phrase(r, core, plain=True), [call("name_room", name=room)], [("name_room", res)], reply


LIST_ROOMS = ["which rooms do you know", "what rooms do you know", "which room are you in", "where are you right now",
              "what rooms are on your map", "do you know any rooms yet", "list the rooms",
              "which rooms have you explored", "what rooms are there", "what room is this"]


def gen_list_rooms(r):
    names = r.sample(ROOMS, r.choice([0, 1, 2, 2, 3, 4]))
    if not names:
        res, reply = EN["rooms_none"], SAY["rooms_none"]
    else:
        joined = names[0] if len(names) == 1 else ", ".join(names[:-1]) + " and " + names[-1]
        if r.random() < 0.6:
            here = r.choice(names)
            res = EN["rooms_known_here"] % {"rooms": joined, "room": here}
            reply = SAY["rooms_known_here"] % {"rooms": joined, "room": here}
        else:
            res, reply = EN["rooms_known"] % {"rooms": joined}, SAY["rooms_known"] % {"rooms": joined}
    return phrase(r, r.choice(LIST_ROOMS), question=True), [call("list_rooms")], [("list_rooms", res)], reply


CANCEL = ["abort", "cancel", "abort the mission", "end the mission", "quit the mission", "forget the search",
          "stop the search", "you don't have to follow me anymore", "never mind the search", "drop the mission",
          "stop exploring", "no more missions", "cancel the search", "stop following me", "call off the search"]


def gen_cancel(r):
    if r.random() < 0.2:
        res, reply = EN["no_mission"], SAY["no_mission"]
    else:
        res, reply = EN["cancelled"], SAY["cancelled"]
    return phrase(r, r.choice(CANCEL)), [call("cancel_mission")], [("cancel_mission", res)], reply


MISSION_FAMILIES = [(gen_scan, 4), (gen_search_object, 4), (gen_patrol, 3), (gen_follow, 4), (gen_come, 3),
                    (gen_calibrate, 1.5), (gen_explore_room, 4), (gen_explore_home, 2), (gen_go_room, 4),
                    (gen_name_room, 3), (gen_list_rooms, 1.5), (gen_cancel, 2)]


def example(r, families):
    fams, weights = zip(*families)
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


def families(missions=True):
    out = list(FAMILIES)
    if missions:
        total = sum(w for _, w in MISSION_FAMILIES)
        out += [(f, w * MISSION_WEIGHT / total) for f, w in MISSION_FAMILIES]
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", default=os.path.join(HERE, "work", "data_en.jsonl"))
    parser.add_argument("--n", type=int, default=9000)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--no-missions", action="store_true", help="the seven tools only")
    args = parser.parse_args()
    r = random.Random(args.seed)
    fams = families(not args.no_missions)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    seen = set()
    with open(args.out, "w", encoding="utf-8") as f:
        attempts = 0
        while len(seen) < args.n:
            attempts += 1
            if attempts > args.n * 50:
                sys.exit("only %d distinct examples possible" % len(seen))
            key = json.dumps(example(r, fams), ensure_ascii=False, sort_keys=True)
            if key not in seen:
                seen.add(key)
                f.write(key + "\n")
    print("wrote %d examples to %s" % (len(seen), args.out))


if __name__ == "__main__":
    main()
