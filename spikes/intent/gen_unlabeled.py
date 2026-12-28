#!/usr/bin/env python3
"""New sentences for the distillation: FunctionGemma labels them (label.py).

Asks a fresh Claude session per request (`claude -p`, no tools, no knowledge
of the templates or the test sets, like ../functiongemma/gen_llm.py) for
sentences about one topic in one speaking style. The topic is only stored to
check the teacher; the label comes from the teacher. Sentences that equal a
test sentence are dropped.

    .venv/bin/python gen_unlabeled.py            # work/unlabeled.jsonl
"""
import argparse
import concurrent.futures
import importlib.util
import json
import os
import random
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(HERE, "..", "..")]
from services.agent.intent import words  # noqa: E402

STYLES = ["casual and colloquial", "very short, like a shout", "polite", "like a child", "with filler words",
          "impatient", "playful, as if to a pet", "like an elderly person", "with unusual word order",
          "as a question or an indirect request", "with idioms and figurative wording"]
# topic -> what the speaker wants; the key is the class of make_data.label()
COMMANDS = {
    "walk_forward": "walk forward (some with a number of steps)",
    "walk_backward": "walk backward (some with a number of steps)",
    "turn_left": "turn its body to the left on the spot", "turn_right": "turn its body to the right on the spot",
    "action:sit": "sit or lie down", "action:stand": "stand up", "action:wave": "wave, greet someone or say goodbye",
    "action:push up": "do push-ups", "action:dance": "dance",
    "action:look left": "only look to the left, without walking",
    "action:look right": "only look to the right, without walking",
    "action:look up": "look up", "action:look down": "look down at the floor",
    "stop": "stop at once", "look": "say what or whom it sees right now",
    "distance": "say how far the obstacle in front is, or whether the way is clear",
    "search": "turn and look for a thing or an animal nearby (vary: household objects, pets, a person)",
    "search_object": "go through the whole room to find a thing (vary: household objects, pets)",
    "scan_surroundings": "look around in all directions and get an overview", "patrol": "patrol, keep watch",
    "follow": "follow a person or a pet", "come_here": "come to the speaker",
    "calibrate_step": "measure or calibrate its own step length",
    "explore_room": "explore and map the room it is in (some name the room)",
    "explore_home": "explore the whole home, all rooms",
    "go_to_room": "go to a named room (vary the rooms)", "name_room": "remember the name of the room it is in",
    "list_rooms": "say which rooms it knows", "cancel_mission": "give up its current task or stop following",
    "calculate": "solve a small arithmetic problem (numbers as words)",
    "time_time": "tell the time", "time_date": "tell the date or the weekday",
    "weather": "tell the weather, today or tomorrow"}
OTHER = {
    "none:talk": "people in the living room talk to each other, not to the robot; many sentences contain words such as "
                 "go, come, turn, look, stop, search, left or right with another meaning",
    "none:story": "someone tells of the day, of work, shopping, school or a trip; movement verbs occur in the past "
                  "tense or about other people",
    "none:tv": "sentences from a television programme, sports commentary, news or a phone call",
    "none:cannot": "someone asks a robot for something it cannot do: cook, fetch, switch lights, play music, clean",
    "none:chat": "small talk with a robot, feelings, praise, jokes and general knowledge questions",
    "none:about": "statements about a robot, or orders to another person or to a pet, not to the robot"}
LANGUAGES = {"de": "German", "en": "English"}


def ask(topic, lang, style, n, timeout=240):
    if topic in COMMANDS:
        what = ("with which someone tells a small four-legged walking robot (camera, distance sensor) to: %s. "
                "Do not address it by name." % COMMANDS[topic])
    else:
        what = "for this situation: %s." % OTHER[topic]
    prompt = ("Write %d different natural spoken %s sentences %s Style: %s. Vary verbs, wording and sentence structure "
              "strongly. One sentence per line, no numbering, no quotation marks, nothing else." % (
                  n, LANGUAGES[lang], what, style))
    run = subprocess.run(["claude", "-p", "--model", "sonnet", "--output-format", "text", prompt],
                         capture_output=True, text=True, timeout=timeout, cwd=os.path.join(HERE, "work", "empty"))
    if run.returncode:
        raise RuntimeError((run.stderr or run.stdout)[:200])
    return [line.strip(" -•\t\"") for line in run.stdout.splitlines() if line.strip() and len(line) < 160]


def test_sentences():
    """Normalized sentences of every test set (never trained on)."""
    # by path: ../functiongemma has an evaluate.py too, which this one imports
    spec = importlib.util.spec_from_file_location("intent_evaluate", os.path.join(HERE, "evaluate.py"))
    module = importlib.util.module_from_spec(spec)
    sys.path[:] = [p for p in sys.path if os.path.abspath(p or ".") != HERE]
    spec.loader.exec_module(module)
    return {" ".join(words(t)) for _, cases, _ in module.sets() for case in cases
            for t in (case[0],) + tuple(case[2:]) if t}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", default=os.path.join(HERE, "work", "unlabeled.jsonl"))
    parser.add_argument("--styles", type=int, default=3, help="requests per command and language")
    parser.add_argument("--other-styles", type=int, default=8, help="requests per other topic and language")
    parser.add_argument("--n", type=int, default=40, help="sentences per request")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--seed", type=int, default=5)
    args = parser.parse_args()
    os.makedirs(os.path.join(HERE, "work", "empty"), exist_ok=True)
    rng = random.Random(args.seed)
    jobs = [(t, lang, s) for lang in LANGUAGES for group, k in ((COMMANDS, args.styles), (OTHER, args.other_styles))
            for t in group for s in rng.sample(STYLES, k)]
    rng.shuffle(jobs)
    held, seen, count, failed = test_sentences(), set(), 0, 0
    with open(args.out, "w", encoding="utf-8") as out, concurrent.futures.ThreadPoolExecutor(args.workers) as pool:
        futures = {pool.submit(ask, t, lang, s, args.n): (t, lang, s) for t, lang, s in jobs}
        for i, future in enumerate(concurrent.futures.as_completed(futures), 1):
            topic, lang, style = futures[future]
            try:
                lines = future.result()
            except Exception as err:
                failed += 1
                print("failed: %s %s: %s" % (topic, lang, err), file=sys.stderr)
                continue
            for text in lines:
                key = " ".join(words(text))
                if not key or key in held or (lang, key) in seen:
                    continue
                seen.add((lang, key))
                out.write(json.dumps({"text": text, "lang": lang, "topic": topic, "style": style},
                                     ensure_ascii=False) + "\n")
                count += 1
            out.flush()
            if i % 20 == 0:
                print("%d/%d requests, %d sentences" % (i, len(jobs), count), file=sys.stderr)
    print("%d sentences, %d of %d requests failed -> %s" % (count, failed, len(jobs), args.out))


if __name__ == "__main__":
    main()
