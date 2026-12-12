"""English test sets for the English command model (gen_data_en.py).

Written before the templates and kept out of the training data
(gen_data_en.held_out, check_overlap below). Same format as
bench_agent.CASES: (command, [(tool, {arg: allowed values})]).

- BENCH_EN: the 20 German bench commands in English, close to the templates;
- FRESH_EN: other verbs and word order than the templates ("scoot",
  "rotate", "freeze", "take a seat", ...), the number to compare;
- MISSIONS_EN: the mission tools and old tools they must not swallow.
"""
F, B, L, R = {"forward"}, {"backward"}, {"left"}, {"right"}
CAT, BALL = {"cat"}, {"ball", "sports ball"}

BENCH_EN = [
    ("Walk two steps forward.", [("walk", {"direction": F, "steps": {2}})]),
    ("Go back three steps.", [("walk", {"direction": B, "steps": {3}})]),
    ("Turn left.", [("turn", {"direction": L})]),
    ("Turn two steps to the right.", [("turn", {"direction": R, "steps": {2}})]),
    ("Sit down.", [("do_action", {"name": {"sit"}})]),
    ("Stand up.", [("do_action", {"name": {"stand"}})]),
    ("Wave.", [("do_action", {"name": {"wave"}})]),
    ("Do some push-ups.", [("do_action", {"name": {"push up"}})]),
    ("Dance for me!", [("do_action", {"name": {"dance"}})]),
    ("Look up.", [("do_action", {"name": {"look up"}})]),
    ("Look left.", [("do_action", {"name": {"look left"}})]),
    ("Stop!", [("stop", {})]),
    ("What do you see right now?", [("look", {})]),
    ("How far away is the nearest obstacle?", [("distance", {})]),
    ("Find the cat.", [("search", {"label": CAT})]),
    ("Find a ball.", [("search", {"label": BALL})]),
    ("Walk forward and then turn right.", [("walk", {"direction": F}), ("turn", {"direction": R})]),
    ("Tell me a short joke.", []),
    ("What's your name?", []),
    ("What time is it?", []),
]

FRESH_EN = [
    # walk
    ("Scoot forward a little.", [("walk", {"direction": F})]),
    ("Take two paces ahead.", [("walk", {"direction": F, "steps": {2}})]),
    ("Move ahead four steps.", [("walk", {"direction": F, "steps": {4}})]),
    ("Five steps straight on, please.", [("walk", {"direction": F, "steps": {5}})]),
    ("Back up one step.", [("walk", {"direction": B, "steps": {1}})]),
    ("Reverse a bit.", [("walk", {"direction": B})]),
    ("Retreat three steps.", [("walk", {"direction": B, "steps": {3}})]),
    ("Ease forward a tiny bit.", [("walk", {"direction": F})]),
    ("Um, walk like two steps ahead.", [("walk", {"direction": F, "steps": {2}})]),
    # turn
    ("Rotate to the left.", [("turn", {"direction": L})]),
    ("Spin three steps to the right.", [("turn", {"direction": R, "steps": {3}})]),
    ("Face right.", [("turn", {"direction": R})]),
    ("Swing a little to the left.", [("turn", {"direction": L})]),
    ("Hang a right.", [("turn", {"direction": R})]),
    ("Turn around.", [("turn", {})]),
    # actions
    ("Take a seat.", [("do_action", {"name": {"sit"}})]),
    ("Get up on your feet.", [("do_action", {"name": {"stand"}})]),
    ("Give us a wave.", [("do_action", {"name": {"wave"}})]),
    ("Show me how strong you are.", [("do_action", {"name": {"push up"}})]),
    ("Bust a move!", [("do_action", {"name": {"dance"}})]),
    ("Peek to the right.", [("do_action", {"name": {"look right"}})]),
    ("Glance down at the floor.", [("do_action", {"name": {"look down"}})]),
    ("Look at the ceiling.", [("do_action", {"name": {"look up"}})]),
    ("Wish grandma a good morning.", [("do_action", {"name": {"wave"}})]),
    # stop
    ("Freeze!", [("stop", {})]),
    ("Hold it right there.", [("stop", {})]),
    ("Cut it out.", [("stop", {})]),
    # look
    ("Anything interesting in front of you?", [("look", {})]),
    ("Describe your view.", [("look", {})]),
    ("Who's there?", [("look", {})]),
    # distance
    ("How much room is there in front of you?", [("distance", {})]),
    ("Is the path ahead clear?", [("distance", {})]),
    ("How close is the wall?", [("distance", {})]),
    # search
    ("Go find my phone.", [("search", {"label": {"cell phone", "phone"}})]),
    ("Where did the dog go?", [("search", {"label": {"dog"}})]),
    ("Can you spot the teddy?", [("search", {"label": {"teddy bear", "teddy"}})]),
    ("Track down a cup.", [("search", {"label": {"cup"}})]),
    # two movements
    ("Back up two steps, then wave.", [("walk", {"direction": B, "steps": {2}}), ("do_action", {"name": {"wave"}})]),
    ("Turn left and after that sit down.", [("turn", {"direction": L}), ("do_action", {"name": {"sit"}})]),
    # chat
    ("Who built you?", []),
    ("Are you a dog?", []),
    ("What's the weather like?", []),
    ("Thanks a lot!", []),
    ("Can you make me a coffee?", []),
    ("Do you like music?", []),
]

MISSIONS_EN = [
    ("Look around.", [("scan_surroundings", {})]),
    ("Check out your surroundings.", [("scan_surroundings", {})]),
    ("Search the whole room for the cat.", [("search_object", {"label": CAT})]),
    ("Hunt around for my backpack.", [("search_object", {"label": {"backpack"}})]),
    ("Go on patrol.", [("patrol", {})]),
    ("Take a stroll around the room.", [("patrol", {})]),
    ("Follow me.", [("follow", {"label": {"person"}})]),
    ("Tag along with me.", [("follow", {"label": {"person"}})]),
    ("Follow the dog.", [("follow", {"label": {"dog"}})]),
    ("Come over here.", [("come_here", {})]),
    ("Calibrate your stride.", [("calibrate_step", {})]),
    ("Explore this room.", [("explore_room", {})]),
    ("Map the kitchen.", [("explore_room", {"name": {"kitchen"}})]),
    ("Explore the whole flat.", [("explore_home", {})]),
    ("Map every room in the house.", [("explore_home", {})]),
    ("Head to the bedroom.", [("go_to_room", {"name": {"bedroom"}})]),
    ("Go into the living room.", [("go_to_room", {"name": {"living room"}})]),
    ("This is the office.", [("name_room", {"name": {"office"}})]),
    ("We're in the hallway now.", [("name_room", {"name": {"hallway"}})]),
    ("Which rooms do you know?", [("list_rooms", {})]),
    ("Which room are we in?", [("list_rooms", {})]),
    ("Cancel the mission.", [("cancel_mission", {})]),
    ("Quit searching.", [("cancel_mission", {})]),
    # old tools the mission tools must not swallow
    ("Look right.", [("do_action", {"name": {"look right"}})]),
    ("Find the ball.", [("search", {"label": BALL})]),
    ("What can you see?", [("look", {})]),
    ("Walk one step forward.", [("walk", {"direction": F, "steps": {1}})]),
    ("Turn right.", [("turn", {"direction": R})]),
]


def check_overlap(path):
    """Test commands that occur in the training data, also behind a wake
    word or filler (should be none)."""
    import json
    from gen_data_en import norm, strip_wrapping
    seen = set()
    with open(path, encoding="utf-8") as f:
        for line in f:
            for m in json.loads(line)["messages"]:
                if m["role"] == "user":
                    seen.add(norm(m["content"]))
                    seen.add(norm(strip_wrapping(m["content"])))
    return [text for text, _ in BENCH_EN + FRESH_EN + MISSIONS_EN if norm(text) in seen]


if __name__ == "__main__":
    import os
    import sys
    here = os.path.dirname(os.path.abspath(__file__))
    path = sys.argv[1] if len(sys.argv) > 1 else os.path.join(here, "work", "data_en.jsonl")
    hits = check_overlap(path)
    print(len(BENCH_EN), "+", len(FRESH_EN), "+", len(MISSIONS_EN), "cases, overlap with %s:" % path, hits)
    sys.exit(1 if hits else 0)
