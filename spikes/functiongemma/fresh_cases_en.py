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


# Information tools (en-round2): written before the templates, held out.
INFO_EN = [
    ("What's nine times seven?", [("calculate", {"expression": {"9*7"}})]),
    ("How much is 250 plus 75?", [("calculate", {"expression": {"250+75"}})]),
    ("Work out sixty divided by four.", [("calculate", {"expression": {"60/4"}})]),
    ("What do you get if you take eight away from three?", [("calculate", {"expression": {"3-8"}})]),
    ("Could you tell me what thirteen times thirteen is?", [("calculate", {"expression": {"13*13"}})]),
    ("What's half of ninety?", [("calculate", {"expression": {"90/2"}})]),
    ("What is two plus three times four?", [("calculate", {"expression": {"2+3*4"}})]),
    ("Five to the power of three, how much is that?", [("calculate", {"expression": {"5^3"}})]),
    ("What's 1000 minus 1?", [("calculate", {"expression": {"1000-1"}})]),
    ("Please work out forty two over six.", [("calculate", {"expression": {"42/6"}})]),
    ("Have you got the time?", [("current_time", {"what": {"time"}})]),
    ("What time do we have right now?", [("current_time", {"what": {"time"}})]),
    ("Could you check the clock for me?", [("current_time", {"what": {"time"}})]),
    ("Do you know today's date?", [("current_time", {"what": {"date"}})]),
    ("What day of the week is it today?", [("current_time", {"what": {"date"}})]),
    ("Which day is it?", [("current_time", {"what": {"date"}})]),
    ("How is it looking outside weather-wise?", [("weather", {"day": {"today"}})]),
    ("Should I take an umbrella?", [("weather", {"day": {"today"}})]),
    ("Will it be sunny later today?", [("weather", {"day": {"today"}})]),
    ("How chilly is it out there?", [("weather", {"day": {"today"}})]),
    ("What will the weather be like tomorrow?", [("weather", {"day": {"tomorrow"}})]),
    ("Is it raining tomorrow morning?", [("weather", {"day": {"tomorrow"}})]),
    ("Do I need a warm coat tomorrow?", [("weather", {"day": {"tomorrow"}})]),
    ("What's the meaning of life?", []),
    ("How old are you?", []),
]
# bench/fresh cases whose meaning the information tools change (with --info)
INFO_REMAP = {"What time is it?": [("current_time", {"what": {"time"}})],
              "What's the weather like?": [("weather", {"day": {"today"}})]}

# Idioms (en-round2), written after en-round1's misses but in other words
# than both FRESH_EN and the templates: the fair test for round 2.
FRESH2_EN = [
    ("Pull back three steps.", [("walk", {"direction": B, "steps": {3}})]),
    ("Withdraw a little.", [("walk", {"direction": B})]),
    ("Scoot forward two steps.", [("walk", {"direction": F, "steps": {2}})]),
    ("Advance four steps.", [("walk", {"direction": F, "steps": {4}})]),
    ("Take a left.", [("turn", {"direction": L})]),
    ("Swivel to the right.", [("turn", {"direction": R})]),
    ("Turn yourself around to the left, three steps.", [("turn", {"direction": L, "steps": {3}})]),
    ("Point yourself to the right.", [("turn", {"direction": R})]),
    ("Enough already, stop!", [("stop", {})]),
    ("Don't take another step.", [("stop", {})]),
    ("Stay exactly where you are.", [("stop", {})]),
    ("Pack it in.", [("stop", {})]),
    ("Show off your muscles.", [("do_action", {"name": {"push up"}})]),
    ("Dance like nobody's watching.", [("do_action", {"name": {"dance"}})]),
    ("Give everyone a friendly wave.", [("do_action", {"name": {"wave"}})]),
    ("Take a seat.", [("do_action", {"name": {"sit"}})]),
    ("On your feet, buddy.", [("do_action", {"name": {"stand"}})]),
    ("Peek to your left.", [("do_action", {"name": {"look left"}})]),
    ("Glance upwards.", [("do_action", {"name": {"look up"}})]),
    ("How much clearance do you have ahead?", [("distance", {})]),
    ("Can you get to the bottle somehow? First find it.", [("search", {"label": {"bottle"}})]),
    ("Seek out the dog.", [("search", {"label": {"dog"}})]),
    ("Who's in front of you right now?", [("look", {})]),
    ("Could you vacuum the floor?", []),
    ("Bring me my slippers.", []),
]


# en-round3: written after the en-round2 misses, before training round 3,
# without looking at the round 3 templates' wording.
FRESH4_EN = [
    ("Can you grab the TV guide for me?", []),
    ("Unload the dishwasher, please.", []),
    ("Pull the blinds down.", []),
    ("Peel me an apple.", []),
    ("How many floors does a skyscraper have?", []),
    ("Who invented football?", []),
    ("Where has the cat crawled off to?", [("search", {"label": {"cat"}})]),
    ("I have no idea where my backpack is.", [("search", {"label": {"backpack"}})]),
    ("The ball must be around here somewhere.", [("search", {"label": {"ball", "sports ball"}})]),
    ("Whoa there, not so fast!", [("stop", {})]),
    ("Stand still for a moment.", [("stop", {})]),
    ("Okay, that's plenty.", [("stop", {})]),
    ("You can quit tailing me now.", [("cancel_mission", {})]),
    ("Don't search any further.", [("cancel_mission", {})]),
    ("Just walk along behind me.", [("follow", {})]),
    ("Rotate a bit towards the window on the right.", [("turn", {"direction": R})]),
    ("Crawl a few steps backwards.", [("walk", {"direction": B})]),
    ("Do some gymnastics.", [("do_action", {"name": {"push up"}})]),
    ("Give us a little dance.", [("do_action", {"name": {"dance"}})]),
    ("Glance around the room and say what's there.", [("scan_surroundings", {})]),
    ("What's nineteen less than fifty?", [("calculate", {"expression": {"50-19"}})]),
    ("Take seven from thirty.", [("calculate", {"expression": {"30-7"}})]),
    ("Divide a hundred by four.", [("calculate", {"expression": {"100/4"}})]),
    ("What does the clock on your side say?", [("current_time", {"what": {"time"}})]),
    ("Which date is it on the calendar today?", [("current_time", {"what": {"date"}})]),
    ("Any sunshine tomorrow?", [("weather", {"day": {"tomorrow"}})]),
    ("What's the weather going to be tomorrow first thing?", [("weather", {"day": {"tomorrow"}})]),
    ("Is it windy out today?", [("weather", {"day": {"today"}})]),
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
    return [text for text, _ in BENCH_EN + FRESH_EN + MISSIONS_EN + INFO_EN + FRESH2_EN + FRESH4_EN if norm(text) in seen]


if __name__ == "__main__":
    import os
    import sys
    here = os.path.dirname(os.path.abspath(__file__))
    path = sys.argv[1] if len(sys.argv) > 1 else os.path.join(here, "work", "data_en.jsonl")
    hits = check_overlap(path)
    print(len(BENCH_EN), "+", len(FRESH_EN), "+", len(MISSIONS_EN), "cases, overlap with %s:" % path, hits)
    sys.exit(1 if hits else 0)
