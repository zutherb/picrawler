import http.server
import inspect
import json
import threading
import unittest
from types import SimpleNamespace as NS
from unittest import mock

from services.agent.agent import STOP_WORDS, Agent
from services.agent.brains import BrainUnavailable, ClaudeBrain, KeywordBrain, OpenAiBrain, claude_tools
from services.agent.missions import (CalibrateStepMission, FollowMission, MissionRunner, MissionStatus, PatrolMission,
                                     ScanSurroundingsMission, SearchObjectMission, WorldSnapshot)
from services.agent.tools import MISSION_SCHEMAS, TOOL_SCHEMAS, build_tools, schemas_for
from services.agent.world import World

try:
    import anthropic
except ImportError:  # pragma: no cover
    anthropic = None


class Clock:
    def __init__(self, t):
        self.t = t

    def __call__(self):
        return self.t


class FakeBody:
    """Answers commands like the body would, synchronously."""

    def __init__(self):
        self.world = None
        self.sent = []
        self.outcome = "idle"           # idle | rejected | silent
        self.on_turn = None             # hook to change the world after a turn

    def publish(self, suffix, payload, qos=0, retain=False):
        self.sent.append((suffix, payload))
        if suffix != "agent/goal" or self.outcome == "silent":
            return
        if self.on_turn and payload["name"].startswith("turn"):
            self.on_turn()
        if self.outcome == "rejected":
            self.world.on_message("event/rejected", {"id": payload["id"], "reason": "locked out"})
        else:
            self.world.on_message("state/motion", {"status": "idle", "command_id": payload["id"]})

    def actions(self):
        return [(p["name"], p["steps"]) for s, p in self.sent if s == "agent/goal"]


def make_world():
    body = FakeBody()
    mono = Clock(100.0)
    world = World(body.publish, mono=mono)
    body.world = world
    world.on_message("status", {"status": "online"})
    world.on_message("arbiter/status", {"status": "online"})
    return body, world, mono


class WorldAndToolsTest(unittest.TestCase):

    def setUp(self):
        self.body, self.world, self.mono = make_world()
        self.tools = {fn.__name__: fn for fn in build_tools(self.world)}

    def test_act_waits_for_its_command(self):
        self.assertEqual(self.world.act("forward", 2), ("done", None))
        self.body.outcome = "rejected"
        self.assertEqual(self.world.act("forward", 1), ("rejected", "locked out"))
        self.body.outcome = "silent"
        self.assertEqual(self.world.act("forward", 1, timeout=0.05)[0], "timeout")

    def test_body_offline(self):
        self.world.on_message("status", {"status": "offline"})
        self.assertEqual(self.world.act("forward")[0], "failed")
        self.assertEqual(self.body.sent, [])

    def test_body_going_offline_while_a_goal_is_sent(self):
        with mock.patch.object(self.world, "send_goal", return_value=None):
            self.assertEqual(self.world.act("forward")[0], "failed")

    def test_schema_descriptions_equal_the_docstrings(self):
        tools = {fn.__name__: fn for fn in build_tools(self.world, runner=mock.Mock())}
        for schema in TOOL_SCHEMAS + MISSION_SCHEMAS:
            name = schema["function"]["name"]
            summary = " ".join(inspect.getdoc(tools[name]).split("Args:")[0].split())
            self.assertEqual(schema["function"]["description"], summary, name)

    def test_arbiter_offline_or_refusing(self):
        self.world.on_message("arbiter/status", {"status": "offline"})
        self.assertEqual(self.world.act("forward"), ("failed", "the arbiter is offline"))
        self.assertEqual(self.body.sent, [])
        self.world.on_message("arbiter/status", {"status": "online"})
        self.body.outcome = "silent"
        timer = threading.Timer(0.05, lambda: self.world.on_message(
            "arbiter/rejected", {"id": self.body.sent[-1][1]["id"], "reason": "manual control active"}))
        timer.start()
        self.assertEqual(self.world.act("forward", 1, timeout=2), ("rejected", "manual control active"))

    def test_stop_event_resolves_waiter(self):
        self.body.outcome = "silent"
        timer = threading.Timer(0.05, lambda: self.world.on_message("event/stop", {"reason": "obstacle"}))
        timer.start()
        self.assertEqual(self.world.act("forward", 1, timeout=2), ("stopped", "obstacle"))

    def test_idle_after_a_stop_does_not_count_as_done(self):
        self.body.outcome = "silent"
        cmd_id = self.world.send_goal("turn left", 2)
        self.world.on_message("event/stop", {"reason": "web:admin"})
        self.world.on_message("state/motion", {"status": "idle", "command_id": cmd_id})    # 25 ms later on the robot
        self.assertEqual(self.world.take_outcome(cmd_id), ("stopped", "web:admin"))

    def test_only_stops_by_people_and_safety_rules_halt(self):
        for reason in ("obstacle", "obstacle 13 cm (body interlock)", "mission patrol: failed"):
            self.world.on_message("event/stop", {"reason": reason})
        self.world.on_message("event/stop", {"reason": "web:admin"}, retain=True)
        self.assertIsNone(self.world.snapshot().halted_at)
        self.world.on_message("event/stop", {"reason": "web:admin"})
        self.assertIsNotNone(self.world.snapshot().halted_at)

    def test_walk_clamps_and_respects_obstacle(self):
        self.assertIn("Walked forward 5", self.tools["walk"]("forward", 50))
        self.world.on_message("sensor/ultrasonic/distance", {"cm": 12})
        self.assertIn("obstacle", self.tools["walk"]("forward", 1))
        self.assertIn("Walked backward", self.tools["walk"]("backward", 1))
        self.assertIn("must be", self.tools["walk"]("sideways", 1))
        self.assertEqual(self.body.actions(), [("forward", 5), ("backward", 1)])

    def test_search_turns_until_found(self):
        turns = []

        def appear():
            turns.append(1)
            if len(turns) == 3:
                self.world.on_message("sensor/vision/detections",
                                      {"objects": [{"label": "cat", "score": 0.8, "box": [0.4, 0.4, 0.6, 0.9]}]})

        self.body.on_turn = appear
        result = self.tools["search"]("cat")
        self.assertIn("Found cat after 3 turn(s)", result)
        self.assertIn("cat on the center", result)
        self.assertEqual(self.body.actions(), [("turn left", 1)] * 3)

    def test_look_and_stale_detections(self):
        self.assertIn("nothing", self.tools["look"]().lower())
        self.world.on_message("sensor/vision/detections",
                              {"objects": [{"label": "person", "score": 0.9, "box": [0.0, 0.1, 0.2, 0.9]}]})
        self.assertIn("person on the left, close", self.tools["look"]())
        self.mono.t += 5
        self.assertIn("offline", self.tools["look"]())

    def test_schemas_match_tools(self):
        self.assertEqual({t["function"]["name"] for t in TOOL_SCHEMAS}, set(self.tools))


class SaySensedTest(unittest.TestCase):

    def test_the_tools_english_reports_in_german(self):
        from services.agent.brains import say_sensed
        for english, german in (
                ("Obstacle 9 cm ahead.", "Vor mir ist in 9 Zentimetern etwas."),
                ("Found duck after 7 turn(s). I see: duck on the center, at medium distance (score 0.70).",
                 "Ich habe eine Ente gefunden, vor mir."),
                ("I see: duck on the left, close (score 0.70); duck on the left, close (score 0.50); person on the right, far away (score 0.60).",
                 "Ich sehe eine Ente links und eine Person rechts."),
                ("Did not find cat after a full turn.", "Ich habe eine Katze nicht gefunden."),
                ("The robot refused: battery", None)):
            self.assertEqual(say_sensed(english, "de"), german)
        self.assertIsNone(say_sensed("Obstacle 9 cm ahead.", "en"))


class KeywordBrainTest(unittest.TestCase):

    def setUp(self):
        self.body, self.world, _ = make_world()
        self.brain = KeywordBrain(build_tools(self.world))

    def test_a_search_that_failed_is_not_okay(self):
        self.assertEqual(self.brain._said("Did wave."), "Okay.")
        self.assertEqual(self.brain._said("Did not find duck after a full turn."), "Ich habe eine Ente nicht gefunden.")
        self.assertEqual(self.brain._said("My camera cannot recognize bottle."), "Ich kann eine Flasche nicht erkennen.")
        english = KeywordBrain(build_tools(self.world), "en")
        self.assertEqual(english._said("Did not find duck after a full turn."), "Did not find duck after a full turn.")

    def test_commands(self):
        cases = [("geh zwei Schritte vorwärts", ("forward", 2)), ("dreh dich nach links", ("turn left", 1)),
                 ("3 Schritte zurück", ("backward", 3)), ("setz dich", ("sit", 1)), ("wink mal", ("wave", 1)),
                 ("turn right", ("turn right", 1)), ("dreh dich zweimal nach rechts", ("turn right", 2)),
                 ("nick mal", ("nod", 1)), ("schüttel den Kopf", ("shake head", 1)), ("freu dich", ("excited", 1))]
        for text, expected in cases:
            self.body.sent.clear()
            self.brain.ask(text)
            self.assertEqual(self.body.actions(), [expected], text)

    def test_time_date_and_weather_without_a_model(self):
        import datetime
        now = datetime.datetime(2026, 12, 14, 9, 5)
        brain = KeywordBrain(build_tools(self.world, now=lambda: now))
        self.assertEqual(brain.ask("wie spät ist"), "Es ist 9 Uhr 5.")
        self.assertEqual(brain.ask("wie viel Uhr ist es"), "Es ist 9 Uhr 5.")
        self.assertEqual(brain.ask("welcher Tag ist heute"), "Heute ist Montag, der 14. Dezember 2026.")
        # no place configured: the fixed reply, no network
        self.assertIn("Ort", brain.ask("wie wird das Wetter morgen"))
        english = KeywordBrain(build_tools(self.world, now=lambda: now), language="en")
        self.assertEqual(english.ask("what time is it"), "It's 9:05 a.m.")
        # greetings are no weather question; movement still works
        self.assertEqual(brain.ask("guten Morgen"), "Das habe ich nicht verstanden.")
        self.assertEqual(brain.ask("geh vorwärts"), "Okay.")

    def test_calibrate_starts_the_mission(self):
        from services.agent.brains import MISSION_PATTERNS
        names = [tool for pattern, tool in MISSION_PATTERNS if pattern.search("kalibrier dich bitte")]
        self.assertEqual(names, ["calibrate_step"])

    def test_movement_is_confirmed_briefly(self):
        self.assertEqual(self.brain.ask("geh vorwärts"), "Okay.")

    def test_stop_search_and_unknown(self):
        self.brain.ask("stopp")
        self.assertEqual(self.body.sent[-1][0], "cmd/stop")
        self.world.on_message("sensor/vision/detections", {"objects": [{"label": "cat", "score": 0.9,
                                                                         "box": [0.4, 0.4, 0.6, 0.6]}]})
        self.assertEqual("Ich habe eine Katze gefunden, vor mir.", self.brain.ask("such die Katze"))
        self.assertEqual(self.brain.ask("erzähl einen Witz"), "Das habe ich nicht verstanden.")


class AgentTest(unittest.TestCase):

    def setUp(self):
        self.sent = []
        self.asked = []
        agent_self = self

        class RecordingBrain:
            name = "recording"

            def ask(self, text, context=""):
                agent_self.asked.append(text)
                return "ok"

        self.world = World(lambda *m: self.sent.append(m))
        self.agent = Agent(lambda *m: self.sent.append(m), [RecordingBrain()], {"language": "en"}, world=self.world)

    def process(self):
        while not self.agent._queue.empty():
            text, source = self.agent._queue.get_nowait()
            reply, brain = self.agent.think(text)
            self.agent.reply(reply, text, source, brain)

    def replies(self):
        return [m[1] for m in self.sent if m[0] == "agent/reply"]

    def test_wake_word(self):
        strip = self.agent.strip_wake_word
        self.assertEqual(strip("Crawler, geh vorwärts"), "geh vorwärts")
        self.assertEqual(strip("Hey Crawler such die Katze"), "such die Katze")
        self.assertIsNone(strip("Was gibt es heute zum Essen"))
        self.assertIsNone(strip("Crawler"))
        # how whisper writes "Krabbler"
        self.assertEqual(strip("Krabble, Sucht die Katze."), "Sucht die Katze.")
        self.assertEqual(strip("Rabler, tritt ich viermal nach rechts."), "tritt ich viermal nach rechts.")
        self.assertEqual(strip("Krabblewarte."), "warte.")
        self.assertEqual(strip("Krabbler steh auf"), "steh auf")
        self.assertEqual(strip("Robote, setz dich"), "setz dich")
        self.assertIsNone(strip("Krabbeln ist schwer"))
        self.assertIsNone(strip("Das Kabel liegt da"))
        self.assertIsNone(strip("Robotik macht Spaß"))
        # only greetings and fillers before the name; else it is talk about the robot
        self.assertEqual(strip("Okay Krabbler, tanz"), "tanz")
        self.assertIsNone(strip("Der Krabbler ist echt süß"))
        self.assertIsNone(strip("Mein Roboter kann schon tanzen"))

    def test_speech_needs_wake_word_web_does_not(self):
        self.agent.on_message("sensor/speech/text", {"text": "geh vorwärts"})
        self.agent.on_message("sensor/speech/text", {"text": "Crawler, geh vorwärts"})
        self.agent.on_message("agent/ask", {"text": "wave please", "user": "anna"})
        self.process()
        self.assertEqual(self.asked, ["geh vorwärts", "wave please"])
        self.assertEqual([r["source"] for r in self.replies()], ["speech", "anna"])

    def test_bare_wake_word_opens_a_listening_window(self):
        now = [100.0]
        self.agent._mono = lambda: now[0]
        self.agent.on_message("sensor/speech/text", {"text": "Krabbler!"})
        self.assertTrue(self.agent.listening)
        status = [m[1] for m in self.sent if m[0] == "agent/status"]
        self.assertTrue(status[-1]["listening"])
        now[0] += 2
        self.agent.on_message("sensor/speech/text", {"text": "dreh dich nach links"})
        self.assertFalse(self.agent.listening)
        self.assertFalse([m[1] for m in self.sent if m[0] == "agent/status"][-1]["listening"])
        self.agent.on_message("sensor/speech/text", {"text": "geh vorwärts"})      # window closed again
        self.process()
        self.assertEqual(self.asked, ["dreh dich nach links"])

    def test_listening_window_expires(self):
        now = [100.0]
        self.agent._mono = lambda: now[0]
        self.agent.on_message("sensor/speech/text", {"text": "Krabble."})
        now[0] += 7
        self.agent.tick()
        self.assertFalse([m[1] for m in self.sent if m[0] == "agent/status"][-1]["listening"])
        self.agent.on_message("sensor/speech/text", {"text": "geh vorwärts"})
        self.assertTrue(self.agent._queue.empty())
        self.assertFalse(self.agent.is_bare_wake_word("Krabbeln ist schwer"))

    def test_wake_detector_opens_the_window_and_flags_misspelt_wake_words(self):
        now = [100.0]
        self.agent._mono = lambda: now[0]
        self.agent.on_message("sensor/speech/wake", {"score": 0.9, "mic": "usb"})
        self.assertTrue(self.agent.listening)
        self.assertTrue([m[1] for m in self.sent if m[0] == "agent/status"][-1]["listening"])
        # the same utterance, the recognizer misspelt "Roboter"
        now[0] += 1
        self.agent.on_message("sensor/speech/text", {"text": "Rotor, komm her", "wake": True})
        self.assertFalse(self.agent.listening)
        # a flagged utterance counts even without the event before it
        self.agent.on_message("sensor/speech/text", {"text": "Ruder setz dich", "wake": True})
        # not flagged and no window: room talk
        self.agent.on_message("sensor/speech/text", {"text": "Rotor setz dich"})
        self.process()
        self.assertEqual(self.asked, ["Rotor, komm her", "Ruder setz dich"])

    def test_wake_word_alone_never_becomes_a_command(self):
        now = [100.0]
        self.agent._mono = lambda: now[0]
        self.agent.on_message("sensor/speech/text", {"text": "Roboter!"})
        now[0] += 5
        # said again inside the window: the window starts over
        self.agent.on_message("sensor/speech/text", {"text": "Roboter?"})
        # one misspelt word the detector heard as the wake word
        self.agent.on_message("sensor/speech/text", {"text": "Rotor", "wake": True})
        now[0] += 5
        self.assertTrue(self.agent.listening)
        self.agent.on_message("sensor/speech/text", {"text": "dreh dich"})
        self.process()
        self.assertEqual(self.asked, ["dreh dich"])

    def test_wake_detector_is_ignored_without_wake_words(self):
        agent = Agent(lambda *m: None, [], {"require_wake_word": False})
        agent.on_message("sensor/speech/wake", {"score": 0.9})
        self.assertFalse(agent.listening)

    def test_stop_is_immediate_and_drains_queue(self):
        self.agent.on_message("agent/ask", {"text": "walk forward"})
        self.agent.on_message("sensor/speech/text", {"text": "Crawler stopp!"})
        self.process()
        self.assertEqual(self.asked, [])
        self.assertIn("cmd/stop", [m[0] for m in self.sent])
        self.assertEqual(self.replies()[0]["brain"], "fast path")

    def test_more_stop_words_take_the_fast_path(self):
        for text in ["Warte!", "Nicht bewegen!", "Keine Bewegung mehr.", "Schluss jetzt.", "Hör auf!",
                     "Sofort aufhören", "Beweg dich nicht", "Genug!"]:
            self.assertTrue(STOP_WORDS.search(text), text)
        for text in ["Geh vorwärts", "Was siehst du?", "Such die Katze", "Bewegung macht Spaß", "Warten ist doof"]:
            self.assertFalse(STOP_WORDS.search(text), text)

    def test_retained_and_garbage_ignored(self):
        self.agent.on_message("agent/ask", {"text": "walk"}, retain=True)
        self.agent.on_message("agent/ask", {"text": ""})
        self.agent.on_message("agent/ask", None)
        self.assertTrue(self.agent._queue.empty())

    def test_fallback_to_next_brain(self):
        class Down:
            name = "down"

            def ask(self, text, context=""):
                raise BrainUnavailable("offline")

        self.agent.brains.insert(0, Down())
        self.assertEqual(self.agent.think("hello"), ("ok", "recording"))



# --- missions ---------------------------------------------------------------

def cat_at(lo, hi, score=0.8, label="cat"):
    """Vision that sees `label` while the robot faces between lo and hi degrees."""
    def see(sim):
        return ({"label": label, "score": score, "box": [0.1, 0.3, 0.3, 0.7]},) if lo <= sim.heading % 360 <= hi else ()
    return see


class Sim:
    """Ticks a MissionRunner at 5 Hz against a scripted body and world."""

    DT = 0.2

    def __init__(self, mission=None, language="en", **runner_kw):
        self.t = 0.0
        self.heading = 0
        self.sent, self.stops, self.spoken, self.forgotten = [], [], [], []
        self.pending = {}
        self.answer_after = 0.0           # seconds the body takes per action
        self.respond = lambda action: ("done", None)
        self.vision = lambda sim: ()      # -> detections tuple, or None for a silent camera
        self.fields = {"distance_cm": 100.0, "battery_percent": 80.0}
        runner_kw.setdefault("retry_delay_s", 0.5)
        self.runner = MissionRunner(self.send_goal, self.take_outcome, self.stops.append,
                                    announce=self.spoken.append, forget=self.forgotten.append,
                                    language=language, **runner_kw)
        if mission is not None:
            self.assertless_start(mission)

    def assertless_start(self, mission):
        return self.runner.start(mission, self.snapshot(), self.t)

    def send_goal(self, name, steps, speed):
        cmd_id = "c%d" % len(self.sent)
        self.sent.append((name, steps))
        outcome = self.respond((name, steps))
        if outcome[0] == "done" and name.startswith("turn"):
            self.heading += (25 if name == "turn left" else -25) * steps
        self.pending[cmd_id] = (self.t + self.answer_after, outcome)
        return cmd_id

    def take_outcome(self, cmd_id):
        due, outcome = self.pending.get(cmd_id, (None, None))
        if due is None or self.t < due:
            return None
        del self.pending[cmd_id]
        return outcome

    def snapshot(self, **extra):
        detections = self.vision(self)
        return WorldSnapshot(now=self.t, detections=detections, detections_at=None if detections is None else self.t,
                             **dict(self.fields, **extra))

    def run(self, max_s=600.0, **extra):
        while self.runner.active and self.t < max_s:
            self.t += self.DT
            self.runner.tick(self.snapshot(**extra), self.t)
        return self.runner.last_result


class ScanSurroundingsTest(unittest.TestCase):

    def test_turns_once_around_and_names_what_it_saw(self):
        sim = Sim(ScanSurroundingsMission("en"))
        sim.vision = lambda s: (cat_at(100, 150)(s) + cat_at(0, 0, label="chair")(s)
                                + cat_at(200, 250, score=0.3, label="dog")(s))     # too unsure to count
        name, status, reason = sim.run()
        self.assertEqual((name, status), ("scan_surroundings", MissionStatus.DONE))
        self.assertEqual(reason, "Seen all around: a chair and a cat.")
        self.assertEqual(sim.sent, [("turn left", 2)] * 7)          # 8 looks, 50 degrees apart
        self.assertEqual(sim.spoken, [reason])
        self.assertEqual(sim.stops, [])

    def test_german_summary(self):
        sim = Sim(ScanSurroundingsMission("de"), language="de")
        sim.vision = cat_at(0, 360)
        self.assertEqual(sim.run()[2], "Rundum gesehen: eine Katze.")
        sim = Sim(ScanSurroundingsMission("de"), language="de")
        self.assertEqual(sim.run()[2], "Ich habe rundum nichts erkannt.")

    def test_fails_without_camera_and_does_not_move(self):
        sim = Sim(ScanSurroundingsMission("en"))
        sim.vision = lambda s: None
        name, status, reason = sim.run()
        self.assertEqual((status, reason), (MissionStatus.FAILED, "The camera reports nothing."))
        self.assertEqual(sim.sent, [])
        self.assertLess(sim.t, 5.0)

    def test_frames_from_before_settling_do_not_count(self):
        sim = Sim(ScanSurroundingsMission("en"))
        stale = {"label": "cat", "score": 0.9, "box": [0, 0, 1, 1]}
        sim.snapshot = lambda **e: WorldSnapshot(now=sim.t, detections=(stale,), detections_at=0.0)
        self.assertEqual(sim.run()[1], MissionStatus.FAILED)


class SearchObjectTest(unittest.TestCase):

    def test_found_while_rotating_stops_at_once(self):
        sim = Sim(SearchObjectMission("cat", "en"))
        sim.vision = cat_at(140, 160)
        name, status, reason = sim.run()
        self.assertEqual((status, reason), (MissionStatus.DONE, "Found a cat, on the left."))
        self.assertEqual(sim.sent, [("turn left", 2)] * 3)          # 150 degrees, then no more actions
        self.assertEqual(sim.heading, 150)

    def test_unsure_detections_are_ignored(self):
        sim = Sim(SearchObjectMission("cat", "en", max_repositions=0))
        sim.vision = cat_at(0, 360, score=0.3)
        self.assertEqual(sim.run()[1:], (MissionStatus.FAILED, "Did not find a cat."))

    def test_repositions_forward_when_clear_then_gives_up(self):
        mission = SearchObjectMission("cat", "en")
        sim = Sim(mission, max_steps=100)
        states = []
        sim.respond = lambda action: (states.append(mission.state), ("done", None))[1]
        self.assertEqual(sim.run()[1], MissionStatus.FAILED)
        self.assertEqual(sim.sent.count(("forward", 2)), 3)          # one walk per new spot
        self.assertEqual(sim.sent.count(("turn left", 2)), 4 * 7)    # four full rounds
        self.assertEqual(mission.repositions, 3)
        self.assertIn(SearchObjectMission.REPOSITION, states)

    def test_turns_away_instead_of_walking_into_an_obstacle(self):
        sim = Sim(SearchObjectMission("cat", "en", max_repositions=1))
        sim.fields["distance_cm"] = 20.0
        sim.run()
        self.assertNotIn(("forward", 2), sim.sent)
        self.assertIn(("turn left", 4), sim.sent)

    def test_refused_walk_turns_away(self):
        sim = Sim(SearchObjectMission("cat", "en", max_repositions=1))
        sim.respond = lambda action: ("rejected", "obstacle ahead") if action[0] == "forward" else ("done", None)
        sim.run()
        walk = sim.sent.index(("forward", 2))
        self.assertEqual(sim.sent[walk + 1], ("turn left", 4))


class PatrolTest(unittest.TestCase):

    def test_walks_and_avoids_obstacles_until_done(self):
        sim = Sim(PatrolMission("en", max_legs=6))
        sim.respond = lambda action: (sim.fields.update(distance_cm=20.0 if len(sim.sent) == 2 else 100.0),
                                      ("done", None))[1]
        name, status, reason = sim.run()
        self.assertEqual((status, reason), (MissionStatus.DONE, "Patrol finished."))
        self.assertEqual(sim.sent, [("forward", 2), ("forward", 2), ("turn left", 3),
                                    ("forward", 2), ("forward", 2), ("forward", 2)])

    def test_refusals_alternate_the_turn_direction(self):
        sim = Sim(PatrolMission("en", max_legs=5))
        sim.respond = lambda action: ("rejected", "obstacle ahead") if action[0] == "forward" else ("done", None)
        sim.run()
        self.assertEqual(sim.sent[:4], [("forward", 2), ("turn left", 3), ("forward", 2), ("turn right", 3)])

    def test_time_limit_ends_the_round(self):
        sim = Sim(PatrolMission("en", duration_s=10.0, max_legs=100))
        sim.answer_after = 2.0
        self.assertEqual(sim.run()[1], MissionStatus.DONE)
        self.assertLess(sim.t, 13.0)

    def test_never_walks_blind(self):
        sim = Sim(PatrolMission("en"))
        sim.fields["distance_cm"] = None
        self.assertEqual(sim.run()[1:], (MissionStatus.FAILED, "No distance reading, not walking blind."))
        self.assertEqual(sim.sent, [])



class CalibrateStepTest(unittest.TestCase):

    def wall(self, sim, step_cm, back_cm=None):
        """The body really walks step_cm (back_cm backwards); the echo follows."""
        def respond(action):
            name, steps = action
            cm = step_cm if name == "forward" else -(back_cm if back_cm is not None else step_cm)
            sim.fields["distance_cm"] = round(sim.fields["distance_cm"] - cm * steps, 1)
            return ("done", None)
        sim.respond = respond

    def test_measures_forward_and_back(self):
        sim = Sim(CalibrateStepMission("de"), language="de")
        self.wall(sim, 4.8)
        name, status, reason = sim.run()
        self.assertEqual(sim.sent, [("forward", 6), ("backward", 6)])
        self.assertEqual((status, reason), (MissionStatus.DONE, "Ich mache etwa 4,8 Zentimeter pro Schritt."))

    def test_needs_a_wall_in_range(self):
        sim = Sim(CalibrateStepMission("en"))
        sim.fields["distance_cm"] = 200.0
        self.assertEqual(sim.run()[1:], (MissionStatus.FAILED, "Needs a wall 50 to 150 cm ahead to measure."))
        self.assertEqual(sim.sent, [])

    def test_slipping_backwards_is_unsteady(self):
        sim = Sim(CalibrateStepMission("en"))
        self.wall(sim, 4.8, back_cm=2.5)
        self.assertEqual(sim.run()[1:], (MissionStatus.FAILED, "The measurement was too unsteady, nothing changed."))


class Target:
    """Something at a fixed angle (degrees, left positive) and distance from the robot."""

    def __init__(self, angle, cm, label="person", hfov=53.5):
        self.angle, self.cm, self.label, self.half = angle, cm, label, hfov / 2

    def see(self, sim):
        rel = (self.angle - sim.heading + 180) % 360 - 180
        if self.cm is None or abs(rel) > self.half:
            return ()
        return ({"label": self.label, "score": 0.9, "bearing_deg": rel, "floor_cm": self.cm,
                 "box": [0.4, 0.3, 0.6, 0.5]},)

    def step(self, action):
        if action[0] == "forward" and self.cm is not None:
            self.cm = max(10, self.cm - 12 * action[1])
        return ("done", None)


def follow_sim(target, mission, **runner_kw):
    sim = Sim(mission, **runner_kw)
    sim.vision, sim.respond = target.see, target.step
    return sim


class FollowTest(unittest.TestCase):

    def test_come_here_turns_toward_the_person_and_walks_up(self):
        target = Target(angle=60, cm=200)
        sim = follow_sim(target, FollowMission("person", "en", stay=False))
        name, status, reason = sim.run()
        self.assertEqual((name, status, reason), ("come_here", MissionStatus.DONE, "Arrived."))
        self.assertEqual(sim.sent[0], ("turn left", 2))              # 60 degrees off: two steps
        walks = [a for a in sim.sent if a[0] == "forward"]
        self.assertEqual(walks[0], ("forward", 2))                    # far away: longer steps
        self.assertEqual(walks[-1], ("forward", 1))
        self.assertLessEqual(target.cm, 45)

    def test_follow_waits_near_the_target_and_goes_on_when_it_moves(self):
        target = Target(angle=0, cm=60)
        sim = follow_sim(target, FollowMission("person", "en", duration_s=30.0))
        sim.run(max_s=5.0)
        self.assertEqual(sim.sent, [("forward", 1), ("forward", 1)])  # 60 -> 48 -> 36 cm, then waits
        sim.run(max_s=10.0)
        self.assertEqual(len(sim.sent), 2)                            # still waiting
        target.cm = 120                                               # the person walks away
        sim.run(max_s=15.0)
        self.assertGreater(len(sim.sent), 2)
        self.assertEqual(sim.run()[1:], (MissionStatus.DONE, "Stopped following."))

    def test_lost_target_is_searched_on_its_side_then_given_up(self):
        target = Target(angle=-20, cm=100)
        sim = follow_sim(target, FollowMission("person", "en"))
        sim.run(max_s=1.0)
        target.cm = None                                              # gone
        self.assertEqual(sim.run()[1:], (MissionStatus.FAILED, "Lost sight of the person."))
        turns = [a for a in sim.sent if a[0].startswith("turn")]
        self.assertEqual(turns[-8:], [("turn right", 2)] * 8)         # toward where it was, once around

    def test_refused_step_with_the_target_ahead_counts_as_arrived(self):
        target = Target(angle=0, cm=100)
        sim = follow_sim(target, FollowMission("person", "en", stay=False))
        sim.respond = lambda action: ("rejected", "obstacle ahead") if action[0] == "forward" else ("done", None)
        self.assertEqual(sim.run()[1:], (MissionStatus.DONE, "Arrived."))
        self.assertEqual(sim.sent, [("forward", 1)])

    def test_keeps_to_the_same_target(self):
        mission = FollowMission("person", "en")
        mission.last_bearing = -15.0
        people = [{"label": "person", "score": 0.95, "bearing_deg": 20.0},
                  {"label": "person", "score": 0.6, "bearing_deg": -12.0}]
        self.assertEqual(mission.pick(people)["bearing_deg"], -12.0)

    def test_own_step_limit_and_hard_cap(self):
        target = Target(angle=0, cm=5000)                             # never reached
        sim = follow_sim(target, FollowMission("person", "en", duration_s=60.0))
        self.assertEqual(sim.run()[1], MissionStatus.DONE)            # ends by its duration...
        self.assertGreater(len(sim.sent), 40)                         # ...above the runner's default of 40
        sim = follow_sim(Target(angle=0, cm=5000), FollowMission("person", "en"), hard_max_steps=10)
        self.assertEqual(sim.run()[1:], (MissionStatus.FAILED, "Too many steps, mission aborted."))
        self.assertEqual(len(sim.sent), 10)


class MissionRunnerTest(unittest.TestCase):

    def test_start_is_refused_on_low_battery_or_offline(self):
        sim = Sim()
        self.assertEqual(sim.runner.start(PatrolMission(), sim.snapshot(battery_percent=10.0), 0), "refused_battery")
        self.assertEqual(sim.runner.start(PatrolMission(), sim.snapshot(battery_level="critical"), 0),
                         "refused_battery")
        self.assertEqual(sim.runner.start(PatrolMission(), sim.snapshot(body_online=False), 0), "refused_offline")
        self.assertFalse(sim.runner.active)

    def test_new_mission_cancels_the_running_one(self):
        sim = Sim(PatrolMission("en"))
        sim.answer_after = 100.0
        sim.run(max_s=1.0)
        self.assertEqual(sim.sent, [("forward", 2)])
        sim.runner.start(ScanSurroundingsMission("en"), sim.snapshot(), sim.t)
        self.assertEqual(sim.forgotten, ["c0"])
        self.assertEqual(len(sim.stops), 1)                           # the running step is stopped
        self.assertEqual(sim.runner.name, "scan_surroundings")
        self.assertEqual(sim.spoken, [])                              # the caller answers, not the runner

    def test_cancel_stops_the_running_step_silently(self):
        sim = Sim(PatrolMission("en"))
        sim.answer_after = 100.0
        sim.run(max_s=1.0)
        self.assertTrue(sim.runner.cancel("stop"))
        self.assertEqual(sim.runner.last_result, ("patrol", MissionStatus.CANCELLED, "stop"))
        self.assertEqual((len(sim.stops), sim.spoken), (1, []))
        self.assertFalse(sim.runner.cancel("again"))

    def test_events_for_the_log(self):
        sim = Sim()
        events = []
        sim.runner.on_event = events.append
        sim.runner.start(SearchObjectMission("cat", "en", max_repositions=0), sim.snapshot(), 0.0)
        sim.run()
        sim.t += 1.0
        sim.runner.start(PatrolMission("en"), sim.snapshot(), sim.t)
        sim.answer_after = 100.0
        sim.run(max_s=sim.t + 3.0)
        sim.runner.cancel("stop")
        self.assertEqual(events[0], {"event": "started", "mission": "search_object", "label": "cat"})
        ended = events[1]
        self.assertEqual((ended["event"], ended["status"], ended["reason"], ended["steps"]),
                         ("ended", "failed", "Did not find a cat.", 7))
        self.assertGreater(ended["seconds"], 5)
        self.assertEqual(events[2], {"event": "started", "mission": "patrol", "label": None})
        self.assertEqual((events[3]["status"], events[3]["reason"], events[3]["steps"]), ("cancelled", "stop", 1))
        self.assertAlmostEqual(events[3]["seconds"], 3.0, delta=0.3)       # time of the last tick

    def test_low_battery_stops_and_fails(self):
        sim = Sim(PatrolMission("en"))
        sim.answer_after = 1.0
        sim.respond = lambda action: (sim.fields.update(battery_percent=15.0), ("done", None))[1]
        self.assertEqual(sim.run()[1:], (MissionStatus.FAILED, "Battery low, mission aborted."))
        self.assertEqual(len(sim.stops), 1)
        self.assertEqual(sim.spoken, ["Battery low, mission aborted."])

    def test_mission_time_limit(self):
        sim = Sim(PatrolMission("en", duration_s=1000, max_legs=1000), max_duration_s=8.0, max_steps=1000)
        sim.answer_after = 1.0
        self.assertEqual(sim.run()[1:], (MissionStatus.FAILED, "Mission took too long, aborted."))
        self.assertTrue(8.0 <= sim.t <= 8.4, sim.t)
        self.assertEqual(len(sim.stops), 1)

    def test_step_limit(self):
        sim = Sim(PatrolMission("en", max_legs=100), max_steps=3)
        self.assertEqual(sim.run()[1:], (MissionStatus.FAILED, "Too many steps, mission aborted."))
        self.assertEqual(len(sim.sent), 3)

    def test_busy_gate_waits_for_the_running_step(self):
        sim = Sim(PatrolMission("en"))
        sim.answer_after = 5.0
        sim.run(max_s=4.8)
        self.assertEqual(len(sim.sent), 1)                            # nothing new while it runs
        sim.run(max_s=5.4)
        self.assertEqual(len(sim.sent), 2)
        sim = Sim(PatrolMission("en"))
        sim.run(max_s=0.3, body_busy=True)                            # someone else's command
        self.assertEqual(sim.sent, [])

    def test_body_that_never_answers_fails_the_mission(self):
        sim = Sim(PatrolMission("en"), command_timeout_s=3.0)
        sim.answer_after = 1e9
        self.assertEqual(sim.run()[1:], (MissionStatus.FAILED, "The body did not respond, mission aborted."))
        self.assertEqual((len(sim.sent), len(sim.stops)), (1, 1))

    def test_repeated_refusals_abort_after_the_retry_limit(self):
        sim = Sim(ScanSurroundingsMission("en"), max_retries=2)
        sim.respond = lambda action: ("rejected", "obstacle ahead")
        self.assertEqual(sim.run()[1:], (MissionStatus.FAILED, "Blocked repeatedly, mission aborted."))
        self.assertEqual(sim.sent, [("turn left", 2)] * 3)            # first try and two retries
        self.assertEqual(sim.stops, [])

    def test_obstacle_stops_count_as_refusals_and_success_resets(self):
        sim = Sim(PatrolMission("en", max_legs=8), max_retries=1)
        answers = iter([("stopped", "obstacle"), ("done", None)] * 10)
        sim.respond = lambda action: next(answers)
        self.assertEqual(sim.run()[1], MissionStatus.DONE)

    def test_gamepad_cancels_at_once_without_a_stop(self):
        sim = Sim(PatrolMission("en"))
        sim.run(max_s=1.0)
        sim.t += 0.2
        self.assertEqual(sim.runner.tick(sim.snapshot(manual_active=True), sim.t), MissionStatus.CANCELLED)
        self.assertEqual((sim.stops, sim.spoken), ([], []))

    def test_a_stop_between_two_steps_cancels(self):
        sim = Sim(PatrolMission("en"))
        sim.run(max_s=1.0)
        sent = len(sim.sent)
        sim.t += 0.2
        self.assertEqual(sim.runner.tick(sim.snapshot(halted_at=-5.0), sim.t), MissionStatus.RUNNING)   # before it began
        sim.t += 0.2
        self.assertEqual(sim.runner.tick(sim.snapshot(halted_at=sim.t), sim.t), MissionStatus.CANCELLED)
        self.assertLessEqual(len(sim.sent), sent + 1)
        self.assertFalse(sim.runner.active)

    def test_manual_refusal_and_foreign_stop_cancel(self):
        for outcome in (("rejected", "manual control active"), ("stopped", "web")):
            sim = Sim(PatrolMission("en"))
            sim.respond = lambda action, outcome=outcome: outcome
            self.assertEqual(sim.run()[1], MissionStatus.CANCELLED, outcome)
            self.assertEqual(len(sim.sent), 1)                        # not retried


class MissionAgentTest(unittest.TestCase):
    """Agent, World, tools and keyword fast path together, with FakeBody."""

    def setUp(self):
        self.body, self.world, self.mono = make_world()
        self.world.on_message("sensor/ultrasonic/distance", {"cm": 120})
        self.runner = MissionRunner(self.world.send_goal, self.world.take_outcome, self.world.stop,
                                    forget=self.world.forget, language="de")
        tools = build_tools(self.world, runner=self.runner, language="de")
        self.asked = []
        test = self

        class CountingBrain:
            name = "functiongemma"

            def ask(self, text, context=""):
                test.asked.append(text)
                return "ok"

        keywords = KeywordBrain(tools, "de")
        self.agent = Agent(self.body.publish, [CountingBrain(), keywords], {"language": "de"}, world=self.world,
                           runner=self.runner, fast_path=keywords.mission, mono=self.mono)

    def say(self, text):
        self.agent.on_message("sensor/speech/text", {"text": "Krabbler, " + text})
        while not self.agent._queue.empty():
            request, source = self.agent._queue.get_nowait()
            reply, brain = self.agent.think(request)
            self.agent.reply(reply, request, source, brain)

    def tick(self, seconds, see=None):
        for _ in range(int(round(seconds / 0.2))):
            self.mono.t += 0.2
            self.world.on_message("sensor/ultrasonic/distance", {"cm": 120})
            self.world.on_message("sensor/vision/detections", {"objects": see() if see else []})
            self.agent.tick_missions()

    def replies(self):
        return [p for s, p in self.body.sent if s == "agent/reply"]

    def test_search_runs_without_the_model_and_reports(self):
        self.say("such die Katze")
        self.assertEqual(self.replies()[-1]["text"], "Ich suche eine Katze.")
        self.assertEqual(self.replies()[-1]["brain"], "missions")
        status = [p for s, p in self.body.sent if s == "agent/status"][-1]
        self.assertEqual((status["mission"], status["busy"]), ("search_object", True))
        turns = []
        self.body.on_turn = lambda: turns.append(1)
        self.tick(20, see=lambda: [{"label": "cat", "score": 0.9, "box": [0.7, 0.2, 0.9, 0.8]}] if len(turns) >= 2
                  else [])
        self.assertFalse(self.runner.active)
        self.assertEqual(self.replies()[-1]["text"], "Ich habe eine Katze gefunden, rechts.")
        self.assertEqual(self.replies()[-1]["source"], "mission")
        self.assertEqual(self.asked, [])                              # the model never ran
        self.assertEqual(self.body.actions(), [("turn left", 2), ("turn left", 2)])
        self.assertIsNone([p for s, p in self.body.sent if s == "agent/status"][-1]["mission"])

    def test_fast_path_only_for_clear_mission_phrases(self):
        for text in ("ich finde dich toll", "such dir was aus", "das ist rundum gut", "wie spät ist es"):
            self.say(text)
            self.assertFalse(self.runner.active, text)
        self.assertEqual(len(self.asked), 4)                         # all went to the model
        self.say("finde den Ball")
        self.assertEqual(self.runner.name, "search_object")
        self.assertEqual(self.runner.mission.label, "sports ball")

    def test_follow_phrases(self):
        cases = [("folge mir", "follow", "person", "Ich folge dir."),
                 ("komm her", "come_here", "person", "Ich komme."),
                 ("folge dem Ball", "follow", "sports ball", "Ich behalte einen Ball im Blick und laufe hinterher."),
                 ("lauf der Katze nach", "follow", "cat", None)]
        for text, name, label, reply in cases:
            self.say(text)
            self.assertEqual((self.runner.name, self.runner.mission.label), (name, label), text)
            if reply:
                self.assertEqual(self.replies()[-1]["text"], reply)
        compound = "dreh dich nach links und dann bitte komm her"           # sequences stay with the model
        for text in ("lauf den Flur entlang", "geh den Ball suchen", compound):
            self.say(text)
            self.assertFalse(self.runner.active, text)
        self.assertEqual(self.asked, ["lauf den Flur entlang", "geh den Ball suchen", compound])

    def test_a_detector_for_a_few_things_says_so(self):
        self.world.on_message("sensor/vision/status", {"status": "online", "labels": ["person", "duck"]})
        self.say("such die Flasche")
        self.assertFalse(self.runner.active)
        self.assertEqual(self.replies()[-1]["text"], "Ich kann eine Flasche nicht erkennen.")
        self.say("such die Ente")
        self.assertEqual((self.runner.name, self.runner.mission.label), ("search_object", "duck"))
        self.world.on_message("sensor/vision/status", {"status": "online", "labels": None})      # COCO
        self.say("such die Flasche")
        self.assertEqual(self.runner.mission.label, "bottle")

    def test_room_phrases(self):
        self.say("erkunde die Küche")
        self.assertEqual((self.runner.name, self.runner.mission.label), ("explore_room", "Küche"))
        self.assertEqual(self.replies()[-1]["text"], "Ich erkunde den Raum Küche.")
        self.say("erkunde die ganze Wohnung")
        self.assertEqual(self.runner.name, "explore_home")
        self.assertEqual(self.replies()[-1]["text"], "Ich erkunde die Wohnung. Das dauert eine Weile.")
        self.say("erkunde den Raum")
        self.assertEqual((self.runner.name, self.runner.mission.label), ("explore_room", None))
        self.say("das hier ist die Küche")
        self.assertEqual([p["name"] for s, p in self.body.sent if s == "agent/room"], ["Küche"])
        self.assertEqual(self.replies()[-1]["text"], "Gut, diesen Raum merke ich mir als Küche.")
        self.say("geh in die Küche")
        self.assertEqual(self.replies()[-1]["text"], "Einen Raum Küche kenne ich nicht.")
        self.world.on_message("map/rooms", {"rooms": [{"name": "Küche"}, {"name": "Werkstatt"}],
                                            "current": "Werkstatt", "usable": True})
        self.say("geh in die küche")
        self.assertEqual((self.runner.name, self.runner.mission.label), ("go_to_room", "Küche"))
        self.assertEqual(self.replies()[-1]["text"], "Ich mache mich auf den Weg: Küche.")
        self.say("lauf in die Werkstatt")
        self.assertEqual(self.runner.mission.label, "Werkstatt")
        self.say("welche Räume kennst du")
        self.assertEqual(self.replies()[-1]["text"], "Ich kenne Küche und Werkstatt. Gerade bin ich hier: Werkstatt.")
        self.world.on_message("map/rooms", {"rooms": [], "current": None, "usable": False})
        self.say("das ist das Bad")
        self.assertEqual(self.replies()[-1]["text"],
                         "Ich weiß gerade nicht genau, wo ich bin, deshalb kann ich mir den Raum nicht merken.")
        asked = len(self.asked)
        for text in ("das ist der Hammer", "geh nach links"):
            self.say(text)
        self.assertEqual(self.asked[asked:], ["das ist der Hammer", "geh nach links"])   # for the model, no room
        self.assertEqual([p["name"] for s, p in self.body.sent if s == "agent/room"], ["Küche"])

    def test_any_new_request_cancels_the_mission(self):
        self.say("schau dich um")
        self.assertEqual(self.runner.name, "scan_surroundings")
        self.say("wie spät ist es")
        self.assertFalse(self.runner.active)
        self.assertEqual(self.asked, ["wie spät ist es"])

    def test_stop_word_and_cancel_phrase(self):
        self.say("patrouillieren")
        self.assertEqual(self.replies()[-1]["text"], "Ich drehe eine Runde.")
        self.tick(0.4)
        self.say("stopp")
        self.assertFalse(self.runner.active)
        self.assertIn("cmd/stop", [s for s, p in self.body.sent])
        self.say("brich ab")
        self.assertEqual(self.replies()[-1]["text"], "Es läuft gerade keine Mission.")
        self.say("schau dich um")
        self.say("brich ab")
        self.assertEqual(self.replies()[-1]["text"], "Mission abgebrochen.")

    def test_battery_and_gamepad_reach_the_runner(self):
        self.world.on_message("state/battery", {"present": True, "voltage": 6.9, "percent": 12, "level": "low"})
        self.say("schau dich um")
        self.assertEqual(self.replies()[-1]["text"], "Mein Akku ist zu schwach dafür.")
        self.world.on_message("state/battery", {"present": True, "voltage": 8.0, "percent": 90, "level": "ok"})
        self.say("schau dich um")
        self.assertTrue(self.runner.active)
        self.world.on_message("sensor/gamepad/state", {"x": 0.0, "y": -0.9, "buttons": []})
        self.agent.tick_missions()
        self.assertEqual(self.runner.last_result[1], MissionStatus.CANCELLED)

    def test_learned_walking_runtime_also_refuses(self):
        self.world.on_message("state/battery", {"present": True, "voltage": 7.4, "percent": 33, "level": "ok",
                                                "minutes_left": {"standing": 90, "walking": 3}})
        self.say("schau dich um")
        self.assertEqual(self.replies()[-1]["text"], "Mein Akku ist zu schwach dafür.")
        self.world.on_message("state/battery", {"present": True, "voltage": 7.4, "percent": 33, "level": "ok",
                                                "minutes_left": {"standing": 90, "walking": 25}})
        self.say("schau dich um")
        self.assertTrue(self.runner.active)

    def test_a_guessed_runtime_does_not_refuse_a_half_full_pack(self):
        self.world.on_message("state/battery", {"present": True, "voltage": 7.52, "percent": 47, "level": "ok",
                                                "minutes_left": {"standing": 24, "walking": 4}})       # 2027-01-02
        self.say("schau dich um")
        self.assertTrue(self.runner.active)

    def test_mission_events_are_published(self):
        self.say("schau dich um")
        self.say("brich ab")
        events = [p for s, p in self.body.sent if s == "agent/mission"]
        self.assertEqual([(e["event"], e["mission"]) for e in events],
                         [("started", "scan_surroundings"), ("ended", "scan_surroundings")])
        self.assertEqual(events[1]["status"], "cancelled")
        self.assertIn("ts", events[1])

    def test_mission_tools_and_schemas(self):
        tools = {fn.__name__: fn for fn in build_tools(self.world, runner=self.runner, language="en")}
        self.assertEqual(tools["cancel_mission"](), "No mission is running.")
        self.assertEqual(tools["search_object"]("ball"), "Started mission search_object for sports ball.")
        self.assertEqual(tools["cancel_mission"](), "Mission cancelled.")
        self.assertEqual({s["function"]["name"] for s in schemas_for(tools.values())},
                         {t["function"]["name"] for t in TOOL_SCHEMAS + MISSION_SCHEMAS})
        self.assertEqual(len(build_tools(self.world)), len(TOOL_SCHEMAS))   # no runner: no mission tools

    def test_world_send_goal_and_snapshot(self):
        self.body.outcome = "silent"
        cmd_id = self.world.send_goal("forward", 1)
        self.assertIsNone(self.world.take_outcome(cmd_id))
        self.world.on_message("state/motion", {"status": "idle", "command_id": cmd_id})
        self.assertEqual(self.world.take_outcome(cmd_id), ("done", None))
        self.assertIsNone(self.world.take_outcome(cmd_id))
        self.world.on_message("status", {"status": "offline"})
        self.assertIsNone(self.world.send_goal("forward", 1))
        snap = self.world.snapshot()
        self.assertFalse(snap.body_online)
        self.assertEqual(snap.distance_cm, 120)
        self.assertFalse(snap.manual_active)


class StubChatServer(http.server.BaseHTTPRequestHandler):
    calls = []

    def log_message(self, *args):
        pass

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        StubChatServer.calls.append(body)
        if not any(m["role"] == "tool" for m in body["messages"]):
            message = {"role": "assistant", "content": "", "tool_calls": [
                {"id": "c1", "type": "function", "function": {"name": "walk",
                                                              "arguments": '{"direction": "forward", "steps": 2}'}}]}
        else:
            message = {"role": "assistant", "content": "Bin zwei Schritte gelaufen."}
        data = json.dumps({"choices": [{"message": message}]}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)


class OpenAiBrainTest(unittest.TestCase):

    def test_tool_round_trip(self):
        server = http.server.HTTPServer(("127.0.0.1", 0), StubChatServer)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        try:
            body, world, _ = make_world()
            brain = OpenAiBrain("http://127.0.0.1:%d" % server.server_address[1], "gemma", build_tools(world))
            self.assertEqual(brain.ask("geh zwei Schritte"), "Bin zwei Schritte gelaufen.")
            self.assertEqual(body.actions(), [("forward", 2)])
            tool_msg = [m for m in StubChatServer.calls[-1]["messages"] if m["role"] == "tool"][0]
            self.assertIn("Walked forward 2", tool_msg["content"])
            self.assertEqual(StubChatServer.calls[0]["tools"], TOOL_SCHEMAS)
        finally:
            server.shutdown()
            server.server_close()

    def test_unreachable_is_skipped_for_a_while(self):
        _, world, _ = make_world()
        brain = OpenAiBrain("http://127.0.0.1:9", "x", build_tools(world), timeout=1)
        with self.assertRaises(BrainUnavailable):
            brain.ask("hi")
        with self.assertRaises(BrainUnavailable) as cm:
            brain.ask("hi")
        self.assertIn("skipped", str(cm.exception))

    def test_bad_tool_arguments(self):
        _, world, _ = make_world()
        brain = OpenAiBrain("http://127.0.0.1:9", "x", build_tools(world))
        self.assertIn("unknown tool", brain.run_tool({"name": "rm"}))
        self.assertIn("bad arguments", brain.run_tool({"name": "walk", "arguments": "{not json"}))
        self.assertIn("bad arguments", brain.run_tool({"name": "walk", "arguments": '{"speed": 1}'}))



class FakeClaude:
    """Stands in for anthropic.Anthropic: replays canned responses."""

    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = []
        self.beta = NS(messages=NS(create=self.create))

    def create(self, **kwargs):
        self.calls.append(dict(kwargs, messages=list(kwargs["messages"])))
        return self.responses.pop(0)


def text_block(text):
    return NS(type="text", text=text)


@unittest.skipIf(anthropic is None, "anthropic not installed")
class ClaudeBrainTest(unittest.TestCase):

    def test_tool_round_trip(self):
        body, world, _ = make_world()
        client = FakeClaude([
            NS(stop_reason="tool_use", content=[NS(type="thinking", thinking=""),
                                                NS(type="tool_use", id="t1", name="walk",
                                                   input={"direction": "forward", "steps": 2})]),
            NS(stop_reason="end_turn", content=[text_block("Bin zwei Schritte gelaufen.")]),
        ])
        brain = ClaudeBrain(build_tools(world), client=client)
        self.assertEqual(brain.ask("geh zwei Schritte", "Robot state: standing."), "Bin zwei Schritte gelaufen.")
        self.assertEqual(body.actions(), [("forward", 2)])
        first, second = client.calls
        self.assertEqual(first["model"], "claude-opus-5-5")
        self.assertEqual(first["fallbacks"], "default")
        self.assertEqual({t["name"] for t in first["tools"]}, {t["name"] for t in claude_tools(TOOL_SCHEMAS)})
        self.assertIn("Robot state", first["messages"][0]["content"])
        result = second["messages"][2]["content"][0]
        self.assertEqual((result["type"], result["tool_use_id"]), ("tool_result", "t1"))
        self.assertIn("Walked forward 2", result["content"])
        self.assertEqual(len(second["messages"][1]["content"]), 2)     # thinking block kept

    def test_refusal_hands_on_and_bad_arguments(self):
        _, world, _ = make_world()
        brain = ClaudeBrain(build_tools(world), client=FakeClaude([NS(stop_reason="refusal", content=[])]))
        with self.assertRaises(BrainUnavailable):
            brain.ask("hi")
        self.assertEqual(brain.run_tool("rm", {})[1], True)
        self.assertIn("bad arguments", brain.run_tool("walk", {"speed": 1})[0])

    def test_offline_is_skipped_for_a_while(self):
        _, world, _ = make_world()
        client = anthropic.Anthropic(api_key="test", base_url="http://127.0.0.1:9", max_retries=0, timeout=2)
        brain = ClaudeBrain(build_tools(world), client=client)
        with self.assertRaises(BrainUnavailable):
            brain.ask("hi")
        with self.assertRaises(BrainUnavailable) as cm:
            brain.ask("hi")
        self.assertIn("skipped", str(cm.exception))


if __name__ == "__main__":
    unittest.main()


class LanguageSwitchTest(unittest.TestCase):
    """config/language (retained, from the web UI) switches brains, fixed
    replies and the mission runner between requests."""

    def test_switch_between_requests(self):
        sent, built = [], []

        class Named:
            def __init__(self, name):
                self.name = name

        def switch(language):
            built.append(language)
            return [Named("fg-" + language)], None

        runner = MissionRunner(lambda *a: "x", lambda cmd_id: None, lambda *a: None, language="de")
        agent = Agent(lambda *m: sent.append(m), [Named("fg-de")], {"language": "de", "languages": ["de", "en"]},
                      world=World(lambda *m: None), runner=runner, switch=switch)
        agent.on_message("config/language", {"language": "fr"}, retain=True)
        self.assertFalse(agent.apply_language())                      # not offered: ignored
        agent.on_message("config/language", {"language": "en"}, retain=True)
        self.assertEqual(agent.language, "de")                         # only the worker switches
        self.assertTrue(agent.apply_language())
        self.assertEqual((agent.language, [b.name for b in agent.brains], built), ("en", ["fg-en"], ["en"]))
        self.assertEqual(agent.messages["stopping"], "Stopping.")
        self.assertEqual(runner.language, "en")
        status = [m[1] for m in sent if m[0] == "agent/status"][-1]
        self.assertEqual((status["language"], status["languages"], status["preset"]), ("en", ["de", "en"], "de"))
        agent.on_message("config/language", {"language": "en"}, retain=False)
        self.assertFalse(agent.apply_language())                       # already there

    def test_mission_tools_speak_the_current_language(self):
        body, world, _ = make_world()
        current = {"language": "de"}
        runner = MissionRunner(world.send_goal, world.take_outcome, world.stop, language="de")
        tools = {fn.__name__: fn for fn in build_tools(world, runner=runner, language=lambda: current["language"])}
        world.on_message("sensor/ultrasonic/distance", {"cm": 120})
        tools["patrol"]()
        self.assertEqual(runner.mission.t["patrol_done"], "Meine Runde ist beendet.")
        runner.cancel("test")
        current["language"] = "en"
        tools["patrol"]()
        self.assertEqual(runner.mission.t["patrol_done"], "Patrol finished.")


class BrainSwitchTest(unittest.TestCase):
    """config/brain (retained, from the web UI) picks who talks."""

    def setUp(self):
        self.sent, self.asked = [], []
        asked = self.asked

        class Talker:
            def __init__(self, name, answer="hello"):
                self.name, self.answer = name, answer

            def ask(self, text, context=""):
                asked.append(self.name)
                return self.answer

        class Command(Talker):
            talk = None

            def set_talk(self, talk=None):
                self.talk = talk

            def ask(self, text, context=""):
                asked.append(self.name)
                if self.talk == "next":
                    raise BrainUnavailable("no tool call")
                return "myself"

        self.command = Command("functiongemma")
        self.agent = Agent(lambda *m: self.sent.append(m),
                           [self.command, Talker("chat"), Talker("litert-lm"), Talker("keywords")],
                           world=World(lambda *m: None))

    def choose(self, brain):
        self.agent.on_message("config/brain", {"brain": brain}, retain=True)
        return [m[1] for m in self.sent if m[0] == "agent/status"][-1]

    def test_modes(self):
        self.assertEqual(self.agent.think("hi"), ("myself", "functiongemma"))
        self.assertIsNone(self.command.talk)                       # as configured
        status = self.choose("litert-lm")
        self.assertEqual((status["brain_mode"], status["brains"]), ("litert-lm", ["functiongemma", "litert-lm", "keywords"]))
        self.assertEqual(status["brain_choices"], ["auto", "functiongemma", "chat", "litert-lm"])
        self.asked.clear()
        self.assertEqual(self.agent.think("hi"), ("hello", "litert-lm"))
        self.assertEqual(self.asked, ["functiongemma", "litert-lm"])     # commands still go through FunctionGemma
        self.assertEqual(self.choose("functiongemma")["brains"], ["functiongemma", "keywords"])
        self.agent.think("hi")
        self.assertEqual(self.command.talk, "self")
        self.choose("auto")
        self.agent.think("hi")
        self.assertIsNone(self.command.talk)

    def test_brain_that_is_not_loaded_counts_as_auto(self):
        status = self.choose("claude")
        self.assertEqual((status["brain_mode"], len(status["brains"])), ("auto", 4))
        self.agent.on_message("config/brain", {"brain": 7}, retain=True)
        self.assertEqual(self.agent.brain_mode, "claude")

    def test_stop_needs_no_brain(self):
        self.choose("litert-lm")
        self.agent.handle("Stopp!", "web")
        self.assertEqual(self.asked, [])
        self.assertTrue(any(m[0] == "agent/reply" for m in self.sent))


class LearnedObjectTest(unittest.TestCase):
    """Objects shown to the robot (vision/imprint.py) can be searched by their name, without a model."""

    def test_search_by_name(self):
        body, world, _ = make_world()
        runner = MissionRunner(world.send_goal, world.take_outcome, world.stop, language="de")
        brain = KeywordBrain(build_tools(world, runner=runner), "de")
        self.assertIsNone(brain.mission("such meinen Schraubenzieher"))
        world.on_message("sensor/vision/imprint", {"objects": [{"name": "schraubenzieher"}, {"name": "tasse"},
                                                               {"name": "rote tasse"}]}, retain=True)
        for text, label in (("Such meinen Schraubenzieher", "schraubenzieher"), ("Wo ist die rote Tasse?", "rote tasse"),
                            ("finde die Tasse", "tasse")):
            self.assertIn(label, brain.mission(text))
            self.assertEqual(runner.mission.label, label)
            runner.cancel("test")
        self.assertIsNone(brain.mission("Ich mag die Tasse"))
        self.assertIsNone(brain.mission("such die Untertassen"))
