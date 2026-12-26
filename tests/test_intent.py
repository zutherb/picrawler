import os
import unittest

from services.agent.intent import DEFAULT_MODEL, expression, features, find_object, find_room, hashed
from services.agent.missions import MissionRunner
from services.agent.tools import build_tools
from tests.test_agent import make_world

try:
    import numpy
except ImportError:  # pragma: no cover
    numpy = None


class IntentRulesTest(unittest.TestCase):
    """The pure parts: features and the values rules take from the text."""

    def test_features_are_stable(self):
        self.assertEqual(features("Geh vor"), features("geh, VOR!"))
        self.assertIn("c:<geh>", features("geh"))
        self.assertIn("b:geh_vor", features("geh vor"))
        # crc32, not hash(): the same buckets in every process (training on the Mac, the Pi)
        self.assertEqual(hashed("geh vor", 16), hashed("geh vor", 16))
        self.assertEqual(sorted(hashed("geh", 16)), [6026, 7091, 17925, 18792, 27315, 30762, 36608, 36932, 37183, 38406, 49727])

    def test_object_room_and_arithmetic(self):
        self.assertEqual(find_object("such mal die katzen"), "cat")
        self.assertEqual(find_object("find the ball"), "sports ball")
        self.assertIsNone(find_object("ich such schon meine brille"))
        self.assertEqual(find_room("dieses zimmer nennen wir büro"), "büro")
        self.assertEqual(find_room("go into the living room"), "living room")
        self.assertEqual(find_room("geh zu oma", known={"oma"}), "oma")
        self.assertIsNone(find_room("erkunde das zimmer"))
        self.assertEqual(expression("was ist sieben mal acht", "de"), "7*8")
        self.assertEqual(expression("wie viel ist die hälfte von achtzig", "de"), "80/2")
        self.assertEqual(expression("what is twelve divided by four", "en"), "12/4")
        self.assertIsNone(expression("wie spät ist es", "de"))


@unittest.skipIf(numpy is None or not os.path.exists(DEFAULT_MODEL), "needs numpy and the shipped model")
class IntentBrainTest(unittest.TestCase):
    """The shipped model with real tools against the FakeBody."""

    @classmethod
    def setUpClass(cls):
        from services.agent.intent import IntentModel
        cls.model = IntentModel(DEFAULT_MODEL)

    def test_the_published_script_scores_the_same(self):
        from spikes.intent.huggingface.intent_model import IntentModel
        published = IntentModel(DEFAULT_MODEL)
        for text in ("geh zwei Schritte vor", "Turn left!", "Oma hat angerufen", ""):
            for (name, p), (other, q) in zip(self.model.predict(text), published.predict(text)):
                self.assertEqual(name, other)
                self.assertAlmostEqual(p, q, places=5)

    def setUp(self):
        from services.agent.intent import IntentBrain
        self.body, self.world, _ = make_world()
        self.world.on_message("sensor/ultrasonic/distance", {"cm": 120})
        self.runner = MissionRunner(self.world.send_goal, self.world.take_outcome, self.world.stop,
                                    forget=self.world.forget, language="de")
        tools = build_tools(self.world, runner=self.runner, language="de")
        self.brain = IntentBrain(tools, self.model, "de")

    def say(self, text):
        self.body.sent.clear()
        reply = self.brain.mission(text) or self.brain.ask(text)
        return reply, self.body.actions()

    def test_reworded_commands(self):
        cases = [("Marschier mal ein Stückchen nach vorn", [("forward", 1)]),
                 ("Zurück mit dir, drei Schritte", [("backward", 3)]),
                 ("Kannst du dich linksherum drehen?", [("turn left", 1)]),
                 ("Hoch mit dir, aufstehen!", [("stand", 1)]),
                 ("setz dich hin und wink", [("sit", 1), ("wave", 1)])]
        for text, expected in cases:
            self.assertEqual(self.say(text)[1], expected, text)

    def test_chatter_and_negation_do_not_move(self):
        for text in ("Ich such schon seit einer Stunde meine Brille.", "Links neben dem Bäcker ist ein Café.",
                     "dreh dich nicht nach links"):
            reply, actions = self.say(text)
            self.assertEqual(actions, [], text)
            self.assertEqual(reply, "Das habe ich nicht verstanden.", text)

    def test_stop_always_wins(self):
        # the keyword stop rule runs before the classifier, also inside chatter
        self.assertEqual(self.say("Stopp, nicht so schnell!")[0], self.brain.confirm)

    def test_search_in_place_vs_room_search(self):
        self.say("such die Katze")
        self.assertFalse(self.runner.active)            # a turn in place, as FunctionGemma does
        self.say("Durchsuch das ganze Zimmer nach dem Hund")
        self.assertEqual(self.runner.name, "search_object")

    def test_falls_back_to_keywords_without_numpy_model(self):
        from services.agent.__main__ import keyword_brain
        from services.agent.brains import KeywordBrain
        tools = build_tools(self.world)
        self.assertEqual(keyword_brain({}, tools, "de").name, "intent")
        self.assertIs(type(keyword_brain({"intent": {"model": ""}}, tools, "de")), KeywordBrain)
        self.assertIs(type(keyword_brain({"intent": {"model": "/nonexistent.npz"}}, tools, "de")), KeywordBrain)
        self.assertIs(type(keyword_brain({}, tools, "de", command=object())), KeywordBrain)


if __name__ == "__main__":
    unittest.main()
