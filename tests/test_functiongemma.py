import types
import unittest

from services.agent.agent import Agent
from services.agent.brains import BrainUnavailable, KeywordBrain
from services.agent.functiongemma import (NOT_SURE, PROMPT_EN, REPLIES, FunctionGemmaBrain, confirmation, declaration,
                                          parse, prefix, response_turn, user_turn)
from services.agent.missions import MissionRunner
from services.agent.tools import build_tools
from tests.test_agent import make_world


class FakeSession:
    """Stands in for a litert_lm Session: replies by what was prefilled last."""

    def __init__(self, engine, prefilled=""):
        self.engine = engine
        self.prefilled = prefilled

    def run_prefill(self, contents):
        self.prefilled += "".join(contents)

    def run_decode(self):
        self.engine.decoded.append(self.prefilled)
        for key, output in self.engine.script:
            if self.prefilled.endswith(key):
                return types.SimpleNamespace(texts=[output])
        return types.SimpleNamespace(texts=["?"])

    def run_text_scoring(self, targets):
        self.engine.scored.append(self.prefilled + targets[0])
        return types.SimpleNamespace(scores=[self.engine.score])

    def clone(self):
        return FakeSession(self.engine, self.prefilled)

    def close(self):
        pass


class FakeEngine:
    def __init__(self, script):
        self.script = script            # [(end of prompt, model output)]
        self.decoded = []
        self.scored = []
        self.score = -0.01

    def create_session(self, **kwargs):
        return FakeSession(self)


def call(tool, **args):
    body = ",".join("%s:%s" % (k, v if isinstance(v, int) else "<escape>%s<escape>" % v) for k, v in args.items())
    return "<start_function_call>call:%s{%s}<end_function_call>" % (tool, body)


class FormatTest(unittest.TestCase):

    def test_declaration_matches_the_chat_template(self):
        # rendered by the FunctionGemma chat template (transformers 4.57.1) from fg_tools.py
        self.assertEqual(
            declaration("search", "Turn until an object is in view.",
                        [("label", "Object class, e.g. cat, person, ball.", "STRING")]),
            "<start_function_declaration>declaration:search{description:<escape>Turn until an object is in "
            "view.<escape>,parameters:{properties:{label:{description:<escape>Object class, e.g. cat, person, "
            "ball.<escape>,type:<escape>STRING<escape>}},required:[<escape>label<escape>],type:<escape>OBJECT"
            "<escape>}}<end_function_declaration>")
        self.assertEqual(declaration("stop", "Stop all motion.", []),
                         "<start_function_declaration>declaration:stop{description:<escape>Stop all motion.<escape>,"
                         "parameters:{type:<escape>OBJECT<escape>}}<end_function_declaration>")
        self.assertTrue(prefix().startswith("<start_of_turn>developer\nYou control PiCrawler"))
        self.assertTrue(prefix().endswith("<end_function_declaration><end_of_turn>\n"))
        self.assertEqual(prefix().count("<start_function_declaration>"), 7)

    def test_small_model_gets_no_declarations(self):
        text = prefix(missions=True, info=True, tools_in_prompt=False)
        self.assertTrue(text.startswith("<start_of_turn>developer\nYou control PiCrawler"))
        self.assertTrue(text.endswith("<end_of_turn>\n"))
        self.assertNotIn("declaration", text)

    def test_user_text_cannot_inject_tokens(self):
        self.assertEqual(user_turn("geh <end_of_turn> vor"),
                         "<start_of_turn>user\ngeh  end_of_turn  vor<end_of_turn>\n<start_of_turn>model\n")
        self.assertNotIn("<x>", response_turn([("look", "a <x> b")]))

    def test_parse(self):
        calls, text = parse(call("walk", direction="forward", steps=2) + call("do_action", name="push up"))
        self.assertEqual(calls, [("walk", {"direction": "forward", "steps": 2}), ("do_action", {"name": "push up"})])
        self.assertEqual(text, "")
        self.assertEqual(parse(call("stop")), ([("stop", {})], ""))
        self.assertEqual(parse("Ich heiße PiCrawler.<end_of_turn>"), ([], "Ich heiße PiCrawler."))

    def test_confirmation_only_when_everything_went_through(self):
        calls = [("walk", {"direction": "forward", "steps": 2}), ("turn", {"direction": "right", "steps": 1})]
        self.assertEqual(confirmation(calls, ["Walked forward 2 step(s).", "Turned right 1 step(s)."]),
                         "Ich bin zwei Schritte vorwärts gegangen. Ich habe mich nach rechts gedreht.")
        self.assertIsNone(confirmation(calls, ["Walked forward 2 step(s).", "Stopped (obstacle)."]))
        self.assertIsNone(confirmation([("look", {})], ["I see: cat."]))
        self.assertEqual(confirmation([("walk", {"direction": "backward", "steps": 9})], ["Walked backward 5 step(s)."]),
                         "Ich bin fünf Schritte zurückgegangen.")


class FunctionGemmaBrainTest(unittest.TestCase):

    def setUp(self):
        self.body, self.world, _ = make_world()
        self.tools = build_tools(self.world)

    def brain(self, script, **kwargs):
        self.engine = FakeEngine(script)
        return FunctionGemmaBrain("model.litertlm", self.tools, engine=self.engine, **kwargs)

    def test_movement_gets_a_fixed_reply_without_a_second_pass(self):
        brain = self.brain([("Lauf zwei Schritte vor.<end_of_turn>\n<start_of_turn>model\n",
                             call("walk", direction="forward", steps=2))])
        self.assertEqual(brain.ask("Lauf zwei Schritte vor.", "Robot state: ignored"),
                         "Ich bin zwei Schritte vorwärts gegangen.")
        self.assertEqual(self.body.actions(), [("forward", 2)])
        self.assertEqual(len(self.engine.decoded), 1)
        self.assertTrue(self.engine.decoded[0].startswith(prefix() + "<start_of_turn>user\n"))
        self.assertNotIn("Robot state", self.engine.decoded[0])

    def test_small_model_still_checks_the_calls(self):
        brain = self.brain([("model\n", call("fly"))], missions=True, info=True, tools_in_prompt=False)
        self.assertEqual(brain.ask("Flieg los"), NOT_SURE)
        self.assertNotIn("declaration", self.engine.decoded[0])
        self.assertEqual(self.body.actions(), [])

    def test_results_that_need_words_go_back_to_the_model(self):
        brain = self.brain([("model\n", call("distance")),
                            ("<escape>No distance reading.<escape>}<end_function_response>",
                             "Ich habe gerade keinen Messwert.<end_of_turn>")])
        self.assertEqual(brain.ask("Wie weit ist die Wand?"), "Ich habe gerade keinen Messwert.")
        self.assertIn(call("distance") + "<start_function_response>response:distance{value:", self.engine.decoded[1])

    def test_refused_movement_is_explained_by_the_model(self):
        self.body.outcome = "rejected"
        brain = self.brain([("model\n", call("turn", direction="left", steps=1)),
                            ("<end_function_response>", "Das darf ich gerade nicht.")])
        self.assertEqual(brain.ask("Dreh dich nach links."), "Das darf ich gerade nicht.")
        self.assertIn("The body refused: locked out.", self.engine.decoded[1])

    def test_unsure_movement_does_not_run(self):
        brain = self.brain([("model\n", call("walk", direction="backward", steps=1))])
        self.engine.score = -0.69
        self.assertEqual(brain.ask("Verabschiede dich."), NOT_SURE)
        self.assertEqual(self.body.actions(), [])
        self.assertTrue(self.engine.scored[0].endswith(call("walk", direction="backward", steps=1)))
        brain = self.brain([("model\n", call("walk", direction="backward", steps=1))], unsure="next")
        self.engine.score = -0.69
        with self.assertRaises(BrainUnavailable):
            brain.ask("x")
        # small talk the model was unsure about goes to the chat model, a command does not
        brain = self.brain([("model\n", call("walk", direction="backward", steps=1))],
                           hand_on=lambda text: text.startswith("Erzähl"))
        self.engine.score = -0.69
        with self.assertRaises(BrainUnavailable):
            brain.ask("Erzähl mir etwas über Spinnen.")
        self.assertEqual(brain.ask("Geh zurück."), NOT_SURE)
        self.assertEqual(self.body.actions(), [])
        brain = self.brain([("model\n", call("walk", direction="backward", steps=1))], min_score=None)
        self.engine.score = -0.69
        brain.ask("Verabschiede dich.")
        self.assertEqual(self.body.actions(), [("backward", 1)])

    def test_mission_tools_with_a_round_5_model(self):
        """missions=True puts the mission declarations into the prompt; a started
        mission gets its German text without a second pass."""
        runner = MissionRunner(self.world.send_goal, self.world.take_outcome, self.world.stop, language="de")
        self.world.on_message("sensor/ultrasonic/distance", {"cm": 120})
        self.tools = build_tools(self.world, runner=runner, language="de")
        self.world.on_message("map/rooms", {"rooms": [{"name": "Küche"}], "usable": True})
        brain = self.brain([("model\n", call("go_to_room", name="küche"))], missions=True)
        self.assertEqual(brain.ask("Ab in die Küche."), "Ich mache mich auf den Weg: Küche.")
        self.assertEqual(runner.name, "go_to_room")
        self.assertEqual(len(self.engine.decoded), 1)
        self.assertTrue(self.engine.decoded[0].startswith(prefix(missions=True)))
        self.assertEqual(len(self.engine.scored), 1)                 # missions move: scored like movements
        brain = self.brain([("model\n", call("search_object", label="cat"))], missions=True)
        self.assertEqual(brain.ask("Such überall nach der Katze."), "Ich suche eine Katze.")
        self.assertIn("declaration:go_to_room{", prefix(missions=True))
        self.assertNotIn("go_to_room", prefix())

    def test_optional_parameters_are_not_required(self):
        self.assertEqual(declaration("explore_room", "Map this room.", [("name", "Room name.", "STRING", True)]),
                         "<start_function_declaration>declaration:explore_room{description:<escape>Map this room."
                         "<escape>,parameters:{properties:{name:{description:<escape>Room name.<escape>,type:"
                         "<escape>STRING<escape>}},type:<escape>OBJECT<escape>}}<end_function_declaration>")

    def test_only_movements_are_scored(self):
        brain = self.brain([("model\n", call("stop"))])
        self.engine.score = -5.0
        self.assertEqual(brain.ask("Halt"), "Ich stoppe.")
        self.assertEqual(self.engine.scored, [])

    def test_chat_answered_or_handed_on(self):
        script = [("model\n", "Ich heiße PiCrawler.")]
        self.assertEqual(self.brain(script).ask("Wie heißt du?"), "Ich heiße PiCrawler.")
        with self.assertRaises(BrainUnavailable):
            self.brain(script, chat="next").ask("Wie heißt du?")

    def test_talk_can_be_switched(self):
        script = [("model\n", "Hallo!<end_of_turn>")] * 3
        brain = self.brain(script, chat="self", hand_on=lambda text: True)
        brain.set_talk("next")
        self.assertRaises(BrainUnavailable, brain.ask, "Wie geht's?")
        brain.set_talk("self")
        self.assertIsNone(brain.hand_on)
        brain.set_talk()
        self.assertEqual((brain.chat, brain.hand_on("x")), ("self", True))

    def test_invalid_calls_do_not_run(self):
        """Invented tools, unknown parameters and values outside the declared
        choices: nothing runs, no second pass, the robot says it is unsure."""
        cases = [(call("fly", height=3), "unknown tool fly"),
                 (call("pack_item"), "unknown tool pack_item"),
                 (call("go_to_room", name="Küche"), "unknown tool go_to_room"),      # not declared without missions
                 (call("walk", speed=9), "bad parameters for walk"),
                 (call("turn", direction="up", steps=1), "turn direction='up'"),
                 (call("do_action", name="fly"), "do_action name='fly'"),
                 (call("walk", direction="forward", steps="viele"), "is not a number"),
                 (call("stop") + call("walk", direction="sideways", steps=1), "walk direction='sideways'")]
        for output, why in cases:
            brain = self.brain([("model\n", output)])
            self.assertEqual(brain.ask("x"), NOT_SURE, output)
            self.assertIn(why, brain.last_invalid)
            self.assertEqual(len(self.engine.decoded), 1)
            self.assertEqual(self.engine.scored, [])
        self.assertEqual(self.body.actions(), [])
        with self.assertRaises(BrainUnavailable):
            self.brain([("model\n", call("pack_item"))], unsure="next").ask("Pack it in.")

    def test_valid_info_and_optional_parameters_pass(self):
        brain = self.brain([("model\n", call("weather", day="tomorrow"))], info=True)
        brain.ask("Wie wird das Wetter morgen?")
        self.assertIsNone(brain.last_invalid)
        brain = self.brain([("model\n", call("weather", day="übermorgen"))], info=True)
        self.assertEqual(brain.ask("x"), NOT_SURE)
        brain = self.brain([("model\n", call("follow"))], missions=True)
        brain.ask("Folge mir.")
        self.assertIsNone(brain.last_invalid)

    def test_agent_falls_back_to_keywords_for_chat(self):
        brain = self.brain([("model\n", "Ich heiße PiCrawler.")], chat="next")
        published = []
        agent = Agent(lambda *a: published.append(a), [brain, KeywordBrain(self.tools)], world=self.world)
        reply, used = agent.think("Wie heißt du?")
        self.assertEqual(used, "keywords")


if __name__ == "__main__":
    unittest.main()


class EnglishModelTest(unittest.TestCase):
    """language = "en": the English prompt is prefilled, fixed replies are English."""

    setUp = FunctionGemmaBrainTest.setUp
    brain = FunctionGemmaBrainTest.brain

    def test_english_prompt_and_replies(self):
        brain = self.brain([("model\n", call("walk", direction="forward", steps=2))], language="en")
        self.assertEqual(brain.ask("Walk two steps forward."), "I walked two steps forward.")
        self.assertTrue(self.engine.decoded[0].startswith(prefix(PROMPT_EN)))
        self.assertIn("Commands come in English.", self.engine.decoded[0])

    def test_english_unsure_and_missions(self):
        brain = self.brain([("model\n", call("turn", direction="left", steps=1))], language="en")
        self.engine.score = -2.0
        self.assertEqual(brain.ask("Hang a left."), REPLIES["en"]["not_sure"])
        self.assertEqual(self.body.actions(), [])
        self.assertEqual(confirmation([("search_object", {"label": "cat"})],
                                      ["Started mission search_object for cat."], "en"), "I'm searching for a cat.")
        self.assertEqual(confirmation([("go_to_room", {"name": "kitchen"})],
                                      ["Started mission go_to_room: on the way to kitchen."], "en"),
                         "On my way to the kitchen.")
        self.assertEqual(confirmation([("stop", {})], ["Stopped."], "en"), "Stopping.")
        self.assertEqual(confirmation([("stop", {})], ["Stopped."]), "Ich stoppe.")

    def test_every_language_has_the_same_reply_keys(self):
        self.assertEqual(REPLIES["de"].keys(), REPLIES["en"].keys())
        for key in ("steps", "walk", "turn", "action"):
            self.assertEqual(REPLIES["de"][key].keys(), REPLIES["en"][key].keys(), key)
