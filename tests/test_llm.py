"""services/llm (the server on the card) and services/agent/see.py (who asks it), without a card."""
import base64
import http.client
import http.server
import json
import threading
import unittest
from unittest import mock

from services.agent.agent import Agent
from services.agent.brains import BrainUnavailable, KeywordBrain
from services.agent.missions import MissionStatus, SearchObjectMission
from services.agent.see import Eyes, SeeBrain
from services.agent.tools import build_tools
from services.llm.__main__ import RETRY_S, Engine, FakeVlm, NotReady, make_handler, split_images
from tests.test_agent import Sim, cat_at

try:
    import numpy
    from PIL import Image
except ImportError:
    numpy = None

JPEG = b"\xff\xd8picture"


class Vlm(FakeVlm):
    """Answers with fixed pieces and notes what it was given."""

    def __init__(self, *pieces, fail_loads=0):
        self.pieces, self.fail_loads, self.loads, self.asked, self.closed = pieces, fail_loads, 0, [], 0

    def load(self):
        self.loads += 1
        if self.loads <= self.fail_loads:
            raise RuntimeError("HAILO_INTERNAL_FAILURE")

    def generate(self, prompt, images, temperature, max_tokens):
        self.asked.append((prompt, images, temperature, max_tokens))
        try:
            yield from self.pieces
        finally:
            self.closed += 1


class Server:
    def __init__(self, engine):
        self.httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), make_handler(engine, "qwen3-vl:2b"))
        self.httpd.daemon_threads = True
        self.port = self.httpd.server_address[1]
        self.url = "http://127.0.0.1:%d" % self.port

    def __enter__(self):
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()
        return self

    def __exit__(self, *exc):
        self.httpd.shutdown()
        self.httpd.server_close()

    def post(self, body):
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=5)
        try:
            conn.request("POST", "/api/chat", json.dumps(body), {"Content-Type": "application/json"})
            response = conn.getresponse()
            return response.status, [json.loads(line) for line in response.read().splitlines()]
        finally:
            conn.close()


def loaded(model):
    engine = Engine(model)
    engine.load()
    return engine


class PromptTest(unittest.TestCase):

    def test_pictures_go_in_front_of_the_text(self):
        prompt, images = split_images([{"role": "system", "content": "Be brief."},
                                       {"role": "user", "content": "What?", "images": [base64.b64encode(JPEG).decode()]}])
        self.assertEqual(images, [JPEG])
        self.assertEqual(prompt[0], {"role": "system", "content": [{"type": "text", "text": "Be brief."}]})
        self.assertEqual(prompt[1]["content"], [{"type": "image"}, {"type": "text", "text": "What?"}])

    def test_refuses_what_it_does_not_understand(self):
        picture = base64.b64encode(JPEG).decode()
        for messages in (None, [], ["x"], [{"role": "tool", "content": "x"}], [{"role": "user"}],
                         [{"role": "user", "content": "x", "images": ["%%"]}],
                         [{"role": "user", "content": "x", "images": [picture, picture]}],
                         [{"role": "system", "content": "x", "images": [picture]}]):
            with self.assertRaises(ValueError, msg=repr(messages)):
                split_images(messages)

    @unittest.skipIf(numpy is None, "numpy or Pillow missing")
    def test_letterbox_keeps_the_proportions(self):
        from services.llm.__main__ import letterbox
        frame = letterbox(Image.new("RGB", (200, 100), (255, 255, 255)), 80, 80)
        self.assertEqual((frame.shape, frame.dtype), ((80, 80, 3), numpy.uint8))
        self.assertTrue(frame.flags.writeable)
        self.assertEqual((frame[0].max(), frame[40].min(), frame[79].max()), (0, 255, 0))


class EngineTest(unittest.TestCase):

    def test_loads_once_and_keeps_the_model(self):
        model = Vlm("Hi")
        engine = loaded(model)
        for _ in range(3):
            self.assertEqual(list(engine.generate([], [])), ["Hi"])
        self.assertEqual(model.loads, 1)

    def test_a_failed_load_is_tried_again_later_not_at_every_request(self):
        now = [0.0]
        model = Vlm("Hi", fail_loads=1)
        engine = Engine(model, clock=lambda: now[0])
        with self.assertRaises(NotReady):          # still loading: answers at once
            list(engine.generate([], []))
        engine.load()
        with self.assertRaises(NotReady):
            list(engine.generate([], []))
        self.assertEqual(model.loads, 1)
        now[0] = RETRY_S + 1
        self.assertEqual(list(engine.generate([], [])), ["Hi"])

    def test_closing_an_answer_frees_the_card(self):
        model = Vlm("one ", "two ")
        engine = loaded(model)
        pieces = engine.generate([], [])
        next(pieces)
        pieces.close()
        self.assertEqual(model.closed, 1)
        self.assertEqual(list(engine.generate([], [])), ["one ", "two "])


class ServerTest(unittest.TestCase):

    def test_streams_like_ollama(self):
        with Server(loaded(Vlm("Hallo ", "du."))) as server:
            status, lines = server.post({"stream": True, "messages": [{"role": "user", "content": "Hi"}]})
            self.assertEqual(status, 200)
            self.assertEqual("".join(p["message"]["content"] for p in lines), "Hallo du.")
            self.assertEqual([p["done"] for p in lines], [False, False, True])
            status, lines = server.post({"stream": False, "messages": [{"role": "user", "content": "Hi"}]})
            self.assertEqual((status, lines[0]["message"]["content"]), (200, "Hallo du."))

    def test_errors_have_a_status(self):
        with Server(Engine(Vlm("x"))) as server:
            self.assertEqual(server.post({"messages": [{"role": "user", "content": "Hi"}]})[0], 503)
            self.assertEqual(server.post({"messages": "Hi"})[0], 400)
            self.assertEqual(server.post(["Hi"])[0], 400)


class EyesTest(unittest.TestCase):

    def ask(self, *pieces, snapshot=lambda: JPEG):
        model = Vlm(*pieces)
        with Server(loaded(model)) as server:
            return model, Eyes(server.url, "qwen3-vl:2b", snapshot, timeout=5).is_there("eine Flasche", "de")

    def test_yes_no_and_neither(self):
        self.assertIs(self.ask("Ja", ".")[1], True)
        self.assertIs(self.ask("No")[1], False)
        self.assertIsNone(self.ask("Vielleicht.")[1])

    def test_the_picture_goes_along(self):
        model, _ = self.ask("Ja")
        prompt, images, temperature, tokens = model.asked[0]
        self.assertEqual((images, temperature, tokens), ([JPEG], 0.0, 4))
        self.assertIn("eine Flasche", prompt[1]["content"][1]["text"])
        self.assertNotIn("no_think", prompt[1]["content"][1]["text"])

    def test_no_picture_or_no_server(self):
        with self.assertRaises(BrainUnavailable):
            self.ask("Ja", snapshot=lambda: None)
        look = Eyes("http://127.0.0.1:9", "x", lambda: JPEG, timeout=1).look_for("eine Flasche", "de")
        look.join(5)
        self.assertEqual((look.done, look.answer), (True, None))


class SeeBrainTest(unittest.TestCase):

    def test_what_is_about_the_picture(self):
        for text in ("Was siehst du?", "Siehst du eine Tasse?", "Welche Farbe hat die Tasse?", "Was ist das?",
                     "Kannst du die Flasche sehen?", "Beschreib mal, was du siehst", "What do you see?",
                     "What color is the ball?", "What is in front of you?"):
            self.assertTrue(SeeBrain.wants(text), text)
        for text in ("Geh vor und dann sag, was du siehst", "Wie geht es dir?", "Schau nach links", "Komm her",
                     "Was ist das Wetter morgen", "Was ist das für ein Tag heute", "Wie sieht das Wetter aus?",
                     "Such die Flasche",
                     "Wer bist du?", "Wie spät ist es?"):
            self.assertFalse(SeeBrain.wants(text), text)

    def test_waits_until_the_legs_are_still(self):
        moving = [True, True, False]
        brain = SeeBrain(None, "de", moving=lambda: moving.pop(0), sleep=lambda s: None)
        brain.eyes = type("E", (), {"ask": staticmethod(lambda text, language, on_sentence: language)})
        self.assertEqual(brain.ask("Was siehst du?"), "de")
        brain = SeeBrain(None, "de", moving=lambda: True, sleep=lambda s: None)
        with self.assertRaises(BrainUnavailable):
            brain.ask("Was siehst du?")

    def test_the_detector_leads_and_the_model_adds(self):
        asked, said, fail = [], [], []

        class More:
            def ask(self, text, language, on_sentence=None):
                asked.append(text)
                if fail:
                    raise BrainUnavailable("not loaded")
                if on_sentence:
                    on_sentence("Eine offene Tür.")
                return "Eine offene Tür."
        seen = ["I see: cat on the left, close (score 0.90)."]
        brain = SeeBrain(More(), "de", describe=lambda: seen[0])
        lead = "Ich sehe eine Katze links."
        self.assertEqual(brain.ask("Was siehst du?", on_sentence=said.append),
                         lead + " Ich glaube, da ist noch mehr: Eine offene Tür.")
        self.assertEqual(said, [lead, "Ich glaube, da ist noch mehr: Eine offene Tür."])
        self.assertIn("eine Katze links", asked[0])
        brain.ask("Welche Farbe hat die Tasse?")                 # one thing: the model answers, knowing the facts
        self.assertTrue(asked[-1].startswith("Welche Farbe hat die Tasse? (Von der Objekterkennung"))
        fail.append(True)
        self.assertEqual(brain.ask("Was siehst du?"), lead)
        fail.clear()
        seen[0] = "Nothing recognized in view."
        self.assertTrue(brain.ask("Was siehst du?").startswith("Sicher erkenne ich gerade nichts. Ich glaube,"))
        seen[0] = "The camera reports nothing (vision service offline or detection off)."
        self.assertEqual(brain.ask("Was siehst du?"), "Eine offene Tür.")

    def test_agent_asks_it_first_and_falls_back(self):
        class See:
            name, wants, fail = "see", staticmethod(SeeBrain.wants), False

            def ask(self, text, on_sentence=None):
                if self.fail:
                    raise BrainUnavailable("not loaded")
                return "Eine Tasse."
        see, sent = See(), []
        agent = Agent(lambda *a: sent.append(a), [], see=see)
        agent.brains = [KeywordBrain(build_tools(agent.world), "de")]
        for mode in ("auto", "functiongemma", "chat"):                      # whoever talks: pictures are for the one that sees
            agent.brain_mode = mode
            with mock.patch.object(agent, "effective_mode", lambda: agent.brain_mode):
                self.assertEqual(agent.think("Was siehst du?"), ("Eine Tasse.", "see"))
        agent.brain_mode = "auto"
        self.assertEqual(agent.think("Geh vor")[1], "keywords")
        self.assertNotIn("see", agent.brain_choices())
        see.fail = True
        self.assertEqual(agent.think("Was siehst du?")[1], "keywords")


class Glance:
    """look_for() of Eyes with scripted answers."""

    def __init__(self, answer, after=0):
        self.answer_of, self.asked = answer if callable(answer) else (lambda n: answer), []

    def look_for(self, thing, language):
        self.asked.append(thing)
        return type("Look", (), {"done": True, "answer": self.answer_of(len(self.asked))})()


class SearchWithEyesTest(unittest.TestCase):

    def search(self, eyes, score=None, **kw):
        sim = Sim(SearchObjectMission("cat", "en", eyes=eyes, max_repositions=0, **kw))
        if score is not None:
            sim.vision = cat_at(0, 360, score=score)
        return sim, sim.run()[1:]

    def test_a_sure_detection_needs_no_second_look(self):
        eyes = Glance(False)
        self.assertEqual(self.search(eyes, 0.9)[1][0], MissionStatus.DONE)
        self.assertEqual(eyes.asked, [])

    def test_an_unsure_one_is_confirmed_or_dropped(self):
        self.assertEqual(self.search(Glance(True), 0.6)[1][0], MissionStatus.DONE)
        self.assertEqual(self.search(Glance(None), 0.6)[1][0], MissionStatus.DONE)     # no answer: believe the detector
        eyes = Glance(False)
        self.assertEqual(self.search(eyes, 0.6)[1], (MissionStatus.FAILED, "Did not find a cat."))
        self.assertEqual(eyes.asked[0], "a cat")

    def test_the_second_look_asks_in_english(self):
        eyes = Glance(True)
        sim = Sim(SearchObjectMission("cat", "de", eyes=eyes))
        sim.vision = cat_at(0, 360, score=0.6)
        self.assertIn("eine Katze gefunden", sim.run()[2])
        self.assertEqual(eyes.asked, ["a cat"])

    def test_things_only_the_model_knows(self):
        sim, (status, reason) = self.search(Glance(lambda n: n == 3), by_eyes=True)
        self.assertEqual((status, reason, len(sim.sent)), (MissionStatus.DONE, "I think it is here in front of me: a cat.", 2))
        self.assertEqual(self.search(Glance(None), by_eyes=True)[1],
                         (MissionStatus.FAILED, "The picture model does not answer, cannot search for that."))

    def test_a_model_that_hangs_does_not_hold_the_mission(self):
        eyes = Glance(None)
        eyes.look_for = lambda thing, language: type("Look", (), {"done": False, "answer": None})()
        sim, (status, _) = self.search(eyes, 0.6)
        self.assertEqual(status, MissionStatus.DONE)
        self.assertLess(sim.t, 20)


class SearchAnythingTest(unittest.TestCase):

    def missions(self, text, eyes):
        started = []
        runner = type("R", (), {"start": lambda self, m, s, n: started.append((m.label, m.by_eyes))})()
        agent = Agent(lambda *a: None, [])
        KeywordBrain(build_tools(agent.world, runner=runner, eyes=eyes), "de").mission(text)
        return started

    def test_only_with_the_model_and_only_for_things(self):
        eyes = Glance(True)
        self.assertEqual(self.missions("such den Schlüssel", eyes), [("schlüssel", True)])
        self.assertEqual(self.missions("suche bitte nach der roten Socke", eyes), [("roten socke", True)])
        self.assertEqual(self.missions("such die Flasche", eyes), [("bottle", False)])
        self.assertEqual(self.missions("such die Flashe", eyes), [("bottle", False)])
        for text in ("ich finde die Musik toll", "such die Küche", "such dir was aus"):
            self.assertEqual(self.missions(text, eyes), [], text)
        self.assertEqual(self.missions("such den Schlüssel", None), [])


if __name__ == "__main__":
    unittest.main()
