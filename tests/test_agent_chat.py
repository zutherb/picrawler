import http.server
import json
import threading
import unittest

from services.agent.agent import Agent
from services.agent.brains import BrainUnavailable
from services.agent.chat import ChatBrain, sentences, speakable
from services.agent.world import World
from services.voice.__main__ import Speeches


class FakeStream:
    """What ChatBrain reads from a Stream: the text so far, finished, error."""

    def __init__(self, text, finished=True, error=None):
        self.text, self.finished, self.error = text, finished, error
        self.changed = threading.Condition()
        self.aborted = False

    def abort(self):
        self.aborted = True


class Opener:
    def __init__(self, *streams):
        self.streams, self.opened = list(streams), []

    def __call__(self, text):
        self.opened.append(text)
        return self.streams.pop(0)


def chat(opener, is_command=lambda text: text.startswith("geh"), **kw):
    return ChatBrain("http://127.0.0.1:8000", "qwen3:1.7b", "de", is_command=is_command, opener=opener, **kw)


class SpeakableTest(unittest.TestCase):

    def test_drops_emoji_markdown_and_thinking(self):
        self.assertEqual(speakable("<think>\n</think>Ich heiße **PiCrawler**! 😊🤖\n\nUnd du?"),
                         "Ich heiße PiCrawler! Und du?")
        self.assertEqual(speakable("<think>still thinking"), "")

    def test_sentences_and_the_rest(self):
        self.assertEqual(sentences("Ja. Nein! Viel"), (["Ja.", "Nein!"], "Viel"))
        self.assertEqual(sentences("Es ist 3.5 Meter"), ([], "Es ist 3.5 Meter"))


class ChatBrainTest(unittest.TestCase):

    def test_sentences_go_out_one_by_one_and_the_answer_is_cut(self):
        opener = Opener(FakeStream("Ich bin PiCrawler. Ich habe vier Beine. Und ich rede zu viel.", finished=False))
        said = []
        reply = chat(opener).ask("Wer bist du?", on_sentence=said.append)
        self.assertEqual(said, ["Ich bin PiCrawler.", "Ich habe vier Beine."])
        self.assertEqual(reply, "Ich bin PiCrawler. Ich habe vier Beine.")

    def test_last_words_without_a_full_stop_are_kept(self):
        opener = Opener(FakeStream("Paris ist es"))
        self.assertEqual(chat(opener).ask("Hauptstadt von Frankreich?"), "Paris ist es")

    def test_a_command_is_not_answered(self):
        opener = Opener()
        with self.assertRaises(BrainUnavailable):
            chat(opener).ask("geh drei Schritte")
        self.assertEqual(opener.opened, [])

    def test_prefetch_only_for_small_talk_and_reused(self):
        stream = FakeStream("Hallo!")
        opener = Opener(stream)
        brain = chat(opener)
        brain.prefetch("geh vor")
        self.assertEqual(opener.opened, [])
        brain.prefetch("Wie geht es dir?")
        self.assertEqual(opener.opened, ["Wie geht es dir?"])
        self.assertEqual(brain.ask("Wie geht es dir?"), "Hallo!")
        self.assertEqual(opener.opened, ["Wie geht es dir?"])        # not started twice

    def test_cancel_aborts_a_prefetched_answer(self):
        stream = FakeStream("", finished=False)
        brain = chat(Opener(stream))
        brain.prefetch("Magst du Katzen?")
        brain.cancel()
        self.assertTrue(stream.aborted)

    def test_without_a_classifier_nothing_starts_early(self):
        opener = Opener(FakeStream("Ja."))
        brain = chat(opener, is_command=None)
        brain.prefetch("Magst du Katzen?")
        self.assertEqual(opener.opened, [])
        self.assertEqual(brain.ask("Magst du Katzen?"), "Ja.")

    def test_a_failing_server_is_skipped_for_a_while(self):
        now = [100.0]
        opener = Opener(FakeStream("", error=OSError("HTTP 500")))
        brain = chat(opener, mono=lambda: now[0])
        with self.assertRaises(BrainUnavailable):
            brain.ask("Wie alt bist du?")
        with self.assertRaises(BrainUnavailable):
            brain.ask("Wie alt bist du?")
        self.assertEqual(len(opener.opened), 1)
        self.assertFalse(brain.wants("Wie alt bist du?"))


class Ollama(http.server.BaseHTTPRequestHandler):
    """hailo-ollama's /api/chat, streamed: one JSON object per line."""
    bodies = []

    def do_POST(self):
        Ollama.bodies.append(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
        self.send_response(200)
        self.send_header("Content-Type", "application/x-ndjson")
        self.end_headers()
        for piece in ["Ich ", "heiße ", "PiCrawler", "! 😊", " Und", " du?"]:
            self.wfile.write(json.dumps({"message": {"content": piece}, "done": False}).encode() + b"\n")
        self.wfile.write(json.dumps({"message": {"content": ""}, "done": True}).encode() + b"\n")

    def log_message(self, *args):
        pass


class StreamTest(unittest.TestCase):

    def test_streams_from_an_ollama_server(self):
        server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Ollama)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        try:
            brain = ChatBrain("http://127.0.0.1:%d" % server.server_port, "qwen3:1.7b", "de")
            said = []
            self.assertEqual(brain.ask("Wie heißt du?\nSag es mir", on_sentence=said.append),
                             "Ich heiße PiCrawler! Und du?")
            self.assertEqual(said, ["Ich heiße PiCrawler!", "Und du?"])
            user = Ollama.bodies[-1]["messages"][1]["content"]
            self.assertEqual(user, "Wie heißt du?\\nSag es mir /no_think")     # no raw newline for hailo-ollama
        finally:
            server.shutdown()
            server.server_close()


class AgentChainTest(unittest.TestCase):

    def setUp(self):
        self.sent = []
        self.log = []
        log = self.log

        class Commands:
            """FunctionGemma: calls a tool for "geh ...", hands everything else on."""
            name = "functiongemma"

            def ask(self, text, context=""):
                log.append("commands")
                if text.startswith("geh"):
                    return "Ich gehe."
                raise BrainUnavailable("no tool call")

        self.stream = FakeStream("Mir geht es gut. Danke!", finished=False)
        self.opener = Opener(self.stream)
        self.chat = chat(self.opener)
        world = World(lambda *m: None)
        self.agent = Agent(lambda *m: self.sent.append(m), [Commands(), self.chat], {"language": "de"}, world=world)

    def run_one(self, text):
        source, spoken = "web", []

        def early(sentence):
            spoken.append(sentence)
            self.agent.reply(sentence, text, source, "chat", partial=True)
        reply, used = self.agent.think(text, early)
        self.agent.reply(reply, text, source, used, spoken=" ".join(spoken))
        return [m[1] for m in self.sent if m[0] == "agent/reply"]

    def test_small_talk_starts_early_and_is_spoken_in_parts(self):
        replies = self.run_one("Wie geht es dir?")
        self.assertEqual(self.opener.opened, ["Wie geht es dir?"])
        self.assertEqual([(r["text"], r.get("partial", False)) for r in replies],
                         [("Mir geht es gut.", True), ("Danke!", True), ("Mir geht es gut. Danke!", False)])
        self.assertEqual(replies[-1]["spoken"], "Mir geht es gut. Danke!")
        self.assertEqual(replies[-1]["brain"], "chat")

    def test_a_command_never_starts_the_chat_model(self):
        replies = self.run_one("geh vor")
        self.assertEqual(self.opener.opened, [])
        self.assertEqual([r["text"] for r in replies], ["Ich gehe."])
        self.assertNotIn("spoken", replies[0])


class VoicePartsTest(unittest.TestCase):

    def drain(self, speeches):
        out = []
        while True:
            try:
                out.append(speeches.get(timeout=0.01))
            except Exception:
                return out

    def test_only_the_unsaid_rest_is_spoken(self):
        speeches = Speeches(maxsize=5)
        speeches.on_message("agent/reply", {"text": "Mir geht es gut.", "partial": True}, False)
        speeches.on_message("agent/reply", {"text": "Mir geht es gut. Danke!", "spoken": "Mir geht es gut."}, False)
        speeches.on_message("agent/reply", {"text": "Ja.", "partial": True}, False)
        speeches.on_message("agent/reply", {"text": "Ja.", "spoken": "Ja."}, False)
        self.assertEqual(self.drain(speeches), ["Mir geht es gut.", "Danke!", "Ja."])


if __name__ == "__main__":
    unittest.main()
