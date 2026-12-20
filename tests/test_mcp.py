"""MCP service: protocol, tokens, HTTP checks. The HTTP tests skip without aiohttp."""
import threading
import unittest

from services.mcp.auth import Clients, hash_token, new_token
from services.mcp.protocol import PROTOCOL_VERSIONS, SAY_MAX_CHARS, McpServer, check_arguments, mcp_tools
from services.mcp.say import SAYS_PER_MINUTE, Say

TOKEN_MOVE = new_token()
TOKEN_LOOK = new_token()
CLIENTS = {"laptop": {"scope": "move", "token_sha256": hash_token(TOKEN_MOVE)},
           "tablet": {"scope": "observe", "token_sha256": hash_token(TOKEN_LOOK)}}


def fake_tools(calls, gate=None):
    def walk(direction, steps):
        calls.append(("walk", direction, steps))
        if gate:
            gate.wait(2)
        return "Walked %s %d step(s)." % (direction, steps)

    def turn(direction, steps):
        calls.append(("turn", direction, steps))
        return "The body refused: manual control active."

    def do_action(name):
        calls.append(("do_action", name))
        return "Did %s." % name

    def stop():
        calls.append(("stop",))
        return "Stopped."

    def look():
        return "I see: cat on the left, close (score 0.80)."

    def distance():
        return "Obstacle 42 cm ahead."

    def search(label):
        raise RuntimeError("boom")

    return [walk, turn, do_action, stop, look, distance, search]


def call(server, name, args=None, scope="move", msg_id=1):
    return server.handle({"jsonrpc": "2.0", "id": msg_id, "method": "tools/call",
                          "params": {"name": name, "arguments": args or {}}}, "laptop", scope)


class ProtocolTest(unittest.TestCase):

    def setUp(self):
        self.calls, self.log, self.busy = [], [], []
        self.server = McpServer(fake_tools(self.calls), "3.0.0", log=self.log.append,
                                on_busy=lambda busy, client: self.busy.append(busy))

    def test_initialize_negotiates_the_version(self):
        reply = self.server.handle({"jsonrpc": "2.0", "id": 0, "method": "initialize",
                                    "params": {"protocolVersion": "2025-06-18"}}, "laptop", "move")
        self.assertEqual(reply["result"]["protocolVersion"], "2025-06-18")
        self.assertEqual(reply["result"]["capabilities"], {"tools": {"listChanged": False}})
        reply = self.server.handle({"jsonrpc": "2.0", "id": 0, "method": "initialize",
                                    "params": {"protocolVersion": "1999-01-01"}}, "laptop", "move")
        self.assertEqual(reply["result"]["protocolVersion"], PROTOCOL_VERSIONS[0])

    def test_notifications_and_responses_get_no_reply(self):
        self.assertIsNone(self.server.handle({"jsonrpc": "2.0", "method": "notifications/initialized"}, "x", "move"))
        self.assertIsNone(self.server.handle({"jsonrpc": "2.0", "id": 5, "result": {}}, "x", "move"))

    def test_invalid_messages(self):
        self.assertEqual(self.server.handle([], "x", "move")["error"]["code"], -32600)
        self.assertEqual(self.server.handle({"id": 1, "method": "ping"}, "x", "move")["error"]["code"], -32600)
        reply = self.server.handle({"jsonrpc": "2.0", "id": 1, "method": "resources/list"}, "x", "move")
        self.assertEqual(reply["error"]["code"], -32601)
        reply = self.server.handle({"jsonrpc": "2.0", "id": True, "method": "ping"}, "x", "move")
        self.assertEqual(reply["error"]["code"], -32600)

    def test_tools_list_follows_the_scope(self):
        def names(scope):
            reply = self.server.handle({"jsonrpc": "2.0", "id": 1, "method": "tools/list"}, "x", scope)
            return {t["name"] for t in reply["result"]["tools"]}
        self.assertEqual(names("move"), {"walk", "turn", "do_action", "stop", "look", "distance", "search"})
        self.assertEqual(names("observe"), {"look", "distance", "stop"})
        self.assertEqual(names("nonsense"), set())

    def test_observe_may_stop_but_not_move(self):
        reply = call(self.server, "walk", {"direction": "forward", "steps": 1}, scope="observe")
        self.assertTrue(reply["result"]["isError"])
        self.assertEqual(self.calls, [])
        reply = call(self.server, "stop", scope="observe")
        self.assertFalse(reply["result"]["isError"])
        self.assertEqual(self.calls, [("stop",)])

    def test_arguments_are_validated_before_the_tool_runs(self):
        for args in ({"direction": "up", "steps": 1}, {"direction": "forward", "steps": 9},
                     {"direction": "forward", "steps": "2"}, {"direction": "forward", "steps": True},
                     {"direction": "forward"}, {"direction": "forward", "steps": 1, "speed": 100}):
            with self.subTest(args=args):
                reply = call(self.server, "walk", args)["result"]
                self.assertTrue(reply["isError"])
                self.assertIn("Invalid arguments", reply["content"][0]["text"])
        self.assertEqual(call(self.server, "fly")["error"]["code"], -32602)
        self.assertEqual(self.calls, [])

    def test_successful_and_refused_moves(self):
        reply = call(self.server, "walk", {"direction": "forward", "steps": 2})
        self.assertEqual(reply["result"]["content"][0]["text"], "Walked forward 2 step(s).")
        self.assertFalse(reply["result"]["isError"])
        self.assertEqual(self.busy, [True, False])
        reply = call(self.server, "turn", {"direction": "left", "steps": 1})
        self.assertTrue(reply["result"]["isError"])
        self.assertTrue(any("laptop walk" in line for line in self.log))

    def test_events_for_the_log(self):
        events = []
        self.server.on_event = events.append
        call(self.server, "walk", {"direction": "forward", "steps": 2})
        call(self.server, "walk", {"direction": "forward", "steps": 1}, scope="observe")
        call(self.server, "turn", {"direction": "left", "steps": 1})
        self.assertEqual(events[0], {"kind": "call", "client": "laptop", "tool": "walk",
                                     "args": {"direction": "forward", "steps": 2},
                                     "result": "Walked forward 2 step(s).", "error": False})
        self.assertEqual((events[1]["kind"], events[1]["scope"]), ("denied", "observe"))
        self.assertTrue(events[2]["error"])

    def test_a_crashing_tool_is_an_error_result(self):
        reply = call(self.server, "search", {"label": "cat"})
        self.assertTrue(reply["result"]["isError"])
        self.assertFalse(self.server.moving)

    def test_second_move_is_refused_but_stop_still_runs(self):
        gate = threading.Event()
        server = McpServer(fake_tools(self.calls, gate), "3.0.0", log=self.log.append)
        first = threading.Thread(target=call, args=(server, "walk", {"direction": "forward", "steps": 1}))
        first.start()
        for _ in range(200):
            if server.moving:
                break
            threading.Event().wait(0.01)
        self.assertTrue(server.moving)
        reply = call(server, "do_action", {"name": "wave"})
        self.assertIn("Busy", reply["result"]["content"][0]["text"])
        self.assertFalse(call(server, "stop")["result"]["isError"])
        gate.set()
        first.join(2)
        self.assertEqual([c[0] for c in self.calls], ["walk", "stop"])

    def test_schemas_forbid_extra_properties(self):
        for tool in mcp_tools().values():
            self.assertFalse(tool["inputSchema"]["additionalProperties"])
        self.assertIn("64", check_arguments({"properties": {"label": {"type": "string"}}}, {"label": "x" * 65}))


class SayTest(unittest.TestCase):

    def setUp(self):
        self.sent, self.log, self.events = [], [], []
        self.say = Say(lambda *message: self.sent.append(message))
        self.say.on_message("voice/status", {"status": "online"}, True)
        self.server = McpServer(fake_tools([]) + [self.say.say], "3.0.0", log=self.log.append,
                                on_event=self.events.append)

    def call(self, text, grants=("say",), scope="observe"):
        return self.server.handle({"jsonrpc": "2.0", "id": 1, "method": "tools/call",
                                   "params": {"name": "say", "arguments": {"text": text}}},
                                  "laptop", scope, grants)["result"]

    def test_needs_the_grant_whatever_the_scope(self):
        for scope in ("observe", "move"):
            self.assertTrue(self.call("Hallo", grants=(), scope=scope)["isError"])
        self.assertTrue(self.call("Hallo", scope="nonsense")["isError"])
        self.assertEqual(self.sent, [])
        self.assertFalse(self.call("Hallo")["isError"])

        def listed(grants):
            reply = self.server.handle({"jsonrpc": "2.0", "id": 1, "method": "tools/list"}, "x", "observe", grants)
            return {t["name"] for t in reply["result"]["tools"]}
        self.assertNotIn("say", listed(()))
        self.assertEqual(listed(("say",)), {"look", "distance", "stop", "say"})
        self.assertNotIn("walk", listed(("walk",)))          # only known grants

    def test_publishes_one_line_on_its_own_topic(self):
        self.call("  Hallo\n Welt ")
        self.assertEqual(self.sent, [("voice/say", {"text": "Hallo Welt"}, 1, False)])

    def test_length_empty_and_offline(self):
        self.assertFalse(self.call("x" * SAY_MAX_CHARS)["isError"])
        self.assertTrue(self.call("x" * (SAY_MAX_CHARS + 1))["isError"])
        self.assertTrue(self.call(" \n ")["isError"])
        self.say.on_message("voice/status", {"status": "offline"})
        self.assertIn("offline", self.call("Hallo")["content"][0]["text"])
        self.assertEqual(len(self.sent), 1)

    def test_rate_limit(self):
        for _ in range(SAYS_PER_MINUTE):
            self.assertFalse(self.call("Hallo")["isError"])
        self.assertTrue(self.call("Hallo")["isError"])
        self.assertEqual(len(self.sent), SAYS_PER_MINUTE)

    def test_the_text_is_not_logged(self):
        self.call("geheim")
        self.call("geheim", grants=())
        self.assertEqual([e["kind"] for e in self.events], ["call", "denied"])
        self.assertEqual([e["args"] for e in self.events], [{"chars": 6}] * 2)
        self.assertNotIn("geheim", repr(self.events) + repr(self.log))


class ClientsTest(unittest.TestCase):

    def test_say_is_off_by_default(self):
        digest = hash_token(TOKEN_MOVE)
        clients = Clients({"a": {"scope": "move", "token_sha256": digest},
                           "b": {"scope": "observe", "token_sha256": digest, "say": True}})
        self.assertEqual((clients.grants("a"), clients.grants("b"), clients.grants("c")), ((), ("say",), ()))
        with self.assertRaises(ValueError):
            Clients({"a": {"scope": "move", "token_sha256": digest, "say": "false"}})

    def test_tokens(self):
        clients = Clients(CLIENTS)
        self.assertEqual(clients.check("Bearer " + TOKEN_MOVE), ("laptop", "move"))
        self.assertEqual(clients.check("Bearer " + TOKEN_LOOK), ("tablet", "observe"))
        for header in (None, "", TOKEN_MOVE, "Basic " + TOKEN_MOVE, "Bearer " + TOKEN_MOVE[:-1] + "x",
                       "Bearer short", "Bearer " + "a" * 300):
            self.assertIsNone(clients.check(header), header)

    def test_bad_config_is_refused(self):
        with self.assertRaises(ValueError):
            Clients({"x": {"scope": "admin", "token_sha256": "0" * 64}})
        with self.assertRaises(ValueError):
            Clients({"x": {"scope": "move", "token_sha256": "plain-token"}})
        self.assertEqual(len(Clients({})), 0)


try:
    from aiohttp.test_utils import AioHTTPTestCase
except ImportError:  # pragma: no cover
    AioHTTPTestCase = None

if AioHTTPTestCase is not None:
    from services.mcp.app import Lockout, McpApp, check_listen

    class FakeClock:
        def __init__(self):
            self.now = 0.0

        def __call__(self):
            return self.now

    class McpAppTest(AioHTTPTestCase):

        async def get_application(self):
            self.calls = []
            self.clock = FakeClock()
            self.server = McpServer(fake_tools(self.calls), "3.0.0", log=lambda line: None)
            self.events = []
            self.mcp = McpApp(self.server, Clients(CLIENTS), calls_per_minute=3,
                              lockout=Lockout(limit=3, clock=self.clock), log=lambda line: None,
                              on_event=self.events.append)
            return self.mcp.make_app()

        def post(self, body, token=TOKEN_MOVE, **headers):
            if token:
                headers["Authorization"] = "Bearer " + token
            return self.client.post("/mcp", json=body, headers=headers)

        async def test_initialize_and_call(self):
            resp = await self.post({"jsonrpc": "2.0", "id": 1, "method": "initialize",
                                    "params": {"protocolVersion": "2025-06-18"}})
            self.assertEqual(resp.status, 200)
            self.assertEqual((await resp.json())["result"]["serverInfo"]["name"], "picrawler")
            resp = await self.post({"jsonrpc": "2.0", "method": "notifications/initialized"})
            self.assertEqual(resp.status, 202)
            resp = await self.post({"jsonrpc": "2.0", "id": 2, "method": "tools/call",
                                    "params": {"name": "distance", "arguments": {}}},
                                   **{"MCP-Protocol-Version": "2025-06-18"})
            self.assertEqual((await resp.json())["result"]["content"][0]["text"], "Obstacle 42 cm ahead.")

        async def test_say_follows_the_client_config(self):
            sent = []
            say = Say(lambda *message: sent.append(message))
            say.voice_online = True
            self.mcp.server = McpServer([say.say], "3.0.0", log=lambda line: None)
            body = {"jsonrpc": "2.0", "id": 1, "method": "tools/call",
                    "params": {"name": "say", "arguments": {"text": "Hallo"}}}
            self.assertTrue((await (await self.post(body)).json())["result"]["isError"])
            self.mcp.clients = Clients({"laptop": dict(CLIENTS["laptop"], say=True)})
            self.assertFalse((await (await self.post(body)).json())["result"]["isError"])
            self.assertEqual(len(sent), 1)

        async def test_token_is_required_and_bad_tokens_lock_out(self):
            ping = {"jsonrpc": "2.0", "id": 1, "method": "ping"}
            self.assertEqual((await self.post(ping, token=None)).status, 401)
            self.assertEqual((await self.post(ping, token=new_token())).status, 401)
            self.assertEqual((await self.post(ping, token=new_token())).status, 401)
            # third failure locks the address out, even for a valid token
            self.assertEqual((await self.post(ping)).status, 429)
            self.assertEqual([e["kind"] for e in self.events], ["lockout"])
            self.clock.now += 301
            self.assertEqual((await self.post(ping)).status, 200)

        async def test_browser_origins_are_refused(self):
            resp = await self.post({"jsonrpc": "2.0", "id": 1, "method": "ping"}, Origin="http://evil.example")
            self.assertEqual(resp.status, 403)

        async def test_request_checks(self):
            resp = await self.client.post("/mcp", data="{}", headers={"Authorization": "Bearer " + TOKEN_MOVE,
                                                                      "Content-Type": "text/plain"})
            self.assertEqual(resp.status, 415)
            resp = await self.post({"jsonrpc": "2.0", "id": 1, "method": "ping"}, **{"MCP-Protocol-Version": "1.0"})
            self.assertEqual(resp.status, 400)
            resp = await self.post([{"jsonrpc": "2.0", "id": 1, "method": "ping"}])
            self.assertEqual(resp.status, 400)
            resp = await self.post({"jsonrpc": "2.0", "id": 1, "method": "ping", "pad": "x" * 70000})
            self.assertEqual(resp.status, 413)
            resp = await self.client.get("/mcp", headers={"Authorization": "Bearer " + TOKEN_MOVE})
            self.assertEqual(resp.status, 405)

        async def test_call_rate_is_limited_except_stop(self):
            look = {"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {"name": "look"}}
            for _ in range(3):
                self.assertEqual((await self.post(look)).status, 200)
            self.assertEqual((await self.post(look)).status, 429)
            stop = {"jsonrpc": "2.0", "id": 2, "method": "tools/call", "params": {"name": "stop"}}
            self.assertEqual((await self.post(stop)).status, 200)
            self.assertIn(("stop",), self.calls)

    class ListenTest(unittest.TestCase):

        def test_plain_http_only_on_loopback(self):
            self.assertEqual(check_listen("127.0.0.1:8090", None), ("127.0.0.1", 8090))
            self.assertEqual(check_listen("0.0.0.0:8090", "/c.pem"), ("0.0.0.0", 8090))
            with self.assertRaises(SystemExit):
                check_listen("0.0.0.0:8090", None)
            with self.assertRaises(SystemExit):
                check_listen("192.168.1.5:8090", None)


if __name__ == "__main__":
    unittest.main()
