import unittest

from services.agent.tools import ImageResult, TOOL_SCHEMAS, build_tools
from services.agent.world import World
from services.mcp.protocol import SCOPES, McpServer, mcp_tools


class Clock:
    def __init__(self, t):
        self.t = t

    def __call__(self):
        return self.t


def make_world():
    world = World(lambda *a, **k: None, mono=Clock(100.0))
    world.on_message("status", {"status": "online"})
    world.on_message("arbiter/status", {"status": "online"})
    return world


class FakeFetchSnapshot:
    def __init__(self, frames):
        self.frames = list(frames)
        self.calls = []

    def __call__(self, url, timeout=3.0):
        self.calls.append(url)
        return self.frames.pop(0) if self.frames else None


class CaptureFrameTest(unittest.TestCase):

    def setUp(self):
        self.world = make_world()

    def tool(self, frames, snapshot_url="http://127.0.0.1:8081/snapshot.jpg"):
        fetch = FakeFetchSnapshot(frames)
        tools = {fn.__name__: fn for fn in build_tools(self.world, snapshot_url=snapshot_url, fetch_snapshot=fetch)}
        return tools["capture_frame"], fetch

    def test_success_returns_image_result(self):
        fn, fetch = self.tool([b"\xff\xd8rawjpeg"])
        result = fn()
        self.assertIsInstance(result, ImageResult)
        self.assertEqual(result.data, b"\xff\xd8rawjpeg")
        self.assertEqual(result.mime, "image/jpeg")
        self.assertEqual(str(result), "Captured one camera frame.")
        self.assertEqual(fetch.calls, ["http://127.0.0.1:8081/snapshot.jpg"])

    def test_no_frame_fails_as_plain_text(self):
        fn, fetch = self.tool([None])
        result = fn()
        self.assertNotIsInstance(result, ImageResult)
        self.assertIn("Failed", result)

    def test_default_snapshot_url_is_the_local_vision_service(self):
        fetch = FakeFetchSnapshot([b"x"])
        tools = {fn.__name__: fn for fn in build_tools(self.world, fetch_snapshot=fetch)}
        tools["capture_frame"]()
        self.assertEqual(fetch.calls, ["http://127.0.0.1:8081/snapshot.jpg"])


class ToolWiringTest(unittest.TestCase):

    def setUp(self):
        self.world = make_world()

    def test_capture_frame_always_present(self):
        names = {fn.__name__ for fn in build_tools(self.world)}
        self.assertIn("capture_frame", names)

    def test_capture_frame_has_a_schema_and_is_read_only_in_both_scopes(self):
        names = {s["function"]["name"] for s in TOOL_SCHEMAS}
        self.assertIn("capture_frame", names)
        self.assertIn("capture_frame", SCOPES["observe"])
        self.assertIn("capture_frame", SCOPES["move"])
        self.assertTrue(mcp_tools()["capture_frame"]["annotations"]["readOnlyHint"])

    def test_mcp_server_wraps_image_result_as_image_content_block(self):
        fetch = FakeFetchSnapshot([b"\xff\xd8rawjpeg"])
        tools = build_tools(self.world, fetch_snapshot=fetch)
        server = McpServer(tools, "test-version")
        reply = server.handle({"jsonrpc": "2.0", "id": 1, "method": "tools/call",
                               "params": {"name": "capture_frame", "arguments": {}}}, "client", "observe")
        content = reply["result"]["content"]
        self.assertEqual(content[0]["type"], "image")
        self.assertEqual(content[0]["mimeType"], "image/jpeg")
        self.assertEqual(content[1]["type"], "text")
        self.assertFalse(reply["result"]["isError"])

    def test_mcp_server_failure_has_only_text_content(self):
        fetch = FakeFetchSnapshot([None])
        tools = build_tools(self.world, fetch_snapshot=fetch)
        server = McpServer(tools, "test-version")
        reply = server.handle({"jsonrpc": "2.0", "id": 1, "method": "tools/call",
                               "params": {"name": "capture_frame", "arguments": {}}}, "client", "observe")
        content = reply["result"]["content"]
        self.assertEqual(len(content), 1)
        self.assertEqual(content[0]["type"], "text")
        self.assertTrue(reply["result"]["isError"])


if __name__ == "__main__":
    unittest.main()
