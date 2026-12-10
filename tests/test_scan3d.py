import unittest

from services.agent.scan3d import Scan3D
from services.agent.tools import TOOL_SCHEMAS, build_tools
from services.agent.world import World
from services.mcp.protocol import MOVING, SCOPES, mcp_tools


class Clock:
    def __init__(self, t):
        self.t = t

    def __call__(self):
        return self.t


class FakeBody:
    """Answers commands like the body would, synchronously (see test_agent.py)."""

    def __init__(self):
        self.world = None
        self.sent = []
        self.outcome = "idle"           # idle | rejected | silent

    def publish(self, suffix, payload, qos=0, retain=False):
        self.sent.append((suffix, payload))
        if suffix != "agent/goal" or self.outcome == "silent":
            return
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


class FakeFetchSnapshot:
    def __init__(self, frames):
        self.frames = list(frames)   # queue of JPEG-bytes-or-None
        self.calls = []

    def __call__(self, url, timeout=3.0):
        self.calls.append(url)
        return self.frames.pop(0) if self.frames else None


class FakeSendReconstruct:
    def __init__(self, result=None, error=None):
        self.result, self.error = result, error
        self.calls = []

    def __call__(self, url, token, images, timeout=60.0):
        self.calls.append((url, token, images))
        return self.result, self.error


class Scan3DTest(unittest.TestCase):

    def setUp(self):
        self.body, self.world, self.mono = make_world()

    def make(self, frames=(b"jpeg1", b"jpeg2"), result=None, error=None, url="http://ws:8090/reconstruct"):
        fetch = FakeFetchSnapshot(frames)
        send = FakeSendReconstruct(result=result, error=error)
        scan = Scan3D(self.world, url, token="tok123", fetch_snapshot=fetch, send_reconstruct=send)
        return scan, fetch, send

    def test_not_configured(self):
        scan, _, _ = self.make(url=None)
        self.assertEqual(scan.run(), "3D scan is not configured.")

    def test_no_first_frame(self):
        scan, fetch, send = self.make(frames=(None,))
        self.assertIn("Failed", scan.run())
        self.assertEqual(send.calls, [])

    def test_turn_rejected(self):
        self.body.outcome = "rejected"
        scan, fetch, send = self.make()
        text = scan.run()
        self.assertIn("Failed", text)
        self.assertIn("could not turn", text)
        self.assertEqual(send.calls, [])

    def test_no_second_frame(self):
        scan, fetch, send = self.make(frames=(b"jpeg1", None))
        self.assertIn("Failed", scan.run())
        self.assertEqual(self.body.actions(), [("turn right", 1)])
        self.assertEqual(send.calls, [])

    def test_reconstruct_network_error(self):
        scan, fetch, send = self.make(error="timed out")
        self.assertIn("unreachable", scan.run())

    def test_reconstruct_not_ok(self):
        scan, fetch, send = self.make(result={"ok": False})
        self.assertIn("Failed", scan.run())

    def test_success(self):
        scan, fetch, send = self.make(result={"ok": True, "points": 98304, "images_used": 2,
                                               "inference_ms": 23960, "extent_m": [1.6, 0.99, 3.26],
                                               "file": "scan_20261210-060358.ply"})
        text = scan.run()
        self.assertIn("98304 points", text)
        self.assertIn("scan_20261210-060358.ply", text)
        self.assertEqual(send.calls[0][1], "tok123")
        self.assertEqual(len(send.calls[0][2]), 2)
        self.assertEqual(self.body.actions(), [("turn right", 1)])


class ToolWiringTest(unittest.TestCase):

    def setUp(self):
        self.body, self.world, self.mono = make_world()

    def test_scan3d_tool_always_present_reports_unconfigured_without_one(self):
        names = {fn.__name__ for fn in build_tools(self.world)}
        self.assertIn("scan3d", names)
        fn = next(f for f in build_tools(self.world) if f.__name__ == "scan3d")
        self.assertEqual(fn(), "3D scan is not configured.")

    def test_scan3d_has_a_schema_and_is_move_only(self):
        names = {s["function"]["name"] for s in TOOL_SCHEMAS}
        self.assertIn("scan3d", names)
        self.assertNotIn("scan3d", SCOPES["observe"])
        self.assertIn("scan3d", SCOPES["move"])
        self.assertIn("scan3d", MOVING)

    def test_scan3d_not_read_only_in_mcp(self):
        tools = mcp_tools()
        self.assertFalse(tools["scan3d"]["annotations"]["readOnlyHint"])


if __name__ == "__main__":
    unittest.main()
