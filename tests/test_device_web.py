"""Pure helpers of the M-W1 device test (tests/device/web_mw1.py)."""
import unittest

from tests.device.web_mw1 import SseParser, login_csrf, motion_status


class DeviceWebHelpersTest(unittest.TestCase):

    def test_login_csrf_from_the_form(self):
        html = '<form><input type="hidden" name="csrf" value="abc-123_x"><input name="user"></form>'
        self.assertEqual(login_csrf(html), "abc-123_x")
        self.assertIsNone(login_csrf("<form></form>"))
        self.assertIsNone(login_csrf(None))

    def test_sse_parser_across_chunks(self):
        p = SseParser()
        self.assertEqual(p.feed(b'event: status\ndata: {"motion": {"sta'), [])
        events = p.feed(b'tus": "idle"}}\n\n: keepalive\n\nevent: log\ndata: not json\n\n')
        self.assertEqual(events, [("status", {"motion": {"status": "idle"}}), ("log", "not json")])

    def test_motion_status(self):
        self.assertEqual(motion_status({"motion": {"status": "running"}}), "running")
        self.assertIsNone(motion_status({"motion": None}))
        self.assertIsNone(motion_status("x"))


if __name__ == "__main__":
    unittest.main()
