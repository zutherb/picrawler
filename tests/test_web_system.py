import unittest

try:
    from services.web.system import SystemActionError, check_action
except ImportError:          # services.web.system pulls in services.display (Pillow)
    check_action = None


@unittest.skipIf(check_action is None, "services.web.system not importable")
class CheckActionTest(unittest.TestCase):
    UNITS = ["picrawler-web.service", "picrawler-sensor@speech.service"]

    def test_allowed(self):
        for action in ("restart", "start", "stop"):
            self.assertEqual(check_action("picrawler-sensor@speech.service", action, self.UNITS),
                             "picrawler-sensor@speech.service")
        self.assertEqual(check_action("picrawler-web.service", "restart", self.UNITS), "picrawler-web.service")

    def test_refused(self):
        for unit, action in (("ssh.service", "restart"), ("picrawler-sensor@speech.service", "kill"),
                             ("picrawler-web.service", "stop")):   # the web UI must not stop itself
            with self.assertRaises(SystemActionError, msg=(unit, action)):
                check_action(unit, action, self.UNITS)


if __name__ == "__main__":
    unittest.main()
