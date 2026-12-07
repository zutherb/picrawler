"""Every action something offers must pass the body's whitelist and exist as a gait.

The whitelist once stayed at the first seven gaits while the agent and the
remotes offered dance, push up and look ...: the body refused them.
"""
import pathlib
import re
import unittest

from picrawler import MoveList
from services.agent.tools import ACTIONS as AGENT_ACTIONS
from services.arbiter.arbiter import Manual
from services.common.schema import DEFAULT_ACTIONS

ROOT = pathlib.Path(__file__).resolve().parent.parent
DEFAULTS = ROOT / "deploy/ansible/roles/picrawler/defaults/main.yml"
MOVES = ("forward", "backward", "turn left", "turn right")       # walk/turn tools, remote stick


def yaml_list(text, key):
    block = re.search(r"^%s:\n((?:  - .*\n)+)" % key, text, re.M).group(1)
    return [line.strip()[2:].strip() for line in block.splitlines()]


def yaml_map_values(text, key):
    block = re.search(r"^%s:\n((?:  \w+: .*\n)+)" % key, text, re.M).group(1)
    return [line.split(":", 1)[1].strip() for line in block.splitlines()]


def web_remote_actions():
    text = (ROOT / "services/web/app.py").read_text()
    return re.findall(r'"([a-z ]+)"', re.search(r"REMOTE_ACTIONS = \((.*?)\)", text, re.S).group(1))


def html_buttons():
    return re.findall(r'data-action="([^"]+)"', (ROOT / "services/web/static/remote.html").read_text())


def ios_actions():
    text = (ROOT / "apps/ios/PiCrawler/Views/RemoteView.swift").read_text()
    return re.findall(r'"([a-z ]+)"', re.search(r"let actions = \[(.*?)\]", text, re.S).group(1))


class ActionsTest(unittest.TestCase):

    def offers(self):
        defaults = DEFAULTS.read_text()
        return {
            "agent/MCP do_action": AGENT_ACTIONS,
            "walk/turn": MOVES,
            "arbiter remote": Manual.REMOTE_ACTIONS,
            "arbiter gamepad defaults": tuple(Manual.DEFAULT_BUTTONS.values()),
            "web remote": web_remote_actions(),
            "web remote buttons": html_buttons(),
            "iOS remote": ios_actions(),
            "Ansible gamepad buttons": yaml_map_values(defaults, "picrawler_manual_buttons"),
        }

    def test_every_offer_passes_the_whitelists(self):
        ansible = yaml_list(DEFAULTS.read_text(), "picrawler_allowed_actions")
        for source, names in self.offers().items():
            self.assertTrue(names, source)
            for name in names:
                self.assertIn(name, DEFAULT_ACTIONS, "%s offers %r" % (source, name))
                self.assertIn(name, ansible, "%s offers %r" % (source, name))

    def test_whitelisted_names_are_gaits(self):
        ansible = yaml_list(DEFAULTS.read_text(), "picrawler_allowed_actions")
        self.assertEqual(sorted(ansible), sorted(DEFAULT_ACTIONS))
        for name in DEFAULT_ACTIONS:
            self.assertIsInstance(getattr(MoveList, name.replace(" ", "_"), None), property, name)

    def test_remote_buttons_match_the_server(self):
        self.assertLessEqual(set(html_buttons()), set(web_remote_actions()))
        self.assertLessEqual(set(ios_actions()), set(web_remote_actions()))
        self.assertEqual(set(web_remote_actions()), set(Manual.REMOTE_ACTIONS))


if __name__ == "__main__":
    unittest.main()
