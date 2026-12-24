"""The web UI's static files against each other, no server."""
import pathlib
import re
import unittest

STATIC = pathlib.Path(__file__).resolve().parent.parent / "services/web/static"


class AdminOnlyTest(unittest.TestCase):

    def test_everything_hidden_for_admins_only_is_shown_to_admins(self):
        html, js = (STATIC / "live.html").read_text(), (STATIC / "live.js").read_text()
        names = dict(re.findall(r'const (\w+) = document\.getElementById\("([\w-]+)"\)', js))
        shown = {names.get(n, n) for n in re.findall(r'(\w+)\.classList\.remove\("hidden"\)', js)}
        shown |= set(re.findall(r'getElementById\("([\w-]+)"\)\.classList\.remove\("hidden"\)', js))
        hidden = {re.search(r'id="([\w-]+)"', tag).group(1) for tag in re.findall(r'<[^>]*admin-only hidden[^>]*>', html)}
        self.assertIn("gait-label", hidden)
        self.assertEqual(hidden - shown, set())


if __name__ == "__main__":
    unittest.main()
