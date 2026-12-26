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

    def test_live_and_remote_share_the_map(self):
        for page in ("live.html", "remote.html"):
            html = (STATIC / page).read_text()
            self.assertEqual(html.count('id="map-panel"'), 1, page)
            scripts = re.findall(r'<script src="/static/([\w.]+)"', html)
            self.assertLess(scripts.index("app.js"), scripts.index("room3d.js"), page)
            self.assertLess(scripts.index("room3d.js"), scripts.index("map.js"), page)
        for script in ("live.js", "remote.js"):
            self.assertNotIn("drawMap", (STATIC / script).read_text())

    def test_every_id_a_page_script_asks_for_exists(self):
        for page in ("live", "remote"):
            html = (STATIC / (page + ".html")).read_text()
            for name in re.findall(r'getElementById\("([\w-]+)"\)', (STATIC / (page + ".js")).read_text()):
                self.assertIn('id="%s"' % name, html, page)


if __name__ == "__main__":
    unittest.main()
