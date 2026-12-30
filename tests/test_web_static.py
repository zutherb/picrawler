"""The web UI's static files against each other, no server."""
import json
import pathlib
import re
import shutil
import subprocess
import unittest

from services.vision.geometry import CameraGeometry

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


@unittest.skipUnless(shutil.which("node"), "needs node")
class DrawingTest(unittest.TestCase):
    CAM = {"hfov_deg": 102.0, "vfov_deg": 67.0, "height_cm": 9.0, "tilt_deg": -1.0, "body_width_cm": 25.0, "body_height_cm": 16.0}

    def js(self, expression):
        code = ("const window = globalThis; const document = {addEventListener() {}, getElementById() { return null; }}; %s;"
                "const cam = %s; console.log(JSON.stringify(%s));" % ((STATIC / "app.js").read_text().replace('"use strict";', ""), json.dumps(self.CAM), expression))
        return json.loads(subprocess.run(["node", "-e", code], capture_output=True, text=True, check=True, timeout=20).stdout)

    def test_the_floor_lines_lie_where_the_vision_service_sees_the_floor(self):
        geometry = CameraGeometry.from_config(self.CAM, 1280, 720)
        for right, ahead in ((-12.5, 20), (12.5, 60), (0, 130)):
            got = self.js("PC.tunnelPixel(cam, %s, 0, %s, 1280, 720)" % (right, ahead))
            for a, b in zip(got, geometry.pixel(right, ahead)):
                self.assertAlmostEqual(a, b, places=3)

    def test_zooming_the_map_keeps_the_point_under_the_pointer(self):
        view = self.js("(() => { const v = {zoom: 1, x: 0, y: 0}; PC.zoomMap(v, 2, 0.2, -0.1); PC.zoomMap(v, 2, 0.2, -0.1); return v; })()")
        self.assertEqual(view["zoom"], 4)
        self.assertAlmostEqual((0.2 - view["x"]) / view["zoom"], 0.2)         # the same place of the map as before
        self.assertAlmostEqual((-0.1 - view["y"]) / view["zoom"], -0.1)
        self.assertEqual(self.js("(() => { const v = {zoom: 4, x: 1.2, y: 0.3}; PC.zoomMap(v, 0.01, 0.4, 0.4); return v; })()"), {"zoom": 1, "x": 0, "y": 0})

    def test_only_what_stands_inside_blocks(self):
        def depth(bearing, cm):
            return json.dumps({"status": "ok", "columns": [{"bearing_deg": b, "cm": cm if b == bearing else None}
                                                           for b in (44.6, 31.9, 19.1, 6.4, -6.4, -19.1, -31.9, -44.6)]})
        self.assertIsNone(self.js("PC.tunnelBlock(cam, null, null)"))
        self.assertEqual(self.js("PC.tunnelBlock(cam, 34, null)"), 34)
        self.assertIsNone(self.js("PC.tunnelBlock(cam, 180, null)"))
        self.assertEqual(self.js("PC.tunnelBlock(cam, 90, %s)" % depth(6.4, 50)), 50)
        self.assertEqual(self.js("PC.tunnelBlock(cam, null, %s)" % depth(19.1, 30)), 30)
        self.assertIsNone(self.js("PC.tunnelBlock(cam, null, %s)" % depth(31.9, 60)))       # beside it


if __name__ == "__main__":
    unittest.main()
