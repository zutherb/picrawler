import os
import tempfile
import unittest

from services.vision.camera import pick_profile, sensor_names

PROFILES = {"imx708": {"tuning": "imx708_wide_noir", "hfov_deg": 102.0}}


class CameraProfileTest(unittest.TestCase):

    def test_plugged_sensor_gets_its_profile(self):
        self.assertEqual(pick_profile(PROFILES, ["csi2", "pisp-fe", "dw9807 11-000c", "imx708"]),
                         ("imx708", PROFILES["imx708"]))
        self.assertEqual(pick_profile(PROFILES, ["imx708 11-001a"])[0], "imx708")

    def test_other_sensor_or_none_keeps_the_defaults(self):
        self.assertEqual(pick_profile(PROFILES, ["csi2", "ov5647 11-0036"]), (None, {}))
        self.assertEqual(pick_profile(PROFILES, []), (None, {}))

    def test_names_come_from_sysfs(self):
        with tempfile.TemporaryDirectory() as d:
            for i, name in enumerate(("csi2", "imx708")):
                os.mkdir(os.path.join(d, "v4l-subdev%d" % i))
                with open(os.path.join(d, "v4l-subdev%d" % i, "name"), "w") as f:
                    f.write(name + "\n")
            self.assertEqual(sensor_names(os.path.join(d, "v4l-subdev*", "name")), ["csi2", "imx708"])


if __name__ == "__main__":
    unittest.main()
