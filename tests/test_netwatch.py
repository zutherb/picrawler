import importlib.util
import json
import os
import tempfile
import unittest
from unittest import mock

SCRIPT = os.path.join(os.path.dirname(__file__), "..", "deploy", "ansible", "roles", "network", "files", "netwatch.py")


def load():
    spec = importlib.util.spec_from_file_location("netwatch", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class WatchTest(unittest.TestCase):

    def setUp(self):
        self.mod = load()
        self.w = self.mod.Watch(boot_grace_s=45, lost_s=20, idle_s=120, retry_s=600, probe_s=40, start=0)

    def test_known_network_needs_nothing(self):
        for t in range(0, 1000, 5):
            self.assertIsNone(self.w.decide("client", 0, t))

    def test_hotspot_after_boot_grace(self):
        self.assertIsNone(self.w.decide("none", 0, 10))
        self.assertIsNone(self.w.decide("none", 0, 44))
        self.assertEqual(self.w.decide("none", 0, 46), "reset_radio")
        self.assertIsNone(self.w.decide("connecting", 0, 60))       # retrying after the reset
        self.assertIsNone(self.w.decide("none", 0, 85))
        self.assertEqual(self.w.decide("none", 0, 86), "hotspot_up")

    def test_radio_reset_fixes_it(self):
        self.assertEqual(self.w.decide("none", 0, 46), "reset_radio")
        self.assertIsNone(self.w.decide("client", 0, 60))
        # a later loss gets its own reset
        self.assertIsNone(self.w.decide("none", 0, 500))
        self.assertEqual(self.w.decide("none", 0, 520), "reset_radio")

    def test_lost_network_later_uses_shorter_wait(self):
        self.w.decide("client", 0, 100)
        self.assertIsNone(self.w.decide("none", 0, 300))
        self.assertIsNone(self.w.decide("connecting", 0, 310))
        self.assertEqual(self.w.decide("none", 0, 321), "reset_radio")
        self.assertEqual(self.w.decide("none", 0, 361), "hotspot_up")

    def test_idle_hotspot_probes_then_comes_back(self):
        self.w.decide("hotspot", 0, 100)
        self.assertIsNone(self.w.decide("hotspot", 0, 699))
        self.assertEqual(self.w.decide("hotspot", 0, 700), "probe")
        self.assertIsNone(self.w.decide("none", 0, 720))          # NetworkManager is looking
        self.assertEqual(self.w.decide("none", 0, 741), "hotspot_up")

    def test_probe_finds_home_network(self):
        self.w.decide("hotspot", 0, 100)
        self.w.decide("hotspot", 0, 700)
        self.assertIsNone(self.w.decide("client", 0, 715))
        self.assertIsNone(self.w.decide("client", 0, 2000))

    def test_connected_phone_keeps_the_hotspot(self):
        self.w.decide("hotspot", 1, 100)
        for t in range(100, 3000, 5):
            self.assertIsNone(self.w.decide("hotspot", 1, t))
        # phone leaves: probe only after idle_s without stations
        self.assertIsNone(self.w.decide("hotspot", 0, 3100))
        self.assertEqual(self.w.decide("hotspot", 0, 3120), "probe")

    def test_failed_radio_reset_escalates_to_driver_reload(self):
        self.assertEqual(self.w.decide("none", 0, 46), "reset_radio")
        self.assertEqual(self.w.decide("none", 0, 86), "hotspot_up")      # hotspot does not come up either
        self.assertIsNone(self.w.decide("none", 0, 100))
        self.assertEqual(self.w.decide("none", 0, 107), "reload_driver")
        self.assertIsNone(self.w.decide("hotspot", 0, 150))               # works again: counter cleared
        self.w.decide("client", 0, 2000, True)
        self.assertIsNone(self.w.decide("none", 0, 2010))
        self.assertEqual(self.w.decide("none", 0, 2030), "reset_radio")

    def test_connected_but_gateway_silent_counts_as_lost(self):
        w = self.mod.Watch(stuck_s=60, start=0)
        self.assertIsNone(w.decide("client", 0, 100, True))
        self.assertIsNone(w.decide("client", 0, 105, False))
        self.assertIsNone(w.decide("client", 0, 140, True))               # one lost ping is no outage
        self.assertIsNone(w.decide("client", 0, 145, False))
        self.assertIsNone(w.decide("client", 0, 200, False))
        self.assertEqual(w.decide("client", 0, 205, False), "reset_radio")
        self.assertIsNone(w.decide("client", 0, 230, False))              # back as "connected", still silent
        self.assertIsNone(w.decide("client", 0, 265, False))              # a fresh stuck_s after the reset
        self.assertEqual(w.decide("client", 0, 290, False), "reload_driver")
        self.assertIsNone(w.decide("client", 0, 300, True))
        self.assertIsNone(w.decide("client", 0, 400, None))               # no gateway to ask: trust NetworkManager
        self.assertEqual(w.resets, 0)

    def test_gateway_parsing(self):
        out = "default via 192.168.178.1 proto dhcp src 192.168.178.59 metric 600 \n"
        with mock.patch.object(self.mod, "run", return_value=(0, out)):
            self.assertEqual(self.mod.gateway("wlan0"), "192.168.178.1")
        with mock.patch.object(self.mod, "run", return_value=(0, "")):
            self.assertIsNone(self.mod.gateway("wlan0"))
            self.assertIsNone(self.mod.reachable("wlan0"))
        calls = iter([(0, out), (1, ""), (0, "")])                        # route, ping lost, ping ok
        with mock.patch.object(self.mod, "run", side_effect=lambda *a, **k: next(calls)):
            self.assertTrue(self.mod.reachable("wlan0"))

    def test_mode_and_nmcli_parsing(self):
        self.assertEqual(self.mod.mode_of("connected", "picrawler-hotspot", "picrawler-hotspot"), "hotspot")
        self.assertEqual(self.mod.mode_of("connected", "Home", "picrawler-hotspot"), "client")
        self.assertEqual(self.mod.mode_of("disconnected", None, "picrawler-hotspot"), "none")
        out = "eth0:ethernet:unavailable:\nwlan0:wifi:connected:My:Home\nlo:loopback:connected (externally):lo\n"
        with mock.patch.object(self.mod, "run", return_value=(0, out)):
            self.assertEqual(self.mod.wifi_state("wlan0"), ("connected", "My:Home"))
        with mock.patch.object(self.mod, "run", return_value=(0, "wlan0:wifi:disconnected:\n")):
            self.assertEqual(self.mod.wifi_state("wlan0"), ("disconnected", None))
        dump = "Station aa:bb:cc:dd:ee:01 (on wlan0)\n\tinactive time: 10 ms\nStation aa:bb:cc:dd:ee:02 (on wlan0)\n"
        with mock.patch.object(self.mod, "run", return_value=(0, dump)):
            self.assertEqual(self.mod.station_count("wlan0"), 2)

    def test_button_starts_and_leaves_the_hotspot(self):
        w = self.w
        self.assertIsNone(w.decide("client", 0, 10))
        self.assertEqual(w.request("client", 11), "hotspot_up")
        # a manual hotspot never probes, even idle for an hour
        for t in range(12, 3600, 30):
            self.assertIsNone(w.decide("hotspot", 0, t))
        self.assertEqual(w.request("hotspot", 3600), "leave_hotspot")
        self.assertFalse(w.manual)
        # back to the automatic rules: no network found within probe_s -> hotspot
        self.assertIsNone(w.decide("none", 0, 3610))
        self.assertEqual(w.decide("none", 0, 3641), "hotspot_up")

    def test_button_keeps_an_automatic_hotspot(self):
        w = self.w
        self.assertIsNone(w.decide("hotspot", 0, 100))
        self.assertIsNone(w.request("hotspot", 110))
        self.assertTrue(w.manual)
        self.assertIsNone(w.decide("hotspot", 0, 2000))          # no probe after retry_s

    def test_request_file_is_taken_once(self):
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "hotspot")
            self.assertFalse(self.mod.take_request(path))
            open(path, "w").close()
            self.assertTrue(self.mod.take_request(path))
            self.assertFalse(self.mod.take_request(path))

    def test_status_file_is_written_atomically(self):
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "sub", "network.json")
            self.mod.write_status(path, {"mode": "hotspot", "ip": "10.42.0.1"})
            with open(path) as f:
                self.assertEqual(json.load(f)["mode"], "hotspot")
            self.assertFalse(os.path.exists(path + ".tmp"))


class DisplayNetworkTest(unittest.TestCase):

    def test_network_status_reader(self):
        from services.display.sysinfo import network_status
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "n.json")
            self.assertIsNone(network_status(path))
            with open(path, "w") as f:
                f.write("{broken")
            self.assertIsNone(network_status(path))
            with open(path, "w") as f:
                json.dump({"mode": "hotspot", "ip": "10.42.0.1"}, f)
            self.assertEqual(network_status(path)["ip"], "10.42.0.1")

    def test_hotspot_icon_replaces_wifi_bars(self):
        try:
            from services.display.render import render
        except ImportError:  # pragma: no cover
            self.skipTest("Pillow not installed")
        try:
            import PIL  # noqa: F401
        except ImportError:
            self.skipTest("Pillow not installed")
        base = {"cpu": 10, "ram": 10, "sd": 10, "wifi": None, "ip": "10.42.0.1", "temp": 40}
        hotspot = render(dict(base, network={"mode": "hotspot"}))
        client = render(dict(base, network={"mode": "client"}))
        icon = lambda img: [img.getpixel((x, y)) for x in range(10, 22) for y in range(0, 11)]
        self.assertNotEqual(icon(hotspot), icon(client))


if __name__ == "__main__":
    unittest.main()
