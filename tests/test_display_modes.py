"""Display modes, mode button and power countdown (services/display/modes.py, screens.py)."""
import unittest

from services.display.screens import MODES, next_mode

try:
    import PIL  # noqa: F401
except ImportError:  # pragma: no cover
    PIL = None

INFO = {"cpu": 20, "ram": 30, "sd": 40, "nvme": None, "wifi": ("wlan0", 50), "ip": "192.168.178.142",
        "temp": 50, "nvme_temp": 33.0, "tpu_temp": None, "bluetooth": ("on", 0),
        "network": {"mode": "client", "connection": "Home"}}


def press(held_s=0.1, button="rst"):
    return {"button": button, "event": "release", "held_s": held_s, "ts": 1.0}


class ChunkTest(unittest.TestCase):

    def test_a_picture_leaves_the_bus_free_in_between(self):
        from services.display.__main__ import CHUNK_BYTES, send_in_chunks
        calls, picture = [], bytes(range(256)) * 4
        send_in_chunks(lambda chunk: calls.append(chunk), picture, pause=lambda s: calls.append(None))
        self.assertEqual(sum((c for c in calls if c), []), list(picture))
        self.assertTrue(all(len(c) <= CHUNK_BYTES for c in calls if c))
        self.assertEqual(calls[1::2], [None] * 32)


class ModeSwitchTest(unittest.TestCase):

    def setUp(self):
        from services.display.modes import Display
        self.display = Display(mode_button="rst")

    def test_next_mode_wraps(self):
        self.assertEqual(next_mode("status"), "network")
        self.assertEqual(next_mode(MODES[-1]), MODES[0])
        self.assertEqual(next_mode("bogus"), MODES[0])

    def test_short_press_switches_and_shows_the_title(self):
        self.assertTrue(self.display.on_message("sensor/hat/event", press(), now=10.0))
        self.assertEqual(self.display.mode, "network")
        self.assertEqual(self.display.screen(10.5), "title")
        self.assertEqual(self.display.screen(11.1), "network")

    def test_long_hold_other_button_and_press_events_do_not_switch(self):
        d = self.display
        self.assertFalse(d.on_message("sensor/hat/event", press(held_s=2.5), 1.0))      # the power hold
        self.assertFalse(d.on_message("sensor/hat/event", press(button="usr"), 1.0))   # the stop button
        self.assertFalse(d.on_message("sensor/hat/event", {"button": "rst", "event": "press"}, 1.0))
        self.assertEqual(d.mode, "status")

    @unittest.skipUnless(PIL, "needs Pillow")
    def test_temps_take_the_hailo_from_the_vision_service(self):
        d = self.display
        d.mode = "temps"
        d.on_message("sensor/vision/status", {"status": "online", "accelerator": "Hailo-10H", "tpu_temp": 63.6}, 1.0)
        info = dict(INFO)
        d.frame(5.0, lambda: info)
        self.assertEqual((info["tpu_temp"], info["accelerator"]), (63.6, "Hailo-10H"))
        info = dict(INFO, tpu_temp=50.0)                  # a Coral's own sensor wins
        d.frame(5.0, lambda: info)
        self.assertEqual(info["tpu_temp"], 50.0)
        d.on_message("sensor/vision/status", {"status": "offline"}, 6.0)
        info = dict(INFO)
        d.frame(7.0, lambda: info)
        self.assertIsNone(info["tpu_temp"])

    def test_configured_modes_only(self):
        from services.display.modes import Display
        d = Display(modes=("status", "off", "nonsense"))
        self.assertEqual(d.modes, ("status", "off"))
        d.on_message("sensor/hat/event", press(), 1.0)
        d.on_message("sensor/hat/event", press(), 1.0)
        self.assertEqual(d.mode, "status")

    def test_priorities(self):
        d = self.display
        d.on_message("sensor/hat/event", press(), 0.0)
        d.on_message("agent/status", {"status": "online", "listening": True}, 0.1)
        self.assertEqual(d.screen(0.2), "voice-anim")
        d.on_message("power/state", {"state": "holding", "remaining_s": 2.0}, 0.3)
        self.assertEqual(d.screen(0.4), "power")
        self.assertEqual(d.screen(3.0), "voice-anim")        # countdown went stale
        d.on_message("power/state", {"state": "idle"}, 3.0)
        d.on_message("agent/status", {"status": "online", "listening": False, "busy": False}, 3.0)
        self.assertEqual(d.screen(3.1), "network")
        d.on_message("power/state", {"state": "stopping"}, 4.0)
        self.assertEqual(d.screen(60.0), "power")            # shutting down stays

    def test_speech_log(self):
        d = self.display
        d.on_message("sensor/speech/text", {"text": "krabble tanz"}, 1.0)
        d.on_message("agent/reply", {"text": "Das war mein Tanz.", "source": "speech"}, 1.5)
        d.on_message("agent/reply", {"text": "web answer", "source": "admin"}, 1.6)
        self.assertEqual((d.heard, d.reply), ("krabble tanz", "Das war mein Tanz."))
        d.on_message("sensor/speech/text", {"text": "neu"}, 2.0)
        self.assertEqual((d.heard, d.reply), ("neu", None))

    def test_wait_is_short_while_animating(self):
        d = self.display
        self.assertEqual(d.wait_s(0.0, 1.0), 1.0)
        d.on_message("power/state", {"state": "holding", "remaining_s": 2.0}, 0.0)
        self.assertEqual(d.wait_s(0.1, 1.0), 0.2)


@unittest.skipIf(PIL is None, "Pillow not installed")
class ScreensTest(unittest.TestCase):

    def lit(self, image):
        return sum(bin(b).count("1") for b in image.tobytes())

    def test_every_mode_draws_128x64(self):
        from services.display.modes import Display
        d = Display(web_url="https://{ip}:8080/")
        seen = set()
        for mode in MODES:
            d.mode = mode
            img = d.frame(100.0, lambda: dict(INFO))
            self.assertEqual(img.size, (128, 64))
            seen.add(img.tobytes())
        self.assertEqual(len(seen), len(MODES))
        d.mode = "off"
        self.assertEqual(self.lit(d.frame(100.0, lambda: dict(INFO))), 0)

    def test_off_and_voice_modes_read_no_system_values(self):
        from services.display.modes import Display
        d = Display()

        def fail():
            raise AssertionError("read_info called")
        for mode in ("off", "voice"):
            d.mode = mode
            d.frame(100.0, fail)

    def test_countdown_digits_change(self):
        from services.display.screens import render_power
        three, one = render_power("holding", 2.4), render_power("holding", 0.3)
        self.assertNotEqual(three.tobytes(), one.tobytes())
        self.assertEqual(render_power("holding", 2.4).tobytes(), render_power("holding", 2.9).tobytes())
        self.assertGreater(self.lit(render_power("stopping")), 0)

    def test_network_without_ip_or_qr_library(self):
        from services.display import screens
        img = screens.render_network(dict(INFO, ip=None), "https://{ip}:8080/")
        self.assertGreater(self.lit(img), 0)

    def test_hotspot_join_code_until_a_phone_connects(self):
        from services.display import screens
        self.assertEqual(screens.wifi_qr_text('Pi;Crawler', 'a"b:c'), 'WIFI:T:WPA;S:Pi\\;Crawler;P:a\\"b\\:c;;')
        hot = dict(INFO, ip="10.42.0.1", network={"mode": "hotspot", "clients": 0})
        join = screens.render_network(hot, "https://{ip}:8080/", hotspot=("PiCrawler-1", "secret123"))
        web = screens.render_network(dict(hot, network={"mode": "hotspot", "clients": 1}), "https://{ip}:8080/",
                                     hotspot=("PiCrawler-1", "secret123"))
        plain = screens.render_network(hot, "https://{ip}:8080/")          # no credentials: web UI code
        self.assertNotEqual(join.tobytes(), web.tobytes())
        self.assertNotEqual(join.tobytes(), plain.tobytes())

    def test_wrap(self):
        from PIL import ImageDraw
        from services.display.render import font, make_image
        from services.display.screens import wrap
        draw = ImageDraw.Draw(make_image())
        lines = wrap(draw, font(), "eins zwei drei vier fünf sechs sieben acht neun zehn elf", 60, 2)
        self.assertEqual(len(lines), 2)
        self.assertTrue(lines[-1].endswith("..."))
        self.assertTrue(all(draw.textlength(line, font=font()) <= 60 for line in lines))
        self.assertEqual(wrap(draw, font(), "", 60, 2), [])
        long_word = wrap(draw, font(), "Donaudampfschifffahrtsgesellschaft", 60, 3)
        self.assertTrue(all(draw.textlength(line, font=font()) <= 60 for line in long_word))


if __name__ == "__main__":
    unittest.main()
