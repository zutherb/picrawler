import unittest

from services.sensor_speech.mics import choose_input
from services.sensor_speech.volume import capture_volume, percent, usb_cards

CARDS = """ 0 [vc4hdmi0       ]: vc4-hdmi - vc4-hdmi-0
                      vc4-hdmi-0
 3 [Device         ]: USB-Audio - USB PnP Sound Device
                      C-Media Electronics Inc. USB PnP Sound Device
"""


class Mixer:
    def __init__(self, value=100):
        self.value = value
        self.calls = []

    def __call__(self, *args):
        self.calls.append(args)
        if "sset" in args:
            self.value = int(args[-2].rstrip("%"))
            return ""
        return "  Mono: Capture %d [%d%%] [23.81dB] [on]\n" % (self.value, self.value)


class VolumeTest(unittest.TestCase):

    def test_only_usb_cards(self):
        self.assertEqual(usb_cards(CARDS), [3])
        self.assertEqual(usb_cards(""), [])

    def test_percent(self):
        self.assertEqual(percent("Capture 16 [100%] [23.81dB] [on]"), 100)
        self.assertIsNone(percent(""))

    def test_set_and_read(self):
        mixer = Mixer()
        self.assertEqual(capture_volume(cards=lambda: [3], amixer=mixer), 100)
        self.assertEqual(len(mixer.calls), 1)                 # reading changes nothing
        self.assertEqual(capture_volume(40, lambda: [3], mixer), 40)
        self.assertEqual(mixer.calls[1], ("-q", "-c", "3", "sset", "Mic", "40%", "cap"))

    def test_no_usb_microphone_or_no_amixer(self):
        def missing(*args):
            raise FileNotFoundError("amixer")
        self.assertIsNone(capture_volume(40, lambda: [], Mixer()))
        self.assertIsNone(capture_volume(40, lambda: [3], missing))


class ChooseInputTest(unittest.TestCase):
    HAT = (2, "snd_rpi_googlevoicehat_soundcar: Google voiceHAT SoundCard HiFi voicehat-hifi-0 (hw:2,0)")
    USB = (3, "USB PnP Sound Device: Audio (hw:3,0)")

    def test_usb_before_the_sound_card_of_an_unplugged_hat(self):
        self.assertEqual(choose_input([self.HAT, self.USB], "", (), [3]), self.USB)

    def test_a_name_decides_and_taken_devices_are_skipped(self):
        self.assertEqual(choose_input([self.HAT, self.USB], "VoiceHAT", (), [3]), self.HAT)
        self.assertEqual(choose_input([self.HAT, self.USB], "", (3,), [3]), self.HAT)

    def test_no_usb_card_or_nothing_at_all(self):
        self.assertEqual(choose_input([self.HAT], "", (), []), self.HAT)
        self.assertEqual(choose_input([], ""), (None, None))
        self.assertEqual(choose_input([self.HAT], "webcam"), (None, None))


if __name__ == "__main__":
    unittest.main()
