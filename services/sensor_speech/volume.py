"""Capture volume of the USB microphones (ALSA mixer control "Mic"), set from the web UI.

Every USB sound card with that control gets the same percentage. The HAT's
microphone has no such control and stays as it is.
"""
import re
import subprocess

CARDS = "/proc/asound/cards"


def usb_cards(text):
    """Card numbers of the USB sound cards in /proc/asound/cards."""
    return [int(n) for n in re.findall(r"^\s*(\d+) \[[^\]]*\]: USB-Audio", text, re.M)]


def percent(text):
    """First "[NN%]" of an amixer answer, None without one."""
    m = re.search(r"\[(\d+)%\]", text or "")
    return int(m.group(1)) if m else None


def _amixer(*args):
    done = subprocess.run(["amixer", *args], capture_output=True, text=True, timeout=5)
    return done.stdout if done.returncode == 0 else ""


def sound_cards():
    """Card numbers of the USB sound cards on this machine."""
    try:
        with open(CARDS) as f:
            return usb_cards(f.read())
    except OSError:
        return []


def capture_volume(wanted=None, cards=sound_cards, amixer=_amixer):
    """Set (with `wanted`) and read the volume in percent; None without a USB microphone."""
    result = None
    for card in cards():
        try:
            if wanted is not None:
                amixer("-q", "-c", str(card), "sset", "Mic", "%d%%" % wanted, "cap")
            now = percent(amixer("-c", str(card), "sget", "Mic"))
        except (OSError, subprocess.SubprocessError):
            continue
        result = now if result is None else result
    return result
