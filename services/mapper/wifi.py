"""Wi-Fi fingerprints: a second opinion when the camera recognizes a place.

Which access points are visible, and how strongly, differs between rooms;
it says nothing about the position within a room (signal strength jumps by
5-10 dB when the crawler turns), so it only vetoes camera matches whose
fingerprint clearly does not fit (places.Recognizer).

Read from NetworkManager's cached scan list (`nmcli ... --rescan no`): no
scan of our own, so the connection is not disturbed, and no root needed.
BSSIDs are kept only as short hashes: the neighbours' access point
addresses do not end up on the disk.
"""
import hashlib
import math
import subprocess

NMCLI = ["nmcli", "-t", "-f", "BSSID,SIGNAL", "device", "wifi", "list", "--rescan", "no"]
MIN_APS = 3                   # fewer visible on either side: no opinion
MIN_SIMILARITY = 0.5          # below this the place is vetoed


def ap_key(bssid):
    return hashlib.sha256(bssid.lower().encode()).hexdigest()[:12]


def parse_nmcli(text):
    """{hashed bssid: signal 0..100} from `nmcli -t -f BSSID,SIGNAL` output (colons escaped as \\:)."""
    out = {}
    for line in text.splitlines():
        bssid, sep, signal = line.rpartition(":")
        bssid = bssid.replace("\\:", ":")
        if not sep or len(bssid) != 17 or not signal.strip().isdigit():
            continue
        key = ap_key(bssid)
        out[key] = max(out.get(key, 0), min(100, int(signal)))
    return out


def similarity(a, b):
    """Cosine similarity of two fingerprints, or None when either sees too few access points."""
    if not isinstance(a, dict) or not isinstance(b, dict) or len(a) < MIN_APS or len(b) < MIN_APS:
        return None
    dot = sum(v * b.get(k, 0) for k, v in a.items())
    na = math.sqrt(sum(v * v for v in a.values()))
    nb = math.sqrt(sum(v * v for v in b.values()))
    return dot / (na * nb) if na and nb else 0.0


def read(run=subprocess.run):
    """The current fingerprint, or None when nmcli is missing or fails."""
    try:
        result = run(NMCLI, capture_output=True, text=True, timeout=5)
    except (OSError, subprocess.SubprocessError):
        return None
    if result.returncode != 0:
        return None
    return parse_nmcli(result.stdout)
