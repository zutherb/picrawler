"""What the mapper keeps across restarts: learned step length, map, places.

One JSON file, written atomically (temporary file + rename). It lives in
the state directory on the NVMe (deploy/ansible storage role: bind mount of
/var/lib/picrawler). With `require_mount` set, nothing is read or written
unless that path is a mount point: when the NVMe is missing the bind mount
is absent and the directory underneath is on the SD card, which must not
get the writes.
"""
import json
import os

VERSION = 1


class MapperStore:
    def __init__(self, path, require_mount=None, ismount=os.path.ismount):
        self.path = path
        self.require_mount = require_mount
        self._ismount = ismount
        self.error = None

    def available(self):
        if self.require_mount and not self._ismount(self.require_mount):
            self.error = "%s is not mounted (NVMe missing?), not saving" % self.require_mount
            return False
        self.error = None
        return True

    def load(self):
        """The saved state as a dict, or {} (nothing saved, unreadable, or not available)."""
        if not self.path or not self.available():
            return {}
        try:
            with open(self.path, encoding="utf-8") as f:
                data = json.load(f)
        except FileNotFoundError:
            return {}
        except (OSError, ValueError) as e:
            self.error = "could not read %s: %s" % (self.path, e)
            return {}
        if not isinstance(data, dict) or data.get("version") != VERSION:
            return {}
        return data

    def save(self, data):
        """True when written."""
        if not self.path or not self.available():
            return False
        tmp = self.path + ".tmp"
        try:
            os.makedirs(os.path.dirname(self.path) or ".", exist_ok=True)
            with open(tmp, "w", encoding="utf-8") as f:
                json.dump(dict(data, version=VERSION), f, separators=(",", ":"))
            os.replace(tmp, self.path)
        except OSError as e:
            self.error = "could not write %s: %s" % (self.path, e)
            return False
        return True
