"""Photo sets for the COLMAP reconstruction: upload, one job at a time, results.

Standard library only and no HTTP in here, so it can be tested anywhere;
reconstruct_server.py does the transport, photogrammetry.py the computing.

A set's id is 128 random bits and works as its key: whoever has it may
upload photos to this one set and download its results, nothing else. That
way the photos can be sent with curl without handing out the bearer token.
"""
import json
import os
import re
import secrets
import shutil
import subprocess
import sys
import time

MIN_PHOTOS, MAX_PHOTOS = 8, 150
MAX_PHOTO_BYTES = 30 * 1024 * 1024
MIN_FREE_BYTES = 20 * 1024 ** 3
JOB_TIMEOUT_S = 3 * 3600
ID = re.compile(r"[0-9a-f]{32}\Z")
PHOTO_NAME = re.compile(r"[A-Za-z0-9_-][A-Za-z0-9._-]{0,79}\.(jpe?g|png)\Z", re.IGNORECASE)
RESULTS = {"viewer.html": "text/html; charset=utf-8", "model.glb": "model/gltf-binary",
           "cloud.ply": "application/octet-stream", "preview.png": "image/png"}
CHUNK = 1 << 20

_SET = {"type": "string", "pattern": "^[0-9a-f]{32}$", "description": "The id create_photo_set returned."}
_NOTES = {"readOnlyHint": False, "destructiveHint": False, "idempotentHint": False, "openWorldHint": False}
TOOLS = [
    {"name": "create_photo_set",
     "description": "Start a new photo set for a COLMAP reconstruction of ONE object and get its upload address. "
                    "Best: %d to 70 sharp photos all around the object with a lot of overlap, from two heights, "
                    "same camera and zoom, nothing moving. Upload with curl, then call reconstruct_photos." % 30,
     "inputSchema": {"type": "object", "additionalProperties": False, "properties": {}},
     "annotations": _NOTES},
    {"name": "reconstruct_photos",
     "description": "Compute a closed, coloured 3D model (GLB plus web viewer) from an uploaded photo set with "
                    "COLMAP and a plane-sweep stereo step. No MASt3R involved, so its non-commercial licence does "
                    "not apply to the result. Returns at once; takes many minutes, one job at a time: ask "
                    "reconstruction_status. The first photo by name defines the front. No real-world scale.",
     "inputSchema": {"type": "object", "additionalProperties": False, "required": ["photo_set"], "properties": {
         "photo_set": _SET,
         "credit": {"type": "string", "maxLength": 500,
                    "description": "Attribution stored in the model and shown in the viewer, e.g. for CC BY photos."},
         "remove_ground": {"type": "boolean", "default": True,
                           "description": "Cut off the table or floor the object stands on."},
         "crop": {"type": "number", "minimum": 0.3, "maximum": 3, "default": 1,
                  "description": "Scales the automatically found region around the object."}}},
     "annotations": _NOTES},
    {"name": "reconstruction_status",
     "description": "Progress of a photo set; once done, the download links.",
     "inputSchema": {"type": "object", "additionalProperties": False, "required": ["photo_set"],
                     "properties": {"photo_set": _SET}},
     "annotations": dict(_NOTES, readOnlyHint=True, idempotentHint=True)},
]
TOOL_NAMES = frozenset(t["name"] for t in TOOLS)


class Refused(Exception):
    """A request that cannot be done; the message is meant for the caller."""


def write_json(path, value):
    """Atomically, because the job writes what the server reads."""
    with open(path + ".tmp", "w") as f:
        json.dump(value, f)
    os.replace(path + ".tmp", path)


def read_json(path):
    try:
        with open(path) as f:
            return json.load(f)
    except (OSError, ValueError):
        return {}


def start_job(directory):
    script = os.path.join(os.path.dirname(os.path.abspath(__file__)), "photogrammetry.py")
    with open(os.path.join(directory, "job.log"), "ab") as log:
        return subprocess.Popen([sys.executable, script, "run", directory], stdin=subprocess.DEVNULL,
                                stdout=log, stderr=subprocess.STDOUT, start_new_session=True)


def pid_alive(pid):
    try:
        os.kill(pid, 0)
    except (OSError, TypeError):
        return False
    return True


class PhotoSets:
    def __init__(self, root, start=start_job, alive=pid_alive, clock=time.time,
                 free=lambda path: shutil.disk_usage(path).free):
        self.root, self._start, self._alive, self._clock, self._free = root, start, alive, clock, free
        self._job = None                  # (id, process) started by this server
        os.makedirs(root, mode=0o700, exist_ok=True)

    def directory(self, set_id):
        if not isinstance(set_id, str) or not ID.match(set_id):
            raise Refused("Unknown photo set.")
        path = os.path.join(self.root, set_id)
        if not os.path.isdir(path):
            raise Refused("Unknown photo set.")
        return path

    def create(self):
        if self._free(self.root) < MIN_FREE_BYTES:
            raise Refused("Not enough free disk space on the workstation.")
        set_id = secrets.token_hex(16)
        os.makedirs(os.path.join(self.root, set_id, "photos"), mode=0o700)
        return set_id

    def photos(self, set_id):
        return sorted(n for n in os.listdir(os.path.join(self.directory(set_id), "photos")) if PHOTO_NAME.match(n))

    def add(self, set_id, name, length, read):
        """Store one photo; read(n) returns up to n bytes of the body."""
        directory = self.directory(set_id)
        if os.path.exists(os.path.join(directory, "status.json")):
            raise Refused("This photo set was already started; create a new one.")
        if not PHOTO_NAME.match(name):
            raise Refused("Bad file name: letters, digits, . _ - and .jpg, .jpeg or .png at the end.")
        if not 0 < length <= MAX_PHOTO_BYTES:
            raise Refused("Photo is empty or larger than %d MB." % (MAX_PHOTO_BYTES >> 20))
        have = self.photos(set_id)
        if name not in have and len(have) >= MAX_PHOTOS:
            raise Refused("At most %d photos per set." % MAX_PHOTOS)
        if self._free(self.root) < MIN_FREE_BYTES:
            raise Refused("Not enough free disk space on the workstation.")
        target = os.path.join(directory, "photos", name)
        part = os.path.join(directory, "part-" + secrets.token_hex(8))
        try:
            with open(part, "wb") as f:
                left, head = length, b""
                while left:
                    data = read(min(CHUNK, left))
                    if not data:
                        raise Refused("Upload was cut off.")
                    head = head or data[:8]
                    f.write(data)
                    left -= len(data)
            if not (head.startswith(b"\xff\xd8\xff") or head == b"\x89PNG\r\n\x1a\n"):
                raise Refused("Not a JPEG or PNG file.")
            os.replace(part, target)
        finally:
            if os.path.exists(part):
                os.remove(part)
        return len(self.photos(set_id))

    def status(self, set_id):
        """The job's status.json; a job that died without a word counts as failed."""
        directory = self.directory(set_id)
        path = os.path.join(directory, "status.json")
        state = read_json(path)
        if not state:
            return {"state": "uploading", "photos": len(self.photos(set_id))}
        if state.get("state") == "running" and not self._running(set_id, state):
            state = read_json(path)       # it may have finished between the two looks
            if state.get("state") == "running":
                state = dict(state, state="failed", error="The job stopped unexpectedly during: %s."
                                                         % state.get("step", "start"))
                write_json(path, state)
        return state

    def _running(self, set_id, state):
        if self._job and self._job[0] == set_id:
            return self._job[1].poll() is None
        return self._alive(state.get("pid"))      # started before this server was restarted

    def busy(self):
        for name in os.listdir(self.root):
            if ID.match(name) and read_json(os.path.join(self.root, name, "status.json")).get("state") == "running":
                if self.status(name).get("state") == "running":
                    return name
        return None

    def start(self, set_id, credit="", remove_ground=True, crop=1.0):
        directory = self.directory(set_id)
        state = self.status(set_id)
        if state["state"] in ("running", "done"):
            raise Refused("This photo set is already %s." % state["state"])
        count = len(self.photos(set_id))
        if count < MIN_PHOTOS:
            raise Refused("Only %d photos uploaded, at least %d are needed." % (count, MIN_PHOTOS))
        if self.busy():
            raise Refused("Another reconstruction is running; try again when it is done.")
        write_json(os.path.join(directory, "options.json"),
                   {"credit": credit, "remove_ground": remove_ground, "crop": crop})
        state = {"state": "running", "step": "starting", "photos": count, "started": self._clock()}
        write_json(os.path.join(directory, "status.json"), state)
        try:
            self._job = (set_id, self._start(directory))
        except OSError:
            write_json(os.path.join(directory, "status.json"), dict(state, state="failed", error="Could not start."))
            raise Refused("The job could not be started.")
        return count

    def result(self, set_id, name):
        """Path and content type of a finished result file."""
        path = os.path.join(self.directory(set_id), "out", name)
        if name not in RESULTS or self.status(set_id)["state"] != "done" or not os.path.isfile(path):
            raise Refused("No such result.")
        return path, RESULTS[name]


class PhotoTools:
    """The three MCP tools: call(name, arguments, base_url) -> (text, is_error)."""

    def __init__(self, sets):
        self.sets = sets

    def call(self, name, args, base_url):
        try:
            return self._call(name, self._checked(name, args), base_url), False
        except Refused as e:
            return str(e), True

    @staticmethod
    def _checked(name, args):
        schema = next(t for t in TOOLS if t["name"] == name)["inputSchema"]
        if not isinstance(args, dict) or set(args) - set(schema["properties"]):
            raise Refused("Invalid arguments: unknown field.")
        if any(k not in args for k in schema.get("required", ())):
            raise Refused("Invalid arguments: photo_set is missing.")
        if not isinstance(args.get("credit", ""), str) or len(args.get("credit", "")) > 500:
            raise Refused("Invalid arguments: credit must be text of at most 500 characters.")
        if not isinstance(args.get("remove_ground", True), bool):
            raise Refused("Invalid arguments: remove_ground must be true or false.")
        crop = args.get("crop", 1)
        if isinstance(crop, bool) or not isinstance(crop, (int, float)) or not 0.3 <= crop <= 3:
            raise Refused("Invalid arguments: crop must be a number from 0.3 to 3.")
        return args

    def _call(self, name, args, base_url):
        if name == "create_photo_set":
            set_id = self.sets.create()
            url = "%s/upload/%s/" % (base_url, set_id)
            return ("Photo set %s created. Upload %d to %d JPEG or PNG photos, one request each, for example:\n"
                    "for f in *.jpg; do curl -sSf -T \"$f\" %s; done\n"
                    "The address works without a token, so treat it as a secret. Then call reconstruct_photos."
                    % (set_id, MIN_PHOTOS, MAX_PHOTOS, url))
        set_id = args["photo_set"]
        if name == "reconstruct_photos":
            count = self.sets.start(set_id, args.get("credit", ""), args.get("remove_ground", True),
                                    float(args.get("crop", 1)))
            return "Started with %d photos. This takes many minutes; ask reconstruction_status." % count
        state = self.sets.status(set_id)
        if state["state"] == "uploading":
            return "Not started yet, %d photos uploaded." % state["photos"]
        if state["state"] == "failed":
            raise Refused("Reconstruction failed. %s" % state.get("error", ""))
        if state["state"] == "running":
            of = " (%d of %d)" % (state["done"], state["total"]) if state.get("total") else ""
            return "Running for %d min, step: %s%s." % ((time.time() - state["started"]) / 60, state["step"], of)
        links = "\n".join("%s/files/%s/%s" % (base_url, set_id, n) for n in RESULTS)
        return "Done: %s\n%s" % (state.get("summary", ""), links)
