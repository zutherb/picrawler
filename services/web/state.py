"""What the web UI knows about the robot, fed from MQTT.

Transport-agnostic: on_message() takes MQTT messages, tick() runs
periodically, push(event, data) sends to all browsers (SSE). Everything
runs on the web server's event loop thread.
"""
import collections
import time

LOGGED_EVENTS = ("event/stop", "event/watchdog", "event/rejected", "event/battery", "event/power")
# Also in the event log (label in brackets): arbiter refusals [rejected], mission
# ends [mission], MCP calls and lockouts [mcp], services going on- or offline
# [service], someone taking over by gamepad or web remote [manual], power-off
# by button [power], sentences with the wake word [speech]. Not stored: room talk, camera frames, raw MQTT traffic.
MANUAL_GAP_S = 10.0               # input after this long a pause counts as a new takeover
STICK_THRESHOLD = 0.5
# Latest payload and receipt time of these, for the hardware check (services/web/hardware.py).
HARDWARE_TOPICS = ("status", "state/battery", "sensor/ultrasonic/status", "sensor/ultrasonic/distance",
                   "sensor/vision/status", "sensor/gamepad/status", "sensor/speech/status", "voice/status",
                   "display/status", "display/frame", "sensor/imu/status", "sensor/imu/attitude",
                   "sensor/current/status", "sensor/current/reading")
WAKE_TEXT_S = 20.0                # a sentence with the wake word is recognized by then
PRUNE_EVERY_S = 3600.0
MIC_KEEP = 120                    # sensor/speech/level messages kept (about 2 min at 1 Hz)
CURRENT_KEEP = 300                # sensor/current/reading messages kept (1 min at 5 Hz)
IMU_PUSH_S = 0.2                  # sensor/imu/attitude to the browser (System tab compass) at most 5 Hz


class LiveState:

    def __init__(self, store, tracker, push, wall=time.time):
        self.store = store
        self.tracker = tracker
        self.push = push
        self._wall = wall
        self.snapshot = {
            "body": None, "motion": None, "arbiter": None, "vision": None,
            "sensors": {}, "gamepad": None, "distance_cm": None, "agent": None, "voice": None, "battery": None,
            "gait": None, "imprint": None,
        }
        self.vision_mode = "detect"
        self.display_frame = None         # latest OLED picture (display/frame)
        self.local_map = None             # latest scan (map/local)
        self.world_map = None             # live map while moving (map/world)
        self.room_map = None              # the last explored room (map/room)
        self.rooms = None                 # named rooms and the current one (map/rooms)
        self.facts = {}                   # suffix -> (payload, received), HARDWARE_TOPICS only
        self.mic_levels = collections.deque(maxlen=MIC_KEEP)   # (received, sensor/speech/level)
        self.current_readings = collections.deque(maxlen=CURRENT_KEEP)    # (received, sensor/current/reading)
        self.on_detections = None         # also handed every detection (recorder box track)
        self.on_pose = None               # also handed every pose and gesture (recorder pose track)
        self.on_gesture = None
        self.on_map = None                # also handed every map/local (recorder map track)
        self._dirty = True
        self._last_prune = None
        self._services = {}               # service name -> last status string
        self._manual_at = {}              # "gamepad" / remote user -> wall time of the last input
        self._imu_pushed = 0.0
        self._wake_at = None              # wake word heard, its sentence not yet

    # --- incoming ---

    def on_message(self, suffix, payload, retain=False):
        if not isinstance(payload, dict):
            return
        if suffix in HARDWARE_TOPICS:
            self.facts[suffix] = (payload, self._wall())
        self._watch_service(suffix, payload, retain)
        if suffix == "status":
            self._set("body", payload)
        elif suffix == "state/motion":
            self._set("motion", payload)
        elif suffix == "state/battery":
            self._set("battery", payload)
        elif suffix == "state/gait":
            self._set("gait", payload)
        elif suffix == "arbiter/status":
            self._set("arbiter", payload)
        elif suffix == "agent/status":
            self._set("agent", payload)
        elif suffix == "voice/status":
            self._set("voice", payload)
        elif suffix == "display/frame":
            self.display_frame = payload
            self.push("display", payload)
        elif suffix == "sensor/imu/attitude":
            now = self._wall()
            if now - self._imu_pushed >= IMU_PUSH_S:
                self._imu_pushed = now
                self.push("imu", payload)
        elif suffix == "map/world":
            self.world_map = payload
            self.push("world", payload)
        elif suffix == "map/room":
            self.room_map = payload
            self.push("room", payload)
        elif suffix == "map/rooms":
            self.rooms = payload
            self.push("rooms", payload)
        elif suffix == "map/local":
            self.local_map = payload
            self.push("map", payload)
            if self.on_map:
                self.on_map(payload)
        elif suffix == "sensor/speech/wake" and not retain:
            self._wake_at = self._wall()
        elif suffix == "sensor/speech/text" and not retain:
            self._log_speech(payload)
        elif suffix == "agent/reply" and not retain and not payload.get("partial"):
            self._log_agent(payload)
        elif suffix == "sensor/vision/status":
            self._set("vision", payload)
            self.vision_mode = payload.get("mode", self.vision_mode)
            if payload.get("status") != "online" or payload.get("mode") != "detect":
                self._handle(self.tracker.close_all())
        elif suffix == "sensor/vision/imprint":
            self._set("imprint", payload)
        elif suffix in ("sensor/vision/depth", "sensor/ultrasonic/grid"):       # the grid: a real ToF sensor
            if not retain:
                payload = dict(payload, sensor="tof", status="ok") if suffix.endswith("grid") else payload
                self.push("depth", payload)
        elif suffix == "sensor/vision/detections":
            if retain:
                return
            self.push("detections", payload)
            if self.on_detections:
                self.on_detections(payload)
            self._handle(self.tracker.feed(payload.get("objects"), self._wall(), self.vision_mode))
        elif suffix == "sensor/vision/pose":
            if not retain:
                self.push("pose", payload)
                if self.on_pose:
                    self.on_pose(payload)
        elif suffix == "sensor/gamepad/state":
            self.snapshot["gamepad"] = payload
            self.push("gamepad", payload)
            if not retain:
                self._watch_manual("gamepad", payload, "gamepad took over")
        elif suffix == "remote/state" and not retain:
            user = str(payload.get("user") or "?")[:32]
            self._watch_manual("remote:" + user, payload, "web remote by %s" % user)
        elif suffix == "arbiter/rejected" and not retain:
            self._log("rejected", "arbiter: %s" % str(payload.get("reason", ""))[:200], payload.get("ts"))
        elif suffix == "arbiter/gesture" and not retain:
            gesture = str(payload.get("gesture", "?"))[:32]
            if payload.get("action"):
                detail = "%s → %s" % (gesture, str(payload["action"])[:32])
            else:
                detail = "%s (no action: %s)" % (gesture, str(payload.get("reason", "?"))[:64])
            self._log("gesture", detail, payload.get("ts"))
            self.push("gesture", payload)
            if self.on_gesture:
                self.on_gesture(payload)
        elif suffix == "agent/body" and not retain:
            event = str(payload.get("event", "?"))[:16]
            extra = payload.get("side") or payload.get("posture") or payload.get("arm") or ""
            self._log("gesture", "%s %s" % (event, str(extra)[:16]) if extra else event, payload.get("ts"))
        elif suffix == "agent/alert" and not retain:
            self._log("alert", str(payload.get("kind", "?"))[:32], payload.get("ts"))
            self.push("alert", payload)
        elif suffix == "agent/mission" and not retain:
            self._log_mission(payload)
        elif suffix == "mcp/event" and not retain:
            self._log_mcp(payload)
        elif suffix == "power/state" and not retain and payload.get("state") == "poweroff":
            self._log("power", "powering off (button)", payload.get("ts"))
        elif suffix == "sensor/speech/level":
            if not retain:
                self.mic_levels.append((self._wall(), payload))
        elif suffix == "sensor/current/reading":
            if not retain:
                self.current_readings.append((self._wall(), payload))
        elif suffix == "sensor/ultrasonic/distance":
            if self.snapshot["distance_cm"] != payload.get("cm"):
                self.snapshot["distance_cm"] = payload.get("cm")
                self._dirty = True
        elif suffix.startswith("sensor/") and suffix.endswith("/status"):
            self.snapshot["sensors"][suffix.split("/")[1]] = payload
            self._dirty = True
        elif suffix in LOGGED_EVENTS and not retain:
            self._log_event(suffix.split("/", 1)[1], payload)

    def features(self):
        """What this robot has, for the pages: they leave out the rest. A service that was seen once
        counts, online or not: what is broken has to stay visible. The broker keeps its last status."""
        s, seen = self.snapshot, self._services
        vision, body, gait = s["vision"] or {}, s["body"] or {}, s["gait"] or {}
        return {
            "board": (s["battery"] or {}).get("board"),
            "gamepad": "gamepad" in seen,
            "speech": "speech" in seen,
            "vision": "vision" in seen,
            "agent": "agent" in seen,
            "distance": "ultrasonic" in seen,
            "map": "mapper" in seen or self.local_map is not None or self.world_map is not None,
            "gait": len(gait.get("gaits") or ()) != 1,         # one gait: nothing to choose
            "pose": vision.get("pose", True),
            "faces": bool(vision.get("blur_faces") or vision.get("face_network", True)),
            "imprint": bool((s["imprint"] or {}).get("available")) or vision.get("status") == "offline",
            "actions": body.get("actions"),                    # None: an older body, unknown
        }

    def _set(self, key, payload):
        self.snapshot[key] = payload
        self._dirty = True

    def recent_mic(self, seconds):
        """sensor/speech/level payloads received in the last `seconds`."""
        since = self._wall() - seconds
        return [payload for received, payload in self.mic_levels if received > since]

    def recent_current(self, seconds):
        """sensor/current/reading payloads received in the last `seconds`."""
        since = self._wall() - seconds
        return [payload for received, payload in self.current_readings if received > since]

    def _log(self, label, detail, ts=None):
        ts = ts if isinstance(ts, (int, float)) and not isinstance(ts, bool) else self._wall()
        row_id = self.store.add_event(label, detail, ts)
        self.push("log", {"id": row_id, "kind": "event", "label": label, "start": ts, "end": None,
                          "max_score": None, "max_count": None, "mode": None, "detail": detail})

    def _watch_service(self, suffix, payload, retain):
        """Log a service going on- or offline; retained states at start-up are only noted."""
        if suffix != "status" and not suffix.endswith("/status"):
            return
        name = "body" if suffix == "status" else suffix[:-len("/status")].replace("sensor/", "", 1)
        state = payload.get("status")
        if name == "web" or not isinstance(state, str):
            return
        before = self._services.get(name)
        self._services[name] = state
        if not retain and before != state:
            self._log("service", "%s %s" % (name, state[:32]), payload.get("ts"))

    def _watch_manual(self, source, payload, text):
        x, y = payload.get("x", 0), payload.get("y", 0)
        stick = [abs(v) for v in (x, y) if isinstance(v, (int, float)) and not isinstance(v, bool)]
        buttons = payload.get("buttons")
        if not (any(v >= STICK_THRESHOLD for v in stick) or payload.get("action")
                or (isinstance(buttons, list) and buttons)):
            return
        now = self._wall()
        last = self._manual_at.get(source)
        self._manual_at[source] = now
        if last is None or now - last > MANUAL_GAP_S:
            self._log("manual", text, now)

    def _log_mission(self, payload):
        if payload.get("event") != "ended":
            return                        # the start shows as the agent's reply
        name = str(payload.get("mission", "?"))[:32]
        if payload.get("label"):
            name += " (%s)" % str(payload["label"])[:32]
        detail = "%s: %s" % (name, str(payload.get("status", "?"))[:16])
        if payload.get("reason"):
            detail += " – %s" % str(payload["reason"])[:200]
        steps, seconds = payload.get("steps"), payload.get("seconds")
        if isinstance(steps, int) and isinstance(seconds, (int, float)):
            detail += " (%d steps, %.0f s)" % (steps, seconds)
        self._log("mission", detail, payload.get("ts"))

    def _log_mcp(self, payload):
        kind, client, tool = payload.get("kind"), str(payload.get("client", "?"))[:32], str(payload.get("tool", "?"))[:32]
        if kind == "call":
            args = payload.get("args") if isinstance(payload.get("args"), dict) else {}
            call = "%s(%s)" % (tool, ", ".join("%s=%s" % (k, v) for k, v in list(args.items())[:4]))
            detail = "%s: %s → %s" % (client, call[:120], str(payload.get("result", ""))[:200])
            if payload.get("error"):
                detail += " [error]"
        elif kind == "denied":
            detail = "%s: %s denied (scope %s)" % (client, tool, str(payload.get("scope", "?"))[:16])
        elif kind == "lockout":
            detail = "lockout of %s after bad tokens" % str(payload.get("address", "?"))[:64]
        else:
            return
        self._log("mcp", detail, payload.get("ts"))

    def _log_event(self, kind, payload):
        if kind == "stop":
            detail = payload.get("reason") or "manual"
            if payload.get("sit"):
                detail += ", sit down"
        elif kind == "rejected":
            detail = "%s: %s" % (payload.get("topic", "?"), payload.get("reason", ""))
        else:
            detail = str(payload.get("message", ""))
        self._log(kind, detail, payload.get("ts"))

    def _log_speech(self, payload):
        """What was understood of a sentence with the wake word. Everything else
        is room talk and never stored; a command after a bare wake word shows up
        with the agent's answer."""
        text = str(payload.get("text") or "")[:200]
        if payload.get("wake") is not True and not any(w.startswith("robot") for w in text.lower().split()[:3]):
            return
        self._wake_at = None
        mic = payload.get("mic")
        self._log("speech", "heard: %s%s" % (text, " [%s]" % str(mic)[:16] if mic else ""), payload.get("ts"))

    def _log_agent(self, payload):
        # Only requests the agent acted on; plain room talk is never stored.
        request, reply = str(payload.get("request", ""))[:200], str(payload.get("text", ""))[:300]
        detail = "%s → %s" % (request, reply)
        if payload.get("brain"):
            detail += " [%s%s]" % (payload["brain"], ", %.1f s" % payload["seconds"]
                                   if isinstance(payload.get("seconds"), (int, float)) else "")
        ts = payload.get("ts") if isinstance(payload.get("ts"), (int, float)) else self._wall()
        row_id = self.store.add_event("agent", detail, ts)
        row = {"id": row_id, "kind": "event", "label": "agent", "start": ts, "end": None, "max_score": None,
               "max_count": None, "mode": None, "detail": detail}
        self.push("log", row)
        self.push("agent", payload)

    def _handle(self, events):
        for what, sighting in events:
            if what == "start":
                self.store.add_sighting(sighting)
            else:
                self.store.finish_sighting(sighting)
            self.push("log", sighting.as_dict())

    # --- periodic ---

    def tick(self):
        now = self._wall()
        self._handle(self.tracker.expire(now))
        if self._wake_at is not None and now - self._wake_at >= WAKE_TEXT_S:
            self._log("speech", "wake word heard, but no words understood", self._wake_at)
            self._wake_at = None
        if self._last_prune is None or now - self._last_prune >= PRUNE_EVERY_S:
            self._last_prune = now
            self.store.prune()
        if self._dirty:
            self._dirty = False
            self.snapshot["features"] = self.features()
            self.push("status", self.snapshot)
