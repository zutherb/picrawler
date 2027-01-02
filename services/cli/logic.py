"""Pure parts of the picrawler command line tool: no MQTT, no terminal.

Facts collects the latest message per topic; render_status() turns facts,
service states and system info into lines; Drive maps keys to the stick
position the arbiter reads from remote/state (the same path as the web
remote, so manual control, the safety stop and the body interlock apply).
"""
import os
import time

SENSORS = ("ultrasonic", "gamepad", "speech", "hat", "imu", "current")
ACTIONS = ("stand", "sit", "fold", "wave", "dance", "push up", "look left", "look right", "look up", "look down",
           "nod", "shake head", "excited")            # arbiter Manual.REMOTE_ACTIONS
FRESH_S = 15.0                    # a status older than this counts as stale

COLORS = {"ok": "\033[32m", "warn": "\033[33m", "bad": "\033[31m", "unknown": "\033[2m", "dim": "\033[2m",
          "bold": "\033[1m", "mark": "\033[1;7m"}
RESET = "\033[0m"


def paint(text, level, color=True):
    return "%s%s%s" % (COLORS[level], text, RESET) if color and level in COLORS else text


def unit_for(name, units=()):
    """'body' -> picrawler-body.service, 'hat' -> picrawler-sensor@hat.service; full names pass."""
    if name.endswith(".service"):
        return name
    candidates = ("picrawler-%s.service" % name, "picrawler-sensor@%s.service" % name)
    for unit in candidates:
        if unit in units:
            return unit
    return candidates[1] if name in SENSORS else candidates[0]


def short_unit(unit):
    return unit.replace("picrawler-", "").replace("sensor@", "").replace(".service", "")


class Facts:
    """Latest payload per topic suffix with its receipt time ({suffix: (payload, received)},
    the format services/web/hardware.assess() expects)."""

    def __init__(self, wall=time.time):
        self.wall = wall
        self.latest = {}

    def on_message(self, suffix, payload, retain=False):
        if isinstance(payload, dict):
            self.latest[suffix] = (payload, self.wall())

    def get(self, suffix):
        item = self.latest.get(suffix)
        return item[0] if item else None

    def age(self, suffix, now=None):
        item = self.latest.get(suffix)
        if not item:
            return None
        ts = item[0].get("ts")
        sent = ts if isinstance(ts, (int, float)) and not isinstance(ts, bool) else item[1]
        return max(0.0, (now or self.wall()) - sent)

    def statuses(self):
        """{name: payload} of every service status topic ("status" is the body)."""
        found = {}
        for suffix, (payload, _) in self.latest.items():
            if suffix == "status":
                found["body"] = payload
            elif suffix.endswith("/status"):
                found[suffix[:-len("/status")].replace("sensor/", "")] = payload
        return found


def duration(seconds):
    if seconds is None:
        return "?"
    seconds = int(seconds)
    if seconds < 90:
        return "%ds" % seconds
    if seconds < 3600:
        return "%dm" % (seconds // 60)
    if seconds < 172800:
        return "%dh%02d" % (seconds // 3600, seconds % 3600 // 60)
    return "%dd" % (seconds // 86400)


def battery_line(facts, color=True):
    b = facts.get("state/battery")
    if b is None:
        return paint("no reading", "unknown", color)
    if not b.get("present"):
        return paint("not detected (no battery, or the HAT is not powered)", "bad", color)
    level = b.get("level", "ok")
    text = "%.2f V" % b["voltage"] if isinstance(b.get("voltage"), (int, float)) else "? V"
    if b.get("percent") is not None:
        text += "  %s %%" % b["percent"]
    return paint(text + ("" if level == "ok" else "  (%s)" % level), {"ok": "ok", "low": "warn"}.get(level, "bad"),
                 color)


def current_text(reading):
    """One line of `picrawler current`, also behind the battery in `picrawler status`."""
    a, watts = reading.get("a"), reading.get("w")
    text = "%5.2f A" % abs(a) + ("  %4.1f W" % abs(watts) if watts is not None else "")
    if a < 0:
        return text + "  charging, %.0f mAh in" % reading.get("in_mah", 0)
    return text + "  peak %.2f A, %.0f mAh used" % (reading.get("a_max", a), reading.get("out_mah", 0)) \
        + ("  MORE than the module can measure" if reading.get("over") else "")


def current_line(facts, color=True):
    """What the battery delivers, or None: this robot has no current sensor."""
    reading, age = facts.get("sensor/current/reading"), facts.age("sensor/current/reading")
    if (facts.get("sensor/current/status") or {}).get("status") != "online" or reading is None or age > FRESH_S \
            or not isinstance(reading.get("a"), (int, float)):
        return None
    return paint(current_text(reading).strip(), "bad" if reading.get("over") else "ok", color)


def motion_line(facts, color=True):
    body = facts.get("status")
    if body is None or body.get("status") != "online":
        return paint("body offline", "bad", color)
    motion = facts.get("state/motion") or {}
    state = motion.get("status") or "idle"
    name = motion.get("name")
    text = "%s%s" % (state, " %s" % name if name and state == "running" else "")
    if motion.get("priority") and state == "running":
        text += " (%s)" % motion["priority"]
    if motion.get("queue_len"):
        text += ", %d queued" % motion["queue_len"]
    if motion.get("error"):
        text += "  " + paint(str(motion["error"])[:80], "warn", color)
    return text


def mic_line(facts, now, color=True):
    level = facts.get("sensor/speech/level")
    speech = facts.get("sensor/speech/status") or {}
    if speech.get("status") != "online":
        return paint("speech sensor offline", "warn", color)
    age = facts.age("sensor/speech/level", now)
    if level is None or age is None or age > 5:
        return paint("no audio from the microphone", "bad", color)
    parts = ["%.0f dBFS" % level["rms_db"] if isinstance(level.get("rms_db"), (int, float)) else "? dBFS"]
    if isinstance(level.get("threshold_db"), (int, float)):
        parts.append("speech above %.0f" % level["threshold_db"])
    if level.get("muted"):
        parts.append("muted (robot speaking)")
    if speech.get("recording"):
        parts.append("archiving")
    return " · ".join(parts)


def network_lines(interfaces, color=True):
    """interfaces: [(name, address or None, extra or None)]."""
    if not interfaces:
        return [paint("no network interface with an address", "bad", color)]
    return ["%-6s %s%s" % (name, addr or paint("no address", "warn", color), "  " + extra if extra else "")
            for name, addr, extra in interfaces]


def fan_text(fan, color=True):
    """'49 % 3100 rpm'; a fan driven but standing still is flagged; '' without a fan."""
    if not fan:
        return ""
    pct, rpm = fan.get("percent"), fan.get("rpm")
    parts = []
    if pct is not None:
        parts.append("off" if pct == 0 else "%d %%" % pct)
    if rpm is not None and (pct is None or pct > 0 or rpm > 0):
        text = "%d rpm" % rpm
        parts.append(paint(text, "warn", color) if rpm == 0 and pct else text)
    return " ".join(parts)


def render_status(facts, services, info, components, interfaces, now=None, color=True, prefix="crawler/1/"):
    """Lines of `picrawler status`.

    services: [{unit, active, sub, since}] (web System.services()),
    info: System.info() dict, components: hardware.assess() result.
    """
    now = now or time.time()
    out = []
    head = "PiCrawler %s" % prefix.rstrip("/")
    if info.get("uptime_s") is not None:
        head += "   up %s" % duration(info["uptime_s"])
    if info.get("cpu_temp_c") is not None:
        temp = info["cpu_temp_c"]
        head += "   CPU %s" % paint("%.0f °C" % temp, "bad" if temp >= 80 else "warn" if temp >= 70 else "ok", color)
    if info.get("cpu_percent") is not None:
        head += " %.0f %%" % info["cpu_percent"]
    fan = fan_text(info.get("fan"), color)
    if fan:
        head += "   fan " + fan
    throttled = info.get("throttled") or {}
    if throttled.get("under_voltage"):
        head += "   " + paint("UNDER-VOLTAGE", "bad", color)
    elif throttled.get("under_voltage_since_boot"):
        head += "   " + paint("under-voltage since boot", "warn", color)
    power = facts.get("state/power") or {}
    if power.get("events"):
        head += "   " + paint("%d supply dips" % power["events"], "warn", color)
    out.append(paint(head, "bold", color))
    out.append("")
    rows = [("Battery", battery_line(facts, color)), ("Motion", motion_line(facts, color))]
    current = current_line(facts, color)
    if current:
        rows.insert(1, ("Current", current))
    board = (facts.get("state/battery") or {}).get("board")
    if board:
        rows.insert(0, ("Board", {"robot_hat": "Robot HAT", "fusion_hat": "Fusion HAT+"}.get(board, board)))
    distance = facts.get("sensor/ultrasonic/distance")
    if distance is not None:
        cm = distance.get("cm")
        rows.append(("Distance", "%.0f cm" % cm if isinstance(cm, (int, float)) else "no echo"))
    agent = facts.get("agent/status")
    if agent:
        text = agent.get("status", "?")
        if agent.get("busy"):
            text += " · busy"
        if agent.get("mission"):
            text += " · mission %s" % agent["mission"]
        rows.append(("Agent", text))
    rows.append(("Mic", mic_line(facts, now, color)))
    for label, text in rows:
        out.append("%-10s %s" % (label, text))
    nets = network_lines(interfaces, color)
    out.append("%-10s %s" % ("Network", nets[0]))
    out += ["%-10s %s" % ("", line) for line in nets[1:]]
    out.append("")

    out.append(paint("Services", "bold", color))
    statuses = facts.statuses()
    for svc in services:
        name = short_unit(svc["unit"])
        active = svc.get("active", "unknown")
        level = "ok" if active == "active" else "warn" if active in ("activating", "reloading") else "bad"
        mqtt = statuses.get(name)
        note = ""
        if mqtt and mqtt.get("status") == "absent":
            note = "  " + paint("no hardware connected", "dim", color)
        elif mqtt and mqtt.get("status") not in (None, "online", "running"):
            note = "  mqtt: %s" % mqtt.get("status")
        if mqtt and mqtt.get("error"):
            note += "  " + paint(str(mqtt["error"])[:80], "warn", color)
        out.append("  %s %-12s %s%s" % (paint("●", level, color), name, active if active != "active" else "", note))
    out.append("")

    out.append(paint("Hardware", "bold", color))
    marks = {"ok": "✓", "warn": "!", "bad": "✗", "unknown": "?"}
    for c in components:
        out.append("  %s %-20s %s" % (paint(marks.get(c["status"], "?"), c["status"], color), c["name"], c["detail"]))
    return out


class Drive:
    """Latched keyboard driving: a direction key keeps the robot walking
    until space (stop) or x (center). The CLI sends the stick every tick;
    when it stops sending (quit, SSH lost), the arbiter centers after 1 s."""

    KEYS = {"w": (0.0, -1.0), "up": (0.0, -1.0), "s": (0.0, 1.0), "down": (0.0, 1.0),
            "a": (-1.0, 0.0), "left": (-1.0, 0.0), "d": (1.0, 0.0), "right": (1.0, 0.0)}
    NAMES = {(0.0, -1.0): "forward", (0.0, 1.0): "backward", (-1.0, 0.0): "turn left", (1.0, 0.0): "turn right",
             (0.0, 0.0): "stopped"}
    ACTION_KEYS = {"1": "stand", "2": "sit", "3": "wave", "4": "dance", "5": "nod", "6": "shake head",
                   "7": "look left", "8": "look right", "9": "look up", "0": "look down"}

    def __init__(self, speed=70):
        self.stick = (0.0, 0.0)
        self.speed = speed

    def key(self, key):
        """Returns (event, value): ("move", None), ("stop", None), ("action", name),
        ("speed", n), ("quit", None) or (None, None) for unknown keys."""
        key = key.lower() if len(key) == 1 else key
        if key in self.KEYS:
            self.stick = self.KEYS[key]
            return "move", None
        if key in (" ", "space"):
            self.stick = (0.0, 0.0)
            return "stop", None
        if key == "x":
            self.stick = (0.0, 0.0)
            return "move", None
        if key in ("+", "="):
            self.speed = min(100, self.speed + 10)
            return "speed", self.speed
        if key in ("-", "_"):
            self.speed = max(10, self.speed - 10)
            return "speed", self.speed
        if key in self.ACTION_KEYS:
            self.stick = (0.0, 0.0)
            return "action", self.ACTION_KEYS[key]
        if key in ("q", "esc", "ctrl-c"):
            self.stick = (0.0, 0.0)
            return "quit", None
        return None, None

    @property
    def direction(self):
        return self.NAMES.get(self.stick, "?")

    def payload(self, user, wall=time.time, action=None):
        payload = {"x": self.stick[0], "y": self.stick[1], "speed": self.speed, "user": user, "ts": wall()}
        if action:
            payload["action"] = action
        return payload


def cli_user():
    """'cli:<login>' as the source in remote/state, cmd/stop and agent/ask."""
    name = os.environ.get("SUDO_USER") or os.environ.get("USER") or "?"
    return "cli:%s" % name[:24]


def reply_for(payload, user):
    """True if an agent/reply answers a question this CLI user asked."""
    return isinstance(payload, dict) and payload.get("source") == user and not payload.get("partial")
