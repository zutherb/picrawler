"""MQTT <-> MotionExecutor glue, with validation and watchdog.

Transport-agnostic: the caller feeds messages in via on_message() and
calls tick() periodically; outgoing messages go through publish().
See docs/target-architecture.md, sections 4 and 5.
"""
import collections
import dataclasses
import statistics
import time

from picrawler.executor import Command, Priority
from services.body.battery import BatteryMonitor, RuntimeEstimator, SagGuard
from services.body.crooked import Crooked
from services.body.drive import DRIVE
from services.mapper.store import MapperStore
from services.body.power import PowerWatch
from services.common import schema

PRIORITY = {"goal": Priority.GOAL, "reflex": Priority.REFLEX}
COMMAND_TOPICS = ("cmd/action", "cmd/frame", "cmd/drive", "cmd/stop", "cmd/heartbeat")
GAIT_TOPIC = "config/gait"                # retained {"gait": "auto" | "classic" | "policy" | "trot" | "climb"} (services/body/walker.py)
CLIMB = "climb"                           # classic frames for a low edge: slow, obstacle stop only close by; a gait, and an action in every gait
IMU_TOPIC = "sensor/imu/attitude"
WALKS = ("forward", "backward", "turn left", "turn right", CLIMB, DRIVE)
DRIVE_TURNS = 0.3                         # share of the full turn rate that counts as turning away
LOW_BLOCKED_ACTIONS = ("dance", "push up", "excited")


class Interlock:
    """Obstacle interlock in the body itself, independent of the arbiter.

    The arbiter's obstacle rule is the configurable behaviour; this is the
    backstop that needs no other process: below min_cm (median of the last
    readings) a running forward action is stopped and new ones are refused.
    Only fresh readings count; without a sensor nothing is blocked.

    At an angle to a surface the sensor loses the direct echo and hears one
    that took a detour: standing still in front of a box, 15 cm became 29 cm
    and 13 cm became 36 cm (on the robot, 2026-12-24). So once something was
    near, a reading up to CLEAR_CM does not clear the way; a farther one or
    a turn or a step back does.

    climbing: the ultrasonic also hears a door sill (14 mm high, 9-13 cm away,
    on the robot 2026-12-28), which stopped the robot in front of it. Then
    climb_cm counts instead of min_cm: closer than that the sill is below the
    sensor's cone, a wall is not.
    """

    CLEAR_CM = 60.0
    MOVES_AWAY = ("backward", "turn left", "turn right")

    def __init__(self, cfg, mono):
        self.enabled = cfg.get("enabled", True)
        self.topic = cfg.get("topic", "sensor/ultrasonic/distance")
        self.field = cfg.get("field", "cm")
        self.min_cm = cfg.get("min_cm", 15.0)
        self.climb_cm = min(self.min_cm, cfg.get("climb_cm", 8.0))
        self.climbing = False
        self.clear_cm = cfg.get("clear_cm", self.CLEAR_CM)      # for a sensor without the ultrasonic's detours
        self.stale_s = cfg.get("stale_s", 1.0)
        self.actions = tuple(cfg.get("actions", ("forward",)))
        self.window = collections.deque(maxlen=cfg.get("median_of", 3))
        self._mono = mono
        self._last = None
        self._near = None                        # last distance below min_cm, until the way is clear

    def climb(self, on):
        if on != self.climbing:
            self.climbing, self._near = on, None

    def limit(self):
        return self.climb_cm if self.climbing else self.min_cm

    def feed(self, payload):
        value = payload.get(self.field) if isinstance(payload, dict) else None
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            return
        if self._last is not None and self._mono() - self._last > self.stale_s:
            self.window.clear()                  # old readings must not mix with new ones
        self.window.append(value)
        self._last = self._mono()
        cm = self.distance()
        if cm is not None and cm < self.limit():
            self._near = cm
        elif cm is not None and self._near is not None and cm > self.clear_cm:
            self._near = None

    def moved_away(self):
        """The robot turns or walks back: what was near no longer counts."""
        self._near = None

    def distance(self):
        """Median distance if fresh and complete, else None. Also called
        from the executor thread (policy gait): reads a copy of the window."""
        if self._last is None or self._mono() - self._last > self.stale_s:
            return None
        values = list(self.window)
        if len(values) < self.window.maxlen:
            return None
        return statistics.median(values)

    def blocks(self, name):
        """Distance in cm if this action must not run now, else None."""
        cm = self.distance() if self.enabled else None
        if name == CLIMB:
            return cm if cm is not None and cm < self.climb_cm else None
        if not self.enabled or name not in self.actions:
            return None
        if cm is None or cm < self.limit():
            return cm
        return self._near


class BodyAdapter:

    def __init__(self, executor, publish, cfg=None, wall=time.time, mono=time.monotonic, walker=None,
                 not_ready=None):
        cfg = cfg or {}
        # fn() -> why the robot cannot move now, or None (services/body/microduck)
        self.not_ready = not_ready or (lambda: None)
        self.walker = walker              # PolicyWalker or None (no numpy / learned_locomotion)
        self.default_gait = cfg.get("gait", {}).get("default", "classic")
        self.board = None       # servo board name, for state/battery (picrawler/board.py)
        watchdog = cfg.get("watchdog", {})
        self.executor = executor
        self.publish = publish            # fn(suffix, payload, qos, retain)
        self.limits = schema.Limits.from_config(cfg)
        self.dedupe = schema.Dedupe()
        self.heartbeat_timeout_s = watchdog.get("heartbeat_timeout_s", 1.0)
        self.sit_after_disconnect_s = watchdog.get("sit_after_disconnect_s", 5.0)
        # standing costs current all the time: sit down after this long without a command, 0 = never
        self.sit_idle_s = watchdog.get("sit_idle_s", 0.0)
        self._idle_since = None
        self._wall = wall
        self._mono = mono
        self._last_heartbeat = None
        self._disconnected_since = None
        self._sat_after_disconnect = False
        battery = cfg.get("battery", {})
        self._battery_present = None
        self.battery = BatteryMonitor(low_v=battery.get("low_v", 7.3), critical_v=battery.get("critical_v", 7.0),
                                      hold_s=battery.get("hold_s", 20.0), absent_s=battery.get("absent_s", 30.0),
                                      load_v=battery.get("load_v", 0.0))
        self.sag = SagGuard(ease_v=battery.get("ease_v", 7.0), stop_v=battery.get("stop_v", 6.6))
        # a low battery sags further under fast or heavy moves, until the Pi resets:
        # cap the speed and refuse the heaviest actions until it is charged
        # how long the charge lasts, learned from resting voltages; kept on the NVMe (learn_path)
        self.runtime = RuntimeEstimator(critical_v=battery.get("critical_v", 7.0))
        path = battery.get("learn_path")
        self.runtime_store = MapperStore(path, battery.get("require_mount") or None) if path else None
        if self.runtime_store is not None:
            self.runtime.from_dict(self.runtime_store.load())
        self.low_speed_max = battery.get("low_speed_max", 60)
        self.climb_speed_max = cfg.get("gait", {}).get("climb_speed_max", 60)
        self.low_blocked = set(battery.get("low_blocked_actions", LOW_BLOCKED_ACTIONS))
        self.power = PowerWatch(cfg.get("power", {}).get("repeat_s", 60.0))
        self.interlock = Interlock(cfg.get("interlock", {}), mono)
        self.crooked = Crooked(cfg.get("crooked", {}).get("max_deg", 0.0))
        self._interlock_stopped = None
        self._drive_id = None                    # the drive accepted last
        self._drive_over = False                 # it was stopped or ran out: its id never moves the robot again
        self._drive_rejected = None              # (id, reason) reported last, updates come five times a second

    @property
    def topics(self):
        """Everything the body subscribes to."""
        topics = COMMAND_TOPICS + ((self.interlock.topic,) if self.interlock.enabled else ())
        if self.walker is not None:
            topics += (GAIT_TOPIC,)
        if self.crooked.max_deg or (self.walker is not None and self.walker.sensors is not None):
            topics += (IMU_TOPIC,)
        return topics

    # --- connection ---

    def on_connect(self):
        self._disconnected_since = None
        self._sat_after_disconnect = False
        self.publish("status", {"status": "online", "actions": sorted(self.limits.actions), "ts": self._wall()}, 1, True)
        self.on_state(self.executor.state)
        if self.walker is not None:
            if self.default_gait != self.walker.gait:
                self.walker.select(self.default_gait)
            self.interlock.climb(self.walker.gait == CLIMB)
            self._gait_state()

    def on_disconnect(self):
        if self._disconnected_since is None:
            self._disconnected_since = self._mono()
            self._stop()

    # --- incoming ---

    def on_message(self, suffix, payload, retain=False):
        if suffix == IMU_TOPIC:
            if not retain:
                self.crooked.feed(payload, self._mono())
                if self.walker is not None and self.walker.sensors is not None:
                    self.walker.sensors.feed_imu(payload)
            return
        if self.walker is not None and suffix == GAIT_TOPIC:
            gait = payload.get("gait") if isinstance(payload, dict) else None
            error = self.walker.select(gait if gait is not None else self.default_gait)
            if error is not None:
                self._event("gait", "gait %s not available: %s" % (gait, error))
            self.interlock.climb(self.walker.gait == CLIMB)
            print("body: gait %s%s" % (self.walker.gait, " (%s)" % error if error else ""), flush=True)
            self._gait_state()
            return
        if self.interlock.enabled and suffix == self.interlock.topic:
            if not retain:
                self.interlock.feed(payload)
                state = self.executor.state
                if state.status == "running" and (state.name in Interlock.MOVES_AWAY + (CLIMB,) or self._drives_away(state)):
                    self.interlock.moved_away()
                self._check_interlock()
            return
        if suffix not in COMMAND_TOPICS:
            return
        if retain:
            self._reject(suffix, payload, "retained command ignored")
            return
        if suffix == "cmd/stop":
            stop = schema.stop(payload)
            self._stop(sit=stop["sit"])
            self.publish("event/stop", {"reason": stop["reason"], "sit": stop["sit"], "ts": self._wall()}, 1, False)
            return
        if suffix == "cmd/heartbeat":
            self._last_heartbeat = self._mono()
            return
        if suffix == "cmd/drive":
            self._on_drive(payload)
            return

        now = self._wall()
        try:
            if suffix == "cmd/action":
                v = schema.action(payload, now, self.limits, self.dedupe)
                cmd = Command("action", name=v["name"], steps=v["steps"], speed=v["speed"],
                              priority=PRIORITY[v["priority"]], id=v["id"])
            else:
                v = schema.frame(payload, now, self.limits, self.dedupe)
                cmd = Command("frame", frame=v["frame"], speed=v["speed"],
                              priority=PRIORITY[v["priority"]], id=v["id"])
        except schema.Rejected as e:
            self._reject(suffix, payload, str(e))
            return

        if self.battery.level == "critical":
            self._reject(suffix, payload, "battery critical, charge first")
            return
        if self.battery.level == "low":
            if cmd.kind == "action" and cmd.name in self.low_blocked:
                self._reject(suffix, payload, "battery low, %s needs too much current" % cmd.name)
                return
            if cmd.speed > self.low_speed_max:
                cmd = dataclasses.replace(cmd, speed=self.low_speed_max)
        if self.sag.ease < 1.0 and cmd.speed > self.low_speed_max:
            cmd = dataclasses.replace(cmd, speed=self.low_speed_max)
        if (self.interlock.climbing or cmd.name == CLIMB) and cmd.speed > self.climb_speed_max:
            cmd = dataclasses.replace(cmd, speed=self.climb_speed_max)
        if cmd.kind == "action":
            cm = self.interlock.blocks(cmd.name)
            if cm is not None:
                self._reject(suffix, payload, "obstacle %.0f cm ahead" % cm)
                return
        reason = self.crooked.reason(self._mono()) if cmd.name in WALKS else None
        if reason is not None:
            self._reject(suffix, payload, reason)
            return
        if cmd.priority == Priority.GOAL and not self._heartbeat_fresh():
            self._reject(suffix, payload, "no heartbeat from a controller")
            return
        reason = self.not_ready()
        if reason is not None:
            self._reject(suffix, payload, reason)
            return
        if not self.executor.submit(cmd):
            self._reject(suffix, payload, "busy or locked out by a higher priority")
            return
        print("body: running %s %s (%s)" % (cmd.kind, cmd.name or "", v["priority"]), flush=True)

    # --- driving: a speed and turn rate, several times a second ---

    def _on_drive(self, payload):
        """Start a drive or change its speed. One id is one drive: once it was
        stopped, updates still on their way must not start it again."""
        try:
            v = schema.drive(payload, self._wall(), self.limits)
        except schema.Rejected as e:
            self._reject_drive(payload, str(e))
            return
        ours = v["id"] == self._drive_id
        if v["end"]:
            if ours and not self._drive_over:
                self._drive_over = True
                self.walker.drive.finish()
            return
        reason = None
        if ours and self._drive_over:
            reason = "this drive has ended"
        elif self.walker is None or not self.walker.handles(DRIVE):
            reason = "driving needs the auto, policy or trot gait"
        elif self.battery.level == "critical":
            reason = "battery critical, charge first"
        elif not self._heartbeat_fresh():
            reason = "no heartbeat from a controller"
        elif not ours and not self._idle():
            reason = "busy"
        else:
            reason = self.crooked.reason(self._mono()) or self.not_ready()
        if reason is None and not ours and v["vx"] > 0 and v["wz"] == 0:       # nothing would be left of it
            cm = self.interlock.blocks("forward")
            reason = None if cm is None else "obstacle %.0f cm ahead" % cm
        if reason is not None:
            self._reject_drive(payload, reason)
            return
        top = self.low_speed_max / 100.0 if self.battery.level == "low" else 1.0
        self.walker.drive.set(max(-top, min(top, v["vx"])), max(-top, min(top, v["wz"])))
        self._hold_drive_back()
        if ours:
            vx, wz = self.walker.drive.walked    # not the command: near an obstacle it is slower
            self.publish("state/drive", {"id": v["id"], "vx": round(vx, 3), "wz": round(wz, 3), "ts": self._wall()}, 0, False)
            return
        self._drive_id, self._drive_over = v["id"], False
        self.walker.drive.walked = (0.0, 0.0)    # it stands up first: the last drive's speed would say it walks already
        if not self.executor.submit(Command("action", name=DRIVE, id=v["id"])):
            self._drive_id = None                # never started: the same id may try again
            self._reject_drive(payload, "busy or locked out by a higher priority")

    def _idle(self):
        state = self.executor.state
        return state.status in ("idle", "error") and not state.queue_len

    def _hold_drive_back(self):
        """An obstacle takes the forward speed, not the drive: it may turn away."""
        if self.walker.drive.command[0] > 0 and self.interlock.blocks("forward") is not None:
            self.walker.drive.no_forward()

    def _drives_away(self, state):
        if state.name != DRIVE:
            return False
        vx, wz = self.walker.drive.command
        return vx < 0 or abs(wz) > DRIVE_TURNS

    def _reject_drive(self, payload, reason):
        cmd_id = payload.get("id") if isinstance(payload, dict) else None
        if self._drive_rejected != (cmd_id, reason):
            self._drive_rejected = (cmd_id, reason)
            self._reject("cmd/drive", payload, reason)

    def _stop(self, sit=False):
        self._drive_over = True
        self.executor.stop(Priority.SAFETY, sit=sit)

    def _check_interlock(self):
        state = self.executor.state
        if state.status != "running" or state.name is None:
            return
        if state.name == DRIVE:
            self._hold_drive_back()
            return
        cm = self.interlock.blocks(state.name)
        if cm is not None and state.command_id != self._interlock_stopped:
            self._interlock_stopped = state.command_id   # once per command, not per reading
            self._stop()
            reason = "obstacle %.0f cm (body interlock)" % cm
            self.publish("event/stop", {"reason": reason, "sit": False, "ts": self._wall()}, 1, False)

    # --- periodic ---

    def tick(self):
        now = self._mono()
        if self._disconnected_since is not None:
            if not self._sat_after_disconnect and now - self._disconnected_since >= self.sit_after_disconnect_s:
                self._sat_after_disconnect = True
                self._stop(sit=True)
            return
        state = self.executor.state
        if state.status == "running" and state.priority == Priority.GOAL and not self._heartbeat_fresh():
            self._stop()
            self._event("watchdog", "heartbeat lost, stopped")
        reason = self.crooked.reason(now)
        if reason is not None and state.status == "running" and state.name in WALKS and state.priority == Priority.GOAL:
            self._stop()
            self._event("crooked", reason + ", stopped")
        self._sit_when_idle(now)

    def _sit_when_idle(self, now):
        if not self.sit_idle_s or not self._idle() or not self.executor.is_up():
            self._idle_since = None
        elif self._idle_since is None:
            self._idle_since = now
        elif now - self._idle_since >= self.sit_idle_s and self._heartbeat_fresh():
            self._idle_since = None
            self._event("watchdog", "nothing to do for %.0f s, sitting down to save the battery" % self.sit_idle_s)
            self.executor.submit(Command("action", name="sit"))

    def _heartbeat_fresh(self):
        return self._last_heartbeat is not None and self._mono() - self._last_heartbeat <= self.heartbeat_timeout_s

    def on_battery(self, volts, charging=False):
        """A raw voltage reading (from the battery thread)."""
        resting = self.executor.state.status == "idle"
        changed = self.battery.feed(volts, self._mono(), resting)
        state = self.battery.state()
        if not state["present"]:
            # once, retained: replaces a stale "critical" from before the battery went away;
            # the HAT sensor also learns from it that its button readings are meaningless
            if self._battery_present is not False:
                self._battery_present = False
                self.publish("state/battery", dict(state, board=self.board, ts=self._wall()), 1, True)
            return
        self._battery_present = True
        self.runtime.feed(state["voltage"], self.executor.state.status == "running", self._mono(), charging)
        if self.runtime.changed and self.runtime_store is not None:
            self.runtime_store.save(self.runtime.to_dict())
        self.publish("state/battery", dict(state, **self.runtime.state(), board=self.board, ts=self._wall()), 1, True)
        if changed is None:
            return
        self._event("battery", "battery %s at %.2f V" % (changed, state["voltage"]))
        if changed == "critical":
            # Sit down before the cells cut out and the robot collapses.
            self._stop(sit=True)

    def on_sag(self, volts):
        """A raw voltage reading about once a second (from the battery thread)."""
        found = self.sag.feed(volts, self.executor.state.status in ("running", "stopping"), self._mono())
        if found == "stop":
            self._event("battery", "battery gives way under load (%.2f V), sitting down" % volts)
            self._stop(sit=True)
        elif found == "eased":
            self._event("battery", "battery sags under load (%.2f V), walking slower" % volts)
        self._ease()

    def _ease(self):
        if self.walker is not None:
            self.walker.ease = self.sag.ease

    def on_power(self, flags):
        """vcgencmd get_throttled flags (from the power thread)."""
        events, before = self.power.events, self.power.last
        state, messages = self.power.feed(flags, self._mono())
        # a short dip is over before the next look, only its trace since the boot is left
        short = before is not None and self.power.last["under_voltage_since_boot"] and not before["under_voltage_since_boot"]
        if self.power.events > events or short:
            self.sag.under_voltage()
            self._ease()
        if state is not None:
            self.publish("state/power", dict(state, ts=self._wall()), 1, True)
        for message in messages:
            print("body: %s" % message, flush=True)
            self._event("power", message)

    # --- outgoing ---

    def on_state(self, state):
        """Executor callback (worker thread)."""
        if state.command_id is not None and state.command_id == self._drive_id and state.status != "running":
            self._drive_over = True
        self.publish("state/motion", {
            "status": state.status,
            "command_id": state.command_id,
            "name": state.name,
            "priority": state.priority.name.lower() if state.priority is not None else None,
            "queue_len": state.queue_len,
            "error": state.error,
            "ts": self._wall(),
        }, 1, True)
        if state.legs is not None and state.status in ("idle", "error"):
            self.publish("state/legs", {"legs": state.legs, "ts": self._wall()}, 0, True)

    def _gait_state(self):
        self.publish("state/gait", dict(self.walker.state(), ts=self._wall()), 1, True)

    def _reject(self, suffix, payload, reason):
        cmd_id = payload.get("id") if isinstance(payload, dict) else None
        name = payload.get("name") if isinstance(payload, dict) else None
        print("body: rejected %s%s: %s" % (suffix, " %s" % name if isinstance(name, str) else "", reason),
              flush=True)
        self.publish("event/rejected", {
            "topic": suffix,
            "id": cmd_id if isinstance(cmd_id, str) else None,
            "reason": reason,
            "ts": self._wall(),
        }, 1, False)

    def _event(self, kind, message):
        self.publish("event/" + kind, {"message": message, "ts": self._wall()}, 1, False)
