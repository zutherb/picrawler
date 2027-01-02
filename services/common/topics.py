"""Who may publish and subscribe what: the single source for the broker ACL.

Topics are relative to crawler/<robot_id>/. Sensors get their own subtree
via "{sensor}". The Ansible role reads the generated vars file

    python -m services.common.topics > deploy/ansible/roles/mosquitto/vars/main.yml

and tests/test_topics.py fails when that file is stale or when a service
subscribes or publishes something its role may not.
"""
import sys

READ, WRITE = "read", "write"

ACL = {
    # only the body owns state/status; it also watches the ultrasonic
    # sensor for its own obstacle interlock
    "body": [
        (READ, "cmd/#"),
        (READ, "sensor/ultrasonic/distance"),
        (READ, "sensor/imu/attitude"),     # policy gait: observation and heading hold
        (READ, "config/gait"),             # classic or policy gait, retained
        (WRITE, "state/#"),
        (WRITE, "status"),
        (WRITE, "event/#"),
    ],
    # the one place that turns facts and requests into commands
    "arbiter": [
        (READ, "sensor/#"),
        (READ, "state/#"),
        (READ, "status"),
        (READ, "event/#"),
        (READ, "agent/status"),
        (READ, "agent/goal"),
        (READ, "agent/drive"),
        (READ, "mcp/status"),
        (READ, "remote/state"),
        (READ, "map/scan"),
        (WRITE, "cmd/#"),
        (WRITE, "vision/mode"),
        (WRITE, "arbiter/#"),
        (WRITE, "map/local"),
    ],
    # sensors publish facts in their own subtree, never commands
    "sensor": [
        (WRITE, "sensor/{sensor}/#"),
    ],
    # web UI: reads everything (MQTT debug page), writes requests and stop
    "ui": [
        (READ, "#"),
        (WRITE, "cmd/stop"),
        (WRITE, "vision/mode"),
        (WRITE, "vision/privacy"),
        (WRITE, "vision/imprint"),       # learn or forget an object
        (WRITE, "web/status"),
        (WRITE, "agent/ask"),
        (WRITE, "remote/state"),
        (WRITE, "map/scan"),
        (WRITE, "config/language"),      # de/en switch, retained; read by agent, speech, voice
        (WRITE, "config/brain"),         # who talks: auto or one of the agent's brains, retained
        (WRITE, "config/microphone"),    # speech: auto, one forced microphone or off (released), retained
        (WRITE, "config/gait"),          # walking gait: classic or policy, retained; read by body
    ],
    # asks the arbiter for movement (agent/goal) and may always stop
    "agent": [
        (READ, "status"),
        (READ, "arbiter/status"),
        (READ, "arbiter/rejected"),
        (READ, "state/motion"),
        (READ, "state/drive"),           # is it still standing up, or does it walk already
        (READ, "state/battery"),         # missions stop on a low battery
        (READ, "state/gait"),            # the learned policies need the policy gait
        (READ, "event/#"),
        (READ, "sensor/#"),
        (READ, "agent/ask"),
        (READ, "map/frontier"),          # explore_room: where to go next
        (READ, "map/route"),             # go_to_room: the way there
        (READ, "map/rooms"),             # which rooms the map knows
        (READ, "config/language"),       # model and replies of the language chosen in the web UI
        (READ, "config/brain"),          # which brain talks, chosen in the web UI
        (WRITE, "cmd/stop"),
        (WRITE, "agent/#"),
    ],
    # MCP clients in the LAN: the agent's tools, so the same path as the agent
    # (agent/goal to the arbiter, cmd/stop), but no agent/ask or agent/reply;
    # the say tool has its own topic, voice/say
    "mcp": [
        (READ, "status"),
        (READ, "arbiter/status"),
        (READ, "arbiter/rejected"),
        (READ, "state/motion"),
        (READ, "event/#"),
        (READ, "sensor/vision/detections"),
        (READ, "sensor/ultrasonic/distance"),
        (WRITE, "agent/goal"),
        (WRITE, "cmd/stop"),
        (READ, "voice/status"),
        (WRITE, "voice/say"),            # say tool, only for clients with say = true
        (WRITE, "mcp/status"),
        (WRITE, "mcp/event"),            # tool calls and lockouts, for the event log
    ],
    # picrawler command line tool on the Pi (services/cli, login user over SSH):
    # reads everything like the web UI, drives like the web remote, may stop
    # and ask the agent; no cmd/action (that stays with the arbiter)
    "cli": [
        (READ, "#"),
        (WRITE, "cmd/stop"),
        (WRITE, "remote/state"),
        (WRITE, "agent/ask"),
        (WRITE, "config/gait"),          # picrawler gait, like the web UI's switch
        (WRITE, "cli/status"),
    ],
    "voice": [
        (READ, "agent/reply"),
        (READ, "voice/say"),             # an MCP client's say tool
        (READ, "config/language"),       # Piper voice of the language
        (WRITE, "voice/#"),
    ],
    "display": [
        (READ, "state/battery"),
        (READ, "agent/status"),          # voice screen while the agent listens or thinks
        (READ, "agent/reply"),           # voice mode: what was heard and done
        (READ, "sensor/speech/text"),
        (READ, "sensor/hat/event"),      # a short press switches the mode
        (READ, "power/state"),           # countdown while the power button is held
        (READ, "sensor/vision/status"),  # temperature of a Hailo (no sysfs file)
        (WRITE, "display/status"),
        (WRITE, "display/frame"),
    ],
    # hold a HAT button: stop and sit, then power off (the only thing it does)
    "power": [
        (READ, "sensor/hat/buttons"),
        (WRITE, "cmd/stop"),
        (WRITE, "power/#"),
    ],
    # live map while moving: reads the IMU, distance, floor edge and what the body does
    "mapper": [
        (READ, "sensor/imu/attitude"),
        (READ, "sensor/imu/status"),
        (READ, "sensor/ultrasonic/distance"),
        (READ, "sensor/vision/floor"),
        (READ, "sensor/vision/flow"),         # floor motion: walked distance
        (READ, "sensor/vision/depth"),        # camera depth grid: obstacles the floor edge misses
        (READ, "sensor/vision/points"),       # denser depth points: the explored room's 3D voxels
        (READ, "sensor/vision/place"),        # place descriptors: recognize a saved map after a restart
        (READ, "map/local"),                  # look-around scans, fitted against the map
        (READ, "state/motion"),
        (READ, "cmd/action"),
        (READ, "state/drive"),                # speed really walked while a policy drives
        (READ, "event/stop"),
        (READ, "sensor/vision/detections"),   # recognized objects: obstacles and named landmarks
        (READ, "agent/mission"),              # explore_room / explore_home / go_to_room started / ended
        (READ, "agent/room"),                 # "das ist die Küche": name the room it stands in
        (WRITE, "map/world"),
        (WRITE, "map/frontier"),              # where to go next while exploring
        (WRITE, "map/blocked"),               # walked but did not move: held back by something unseen
        (WRITE, "map/room"),                  # the explored room, retained
        (WRITE, "map/rooms"),                 # named rooms and the current one, retained
        (WRITE, "map/route"),                 # go_to_room: the way to the room
        (WRITE, "mapper/status"),
    ],
}

# Extra rights for single sensors, on top of their own subtree.
SENSOR_EXTRA = {
    "vision": [(READ, "vision/mode"), (READ, "vision/privacy"), (READ, "vision/imprint"),
               (READ, "sensor/ultrasonic/distance"), (READ, "sensor/imu/attitude"),
               (READ, "state/motion")],
    "speech": [(READ, "voice/speaking"), (READ, "config/language"), (READ, "config/microphone")],
    # the Robot HAT's LED shows the robot's state
    "hat": [(READ, "status"), (READ, "state/motion"), (READ, "state/battery"), (READ, "agent/status")],
}


def rules(role, sensor=None):
    """(access, topic) pairs for one broker user."""
    found = list(ACL[role])
    if role == "sensor":
        found = [(access, topic.replace("{sensor}", sensor)) for access, topic in found]
        found += SENSOR_EXTRA.get(sensor, [])
    return found


def covers(pattern, topic):
    """True if ACL pattern covers topic, which may be a subscription filter."""
    p, t = pattern.split("/"), topic.split("/")
    for i, part in enumerate(p):
        if part == "#":
            return True
        if i >= len(t):
            return False
        if part == "+":
            if t[i] == "#":
                return False
            continue
        if part != t[i]:
            return False
    return len(p) == len(t)


def allowed(role, access, topic, sensor=None):
    return any(a == access and covers(pattern, topic) for a, pattern in rules(role, sensor))


def ansible_vars():
    """YAML for deploy/ansible/roles/mosquitto/vars/main.yml (no PyYAML needed)."""
    lines = ["---",
             "# Generated from services/common/topics.py, do not edit. Regenerate with:",
             "#   python -m services.common.topics > deploy/ansible/roles/mosquitto/vars/main.yml",
             "mosquitto_acl:"]
    for role, entries in ACL.items():
        lines.append("  %s:" % role)
        lines += ['    - {access: %s, topic: "%s"}' % (access, topic) for access, topic in entries]
    lines.append("mosquitto_acl_sensor:")
    for sensor, entries in SENSOR_EXTRA.items():
        lines.append("  %s:" % sensor)
        lines += ['    - {access: %s, topic: "%s"}' % (access, topic) for access, topic in entries]
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    sys.stdout.write(ansible_vars())
