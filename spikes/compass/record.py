"""On the robot: writes the IMU's messages to stdout while the robot is turned by hand.

    cd /opt/picrawler/src && venv/bin/python /tmp/record.py 120 > turn.log      (as in README.md)
"""
import sys
import time

from services.common import config
from services.common.mqtt import Bus


def got(suffix, payload, *_):
    m = payload.get("mag") or {}
    print(time.strftime("%H:%M:%S"), payload.get("roll"), payload.get("pitch"), payload.get("yaw"),
          m.get("heading_deg"), m.get("north_deg"), m.get("field_ut"), m.get("dip_deg"), m.get("accuracy"), flush=True)


bus = Bus(config.load("/etc/picrawler/cli.toml"), client_id="picrawler-cli-compass")
bus.on_message = got
bus.subscribe("sensor/imu/attitude", 0)
bus.start()
time.sleep(float(sys.argv[1]))
bus.stop()
