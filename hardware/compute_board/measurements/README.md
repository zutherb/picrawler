# Measurements of the robot's battery

Recorded with `picrawler battery-log` on the robot of today (Fusion HAT+, closed 2S pack with two wires), twice a
second, on battery. `../simulate_power.py` reads them. Times are the Pi's local time.

| File | What the robot did |
|---|---|
| `battery-20261231-185723.csv.gz` | sitting, all servos unplugged; until 19:28 usable, then the voltage stands still |
| `battery-20261231-193122.csv.gz` | sitting, only the right front leg plugged in (from 00:07; the clock was wrong before) |
| `battery-20270101-064341.csv.gz` | single servo tests until 06:51 (two legs plugged in with the power on: 6.01 V is from that), then sitting with all 12 servos, no command |
| `battery-20270101-stand.csv.gz` | copied from the terminal, one row a second: 09:08 gait classic on a stand, off within a second of `forward`; 09:14:12 gait v9 on the stand, 32 s without a cut, off when put on the floor |

Result: the resting voltage falls evenly. With all servos, from 06:55 to 07:12 a quarter of the readings were
more than 0.15 V below it, without servos 1 %. The thigh servo of the right front leg (channel 10) was warm
afterwards. The pack's current is not measured.
