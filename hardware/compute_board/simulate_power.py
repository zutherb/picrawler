"""How the supplies behave when the servos pull hard: battery -> 5 V converter -> leg fuses -> 12 servos, in 2 us steps.

    python3 simulate_power.py [CSV]      table of all cases; CSV = curve of the worst start

Measured is only the voltage of today's robot with its old pack (spikes/battery/, table "today's pack"). SOURCES says for every number where it comes from: "data sheet", "layout"
(resistance.json, calculated by simulate_layout.py), "shop" or "estimated"; the last table shows how much the estimates matter.
Not in it: the ground's resistance and the converter's switching ripple.
"""
import concurrent.futures
import csv
import json
import math
import pathlib
import statistics
import sys

import design

DT = 2e-6
MEASUREMENTS = pathlib.Path(__file__).parents[2] / "spikes/battery"
OHM = json.loads((pathlib.Path(__file__).parent / "resistance.json").read_text())
LEG_ORDER = (("RF", "U23"), ("LF", "U21"), ("LR", "U20"), ("RR", "U22"))
# battery to VIN: pack, protection board with wires and XT30, 10 A fuse, AO4407A, copper to U4
R_PACK, R_WIRES, R_F1, R_Q1 = 0.04, 0.022, 0.0056, 0.013
R_BOARD = OHM["BAT"]["F1"] + OHM["BAT_F"]["Q1"] + OHM["VIN alone"]["U4"]
R_IN = R_PACK + R_WIRES + R_F1 + R_Q1 + R_BOARD
# servo converter as in design.supplies()
V_SET, L, FSW = 0.6 * (1 + 30.1 / 4.02), 4.7e-6, 500e3
VALLEY, RATED = 9.6, 8.0                                # typical limit with MODE = 30.1k; the converter's rating
R_HIGH, R_LOW, R_COIL = 0.0204, 0.0095, 0.0166          # coil: SPM7054VT-4R7M-D
C_OUT = 6 * 13.6e-6                                     # 22 uF each, less at 5 V
SOFT_START = 22e-9 * 0.6 / 6e-6
# leg fuse as in design.leg()
I_LEG, R_FUSE = 3334 / 1300, 0.0283
BLANK = 100e-9 * 1.51 / 1.8e-6                          # so long a leg may exceed its limit, up to twice of it
R_TO_FUSE = [OHM["+5V_SERVO"][chip] for _, chip in LEG_ORDER]                                      # with all legs pulling: the worse case
R_SHUNT = 0.01                                          # in front of every servo plug
# three plugs share the way, so a third of the single value; then each has its own shunt and trace
R_TO_PLUG = [sum(OHM["+5V_" + name].values()) / 3 / 3 + (R_SHUNT + sum(OHM["SV%d" % ch]["J%d" % (10 + ch)] for ch in design.CHANNELS[name]) / 3) / 3 for name, _ in LEG_ORDER]
C_LEG, ESR = 100e-6, 0.36
TAU_MOTOR = 0.03                                        # a servo is at speed after this
K_FAST, K_SLOW, T_FAST, T_SLOW, T_ROBOT = 10, 40, 5e-3, 10.0, 50                                   # the fuse chip's warming, K/W and s; air in the robot
SOURCES = [("R_PACK", R_PACK, "shop", "2 x P28A at 20 mOhm; UNBELEGT, measure it"), ("R_WIRES", R_WIRES, "estimated", "protection board, wires, XT30; UNBELEGT"),
           ("R_F1", R_F1, "data sheet", "Littelfuse 451, cold"), ("R_Q1", R_Q1, "data sheet", "AO4407A, maximum at -10 V; 17 mOhm at -6 V"), ("R_BOARD", R_BOARD, "layout", "J1 to U4"),
           ("VALLEY", VALLEY, "data sheet", "TPS56837H with 30.1k, typical"), ("R_HIGH", R_HIGH, "data sheet", "TPS56837H"), ("R_LOW", R_LOW, "data sheet", "TPS56837H"), ("R_COIL", R_COIL, "data sheet", "SPM7054VT-4R7M-D, +-10 %"),
           ("C_OUT", C_OUT, "data sheet", "CL31A226KAHNNNE, typical -38 % at 5 V"), ("I_LEG", I_LEG, "data sheet", "TPS25947 with 1.3k; whether a leg needs less is not measured"), ("R_FUSE", R_FUSE, "data sheet", "TPS25947, typical"),
           ("R_TO_FUSE", max(R_TO_FUSE), "layout", "worst leg"), ("R_TO_PLUG", max(R_TO_PLUG), "layout", "worst leg"),
           ("ESR", ESR, "data sheet", "EEEFK1C101P: impedance at 100 kHz, 20 C; the ESR itself is not published: UNBELEGT"),
           ("TAU_MOTOR", TAU_MOTOR, "estimated", "UNBELEGT, measure the current while a servo starts"), ("K_FAST+K_SLOW", K_FAST + K_SLOW, "estimated", "K/W of the fuse chip on this board; UNBELEGT"),
           ("stall", 1.1, "shop", "A per servo, servodatabase.com 0.85 to 1.1; UNBELEGT, measure it")]
PLUG_RATED, FUSE_RATED = 15.0, 10.0
# today's robot, sitting: file, from, to, what was plugged in
MEASURED = [("battery-20261231-185723", "18:58", "19:28", "no servos"), ("battery-20261231-193122", "00:08", "00:27", "right front leg"),
            ("battery-20270101-064341", "06:52", "06:55", "all, calm"), ("battery-20270101-064341", "06:55", "07:12", "all, restless")]
# ordered for today's robot on 2027-01-01: AOLIKES 2S1P, 2600 mAh, XH 3P. Two cells of 30-60 mOhm, protection board, wires, plug; not for this board
R_ORDERED = (0.12, 0.20)                                # estimated, UNBELEGT: measure it
AIR = ("battery-20270101-stand", ("09:13:25", "09:14:12"), ("09:14:13", "09:14:36"))      # robot on a stand: sitting, then gait v9 forward
FLOOR = ("battery-20270102-walking", "08:54:42", "08:54:48", "08:55:20")      # on the floor: charger just unplugged, then walking until the robot went off
AIR_MUJOCO_W, FLOOR_MUJOCO_W = 0.5, 2.7                 # servos of v9, learned_locomotion/mujoco_power.py: without friction of the gears
R_OLD = (0.15, 0.20, 0.30)                              # pack, wires and plug of today's robot: assumed, UNBELEGT
DIP = 0.15                                              # V below the minute's resting voltage


def run(cell, computer_w, stall, loads, t_end=0.25, starts=(0.0,) * 4, curve=None):
    """loads: torque per leg as part of the stall torque (1 = jammed). starts: when each leg begins to move, s."""
    ocv, r_motor, demand = 2 * cell, 5.0 / stall, computer_w / 0.93
    v_out, i_coil, integral = V_SET, 0.0, 0.0
    v_leg, plug, speed = [V_SET] * 4, [V_SET] * 4, [0.0] * 4                # speed 0..1 of the no-load speed
    over, limiting, dead, chip = [0.0] * 4, [False] * 4, [False] * 4, [[0.0, 0.0] for _ in range(4)]
    under, off_until, ramp = 0.0, -1.0, V_SET
    out = dict(vin=99.0, rail=99.0, leg=99.0, i_bat=0.0, i_servo=0.0, hiccups=0, limited=0, dead=0)
    heat = charge = 0.0
    for n in range(int(t_end / DT)):
        t = n * DT
        p = demand + max(0.0, v_out * i_coil / 0.93)
        root = ocv * ocv - 4 * R_IN * p
        vin = (ocv + math.sqrt(root)) / 2 if root > 0 else ocv / 2
        i_bat = p / vin
        total = 0.0
        for k in range(4):
            moving = t >= starts[k]
            i_motor = 3 * (v_leg[k] - 5.0 * speed[k]) / (r_motor + 3 * R_TO_PLUG[k]) if moving else 0.02
            i_motor = max(0.0, i_motor)
            if moving:
                speed[k] = max(0.0, speed[k] + DT / TAU_MOTOR * (i_motor / 3 / stall - loads[k]))
            i_fuse = 0.0
            if not dead[k]:
                i_fuse = max(0.0, (v_out - v_leg[k] + ESR * i_motor) / (R_TO_FUSE[k] + R_FUSE + ESR))
                if i_fuse > I_LEG:
                    over[k] += DT
                    limiting[k] = limiting[k] or over[k] > BLANK
                else:
                    over[k] = max(0.0, over[k] - DT)
                    if v_out - v_leg[k] < 0.15 + R_TO_FUSE[k] * i_fuse:
                        limiting[k] = False
                i_fuse = min(i_fuse, I_LEG if limiting[k] else 2 * I_LEG)
                loss = i_fuse * max(v_out - v_leg[k] - R_TO_FUSE[k] * i_fuse, R_FUSE * i_fuse)
                a, b = chip[k]                              # fast and slow part of the chip's warming
                chip[k] = [a + DT * (loss * K_FAST - a) / T_FAST, b + DT * (loss * K_SLOW - b) / T_SLOW]
                if sum(chip[k]) > 154 - T_ROBOT:
                    dead[k] = True
            v_leg[k] = max(0.0, v_leg[k] + DT * (i_fuse - i_motor) / C_LEG)
            plug[k] = v_leg[k] - R_TO_PLUG[k] * i_motor
            total += i_fuse
        if t < off_until:
            i_coil, ramp, integral = 0.0, 0.0, 0.0
        else:
            ramp = min(V_SET, ramp + V_SET * DT / SOFT_START)
            ripple = v_out * max(0.0, 1 - v_out / vin) / L / FSW
            error = ramp - v_out
            integral = max(0.0, min(20.0, integral + 4e4 * error * DT * 20))
            wanted = max(0.0, min(VALLEY + ripple / 2, 25.0 * error + integral))
            up, down = (vin * 0.98 - v_out) / L * DT, v_out / L * DT
            i_coil += max(-down, min(max(up, 0.0), wanted - i_coil))
            under = under + DT if v_out < 0.65 * V_SET and ramp >= V_SET else 0.0
            if under > 256e-6:
                off_until, under = t + 10.5 * SOFT_START, 0.0
                out["hiccups"] += 1
        v_out = max(0.0, v_out + DT * (i_coil - total) / C_OUT)
        if t > 1e-3:
            out["vin"], out["rail"] = min(out["vin"], vin), min(out["rail"], v_out)
            out["leg"] = min(out["leg"], *plug)
            out["i_bat"], out["i_servo"] = max(out["i_bat"], i_bat), max(out["i_servo"], total)
        d = min(1.0, v_out / vin)
        heat += DT * (1.3 * i_coil ** 2 * (d * R_HIGH + (1 - d) * R_LOW) + 0.5 * vin * i_coil * 20e-9 * FSW + 0.1)
        charge += DT * i_bat
        if curve is not None and n % 1000 == 0:
            curve.append((1000 * t, vin, v_out, min(plug), total, i_bat))
    out["pi_ok"] = out["vin"] > 5.09 + computer_w / 5.09 * (R_HIGH + R_COIL)       # its converter only steps down
    out.update(limited=sum(limiting), dead=sum(dead), heat=heat / t_end, i_mean=charge / t_end)
    return out


CASES = [("walking, two legs carry", (0.45, 0.10, 0.10, 0.45), (0.0,) * 4), ("standing up, all at once", (0.6,) * 4, (0.0,) * 4),
         ("standing up, 40 ms apart", (0.6,) * 4, (0.0, 0.04, 0.08, 0.12)), ("one leg jammed", (1.0, 0.10, 0.10, 0.45), (0.0,) * 4), ("all twelve jammed", (1.0,) * 4, (0.0,) * 4)]


def dips(name, start, end):
    """Readings, share below the resting voltage (90th percentile of each minute) by more than DIP, their median depth and the deepest, V."""
    minutes = {}
    with open(MEASUREMENTS / (name + ".csv"), encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if start <= (row["time"] or "") < end and row["v_raw"]:
                minutes.setdefault(row["time"][:5], []).append(float(row["v_raw"]))
    depth = [sorted(m)[int(0.9 * len(m))] - v for m in minutes.values() for v in m]
    deep = [d for d in depth if d > DIP]
    return len(depth), len(deep) / len(depth), statistics.median(deep) if deep else 0.0, max(depth)


def todays_pack():
    """What the measured dips say about the old pack, and the same load on the ordered one. The current is not measured, so the cause stays open."""
    print("\ntoday's robot, sitting: readings more than %.2f V below the resting voltage\n%-18s %8s %8s %8s %8s" % (DIP, "servos", "readings", "share", "median", "deepest"))
    for name, start, end, what in MEASURED:
        n, share, typical, deepest = dips(name, start, end)
        print("%-18s %8d %6.0f %% %6.2f V %6.2f V" % (what, n, 100 * share, typical, deepest))
    print("\nif jammed servos made the last line's typical dip (%.2f V): resistance of pack, wires and plug, and the dip with the ordered pack (%.2f to %.2f ohm, estimated)" % (typical, *R_ORDERED))
    for count in (1, 2, 3):
        for stall in (0.9, 1.1):
            amps = count * stall * 5.0 / 0.9 / 7.5              # 5 V converter of the Fusion HAT+ at 90 % (estimated), pack at 7.5 V
            print("%d servo%s at %.1f A: %.1f A from the pack, %.2f ohm; ordered pack %.2f to %.2f V" % (count, "s" if count > 1 else " ", stall, amps, typical / amps, *(amps * r for r in R_ORDERED)))


def in_the_air():
    """How much the servos take while walking in the air: from the voltage's mean fall, for an assumed resistance, against MuJoCo."""
    name, *spans = AIR
    with open(MEASUREMENTS / (name + ".csv"), encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    parts = [[(float(r["v_raw"]), float(r["pi_w"])) for r in rows if a <= r["time"] < b] for a, b in spans]
    (v0, v1), (p0, p1) = ([statistics.mean(x[i] for x in part) for part in parts] for i in (0, 1))
    error = math.sqrt(sum(statistics.variance(x[0] for x in part) / len(part) for part in parts))
    print("\nwalking in the air, gait v9: pack %.2f -> %.2f V, falls by %.3f +- %.3f V; lowest %.2f V" % (v0, v1, v0 - v1, 2 * error, min(x[0] for x in parts[1])))
    for ohm in R_OLD:
        watts = (v0 - v1) / ohm * v1 * 0.9 - (p1 - p0)      # converter 90 % (estimated); the Pi's own increase is not the servos'
        print("%.2f ohm: servos take %.1f W, MuJoCo says %.1f W: %.1f W are missing there; on the floor then about %.1f W instead of %.1f"
              % (ohm, watts, AIR_MUJOCO_W, watts - AIR_MUJOCO_W, FLOOR_MUJOCO_W + watts - AIR_MUJOCO_W, FLOOR_MUJOCO_W))


def on_the_floor():
    """The same walking on the floor, until the robot went off: what resistance explains the fall, and what could be drawn from such a pack at all."""
    name, a, b, c = FLOOR
    with open(MEASUREMENTS / (name + ".csv"), encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if a <= r["time"] < c and r["motion"]]
    rest = statistics.mean(float(r["v_raw"]) for r in rows if r["time"] < b)
    walk = [float(r["v_raw"]) for r in rows if r["time"] >= b and r["motion"] == "running"]
    mean = statistics.mean(walk)
    print("\nwalking on the floor, the robot went off: pack %.2f V sitting -> %.2f V on average; lowest %.2f V (%d readings, one in 2 s: shorter dips are not in them)" % (rest, mean, min(walk), len(walk)))
    for watts in (FLOOR_MUJOCO_W, 4.7, 7.8):                                     # MuJoCo alone, and with what in_the_air() finds missing
        amps = watts / 0.9 / mean
        print("servos take %.1f W: %.1f A more from the pack, %.2f ohm; such a pack gives at most %.0f W" % (watts, amps, (rest - mean) / amps, rest ** 2 / 4 * amps / (rest - mean)))


def job(args):
    cell, watts, stall, loads, starts, change = args
    globals().update(change)
    return run(cell, watts, stall, loads, starts=starts)


def staggered(ms):
    return tuple(ms * k / 1000 for k in range(4))


def main(path=None):
    print("%-14s %9s  %-11s %s" % ("number", "value", "from", "note"))
    for name, v, kind, note in SOURCES:
        print("%-14s %9.3g  %-11s %s" % (name, v, kind, note))
    print("\nlimits: converter %.0f A (cuts at about %.1f), leg %.2f A after %.0f ms, plug %.0f A, fuse %.0f A" % (RATED, VALLEY, I_LEG, 1000 * BLANK, PLUG_RATED, FUSE_RATED))
    up = (0.6,) * 4
    # A per servo: servodatabase.com has 0.85-1.0 for the SF006FM, 0.9-1.1 for the ES08MA II; typical pack, and nearly empty with everything at full load
    table = [(name, stall, cell, watts, loads, starts) for stall in (0.9, 1.1) for cell, watts in ((4.0, 12.0), (3.4, 27.0)) for name, loads, starts in CASES]
    gaps = (0, 10, 20, 30, 40, 60, 80)
    changes = [("as above", {})] + [("%s %s" % (k, t), {k: globals()[k] * f}) for k, t, f in (
        ("R_IN", "-30 %", 0.7), ("R_IN", "+50 %", 1.5), ("R_IN", "x 3", 3), ("R_IN", "x 5", 5), ("ESR", "-70 %", 0.3), ("ESR", "+100 %", 2), ("TAU_MOTOR", "halved", 0.5), ("TAU_MOTOR", "doubled", 2), ("C_OUT", "halved", 0.5))]
    # one process per run: a changed number must not reach the next one
    with concurrent.futures.ProcessPoolExecutor(max_tasks_per_child=1) as pool:
        a = pool.map(job, [(cell, watts, stall, loads, starts, {}) for _, stall, cell, watts, loads, starts in table])
        b = pool.map(job, [(4.0, 12.0, 1.1, up, staggered(ms), {}) for ms in gaps])
        c = pool.map(job, [(4.0, 12.0, 1.1, up, staggered(ms), change) for _, change in changes for ms in (0, 40)])
        print("%-26s %-6s %-5s %-5s| %6s %6s %6s | %7s %7s %7s | %6s %5s %5s | %5s  %s" % ("case", "stall", "cell", "Pi W", "VIN", "5 V", "plug", "servo A", "bat A", "mean A", "limit", "off", "hicc", "U4 W", "computer"))
        for (name, stall, cell, watts, _, _), o in zip(table, a, strict=True):
            print("%-26s %-6.1f %-5.1f %-5.0f| %6.2f %6.2f %6.2f | %7.1f %7.1f %7.1f | %6d %5d %5d | %5.1f  %s"
                  % (name, stall, cell, watts, o["vin"], o["rail"], o["leg"], o["i_servo"], o["i_bat"], o["i_mean"], o["limited"], o["dead"], o["hiccups"], o["heat"], "keeps its 5 V" if o["pi_ok"] else "LOSES ITS 5 V"))
        print("\nstanding up, 1.1 A, 4.0 V per cell: time between the legs\n%-10s %6s %6s %8s" % ("ms", "5 V", "plug", "bat A"))
        for ms, o in zip(gaps, b, strict=True):
            print("%-10d %6.2f %6.2f %8.1f" % (ms, o["rail"], o["leg"], o["i_bat"]))
        c = list(c)
        print("\nhow much the uncertain numbers matter (5 V rail / plug at the lowest, VIN)\n%-20s %22s %22s" % ("", "all at once", "40 ms apart"))
        for (name, _), o, q in zip(changes, c[::2], c[1::2], strict=True):
            print("%-20s %8.2f / %.2f, %5.2f %8.2f / %.2f, %5.2f%s" % (name, o["rail"], o["leg"], o["vin"], q["rail"], q["leg"], q["vin"], "" if o["pi_ok"] and q["pi_ok"] else "  COMPUTER LOSES ITS 5 V"))
    todays_pack()
    in_the_air()
    on_the_floor()
    if path:
        curve = []
        run(3.4, 27.0, 1.2, up, curve=curve)
        with open(path, "w", encoding="utf-8") as f:
            f.write("ms,vin,v5,plug,servo_a,battery_a\n" + "\n".join(",".join("%.3f" % v for v in row) for row in curve) + "\n")


if __name__ == "__main__":
    main(*sys.argv[1:2])
