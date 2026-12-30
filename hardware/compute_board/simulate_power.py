"""How the supplies behave when the servos pull hard: battery -> 5 V converter -> leg fuses -> 12 servos, in 2 us steps.

    python3 simulate_power.py [CSV]      table of all cases; CSV = curve of the worst start

Limits are from the data sheets (TPS56837H, TPS259470L, Littelfuse 451). Marked (e) = estimated: nobody
has measured the pack's resistance or a servo's stall current yet. There is no layout, so no copper: real drops
and temperatures are higher than these.
"""
import math
import sys

DT = 2e-6
# battery to VIN: 2 x Molicel P28A at 20 mOhm (a shop's figure), protection board, wires and XT30 (e) + 10 A fuse + AO4407A
R_IN = 0.04 + 0.022 + 0.0056 + 0.013
# servo converter as in design.supplies()
V_SET, L, FSW = 0.6 * (1 + 30.1 / 4.02), 4.7e-6, 500e3
VALLEY, RATED = 9.6, 8.0                                # typical limit with MODE = 30.1k; the converter's rating
R_HIGH, R_LOW, R_COIL = 0.0204, 0.0095, 0.0166          # coil: SPM7054VT-4R7M-D
C_OUT = 6 * 15e-6                                       # 22 uF each, less at 5 V (e)
SOFT_START = 22e-9 * 0.6 / 6e-6
# leg fuse as in design.leg()
I_LEG, R_FUSE = 3334 / 1300, 0.0283
BLANK = 100e-9 * 1.51 / 1.8e-6                          # so long a leg may exceed its limit, up to twice of it
C_LEG, ESR = 100e-6, 0.3                                # ESR (e)
TAU_MOTOR = 0.03                                        # a servo is at speed after this (e)
PLUG_RATED, FUSE_RATED = 15.0, 10.0


def run(cell, computer_w, stall, loads, t_end=0.25, starts=(0.0,) * 4, curve=None):
    """loads: torque per leg as part of the stall torque (1 = jammed). starts: when each leg begins to move, s."""
    ocv, r_motor, demand = 2 * cell, 5.0 / stall, computer_w / 0.93
    v_out, i_coil, integral = V_SET, 0.0, 0.0
    v_leg, speed = [V_SET] * 4, [0.0] * 4                # speed 0..1 of the no-load speed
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
            i_motor = 3 * (v_leg[k] - 5.0 * speed[k]) / r_motor if moving else 0.02
            i_motor = max(0.0, i_motor)
            if moving:
                speed[k] = max(0.0, speed[k] + DT / TAU_MOTOR * (i_motor / 3 / stall - loads[k]))
            i_fuse = 0.0
            if not dead[k]:
                i_fuse = max(0.0, (v_out - v_leg[k] + ESR * i_motor) / (R_FUSE + ESR))
                if i_fuse > I_LEG:
                    over[k] += DT
                    limiting[k] = limiting[k] or over[k] > BLANK
                else:
                    over[k] = max(0.0, over[k] - DT)
                    if v_out - v_leg[k] < 0.15:
                        limiting[k] = False
                i_fuse = min(i_fuse, I_LEG if limiting[k] else 2 * I_LEG)
                loss = i_fuse * max(v_out - v_leg[k], R_FUSE * i_fuse)
                a, b = chip[k]                              # fast and slow part of the chip's warming (e), 50 K/W in all
                chip[k] = [a + DT * (loss * 10 - a) / 5e-3, b + DT * (loss * 40 - b) / 10.0]
                if sum(chip[k]) > 154 - 50:                 # from 50 degrees inside the robot
                    dead[k] = True
            v_leg[k] = max(0.0, v_leg[k] + DT * (i_fuse - i_motor) / C_LEG)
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
            out["leg"] = min(out["leg"], *v_leg)
            out["i_bat"], out["i_servo"] = max(out["i_bat"], i_bat), max(out["i_servo"], total)
        d = min(1.0, v_out / vin)
        heat += DT * (1.3 * i_coil ** 2 * (d * R_HIGH + (1 - d) * R_LOW) + 0.5 * vin * i_coil * 20e-9 * FSW + 0.1)
        charge += DT * i_bat
        if curve is not None and n % 1000 == 0:
            curve.append((1000 * t, vin, v_out, min(v_leg), total, i_bat))
    out["pi_ok"] = out["vin"] > 5.09 + computer_w / 5.09 * (R_HIGH + R_COIL)       # its converter only steps down
    out.update(limited=sum(limiting), dead=sum(dead), heat=heat / t_end, i_mean=charge / t_end)
    return out


CASES = [("walking, two legs carry", (0.45, 0.10, 0.10, 0.45), (0.0,) * 4), ("standing up, all at once", (0.6,) * 4, (0.0,) * 4),
         ("standing up, 40 ms apart", (0.6,) * 4, (0.0, 0.04, 0.08, 0.12)), ("one leg jammed", (1.0, 0.10, 0.10, 0.45), (0.0,) * 4), ("all twelve jammed", (1.0,) * 4, (0.0,) * 4)]


def main(path=None):
    print("limits: converter %.0f A (cuts at about %.1f), leg %.2f A after %.0f ms, plug %.0f A, fuse %.0f A" % (RATED, VALLEY, I_LEG, 1000 * BLANK, PLUG_RATED, FUSE_RATED))
    print("%-26s %-6s %-5s %-5s| %6s %6s %6s | %7s %7s %7s | %6s %5s %5s | %5s  %s" % ("case", "stall", "cell", "Pi W", "VIN", "5 V", "leg", "servo A", "bat A", "mean A", "limit", "off", "hicc", "U4 W", "computer"))
    for stall in (0.9, 1.1):                                                      # A per servo: servodatabase.com has 0.85-1.0 for the SF006FM, 0.9-1.1 for the ES08MA II
        for cell, watts in ((4.0, 12.0), (3.4, 27.0)):                            # typical, and nearly empty with everything at full load
            for name, loads, starts in CASES:
                o = run(cell, watts, stall, loads, starts=starts)
                print("%-26s %-6.1f %-5.1f %-5.0f| %6.2f %6.2f %6.2f | %7.1f %7.1f %7.1f | %6d %5d %5d | %5.1f  %s"
                      % (name, stall, cell, watts, o["vin"], o["rail"], o["leg"], o["i_servo"], o["i_bat"], o["i_mean"], o["limited"], o["dead"], o["hiccups"], o["heat"], "keeps its 5 V" if o["pi_ok"] else "LOSES ITS 5 V"))
    if path:
        curve = []
        run(3.4, 27.0, 1.2, (0.6,) * 4, curve=curve)
        with open(path, "w", encoding="utf-8") as f:
            f.write("ms,vin,v5,leg,servo_a,battery_a\n" + "\n".join(",".join("%.3f" % v for v in row) for row in curve) + "\n")


if __name__ == "__main__":
    main(*sys.argv[1:2])
