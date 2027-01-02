"""The whole board in SPICE, made from design.py: battery, switching on, legs one after the other, full load, short circuit, off.

    python3 simulate_board.py KICAD_CONTENTS [CASE ...]      e.g. ~/Applications/KiCad/KiCad.app/Contents (its ngspice library)

Every resistor, capacitor, coil, diode and transistor of the circuit is in it with its nets, so a wrong value or a
wrong connection shows. The chips are models of what their data sheets say (thresholds, limits, soft start); the
converters are averaged, without the switching ripple. What the controller and the module do is a script.

Not in it: PCIe, USB, HDMI and camera signals (they depend on the traces), the chips' firmware, heat. The copper is in it, from resistance.json.
Marked (e) = estimated.
"""
import concurrent.futures
import ctypes
import json
import math
import pathlib
import re
import sys

import design

LIB = "PlugIns/sim/libngspice.0.dylib"
STALL = 1.0                                             # A per servo (servodatabase.com: 0.85 to 1.1)
TAU_MOTOR = 0.03                                        # s until a servo is at speed (e)
PARTS = {p["ref"]: p for p in design.PARTS}
FILE = pathlib.Path(__file__).parent / "resistance.json"                         # of the areas and traces, from simulate_layout.py
COPPER = {(net, ref): ohm for net, loads in (json.loads(FILE.read_text()) if FILE.exists() else {}).items() for ref, ohm in loads.items() if ohm and not math.isnan(ohm) and " " not in net}
DERATE = {"VIN": 0.6, "PMID": 0.75, "+5V_PI": 0.7, "+5V_SERVO": 0.7, "VBUS_OUT": 0.7, "+3V3": 0.8, "+3V3_RAW": 0.8, "+5V_CM5": 0.7, "+5V_EXT": 0.7}      # what is left of a 22 uF at that voltage (e)
MODULE_PINS = sorted({v for n, v in design.CM5.items() if v and re.fullmatch(r"GPIO\d+|SDA|SCL|MCU_INT|MCU_RUN_PI|SWDIO_PI|SWCLK_PI", v)})


def node(net):
    return "0" if net == "GND" else re.sub(r"[^a-z0-9_]", "_", net.lower().replace("+", "p"))


def value(text):
    m = re.match(r"([\d.]+)([pnumkM]?)", text)
    return float(m[1]) * {"p": 1e-12, "n": 1e-9, "u": 1e-6, "m": 1e-3, "": 1, "k": 1e3, "M": 1e6}[m[2]]


def at(net, ref):
    """The supply as this part sees it: behind the copper that leads to it."""
    return node(net) + "_" + ref.lower() if (net, ref) in COPPER else node(net)


def resistor(a, b="GND"):
    return next(value(p["value"]) for p in design.PARTS if p["ref"][0] == "R" and sorted(p["nets"].values()) == sorted((a, b)))


def step(x, width):
    return "(0.5+0.5*tanh((%s)/%g))" % (x, width)


def state(name, x, on, off, width=0.01):
    """A comparator with hysteresis: node NAME goes to 1 above ON, to 0 below OFF, within about a microsecond, and stays in between.
    A capacitor that is pushed up or down; fed back to its own threshold instead it jumped by itself in long time steps."""
    return ["B%s 0 %s_c I=1m*(%s*(1-V(%s_c))-%s*V(%s_c))" % (name, name, step("(%s)-%g" % (x, on), width), name, step("%g-(%s)" % (off, x), width), name), "C%s %s_c 0 1n" % (name, name),
            "B%s_o %s 0 V=max(0,min(1,V(%s_c)))" % (name, name, name)]                # a trace below 0 would make a resistor negative


BUCKS = {"TPS56837H": (9.6, 0.0204, 0.0), "TPS56637": (7.5, 0.026, 20e-9)}        # valley limit A, upper transistor Ohm, own soft start (2 ms) as a capacitor
COILS = {"4.7u": 0.0166, "2.2u": 0.0074}                                        # Ohm (TDK's table)


def buck(ref, p, broken=None):
    """TPS56837H or TPS56637, averaged: soft start, voltage from the FB pin, valley limit, 200 Ohm discharge when off.
    BROKEN: from that second on its upper transistor is a short circuit and the lower one gone: the battery stands behind the coil."""
    limit, upper, soft = BUCKS[p["symbol"].split(":")[1]]
    n = {k: at(v, ref) for k, v in p["nets"].items()}
    vin, en, ss, sw, fb, pg = n["8"], n["1"], n["5"], n["6"], n["2"], n["4"]
    k = ref.lower()
    alive = "*(time<%g ? 1 : 0)" % broken if broken else ""
    return [*(["C%ssoft %s 0 %g" % (k, ss, soft)] if soft else []),
            *(["B%sbroken %s %s I=(time<%g ? 0 : 1)*(V(%s)-V(%s))/%g" % (k, vin, sw, broken, vin, sw, upper)] if broken else []),
            *state(k + "on", "V(%s)*%s%s" % (en, step("V(%s)-4.0" % vin, 0.05), alive), 1.18, 1.07),
            "I%sen 0 %s 1u" % (k, en),
            "B%sss 0 %s I=V(%son)*6u*%s-(1-V(%son))*V(%s)/500" % (k, ss, k, step("3-V(%s)" % ss, 0.05), k, ss),
            "B%serr %serr 0 V=V(%son)*(min(V(%s),0.6)-V(%s))" % (k, k, k, ss, fb),
            "B%sint 0 %sint I=1u*(2e6*V(%serr)-1e5*max(0,V(%sint)-%g)+1e5*max(0,-V(%sint))-(1-V(%son))*1e5*V(%sint))" % (k, k, k, k, limit, k, k, k),
            "C%sint %sint 0 1u" % (k, k),
            "B%siref %siref 0 V=min(%g,max(0,100*V(%serr)+V(%sint)))" % (k, k, limit, k, k),
            "V%ssense %sx %s 0" % (k, k, sw), "D%sfw 0 %sx DB" % (k, k),
            "B%ssw 0 %sx I=(V(%son)*max(0,min(0.98*V(%s)-%g*I(V%ssense),V(%sflt)+1.0*(V(%siref)-I(V%ssense))))-V(%sx))*(V(%son)/0.005+(1-V(%son))/200)"
            % (k, k, k, vin, upper, k, k, k, k, k, k, k),
            "R%sflt %s %sflt 1k" % (k, sw, k), "C%sflt %sflt 0 20n" % (k, k),
            "B%sin %s 0 I=V(%son)*max(0,V(%s)*I(V%ssense))/(0.93*max(3,V(%s)))+5u" % (k, vin, k, sw, k, vin),
            "B%spg %s 0 I=V(%s)*(1-V(%son)*%s)/40" % (k, pg, pg, k, step("V(%s)-0.54" % fb, 0.003)),
            "R%sboot %s %s 1k" % (k, n["7"], sw), "R%smode %s 0 1meg" % (k, n["10"])]


def small_buck(ref, p):
    """TLV62568, averaged: 700 us soft start, 1.5 A."""
    n, k = {i: at(v, ref) for i, v in p["nets"].items()}, ref.lower()
    return [*state(k + "on", "V(%s)*%s" % (n["1"], step("V(%s)-2.45" % n["4"], 0.03)), 0.95, 0.85),
            "B%sss 0 %sss I=V(%son)*0.857u*%s-(1-V(%son))*V(%sss)/500" % (k, k, k, step("0.6-V(%sss)" % k, 0.002), k, k), "C%sss %sss 0 1n" % (k, k),
            "B%serr %serr 0 V=V(%son)*(min(V(%sss),0.6)-V(%s))" % (k, k, k, k, n["5"]),
            "B%sint 0 %sint I=1u*(2e5*V(%serr)-1e5*max(0,V(%sint)-1.5)+1e5*max(0,-V(%sint))-(1-V(%son))*1e5*V(%sint))" % ((k,) * 7), "C%sint %sint 0 1u" % (k, k),
            "V%ssense %sx %s 0" % (k, k, n["3"]), "D%sfw 0 %sx DB" % (k, k),
            "B%ssw 0 %sx I=(V(%son)*max(0,min(V(%s)-0.15*I(V%ssense),V(%sflt)+0.5*(min(1.5,max(0,5*V(%serr)+V(%sint)))-I(V%ssense))))-V(%sx))*(V(%son)/0.01+(1-V(%son))/1e5)"
            % (k, k, k, n["4"], k, k, k, k, k, k, k, k),
            "R%sflt %s %sflt 1k" % (k, n["3"], k), "C%sflt %sflt 0 10n" % (k, k),
            "B%sin %s 0 I=V(%son)*max(0,V(%s)*I(V%ssense))/(0.88*max(2,V(%s)))" % (k, n["4"], k, n["3"], k, n["4"])]


def fuse(ref, p):
    """TPS259470L: slow rise (DVDT, 2000 / pF in V per ms); above the limit for the ITIMER's time or above twice of it at once: held at the limit, off for good when too hot.
    A guard has a divider at pin 2: open while that is above 1.20 V."""
    n, k = {i: at(v, ref) for i, v in p["nets"].items() if v}, ref.lower()
    vin, out, limit = n["5"], n["6"], 3334 / resistor(p["nets"]["9"])
    over = [] if n["2"] == "0" else state(k + "ov", "V(%s)" % n["2"], 1.20, 1.09, 0.002)
    return [*over, *state(k + "on", "V(%s)*%s*(1-V(%sdead))%s" % (n["1"], step("V(%s)-2.5" % vin, 0.02), k, "*(1-V(%sov))" % k if over else ""), 1.20, 1.09),
            "B%sdv 0 %s I=V(%son)*2.0u*%s-(1-V(%son))*V(%s)/500" % (k, n["7"], k, step("7-V(%s)" % n["7"], 0.05), k, n["7"]),
            "V%ssense %sx %s 0" % (k, k, out),
            *state(k + "lim", "%s+%s+0.7*%s" % (step("1.06-V(%s)" % n["10"], 0.02), step("I(V%ssense)-%g" % (k, 2.01 * limit), 0.02), step("V(%s)-V(%sx)-0.2" % (vin, k), 0.02)), 0.9, 0.5),
            "B%smax %smax_t 0 V=%g*(3-2*V(%slim))" % (k, k, limit, k), "R%smax %smax_t %smax 1k" % (k, k, k), "C%smax %smax 0 1n" % (k, k),      # within 1 us; without it ngspice stops at a short circuit
            "B%spass %s %sx I=V(%son)*max(0,min(V(%smax),(min(V(%s),V(%s))-V(%sx))/0.0283))" % (k, vin, k, k, k, vin, n["7"], k),
            "B%silm 0 %s I=182u*I(V%ssense)" % (k, n["9"], k),
            "B%stim %s 0 I=(V(%s)-2.57)/15k*%s+1.8u*V(%sover)" % (k, n["10"], n["10"], step("0.5-V(%sover)" % k, 0.05), k), "B%sovr %sover 0 V=%s*(1-V(%slim))" % (k, k, step("I(V%ssense)-%g" % (k, limit), 0.01), k),
            "B%sheat 0 %shot I=max(0,V(%s)-V(%sx))*I(V%ssense)*V(%son)" % (k, k, vin, k, k, k), "R%shot %shot 0 10" % (k, k), "C%shot %shot 0 0.5m" % (k, k),      # 10 K/W within 5 ms (e)
            *state(k + "dead", "V(%shot)" % k, 100, -20, 1),
            *(["B%sflt %s 0 I=V(%s)*V(%sdead)/40" % (k, n["4"], n["4"], k)] if "4" in n else [])]


def usb_switch(ref, p):
    n, k = {i: at(v, ref) for i, v in p["nets"].items() if v}, ref.lower()
    limit = 19.94 / (resistor(p["nets"]["5"]) / 1000) ** 0.925                  # typical, data sheet
    return [*state(k + "on", "V(%s)" % n["3"], 2.0, 0.8, 0.05), "R%sslow %son %sup 10k" % (k, k, k), "C%sslow %sup 0 100n" % (k, k),
            "B%spass %s %s I=max(0,min(%g,(V(%s)*V(%sup)-V(%s))/0.085))" % (k, n["1"], n["6"], limit, n["1"], k, n["6"]), "R%silim %s 0 1meg" % (k, n["5"])]


def controller(p, events):
    """RP2350B: works only while its RUN pin is high; then it drives its outputs as the firmware's script says."""
    out = [*state("alive", "V(mcu_run)*%s" % step("V(p3v3_mcu)-2.7", 0.05), 2.0, 0.8, 0.05),
           "Bmcu p3v3_mcu 0 I=0.03*V(alive)*%s+V(p3v3_mcu)/20k" % step("V(p3v3_mcu)-2", 0.1), "Bcore vreg_lx 0 I=(V(vreg_lx)-1.1*V(alive))/0.2"]
    for net, points in events.items():
        name = node(net)
        out += ["V%s_s %s_s 0 PWL(%s)" % (name, name, " ".join("%g %g" % q for q in points)), "B%s_d %s 0 I=(V(%s)-3.3*V(%s_s)*V(alive))/(V(alive)>0.5 ? 50 : 1e6)" % (name, name, name, name)]
    return out


def module(clamps, watts, off_load, halt):
    """CM5: its 3.3 V comes 5 ms after 5 V and PMIC_EN; load in two steps. CLAMPS: its pins feed its 3.3 V when that is off (worst case)."""
    v = "cm5_3v3"
    out = ["Rpmic p5v_cm5 pmic_en 100k", "Dpmic pmic_en p5z DZ", "Vp5z p5z 0 4.6", *state("mod", "V(p5v_cm5)*%s" % step("V(pmic_en)-1.2", 0.05), 4.75, 4.2, 0.02),
           "Rmodd mod modd 100k", "Cmodd modd 0 72n", *state("modon", "V(modd)*%s*(time<%g ? 1 : 0)" % (step("V(mod)-0.5", 0.05), halt), 0.5, 0.4),
           "Rmodr modon modr 10k", "Cmodr modr 0 30n",
           "Bmod33 %s 0 I=(V(%s)-3.3*V(modr))*V(modon)*V(mod)/0.05+(1-V(modon)*V(mod))*V(%s)/%g" % (v, v, v, off_load), "Cmod33 %s 0 40u" % v,
           "Rboot modon boot 100k", "Cboot boot 0 200n",
           "Bmodload %s 0 I=V(modon)*V(mod)*%g*(0.3+0.7*%s)/max(4,V(%s))+0.0013*%s" % (at("+5V_CM5", "M1"), watts, step("V(boot)-0.6", 0.05), at("+5V_CM5", "M1"), step("V(p5v_cm5)-2", 0.1)), "Cmod5 %s 0 40u" % at("+5V_CM5", "M1")]
    for i, net in enumerate(MODULE_PINS):
        out.append("D%s%d %s %s DCL" % ("clamp", i, node(net), v if clamps else "far"))
    return out + ["Vfar far 0 5.5"]


def servos(starts, torque, jammed=()):
    """A motor is a resistor and a capacitor (its speed); the torque discharges it."""
    out = []
    for leg, channels in design.CHANNELS.items():
        for ch in channels:
            rail = at("SV%d" % ch, "J%d" % (10 + ch))
            r, t = 5.0 / STALL, starts.get(leg)
            out += ["R_idle%d %s 0 1k" % (ch, rail), "Rsig%d servo%d 0 20k" % (ch, ch), "Csig%d servo%d 0 60p" % (ch, ch)]
            if t is None:
                continue
            load = 1.0 if ch in jammed else torque
            out += ["Vgo%d go%d 0 PWL(0 0 %g 0 %g 1)" % (ch, ch, t, t + 1e-4), "Bmot%d %s sp%d I=V(go%d)*max(0,V(%s)-V(sp%d))/%g" % (ch, rail, ch, ch, rail, ch, r),
                    "Csp%d sp%d 0 %g" % (ch, ch, TAU_MOTOR / r), "Bload%d sp%d 0 I=%g*%s" % (ch, ch, load * STALL, step("V(sp%d)-0.05" % ch, 0.02))]
    return out


def netlist(cell=3.9, watts=12.0, hailo=2.5, nvme=2.0, clamps=True, off_load=3300.0, halt=99.0, events=None, starts=None, torque=0.6, jammed=(), t_end=0.3, extra=(), save=(), broken=(), gap=None, solver=""):
    out = ["* PiCrawler main board", ".model DCL D(is=1e-14 rs=5 n=1)", ".model DZ D(is=1e-12 rs=10)", ".model DS D(is=2e-7 rs=2 n=1.05)", ".model DG D(is=1e-20 rs=8 n=2)", ".model DTVS D(is=1e-12 bv=6.4 rs=0.1)",
           ".model PM PMOS(level=1 vto=-2.3 kp=10.8 rd=2m rs=2m)", ".model NM NMOS(level=1 vto=1.05 kp=20 rd=10m)", ".model DB D(is=1e-9 rs=8m)",
           "Vbat ocv 0 PWL(0 0 1m %g)" % (2 * cell), "Vgap gap 0 PWL(%s)" % ("0 1 %g 1 %g 0 %g 0 %g 1" % (gap[0], gap[0] + 1e-6, sum(gap), sum(gap) + 1e-6) if gap else "0 1 1 1"),
           "Bbat ocv bat_i I=V(gap)*(V(ocv)-V(bat_i))/0.062",  "Vibat bat_i bat 0", "Rjbat bat 0 1e6"]
    seen = set()
    for ref, p in PARTS.items():
        n = {k: at(v, ref) for k, v in p["nets"].items() if v}
        seen |= set(n.values())
        kind = p["symbol"].split(":")[1]
        if not p["fit"] or ref == "M1":
            continue
        if ref[0] == "R":
            out.append("R%s %s %s %g" % (ref, n["1"], n["2"], value(p["value"])))
        elif ref[0] == "C":
            c, esr = value(p["value"]), 0.3 if kind == "C_Polarized" else 0.004
            if p["value"].startswith("22u"):
                c *= DERATE.get(p["nets"]["1"], 0.9)
            out += ["C%s %s %s_e %g" % (ref, n["1"], ref, c), "R%s_e %s_e %s %g" % (ref, ref, n["2"], esr)]
        elif ref[0] == "L":
            out += ["L%s %s %s_r %g" % (ref, n["1"], ref, value(p["value"])), "R%s_r %s_r %s %g" % (ref, ref, n["2"], COILS.get(p["value"], 0.0166))]
        elif kind == "LED":
            out.append("D%s %s %s DG" % (ref, n["2"], n["1"]))
        elif kind == "BAT54C":
            out += ["D%sa %s %s DS" % (ref, n["1"], n["3"]), "D%sb %s %s DS" % (ref, n["2"], n["3"])]
        elif kind == "D_TVS":
            out.append("D%s %s %s DTVS" % (ref, n["2"], n["1"]))
        elif kind == "Polyfuse":
            out.append("R%s %s %s 0.3" % (ref, n["1"], n["2"]))                  # (e)
        elif kind == "Fuse":
            out.append("R%s %s %s 0.0056" % (ref, n["1"], n["2"]))
        elif kind == "AO4407A":
            out += ["M%s %s %s %s %s PM" % (ref, n["5"], n["4"], n["1"], n["1"]), "D%s %s %s DB" % (ref, n["5"], n["1"])]
        elif kind == "AO3400A":
            out.append("M%s %s %s 0 0 NM" % (ref, n["3"], n["1"]))
        elif kind in BUCKS:
            out += buck(ref, p, dict(broken).get(ref))
        elif kind == "TLV62568DBV":
            out += small_buck(ref, p)
        elif kind == "TPS259470L":
            out += fuse(ref, p)
        elif kind == "AP2553W6":
            out += usb_switch(ref, p)
        elif kind == "AP2204K-3.3":
            out.append("B%s %s %s I=max(0,min(0.15,(min(3.3,V(%s)-0.2)-V(%s))/0.2))" % (ref, n["1"], n["5"], n["1"], n["5"]))
        elif kind == "TLV75533PDBV":                                             # 3.3 V, 0.5 A; on above 1.0 V, surely off below 0.3 V: in the middle here. Off it empties its output (e: 120 Ohm)
            k = ref.lower()
            out += [*state(k + "on", "V(%s)*%s" % (n["3"], step("V(%s)-1.3" % n["1"], 0.05)), 0.7, 0.6),
                    "B%s %s %s I=V(%son)*max(0,min(0.5,(min(3.3,V(%s)-0.1)-V(%s))/0.1))" % (k, n["1"], n["5"], k, n["1"], n["5"]), "B%sdis %s 0 I=(1-V(%son))*V(%s)/120" % (k, n["5"], k, n["5"])]
        elif kind == "TCA4307":                                                  # passes a low on, never a high: 1 V behind 100k on the module's side is all it can feed
            k = ref.lower()
            out += ["B%spre %spre 0 V=min(1,V(%s))" % (k, k, n["8"]), "R%sda %spre %s 100k" % (k, k, n["6"]), "R%scl %spre %s 100k" % (k, k, n["3"]), "B%s %s 0 I=0.003*%s" % (k, n["8"], step("V(%s)-2.3" % n["8"], 0.1))]
        elif kind == "INA238":
            out += ["R%sbus %s 0 1meg" % (ref, n["8"]), "R%sin %s %s 92k" % (ref, n["10"], n["9"]), "B%s %s 0 I=0.00064*%s" % (ref, n["6"], step("V(%s)-2.5" % n["6"], 0.1))]
        elif kind == "INA3221":                                                  # 0.45 mA, and up to 20 uA out of every shunt
            out.append("B%s %s 0 I=0.00045*%s" % (ref, n["4"], step("V(%s)-2.5" % n["4"], 0.1)))
        elif kind == "RP2350B":
            out += controller(p, events or {})
    out += module(clamps, watts, off_load, halt) + servos(starts or {}, torque, jammed)
    out += ["Bhailo %s 0 I=%g/3.3*%s" % (at("+3V3", "J53"), hailo + 0.5, step("V(p3v3)-2.9", 0.05)), "Bnvme %s 0 I=%g/3.3*%s" % (at("+3V3", "J54"), nvme, step("V(p3v3)-2.9", 0.05)),
            "Bswitch %s 0 I=0.6*%s" % (at("+1V0", "U17"), step("V(p1v0)-0.85", 0.02)), "Bfan p5v_ext 0 I=0.15*%s" % step("V(p5v_ext)-3", 0.1),
            "Bimu p3v3_sens 0 I=0.02*%s" % step("V(p3v3_sens)-2.4", 0.05), "Btof p3v3_sens 0 I=0.15*%s" % step("V(p3v3_sens)-2.9", 0.05), "Ctof p3v3_sens 0 10u"]      # the distance sensor at its highest; its module's capacitors (e)
    out += ["Rcopper_%s_%s %s %s %g" % (node(net), ref, node(net), at(net, ref), ohm) for (net, ref), ohm in COPPER.items()]
    out += ["Rfloat_%d %s 0 100meg" % (i, x) for i, x in enumerate(sorted(seen - {"0"}))]
    save = ["v(%s)" % s for s in save] + ["i(vibat)"]
    return [*out, *extra, ".options %s gmin=1e-11" % solver, ".save " + " ".join(save), ".tran 20u %g 0 50u uic" % t_end, ".end"]


class Spice:
    def __init__(self, contents):
        self.log, lib = [], ctypes.CDLL(str(pathlib.Path(contents).expanduser() / LIB))
        self.lib = lib
        text = ctypes.CFUNCTYPE(ctypes.c_int, ctypes.c_char_p, ctypes.c_int, ctypes.c_void_p)
        leave = ctypes.CFUNCTYPE(ctypes.c_int, ctypes.c_int, ctypes.c_bool, ctypes.c_bool, ctypes.c_int, ctypes.c_void_p)
        self.keep = text(self._print), text(lambda *_: 0), leave(lambda *_: 0)
        lib.ngSpice_Init(*self.keep, None, None, None, None)

        class Vector(ctypes.Structure):
            _fields_ = [("name", ctypes.c_char_p), ("type", ctypes.c_int), ("flags", ctypes.c_short), ("real", ctypes.POINTER(ctypes.c_double)), ("complex", ctypes.c_void_p), ("n", ctypes.c_int)]
        lib.ngGet_Vec_Info.restype, lib.ngGet_Vec_Info.argtypes = ctypes.POINTER(Vector), [ctypes.c_char_p]

    def _print(self, line, *_):
        self.log.append(line.decode(errors="replace"))
        return 0

    def run(self, lines, names):
        self.lib.ngSpice_Circ((ctypes.c_char_p * (len(lines) + 1))(*[s.encode() for s in lines], None))
        self.lib.ngSpice_Command(b"run")
        out = {}
        for name in ("time", "vibat#branch", *names):
            v = self.lib.ngGet_Vec_Info(name.encode())
            if not v or v.contents.n < 10:
                raise RuntimeError("no result for %s:\n%s" % (name, "\n".join(self.log[-25:])))
            out[name] = v.contents.real[:v.contents.n]
        end = float(next(q for q in lines if q.startswith(".tran")).split()[2])
        if out["time"][-1] < 0.999 * end:                                       # ngspice gives up without an error code
            raise RuntimeError("stopped at %g of %g s:\n%s" % (out["time"][-1], end, "\n".join(self.log[-12:])))
        out["bat_a"] = out.pop("vibat#branch")
        return out


RAILS = ("vin", "vin_mcu", "p3v3_mcu", "p5v_pi", "p5v_cm5", "p5v_ext", "cm5_3v3", "p3v3_raw", "p3v3", "p3v3_sens", "p1v0", "p5v_servo", "p5v_rf", "p5v_lf", "p5v_lr", "p5v_rr")
WATCH = (*RAILS, "mcu_run", "pi_en", "pi_on", "v33_en", "adc_rf", "bat_sense", "flt", "hdmi_5v", "gpio12", "gpio0", "imu_int", "imu_nrst", "u20dead", "u21dead", "u22dead", "u23dead", "en_pi", "pg_3v3", "pg_pi")
LOADS = {"module": at("+5V_CM5", "M1"), "Hailo": at("+3V3", "J53"), "NVMe": at("+3V3", "J54"), **{"servo %d" % c: at("SV%d" % c, "J%d" % (10 + c)) for c in range(12)}}
ON, LEGS_ON = 0.02, 0.09                                # the button; the servos' supply


def script(legs=True, off_at=None, short=False):
    """What the controller's firmware will do. The button holds EN_PI until the module's own 3.3 V does."""
    e = {"EN_PI": [(0, 0), (ON, 0), (ON + 1e-4, 1), (0.08, 1), (0.0801, 0)], "PI_KILL": [(0, 0)], "EN_SERVO": [(0, 0)]}
    if legs:
        e["EN_SERVO"] = [(0, 0), (LEGS_ON, 0), (LEGS_ON + 1e-4, 1)]
        for i, leg in enumerate(design.LEGS):
            t = 0.105 + 0.005 * i
            e["EN_" + leg] = [(0, 0), (t, 0), (t + 1e-4, 1)]
    if off_at:
        e["PI_KILL"] = [(0, 0), (off_at, 0), (off_at + 1e-4, 1), (off_at + 0.25, 1), (off_at + 0.2501, 0)]
        e["EN_SERVO"] = [*e["EN_SERVO"], (off_at - 0.02, 1), (off_at - 0.0199, 0)] if legs else e["EN_SERVO"]
    return e


LEAKS = ("Roled1 p3v3 sda_ext 4.7k", "Roled2 p3v3 scl_ext 4.7k", "Rint p3v3_sens %s 100" % node(PARTS["U13"]["nets"]["14"]), "Rtof1 p3v3_sens gpio0 10k", "Rtof2 p3v3_sens gpio1 10k", "Ruart p3v3 gpio15 1k")      # modules on the plugs and the IMU's interrupt line, all high (e)
SENSORS_OFF, SENSORS_ON = 0.12, 0.17
STAGGER = {leg: 0.15 + 0.04 * i for i, leg in enumerate(design.LEGS)}
TOGETHER = dict.fromkeys(design.LEGS, 0.15)
CASES = {
    "switching on": dict(events=script(legs=False), t_end=0.15),
    "standing up, legs 40 ms apart": dict(events=script(), starts=STAGGER, t_end=0.36),
    "standing up, all at once": dict(events=script(), starts=TOGETHER, t_end=0.3),
    "nearly empty, everything at full load": dict(events=script(), starts=STAGGER, cell=3.4, watts=13.0, hailo=8.25, nvme=4.0, t_end=0.36),
    "short circuit at one leg": dict(events=script(), starts={k: v for k, v in STAGGER.items() if k != "RF"}, extra=("Vsh sh 0 PWL(0 0 0.2 0 0.2001 1)", "Bsh p5v_rf 0 I=V(sh)*V(p5v_rf)/0.05"), t_end=0.4),
    "one servo jammed": dict(events=script(), starts=STAGGER, torque=0.3, jammed=(10,), t_end=0.5),
    # as on the robot on 2026-12-31: a whole leg blocked; the battery's plug without contact for a moment (start in s, length in s)
    "one leg jammed, all three servos": dict(events=script(), starts=STAGGER, torque=0.3, jammed=(9, 10, 11), t_end=0.35),      # 3 ms later U23 begins to hold 2.56 A; ngspice stops there
    **{"battery's plug loose for %g ms" % ms: dict(events=script(), starts=STAGGER, torque=0.3, gap=(0.32, ms / 1000), t_end=0.4) for ms in (0.05,)},
    "battery's plug pulled for good": dict(events=script(legs=False), gap=(0.16, 9.0), t_end=0.22),
    "switching off": dict(events=script(legs=False, off_at=0.16), t_end=0.7),
    "switching off, module takes little current": dict(events=script(legs=False, off_at=0.16), off_load=33000.0, t_end=0.7),
    "switching off by itself (shutdown)": dict(events=script(legs=False), off_load=33000.0, halt=0.16, t_end=0.7, extra=LEAKS),
    # the battery is full and the upper transistor of a converter becomes a short circuit: the worst that can happen to module and cards
    # a hung IMU: software pulls GPIO23 low for 50 ms (ten seconds on the robot) and holds the two buses low meanwhile
    "sensors switched off and on": dict(events=script(legs=False), t_end=0.21, extra=(*LEAKS, "Voff off 0 PWL(0 0 %g 0 %g 1 %g 1 %g 0)" % (SENSORS_OFF, SENSORS_OFF + 1e-4, SENSORS_ON, SENSORS_ON + 1e-4),
                                        *("Boff%d %s 0 I=V(off)*V(%s)/50" % (i, n, n) for i, n in enumerate(("gpio23", "gpio0", "gpio1", "gpio12", "gpio13", "gpio5"))))),
    "converter broken: 5 V computer": dict(events=script(legs=False), cell=4.2, broken=(("U3", 0.13),), t_end=0.16),
    "converter broken: 3.3 V": dict(events=script(legs=False), cell=4.2, broken=(("U5", 0.13),), t_end=0.16),
    "converter broken: 3.3 V, cards idle": dict(events=script(legs=False), cell=4.2, watts=3.0, hailo=0.1, nvme=0.1, broken=(("U5", 0.13),), t_end=0.16),
    "converter broken: 5 V, module idle": dict(events=script(legs=False), cell=4.2, watts=3.0, hailo=0.1, nvme=0.1, broken=(("U3", 0.13),), t_end=0.16),
}
MOST = {"p3v3_sens": 3.6, "p5v_cm5": 6.0, "p5v_ext": 6.0, "p3v3": 3.8, "cm5_3v3": 3.8}                             # V: the module's absolute limits; for cards (e)


SOLVERS = ("method=gear reltol=2e-3 abstol=1e-7 vntol=1e-5 itl4=60", "method=gear reltol=2e-3 abstol=1e-5 vntol=1e-4 itl4=200", "method=trap reltol=2e-3 abstol=1e-7 vntol=1e-5 itl4=60",
           "method=trap reltol=5e-3 abstol=1e-5 vntol=1e-4 itl4=200")


def after(r, name, t0, t1=9.0):
    return [v for t, v in zip(r["time"], r[name]) if t0 <= t <= t1]


def rise(r, name, level):
    return next((1000 * t for t, v in zip(r["time"], r[name]) if v >= level), None)


def simulate(contents, case):
    """Where one way of solving gets stuck at a sudden step, the next one goes through; they agree where both do."""
    for solver in SOLVERS:
        try:
            return case, Spice(contents).run(netlist(save=(*WATCH, *LOADS.values()), solver=solver, **CASES[case]), (*WATCH, *LOADS.values()))
        except RuntimeError as e:
            stuck = e
    raise stuck


def report(case, r):
    end = r["time"][-1]
    ms = lambda name, level: "never" if rise(r, name, level) is None else "%.1f ms" % (rise(r, name, level) - 1000 * ON)      # noqa: E731
    print("\n== " + case)
    print("   up after the button: 5 V %s, module 3.3 V %s, board 3.3 V %s, 1.0 V %s" % (ms("p5v_pi", 4.75), ms("cm5_3v3", 3.1), ms("p3v3", 3.1), ms("p1v0", 0.95)))
    print("   end: " + ", ".join("%s %.2f" % (n, r[n][-1]) for n in RAILS))
    print("   controller's RUN pin %.2f V before the button, highest battery current %.1f A" % (after(r, "mcu_run", 0.0, ON)[-1], max(r["bat_a"])))
    print("   highest: " + ", ".join("%s %.2f%s" % (n, max(r[n]), "" if max(r[n]) < MOST.get(n, 99) else " TOO MUCH") for n in ("p5v_pi", "p5v_cm5", "p5v_ext", "p3v3_raw", "p3v3", "p3v3_sens", "cm5_3v3")))
    if case.startswith("switching off"):
        for name, level in (("cm5_3v3", 0.5), ("p3v3", 0.5), ("p3v3_sens", 0.5), ("p5v_pi", 0.5), ("p5v_ext", 0.5)):
            low = next((t for t, v in zip(r["time"], r[name]) if t > 0.16 and v < level), None)
            print("   %s below %.1f V: %s" % (name, level, "never" if low is None else "%.0f ms after the start of switching off" % (1000 * (low - 0.16))))
        print("   highest 5 V after PI_KILL is released: %.2f V" % max(after(r, "p5v_pi", 0.42), default=float("nan")))
    if case.startswith("sensors"):
        print("   before: %.2f V; off, last millisecond: supply %.2f V, IMU's reset %.2f V, interrupt %.2f V, buses %.2f and %.2f V; on again: 3.1 V after %.1f ms, other 3.3 V at least %.2f V"
              % (after(r, "p3v3_sens", 0.11, SENSORS_OFF)[-1], *(max(after(r, n, SENSORS_ON - 0.001, SENSORS_ON)) for n in ("p3v3_sens", "imu_nrst", "imu_int", "gpio12", "gpio0")),
                 1000 * (next(t for t, v in zip(r["time"], r["p3v3_sens"]) if t > SENSORS_ON and v > 3.1) - SENSORS_ON), min(after(r, "p3v3", 0.1))))
    if "for good" in case:
        gone = CASES[case]["gap"][0]
        for name, level in (("pg_pi", 1.0), ("cm5_3v3", 3.0), ("p3v3_mcu", 2.9)):
            low = next((t for t, v in zip(r["time"], r[name]) if t > gone and v < level), None)
            print("   %s below %.1f V: %s" % (name, level, "never" if low is None else "%.2f ms after the plug" % (1000 * (low - gone))))
    for i, leg in enumerate(design.LEGS):
        trip = rise(r, "u2%ddead" % i, 0.5)
        if trip:
            print("   leg %s off at %.1f ms, fault line %.2f V, leg voltage %.2f V" % (leg, trip, r["flt"][-1], r[node("+5V_" + leg)][-1]))
    if "RF" in design.LEGS and end > 0.2 and "off" not in case:
        print("   current signal of leg RF, highest: %.2f V" % max(r["adc_rf"]))
    if end > 0.2 and "off" not in case:
        print("   from 0.149 s, lowest: " + ", ".join("%s %.2f" % (n, min(after(r, n, 0.149))) for n in RAILS) + "; tripped legs: %d" % sum(r["u2%ddead" % i][-1] > 0.5 for i in range(4)))
        if COPPER:
            print("   at the plugs, lowest: " + ", ".join("%s %.2f" % (n, min(after(r, v, 0.149))) for n, v in LOADS.items()))


def fixed_values():
    """What needs no curve: (name, value, lowest, highest, unit); limits from the data sheets."""
    out = []
    for name, net, low, high in (("5 V computer", "PI_FB", 4.85, 5.25), ("5 V servos", "SRV_FB", 4.8, 6.0), ("3.3 V", "V33_FB", 3.2, 3.45), ("1.0 V", "V10_FB", 0.95, 1.1)):
        rail = {"PI_FB": "+5V_PI", "SRV_FB": "+5V_SERVO", "V33_FB": "+3V3_RAW", "V10_FB": "+1V0"}[net]
        out.append((name, 0.6 * (1 + resistor(rail, net) / resistor(net)), low, high, "V"))
    for leg in design.LEGS:
        out.append(("leg %s, current limit" % leg, 3334 / resistor("ILM_" + leg), 0.5, 6.0, "A"))
    shunt = next(value(p["value"]) for p in design.PARTS if p["ref"] == "RS0")
    out += [("one step of a servo's current", 40e-6 / shunt * 1000, 0, 10, "mA"), ("offset of a servo's current, highest", 80e-6 / shunt * 1000, 0, 20, "mA"),
            ("highest current of a servo that can be read", 163.8e-3 / shunt, 3.0, 99, "A"), ("heat in a shunt at the leg's limit", (3334 / resistor("ILM_RF")) ** 2 * shunt * 1000, 0, 250, "mW")]
    ilm = resistor("ILM_RF")
    out += [("ADC at twice the leg limit", 182e-6 * 2 * 3334 / ilm * ilm, 0.0, 3.3, "V"),
            ("ADC at a full battery", 8.4 * resistor("BAT_SENSE") / (resistor("BAT_SENSE") + resistor("VIN", "BAT_SENSE")), 0.0, 3.3, "V"),
            ("USB-C input limit", 1110 / resistor("CHG_ILIM"), 0.5, 3.0, "A"), ("USB port limit, lowest", 20.26 / (resistor("USB_ILIM") / 1000) ** 0.956, 0.5, 2.1, "A"), ("USB port limit, highest", 20.08 / (resistor("USB_ILIM") / 1000) ** 0.904, 0.5, 1.5, "A")]
    for name, net, rail, most, least in (("module", "GCM_OV", "+5V_PI", 6.0, 5.25), ("sound, USB, fan", "GEX_OV", "+5V_PI", 6.0, 5.25), ("3.3 V", "G33_OV", "+3V3_RAW", 3.8, 3.45)):       # 1.183 to 1.223 V, 1 % resistors
        up, low = resistor(rail, net), resistor(net)
        out += [("guard of the %s opens, lowest" % name, 1.183 * (1 + up * 0.99 / low / 1.01), least, most, "V"), ("guard of the %s opens, highest" % name, 1.223 * (1 + up * 1.01 / low / 0.99), least, most, "V")]
    low, up = resistor("CHG_TS"), next(value(p["value"]) for p in design.PARTS if p["ref"][0] == "R" and "CHG_TS" in p["nets"].values() and "GND" not in p["nets"].values())
    for name, ohm, a, b in (("charging allowed at 25 C", 10000, 44.75, 68.25), ("charging stopped at -5 C", 34500, 73.25, 100), ("charging stopped at 65 C", 2580, 0, 34.375)):      # 103AT (e for the two ends)
        r = 1 / (1 / ohm + 1 / low)
        out.append((name, 100 * r / (r + up), a, b, "% of REGN"))
    for name, ohm, farad in (("I2C bus, rise", 1800, 150e-12), ("I2C of the IMU, rise", resistor("GPIO12", "+3V3_SENS"), 60e-12), ("I2C of the distance sensor, rise", resistor("GPIO0", "+3V3_SENS"), 60e-12), ("I2C of the plugs, rise", resistor("SDA_EXT", "+3V3"), 150e-12)):      # capacitance (e)
        out.append((name, 0.847 * ohm * farad * 1e9, 0, 300, "ns"))
    out.append(("sensors' switch while the module runs", 3.3 / (1 + resistor("GPIO23", "CM5_3V3") / (1 / (1 / resistor("GPIO23") + 1 / 50e3))), 1.0, 5.5, "V"))      # 50k: the pin's own pull-down (e)
    out.append(("servo pulse, rise at 1 m of wire", 2.2 * 380 * 110e-12 * 1e9, 0, 1000, "ns"))
    caps = [value(p["value"]) for p in design.PARTS if p["ref"][0] == "C" and "GND" in p["nets"].values() and {"XIN", "XTAL"} & set(p["nets"].values())]
    out.append(("crystal's load", (caps[0] / 2 + 3e-12) * 1e12, 8.0, 12.0, "pF"))
    for p in design.PARTS:
        if p["symbol"] == "Device:LED":
            k, a = p["nets"][1] if 1 in p["nets"] else p["nets"]["1"], p["nets"][2] if 2 in p["nets"] else p["nets"]["2"]
            series = [q for q in design.PARTS if q["ref"][0] == "R" and {k, a} - {"GND", "+3V3_MCU", "CM5_3V3"} & set(q["nets"].values())]
            ohm = min((value(q["value"]) for q in series if set(q["nets"].values()) & ({k, a} - {"GND", "+3V3_MCU", "CM5_3V3", "+3V3"})), default=0)
            supply = 5.09 if any(n.startswith("LEGLED") for n in (k, a)) else 3.3
            forward = 2.0 if "red" in p["value"] or "orange" in p["value"] else 2.8
            out.append(("light " + p["value"], 1000 * (supply - forward) / ohm if ohm else 0, 0.2, 12.0, "mA"))
    return out


def main(contents, *wanted):
    if not wanted:
        print("== fixed values")
        for name, v, low, high, unit in fixed_values():
            print("   %-34s %8.2f %-10s %s" % (name, v, unit, "ok" if low <= v <= high else "WRONG: %g to %g" % (low, high)))
    names = [c for c in CASES if not wanted or any(w in c for w in wanted)]
    with concurrent.futures.ProcessPoolExecutor(6) as pool:                       # ngspice: one circuit per process
        for job in [pool.submit(simulate, contents, c) for c in names]:
            report(*job.result())


if __name__ == "__main__":
    main(*sys.argv[1:])
