"""The main board: every part and what its pins connect to. CM5, PCIe switch, Hailo and NVMe on M.2, 12 servos, charger, sound, IMU.

make_schematic.py turns this into the KiCad schematic, make_floorplan.py checks the size, so change the
circuit here and not in KiCad. Values follow the data sheets (README.md).
"""
import pathlib

# Seen from above, the robot's front (camera) at the lower edge, so its right legs are on the left. Today's plate is about
# 93 x 60 mm with 28 mm left and 7 mm right of the holes (photos of 2026-12-30, scaled by the holes' 58 x 49 mm); this one
# grows 1 mm to the right, 6 to the left and 14 to the rear. Fixed rule: the front edge stays 6 mm before the front holes,
# as today, and no cable leaves there, or the board gets into the camera's picture.
BOARD = (100.0, 75.0)
FRONT = 6.0
HOLES = [(34.0, 20.0), (92.0, 20.0), (34.0, 69.0), (92.0, 69.0)]                      # Raspberry Pi HAT pattern
# M.2 cards: length from the socket's locating pegs to the screw, as on Raspberry Pi's CM5 IO board (NVMe: 28.25 there for a 2230 card, 12 mm more for a 2242). The screw (M2 x 3) goes into a
# threaded spacer soldered to the card's side; 2.5 mm belongs to a 4.2 mm high socket.
CARD_SCREW = {"J54": 40.25, "J53": 78.25}
SPACER = ("Mounting_Wuerth:Mounting_Wuerth_WA-SMSI-M2_H2.5mm_9774025243", "9774025243R")
MODULE_PLUG = ("10164227-1004A1RLF", ((2.5, 17.0), (2.5, -17.0)))                          # Amphenol, 4 mm; M1 in the layout is these two plugs (centres seen from M1, y down)
MODULE_PLUG_SIZE = (22.6, 3.8)                                                           # with its soldered feet; length as Hirose DF40HC, same pattern
assert BOARD[1] - max(y for _, y in HOLES) <= FRONT, "the board sticks out towards the camera"
LEGS = ("LR", "LF", "RR", "RF")                                                       # in the order of the channels
CHANNELS = {"RF": (9, 10, 11), "LF": (3, 4, 5), "LR": (0, 1, 2), "RR": (6, 7, 8)}     # Picrawler.PIN_LIST

R0402, R0603, R1210 = ("Resistor_SMD:R_%s" % s for s in ("0402_1005Metric", "0603_1608Metric", "1210_3225Metric"))
C0402, C0603, C1206 = ("Capacitor_SMD:C_%s" % s for s in ("0402_1005Metric", "0603_1608Metric", "1206_3216Metric"))
C0805 = "Capacitor_SMD:C_0805_2012Metric"
LED = "LED_SMD:LED_0603_1608Metric"
HEADER = "Connector_PinHeader_2.54mm:PinHeader_1x%02d_P2.54mm_Vertical"
SOT23, SOT235, SOT236 = ("Package_TO_SOT_SMD:SOT-23%s" % s for s in ("", "-5", "-6"))
BUTTON = "Button_Switch_SMD:SW_SPST_B3U-1000P"


def _switch_pins():
    """PI7C9X2G304EL, data sheet DS39931 chapter 4.1."""
    named = {"A5": "PETP0", "A7": "PETN0", "B4": "PERP0", "B6": "PERN0", "A31": "PETP1", "A29": "PETN1", "B32": "PERP1", "B30": "PERN1",
             "A25": "PETP2", "A23": "PETN2", "B26": "PERP2", "A27": "PERN2", "A11": "PETP3", "A13": "PETN3", "B10": "PERP3", "A9": "PERN3",
             "A21": "REFCLKP", "A19": "REFCLKN", "A17": "AVDDH", "B14": "REXT", "B16": "REXT_GND", "B18": "AGND", "B22": "AGND",
             "AG35": "REFCLKI_P", "AF34": "REFCLKI_N", "N35": "REFCLKO_P0", "R35": "REFCLKO_N0", "U35": "REFCLKO_P1", "W35": "REFCLKO_N1",
             "AA35": "REFCLKO_P2", "AC35": "REFCLKO_N2", "M34": "IREF", "AP28": "CLKBUF_PD", "N1": "PERST_L", "G1": "DWNRST_L1", "K2": "DWNRST_L2",
             "W1": "VC1_EN", "AD2": "RXPOLINV_DIS", "AP22": "PL_512B", "Y2": "PRSNT1", "AA1": "PRSNT2", "AP6": "SLOTCLK", "AP14": "SLOT_IMP1", "AR15": "SLOT_IMP2",
             "AM34": "PORTSTATUS0", "AN35": "PORTSTATUS1", "AK34": "PORTSTATUS2", "AL35": "EECLK", "AH34": "EEPD", "AG1": "SMBCLK", "AF2": "SMBDATA", "AJ35": "SCAN_EN",
             "AP8": "GPIO0", "AR5": "GPIO1", "AR7": "GPIO2", "AP10": "GPIO3", "AR9": "GPIO4", "AR11": "GPIO5", "AP12": "GPIO6", "AR13": "GPIO7", "AH2": "PWR_SAV",
             "L1": "TEST1", "U1": "TEST2", "V2": "TEST3", "AC1": "TEST4", "AE1": "TEST5", "AP20": "TEST6",
             "J35": "TCK", "K34": "TMS", "L35": "TDO", "G35": "TDI", "H34": "TRST_L", "F2": "VDDR", "F34": "VDDR", "M2": "VDDR", "AP18": "VDDR", "AP30": "VDDR",
             "AR31": "VDDR", "AR19": "VDDR", "P34": "CVDDR", "T34": "CVDDR", "Y34": "CVDDR", "P2": "VDDCAUX", "R1": "VDDCAUX", "T2": "VAUX", "V34": "CGND", "AB34": "CGND",
             "T": "AVDD", "B": "VDDC", "R": "VDDC", "L": "VDDC", "GND": "VSS"}
    power = ("AVDD", "VDD", "CVDD", "VAUX", "AGND", "CGND", "VSS")
    out = ("PET", "REFCLKO", "DWNRST", "PORTSTATUS", "EECLK", "TDO")
    return [(p, n, "power_in" if n.startswith(power) else "output" if n.startswith(out) else "bidirectional" if n.startswith(("GPIO", "EEPD", "SMBDATA", "SCAN")) else "passive" if n.startswith(("REXT", "IREF")) else "input")
            for p, n in named.items()] + [(p, "NC", "no_connect") for p in SWITCH_LANDS if p not in named]


ROWS = ("A B C D E F G H J K L M N P R T U V W Y AA AB AC AD AE AF AG AH AJ AK AL AM AN AP AR").split()
SWITCH_LANDS = (["A%d" % n for n in range(1, 36, 2)] + ["B%d" % n for n in range(2, 35, 2)] + ["AR%d" % n for n in range(1, 36, 2)] + ["AP%d" % n for n in range(2, 35, 2)]
                + [r + c for r in ["B"] + ROWS[2:33:2] + ["AP"] for c in ("1", "35")] + [r + c for r in ROWS[3:32:2] for c in ("2", "34")])

# own symbols: name -> [(pin, name, type)], first half drawn left, second half right
SYMBOLS = {
    "PI7C9X2G304EL": _switch_pins(),
    "TPS56837H": [("8", "VIN", "power_in"), ("1", "EN", "input"), ("10", "MODE", "passive"), ("5", "SS", "passive"), ("3", "AGND", "power_in"),
                  ("7", "BOOT", "passive"), ("6", "SW", "power_out"), ("2", "FB", "input"), ("4", "PG", "open_collector"), ("9", "PGND", "power_in")],
    "TPS56637": [("8", "VIN", "power_in"), ("1", "EN", "input"), ("10", "MODE", "passive"), ("5", "NC", "passive"), ("3", "AGND", "power_in"),
                 ("7", "BOOT", "passive"), ("6", "SW", "power_out"), ("2", "FB", "input"), ("4", "PG", "open_collector"), ("9", "PGND", "power_in")],
    "TPS259470L": [("5", "IN", "power_in"), ("1", "EN", "input"), ("2", "OVLO", "input"), ("7", "DVDT", "passive"), ("8", "GND", "power_in"),
                   ("6", "OUT", "power_out"), ("9", "ILM", "passive"), ("10", "ITIMER", "passive"), ("3", "AUXOFF", "open_collector"), ("4", "~{FLT}", "open_collector")],
    "AO4407A": [("5", "D", "passive"), ("6", "D", "passive"), ("7", "D", "passive"), ("8", "D", "passive"),
                ("1", "S", "passive"), ("2", "S", "passive"), ("3", "S", "passive"), ("4", "G", "input")],
    "AP2553W6": [("1", "IN", "power_in"), ("3", "EN", "input"), ("2", "GND", "power_in"), ("6", "OUT", "power_out"), ("5", "ILIM", "passive"), ("4", "~{FAULT}", "open_collector")],
    "TCA4307": [("8", "VCC", "power_in"), ("4", "GND", "power_in"), ("1", "EN", "input"), ("5", "READY", "open_collector"), ("6", "SDAIN", "bidirectional"), ("3", "SCLIN", "bidirectional"),
                ("7", "SDAOUT", "bidirectional"), ("2", "SCLOUT", "bidirectional")],
    "BNO086": [("3", "VDD", "power_in"), ("28", "VDDIO", "power_in"), ("2", "GND", "power_in"), ("25", "GND", "power_in"), ("4", "BOOTN", "input"), ("5", "PS1", "input"), ("6", "PS0", "input"),
               ("9", "CAP", "passive"), ("10", "CLKSEL0", "input"), ("26", "CLKSEL1", "bidirectional"), ("27", "XIN32", "bidirectional"), ("11", "NRST", "input"), ("18", "H_CSN", "input"), ("17", "SA0", "input"),
               ("19", "H_SCL", "bidirectional"), ("20", "H_SDA", "bidirectional"), ("14", "H_INTN", "output"), ("15", "ENV_SCL", "bidirectional"), ("16", "ENV_SDA", "bidirectional")]
              + [(str(n), "NC", "no_connect") for n in (1, 7, 8, 12, 13, 21, 22, 23, 24)],
}
# M.2 key M, named as the board sees it: PET = the switch sends
_m2 = {**{n: "GND" for n in (1, 3, 9, 15, 21, 27, 33, 39, 45, 51, 57, 71, 73, 75)}, **{n: "3V3" for n in (2, 4, 12, 14, 16, 18, 70, 72, 74)},
       41: "PERn0", 43: "PERp0", 47: "PETn0", 49: "PETp0", 50: "~{PERST}", 52: "~{CLKREQ}", 53: "REFCLKn", 54: "~{PEWAKE}", 55: "REFCLKp", 68: "SUSCLK", 69: "PEDET"}
SYMBOLS["M2_KEY_M"] = [(str(n), _m2.get(n, "NC"), "passive") for n in range(1, 76) if not 59 <= n <= 66] + [("MP", "MP", "passive")]
SYMBOLS["INA238"] = [("10", "IN+", "input"), ("9", "IN-", "input"), ("8", "VBUS", "input"), ("3", "~{ALERT}", "open_collector"), ("7", "GND", "power_in"),
                     ("6", "VS", "power_in"), ("5", "SCL", "input"), ("4", "SDA", "bidirectional"), ("2", "A0", "input"), ("1", "A1", "input")]
SYMBOLS["INA3221"] = [("4", "VS", "power_in"), ("16", "VPU", "passive"), ("3", "GND", "power_in"), ("17", "PAD", "passive"), ("6", "SCL", "input"), ("7", "SDA", "bidirectional"), ("5", "A0", "input"),
                      ("12", "IN+1", "input"), ("11", "IN-1", "input"), ("15", "IN+2", "input"), ("14", "IN-2", "input"), ("2", "IN+3", "input"), ("1", "IN-3", "input"),
                      ("9", "~{CRIT}", "open_collector"), ("8", "~{WARN}", "open_collector"), ("10", "PV", "open_collector"), ("13", "TC", "open_collector")]
SYMBOLS["SHUNT"] = [("1", "1", "passive"), ("3", "S1", "passive"), ("2", "2", "passive"), ("4", "S2", "passive")]      # 3 and 4: copper taps at the inner ends of its pads
SYMBOLS["USB3_A_X2"] = [(str(n + 9 * k), name + "ba"[k], "passive") for k in (0, 1) for n, name in enumerate(("VBUS", "D-", "D+", "GND", "SSRX-", "SSRX+", "DRAIN", "SSTX-", "SSTX+"), 1)] + [("SH", "SHIELD", "passive")]
SYMBOLS["74LVC1G3157"] = [("1", "B2", "passive"), ("3", "B1", "passive"), ("6", "S", "input"), ("4", "A", "passive"), ("5", "VCC", "power_in"), ("2", "GND", "power_in")]
SYMBOLS["CM5"] = [tuple(line.split()) for line in (pathlib.Path(__file__).parent / "cm5_pins.txt").read_text().splitlines() if line[0] != "#"]
CM5 = {}          # pin -> net, filled below
PADS = "Jumper:SolderJumper-2_P1.3mm_Open_Pad1.0x1.5mm"                                # two bare pads to solder wires to, for debugging
# order numbers of everything that is only a value or a plug above: (value, colour or nothing, footprint) -> number; evidence, ratings and notes: parts.csv
MPN = {
    ("", "AMASS_XT30PW-M_1x02_P2.50mm_Horizontal"): "XT30PW-M30.G.Y",
    ("100u 16V", "CP_Elec_6.3x5.8"): "EEEFK1C101P",
    ("100n 50V", "C_0402_1005Metric"): "CL05B104KB5NNNC",
    ("10n", "C_0402_1005Metric"): "CL05B103KB5NNNC",
    ("3.3n", "C_0402_1005Metric"): "CL05B332KB5NNNC",
    ("150p", "C_0402_1005Metric"): "CL05C151JB5NNNC",
    ("15p", "C_0402_1005Metric"): "CL05C150JB5NNNC",
    ("220n", "C_0402_1005Metric"): "CL05B224KO5NNNC",
    ("22n", "C_0402_1005Metric"): "CL05B223KB5NNNC",
    ("4.7u", "C_0402_1005Metric"): "CL05A475MP5NRNC",
    ("47n", "C_0402_1005Metric"): "CL05B473KO5NNNC",
    ("1u 25V", "C_0603_1608Metric"): "CL10B105KA8NNNC",
    ("4.7u", "C_0603_1608Metric"): "CL10A475KA8NQNC",
    ("10u 25V", "C_0805_2012Metric"): "CL21A106KAYNNNE",
    ("", "Hirose_FH12-22S-0.5SH_1x22-1MP_P0.50mm_Horizontal"): "FH12-22S-0.5SH(55)",
    ("", "JST_PH_B2B-PH-K_1x02_P2.00mm_Vertical"): "B2B-PH-K-S(LF)(SN)",
    ("", "JST_SH_BM04B-SRSS-TB_1x04-1MP_P1.00mm_Vertical"): "BM04B-SRSS-TB(LF)(SN)",
    ("", "JST_SH_SM04B-SRSS-TB_1x04-1MP_P1.00mm_Horizontal"): "SM04B-SRSS-TB(LF)(SN)",
    ("", "JST_XH_B3B-XH-A_1x03_P2.50mm_Vertical"): "B3B-XH-A(LF)(SN)",
    ("", "JST_ZH_B3B-ZR_1x03_P1.50mm_Vertical"): "B3B-ZR(LF)(SN)",
    ("blue", "LED_0603_1608Metric"): "LTST-C191TBKT",
    ("green", "LED_0603_1608Metric"): "LTST-C191KGKT",
    ("orange", "LED_0603_1608Metric"): "LTST-C191KFKT",
    ("red", "LED_0603_1608Metric"): "LTST-C191KRKT",
    ("", "PinHeader_1x02_P2.54mm_Vertical"): "M20-9990245",
    ("", "PinHeader_1x03_P2.54mm_Vertical"): "M20-9990345",
    ("", "PinHeader_1x04_P2.54mm_Vertical"): "M20-9990445",
    ("", "PinHeader_1x07_P2.54mm_Vertical"): "M20-9990745",
    ("", "PinSocket_1x04_P2.54mm_Vertical"): "PPTC041LFBN-RC",
    ("", "PinSocket_1x09_P2.54mm_Vertical"): "PPTC091LFBN-RC",
    ("1.3k 1%", "R_0402_1005Metric"): "RC0402FR-071K3L",
    ("15k 1%", "R_0402_1005Metric"): "RC0402FR-0715KL",
    ("604 1%", "R_0402_1005Metric"): "RC0402FR-07604RL",
    ("6.49k 1%", "R_0402_1005Metric"): "RC0402FR-076K49L",
    ("8.25k 1%", "R_0402_1005Metric"): "RC0402FR-078K25L",
    ("1.43k 1%", "R_0402_1005Metric"): "RC0402FR-071K43L",
    ("100k 1%", "R_0402_1005Metric"): "RC0402FR-07100KL",
    ("10k", "R_0402_1005Metric"): "RC0402FR-0710KL",
    ("150k 1%", "R_0402_1005Metric"): "RC0402FR-07150KL",
    ("20k 1%", "R_0402_1005Metric"): "RC0402FR-0720KL",
    ("1k", "R_0402_1005Metric"): "RC0402FR-071KL",
    ("2.2k", "R_0402_1005Metric"): "RC0402FR-072K2L",
    ("200k 1%", "R_0402_1005Metric"): "RC0402FR-07200KL",
    ("30.1k 1%", "R_0402_1005Metric"): "RC0402FR-0730K1L",
    ("300", "R_0402_1005Metric"): "RC0402FR-07300RL",
    ("33.2 1%", "R_0402_1005Metric"): "RC0402FR-0733R2L",
    ("330", "R_0402_1005Metric"): "RC0402FR-07330RL",
    ("383 1%", "R_0402_1005Metric"): "RC0402FR-07383RL",
    ("4.02k 1%", "R_0402_1005Metric"): "RC0402FR-074K02L",
    ("475 1%", "R_0402_1005Metric"): "RC0402FR-07475RL",
    ("49.9 1%", "R_0402_1005Metric"): "RC0402FR-0749R9L",
    ("5.1k", "R_0402_1005Metric"): "RC0402FR-075K1L",
    ("5.23k 1%", "R_0402_1005Metric"): "RC0402FR-075K23L",
    ("6.65k 1%", "R_0402_1005Metric"): "RC0402FR-076K65L",
    ("634k 1%", "R_0402_1005Metric"): "RC0402FR-07634KL",
    ("47 0.5W", "R_1210_3225Metric"): "RC1210FR-0747RL",
}
PARTS = []
_count = {}


def part(ref, symbol, footprint, value, nets, group, mpn="", fit=True):
    """nets: {pin: net}; None = deliberately open. ref "R" takes the next free number."""
    if ref[-1].isalpha():
        _count[ref] = _count.get(ref, 0) + 1
        ref += str(_count[ref])
    name = footprint.split(":")[1]
    kind = value.split()[-1] if "LED" in name else value if name.startswith(("R_", "C_", "CP_")) else ""      # the value of a plug or a light is only its label on the board
    PARTS.append(dict(ref=ref, symbol=symbol, footprint=footprint, value=value, nets={str(k): v for k, v in nets.items()}, mpn=mpn or MPN.get((kind, name), ""), group=group, fit=fit))


def r(value, a, b, g, footprint=R0402, mpn="", fit=True):
    part("R", "Device:R", footprint, value, {1: a, 2: b}, g, mpn, fit)


def c(value, a, b, g, footprint=C0402, mpn="", fit=True):
    part("C", "Device:C", footprint, value, {1: a, 2: b}, g, mpn, fit)


def big(net, n, g, fitted=99):
    for i in range(n):
        c("22u 25V", net, "GND", g, C1206, "CL31A226KAHNNNE", i < fitted)


def small(net, n, g):
    for _ in range(n):
        c("100n 50V", net, "GND", g)


def light(name, colour, g):
    r("330" if colour == "blue" else "1k", "LED_" + name, "LED_%s_A" % name, g)            # blue needs about 3 V itself
    part("D", "Device:LED", LED, "%s %s" % (name, colour), {1: "GND", 2: "LED_%s_A" % name}, g)


def plug(ref, value, nets, g, footprint=None, shield=False):
    n = len(nets)
    pins = dict(enumerate(nets, 1))
    if shield:
        pins["MP"] = "GND"
    part(ref, "Connector_Generic%s:Conn_01x%02d%s" % (("_MountingPin", n, "_MountingPin") if shield else ("", n, "")), footprint or HEADER % n, value, pins, g)


def battery():
    g = "Battery, fuse, reverse protection, charger"
    plug("J1", "BATTERY XT30", ("GND", "BAT"), g, "Connector_AMASS:AMASS_XT30PW-M_1x02_P2.50mm_Horizontal")
    # the usual balance plug of a 2S pack. Only the middle is connected: the servos' current must not take this thin way
    plug("J4", "CELL TAP", (None, "CELL_TAP", None), g, "Connector_JST:JST_XH_B3B-XH-A_1x03_P2.50mm_Vertical")
    part("F1", "Device:Fuse", "Fuse:Fuseholder_Littelfuse_Nano2_154x", "10 A", {1: "BAT", 2: "BAT_F"}, g, "0154010.DR")      # in a clip: no soldering after it has blown
    part("Q1", "own:AO4407A", "Package_SO:SOIC-8_3.9x4.9mm_P1.27mm", "AO4407A", {**{n: "VIN" for n in (1, 2, 3)}, 4: "Q_GATE", **{n: "BAT_F" for n in (5, 6, 7, 8)}}, g, "AO4407A")
    r("100k 1%", "Q_GATE", "GND", g)
    part("J2", "Connector:USB_C_Receptacle_USB2.0_16P", "Connector_USB:USB_C_Receptacle_GCT_USB4105-xx-A_16P_TopMnt_Horizontal", "CHARGE + USB",
         {**{n: "GND" for n in ("A1", "A12", "B1", "B12", "SH")}, **{n: "VBUS" for n in ("A4", "A9", "B4", "B9")}, "A5": "CC1", "B5": "CC2",
          "A6": "USB_P", "B6": "USB_P", "A7": "USB_N", "B7": "USB_N", "A8": None, "B8": None}, g, "USB4105-GF-A")
    r("5.1k", "CC1", "GND", g), r("5.1k", "CC2", "GND", g)
    part("D", "Device:D_TVS", "Diode_SMD:D_SOD-123F", "SMF5.0A", {1: "VBUS", 2: "GND"}, g, "SMF5.0A")
    part("U1", "Battery_Management:BQ25887RGE", "Package_DFN_QFN:Texas_RGE0024H_VQFN-24-1EP_4x4mm_P0.5mm_EP2.7x2.7mm_ThermalVias", "BQ25887",
         {1: "CHG_PG", 2: "CHG_STAT", 3: "CHG_OFF", 4: "CHG_SDA", 5: "CHG_SCL", 6: "CHG_INT", 7: "CHG_TS", 8: "CHG_ILIM", 9: "CHG_MID", 10: "CBSET", 11: "REGN", 12: "CHG_BTST",
          13: "VIN", 14: "VIN", 15: "CHG_SNS", 16: "CHG_SNS", 17: "CHG_SW", 18: "CHG_SW", 19: "GND", 20: "GND", 21: "PMID", 22: "PMID", 23: "VBUS", 24: "GND", 25: "GND"}, g, "BQ25887RGER")
    c("1u 25V", "VBUS", "GND", g, C0603)
    big("PMID", 2, g), big("CHG_SNS", 3, g)
    big("VIN", 1, g)                                                                    # with a second one (last line of pcie()): 10 uF after derating at its BAT pins
    c("4.7u", "REGN", "GND", g, C0603), c("47n", "CHG_BTST", "CHG_SW", g)
    part("L1", "Device:L", "Inductor_SMD:L_Vishay_IHLP-2525", "1u", {1: "PMID", 2: "CHG_SW"}, g, "IHLP2525CZER1R0M01")
    r("383 1%", "CHG_ILIM", "GND", g)                                                   # 1110 / 383 = 2.9 A from the plug at most
    r("300", "CHG_MID", "CELL_TAP", g)
    r("47 0.5W", "CBSET", "CELL_TAP", g, R1210)                                         # balances with 0.09 A, 0.38 W
    r("5.23k 1%", "REGN", "CHG_TS", g), r("30.1k 1%", "CHG_TS", "GND", g)
    plug("J3", "NTC (103AT)", ("CHG_TS", "GND"), g)                                     # without the sensor on the pack it does not charge
    for net in ("CHG_PG", "CHG_STAT", "CHG_INT", "CHG_SDA", "CHG_SCL"):
        r("10k", net, "+3V3_MCU", g)
    r("100k 1%", "CHG_OFF", "GND", g)
    part("U2", "Power_Protection:USBLC6-2SC6", SOT236, "USBLC6-2SC6", {1: "USB_P", 6: "USB_P", 3: "USB_N", 4: "USB_N", 2: "GND", 5: "VBUS"}, g, "USBLC6-2SC6")


def guard(ref, name, raw, out, low, g, limit="604 1%"):
    """TPS259470L between a converter and what must never see the battery's voltage: if the converter's upper transistor breaks,
    up to 8.4 V arrive here, and it opens within about a microsecond. Opens at 1.2 V x (1 + 30.1k / low)."""
    part(ref, "own:TPS259470L", "own:TI_RPW0010A", "TPS259470L",
         {1: name + "_UV", 2: name + "_OV", 3: None, 4: None, 5: raw, 6: out, 7: name + "_DVDT", 8: "GND", 9: name + "_ILM", 10: name + "_ITIMER"}, g, "TPS259470LRPWR")
    r("30.1k 1%", raw, name + "_OV", g), r(low, name + "_OV", "GND", g)
    r("100k 1%", raw, name + "_UV", g), r("100k 1%", name + "_UV", "GND", g)               # its pins stand 6.5 V: never straight at the supply
    r(limit, name + "_ILM", "GND", g)                                                   # 3334 / 604 = 5.5 A, what the chip carries for long
    c("3.3n", name + "_DVDT", "GND", g), c("100n 50V", name + "_ITIMER", "GND", g), c("1u 25V", raw, "GND", g, C0603)


def buck(ref, coil, name, out, low, enable, good, g, chip="TPS56837H", n_out=6):
    """TPS56837H as in table 7-2 of its data sheet, or TPS56637 for less than 4 V: 0.6 V x (1 + 30.1k / low)."""
    old = chip == "TPS56837H"
    p = name + "_"
    part(ref, "own:" + chip, "own:TI_RPA0010A", chip,
         {1: enable, 2: p + "FB", 3: "GND", 4: good, 5: p + "SS", 6: p + "SW", 7: p + "BOOT", 8: "VIN", 9: "GND", 10: p + "MODE"}, g, chip + "RPAR")
    big("VIN", 3, g), c("100n 50V", "VIN", "GND", g)
    c("100n 50V", p + "BOOT", p + "SW", g), c("22n", p + "SS", "GND", g, fit=old), r("30.1k 1%" if old else "1k", p + "MODE", "GND", g)      # TPS56637: pin 5 stays open, MODE below 10k
    r("30.1k 1%", out, p + "FB", g), c("150p", out, p + "FB", g), r(low, p + "FB", "GND", g)
    part(coil, "Device:L", "own:TDK_SPM7054VT", "4.7u" if old else "2.2u", {1: p + "SW", 2: out}, g, "SPM7054VT-4R7M-D" if old else "SPM7054VT-2R2M-D")      # 20 % less at 11.2 A; the converter cuts at 9.6 A (typical, 11.1 at most) in the valley, the ripple comes on top
    big(out, n_out, g)
    _count["C"] += 6 - n_out                                                            # the other parts keep their numbers


def supplies():
    g = "5 V for the computer"                                                          # the two 5 V meet nowhere but at the battery
    buck("U3", "L2", "PI", "+5V_PI", "4.02k 1%", "PI_EN", "PG_PI", g)                   # 5.09 V
    part("D", "Diode:BAT54C", SOT23, "BAT54C", {1: "EN_PI", 2: "PI_HOLD", 3: "PI_EN"}, g, "BAT54C,215")      # the button starts, the running computer holds
    r("100k 1%", "PI_EN", "GND", g), r("100k 1%", "EN_PI", "GND", g), r("10k", "PG_PI", "+3V3_MCU", g)
    g = "5 V for the servos"
    buck("U4", "L3", "SRV", "+5V_SERVO", "4.02k 1%", "EN_SERVO", "PG_SERVO", g)
    r("10k", "EN_SERVO", "GND", g), r("10k", "PG_SERVO", "+3V3_MCU", g), r("10k", "FLT", "+3V3_MCU", g)
    g = "3.3 V for Hailo, NVMe and everything small; 1.0 V for the PCIe switch"
    # its data sheet allows 20 to 100 uF at the output, after derating and with everything on the rail: 2 of 6 here, 1 of 2 at each card
    buck("U5", "L4", "V33", "+3V3_RAW", "6.49k 1%", "V33_EN", "PG_3V3", g, "TPS56637", 2)      # 3.38 V, a little is lost in U26; follows the computer's own 3.3 V
    r("1k", "CM5_3V3", "V33_EN", g), r("10k", "V33_EN", "GND", g), r("10k", "PG_3V3", "+3V3", g)
    part("U6", "Regulator_Switching:TLV62568DBV", SOT235, "TLV62568", {1: "PG_3V3", 2: "GND", 3: "V10_SW", 4: "+3V3", 5: "V10_FB"}, g, "TLV62568DBVR")      # 3.3 V first, then 1.0 V
    part("L5", "Device:L", "Inductor_SMD:L_Taiyo-Yuden_NR-30xx", "2.2u", {1: "V10_SW", 2: "+1V0"}, g, "NR3015T2R2M")
    r("100k 1%", "+1V0", "V10_FB", g), r("150k 1%", "V10_FB", "GND", g)
    c("10u 25V", "+3V3", "GND", g, C0805), big("+1V0", 1, g)
    g = "Always on: 3.3 V for the controller"
    part("U7", "Regulator_Linear:AP2204K-3.3", SOT235, "AP2204K-3.3", {1: "VIN_MCU", 2: "GND", 3: "VIN_MCU", 4: None, 5: "+3V3_MCU"}, g, "AP2204K-3.3TRG1")
    c("1u 25V", "VIN_MCU", "GND", g, C0603), c("10u 25V", "+3V3_MCU", "GND", g, C0805)


def leg(ref, name, g, address):
    """Fuse with current signal, bulk capacitor, light, three servos, each with its current measured. ADDRESS: where the chip's A0 goes."""
    out = "+5V_%s" % name
    part(ref, "own:TPS259470L", "own:TI_RPW0010A", "TPS259470L",
         {1: "EN_" + name, 2: "GND", 3: None, 4: "FLT", 5: "+5V_SERVO", 6: out, 7: "DVDT_" + name, 8: "GND", 9: "ILM_" + name, 10: "ITIMER_" + name}, g, "TPS259470LRPWR")
    r("1.3k 1%", "ILM_" + name, "GND", g)                                               # 3334 / 1300 = 2.56 A, a guess until a leg is measured
    r("10k", "ILM_" + name, "ADC_" + name, g), c("100n 50V", "ADC_" + name, "GND", g)
    c("100n 50V", "ITIMER_" + name, "GND", g), c("10n", "DVDT_" + name, "GND", g), r("100k 1%", "EN_" + name, "GND", g)
    c("1u 25V", "+5V_SERVO", "GND", g, C0603)
    part("C", "Device:C_Polarized", "Capacitor_SMD:CP_Elec_6.3x5.8", "100u 16V", {1: out, 2: "GND"}, g)
    r("1k", out, "LEGLED_" + name, g)
    part("D", "Device:LED", LED, name + " green", {1: "GND", 2: "LEGLED_" + name}, g)
    for ch in CHANNELS[name]:
        r("330", "PWM%d" % ch, "SERVO%d" % ch, g)
        plug("J%d" % (10 + ch), "P%d" % ch, ("SERVO%d" % ch, "SV%d" % ch, "GND"), g)     # signal, 5 V, ground as on the Fusion HAT+
        # 10 mOhm: one step of the INA3221 (40 uV) is 4 mA, its offset 8 mA at most; a jammed servo loses 10 mV and warms it with 10 mW
        part("RS%d" % ch, "own:SHUNT", "own:SHUNT_0805_KELVIN", "10m 1%", {1: out, 2: "SV%d" % ch, 3: "CS%d_IN" % ch, 4: "CS%d_OUT" % ch}, g, "RLM10FTSMR010")
    a, b, d = CHANNELS[name]
    part("U%d" % (int(ref[1:]) + 11), "own:INA3221", "Package_DFN_QFN:Texas_RGV0016A_VQFN-16-1EP_4x4mm_P0.65mm_EP2.1x2.1mm", "INA3221",
         {4: "+3V3_MCU", 16: "+3V3_MCU", 3: "GND", 17: "GND", 6: "CHG_SCL", 7: "CHG_SDA", 5: address, 12: "CS%d_IN" % a, 11: "CS%d_OUT" % a, 15: "CS%d_IN" % b, 14: "CS%d_OUT" % b,
          2: "CS%d_IN" % d, 1: "CS%d_OUT" % d, 8: None, 9: None, 10: None, 13: None}, g, "INA3221AIRGVR")


# RP2350B: GPIO -> pin of the QFN-80
GPIO = {**{n: 77 + n for n in range(4)}, **{n: n - 3 for n in range(4, 8)}, **{n: n - 2 for n in range(8, 12)}, **{n: n - 1 for n in range(12, 16)}, **{n: n for n in range(16, 24)},
        **{n: n + 1 for n in range(24, 28)}, **{n: n + 8 for n in range(28, 33)}, **{n: n + 9 for n in range(33, 40)}, 40: 49, **{n: n + 11 for n in range(41, 48)}}
USE = {0: "SDA", 1: "SCL", 2: "MCU_INT", 19: "FLT", 20: "LED_BAT1", 21: "LED_BAT2", 22: "CHG_SDA", 23: "CHG_SCL", 24: "LED_CHARGE", 25: "LED_USR", 26: "LED_PWR", 27: "EN_SERVO", 28: "PG_SERVO",
       29: "EN_PI", 30: "PG_PI", 31: "BTN_PWR", 32: "BTN_USR", 33: "PI_KILL", 34: "PI_ON", 35: "GPIO26", 36: "AMP_ON", 37: "CHG_INT", 38: "CHG_OFF", 39: "ADC_SEL", 44: "A0", 45: "A1", 46: "A2", 47: "A3_BAT"}
for i, leg_name in enumerate(LEGS):
    for k, net in enumerate(["EN_" + leg_name] + ["PWM%d" % ch for ch in CHANNELS[leg_name]]):
        USE[3 + 4 * i + k] = net
    USE[40 + i] = "ADC_" + leg_name


def controller():
    g = "Controller: servos, button, battery, charger; answers like the Fusion HAT+ at 0x17"
    v = "+3V3_MCU"
    nets = {n: v for n in (5, 15, 24, 29, 41, 50, 60, 76, 59, 64, 68, 69)}
    nets.update({10: "+1V1", 32: "+1V1", 51: "+1V1", 65: "+1V1", 61: "VREG_AVDD", 62: "GND", 63: "VREG_LX", 81: "GND", 30: "XIN", 31: "XOUT", 33: "SWCLK", 34: "SWDIO", 35: "MCU_RUN",
                 66: "MCU_DM", 67: "MCU_DP", 70: "QSPI_D3", 71: "QSPI_CLK", 72: "QSPI_D0", 73: "QSPI_D2", 74: "QSPI_D1", 75: "QSPI_CS"})
    nets.update({GPIO[n]: net for n, net in USE.items()})
    part("U8", "MCU_RaspberryPi:RP2350B", "Package_DFN_QFN:QFN-80-1EP_10x10mm_P0.4mm_EP3.4x3.4mm_ThermalVias", "RP2350B", nets, g, "SC1510-A4")
    part("U9", "Memory_Flash:W25Q16JVSS", "Package_SO:SOIC-8_5.3x5.3mm_P1.27mm", "W25Q16JVSS",
         {1: "QSPI_CS", 2: "QSPI_D1", 3: "QSPI_D2", 4: "GND", 5: "QSPI_D0", 6: "QSPI_CLK", 7: "QSPI_D3", 8: v}, g, "W25Q16JVSSIQ")
    part("Y1", "Device:Crystal_GND24", "Crystal:Crystal_SMD_3225-4Pin_3.2x2.5mm", "12 MHz", {1: "XIN", 2: "GND", 3: "XTAL", 4: "GND"}, g, "ABM8-272-T3")
    r("1k", "XOUT", "XTAL", g), c("15p", "XIN", "GND", g), c("15p", "XTAL", "GND", g)
    part("L6", "Device:L", "Inductor_SMD:L_Abracon_AOTA-B201610S", "3.3u", {1: "VREG_LX", 2: "+1V1"}, g, "AOTA-B201610S3R3-101-T")      # polarity matters: dot as in RP's layout
    r("33.2 1%", v, "VREG_AVDD", g), c("4.7u", "VREG_AVDD", "GND", g), c("4.7u", v, "GND", g), c("4.7u", "+1V1", "GND", g)
    small("+1V1", 3, g), small(v, 9, g)
    r("10k", v, "MCU_RUN", g), r("1k", "QSPI_CS", "BOOTSEL", g)
    part("SW1", "Switch:SW_Push", BUTTON, "MCU BOOTSEL", {1: "BOOTSEL", 2: "GND"}, g, "B3U-1000P")
    plug("J30", "MCU USB D- D+", ("MCU_DM", "MCU_DP"), g, PADS), plug("J31", "MCU SWD", ("SWCLK", "GND", "SWDIO"), g)
    # force the computer off: its converter is held by its own 3.3 V, and this takes that away
    part("Q2", "Transistor_FET:AO3400A", SOT23, "AO3400A", {1: "PI_KILL", 2: "GND", 3: "PMIC_EN"}, g, "AO3400A")
    r("100k 1%", "PI_KILL", "GND", g), r("10k", "CM5_3V3", "PI_ON", g), r("100k 1%", "PI_ON", "GND", g)
    # ... and stops both converters itself: whatever else is still powered may leak into the module's 3.3 V and hold them (simulate_board.py)
    part("Q4", "Transistor_FET:AO3400A", SOT23, "AO3400A", {1: "PI_KILL", 2: "GND", 3: "ALL_OFF"}, g, "AO3400A")
    part("D", "Diode:BAT54C", SOT23, "BAT54C", {1: "PI_EN", 2: "V33_EN", 3: "ALL_OFF"}, g, "BAT54C,215")
    r("1k", "CM5_3V3", "PI_HOLD", g), r("330", "CM5_3V3", "GND", g)                      # the 330 empties that rail
    # A3 and the battery share the last analog pin
    part("U10", "own:74LVC1G3157", SOT236, "74LVC1G3157", {1: "A3", 3: "BAT_SENSE", 4: "A3_BAT", 6: "ADC_SEL", 2: "GND", 5: v}, g, "SN74LVC1G3157DBVR")
    r("200k 1%", "VIN", "BAT_SENSE", g), r("100k 1%", "BAT_SENSE", "GND", g), small("BAT_SENSE", 1, g), small(v, 1, g)


def panel():
    g = "Buttons and lights, as on the Fusion HAT+"
    for ref, value, net in (("SW2", "POWER", "BTN_PWR"), ("SW3", "USR", "BTN_USR")):
        big_one = value == "POWER"
        part(ref, "Switch:SW_Push", "Button_Switch_SMD:SW_Push_1P1T_NO_E-Switch_TL3301NxxxxxG" if big_one else BUTTON, value, {1: net, 2: "GND"}, g, "TL3301NF160QG" if big_one else "B3U-1000P")
        r("10k", net, "+3V3_MCU", g)
    for name, colour in (("PWR", "red"), ("USR", "blue"), ("BAT1", "green"), ("BAT2", "green"), ("CHARGE", "orange")):
        light(name, colour, g)


def headers():
    g = "Pin headers and plugs, same Pi pins as the Fusion HAT+"
    for i, pin in enumerate((22, 27, 4, 17)):
        plug("J%d" % (32 + i), "D%d" % pin, ("GPIO%d" % pin, "+3V3", "GND"), g)          # 3.3 V: the ultrasonic's ECHO stays safe
    for i in range(4):
        plug("J%d" % (36 + i), "A%d" % i, ("A%d" % i, "+3V3", "GND"), g)
    plug("J40", "SPI", ("GPIO6", "GPIO8", "GPIO11", "GPIO9", "GPIO10", "+3V3", "GND"), g)
    plug("J41", "UART", ("GPIO14", "GPIO15", "+3V3", "GND"), g)
    plug("J42", "I2C", ("SCL_EXT", "SDA_EXT", "+3V3", "GND"), g)
    plug("J43", "I2C QWIIC", ("GND", "+3V3", "SDA_EXT", "SCL_EXT"), g, "Connector_JST:JST_SH_SM04B-SRSS-TB_1x04-1MP_P1.00mm_Horizontal", True)
    plug("J44", "OLED", ("GND", "+3V3", "SCL_EXT", "SDA_EXT"), g, "Connector_PinSocket_2.54mm:PinSocket_1x04_P2.54mm_Vertical")          # check the module's order
    part("U11", "Logic_LevelTranslator:SN74LV1T34DBV", SOT235, "SN74LV1T34", {1: None, 2: "GPIO10", 3: "GND", 4: "WS2812_DRV", 5: "+5V_EXT"}, g, "SN74LV1T34DBVR")
    r("330", "WS2812_DRV", "WS2812", g), small("+5V_EXT", 1, g)
    part("F2", "Device:Polyfuse", "Fuse:Fuse_1206_3216Metric", "0.5 A", {1: "+5V_EXT", 2: "+5V_LED"}, g, "1206L050YR")      # the plug stands 1 A
    plug("J45", "WS2812", ("+5V_LED", "WS2812", "GND"), g, "Connector_JST:JST_ZH_B3B-ZR_1x03_P1.50mm_Vertical")


def sound():
    g = "Speaker and microphone (I2S, same pins as the Fusion HAT+)"
    part("U12", "Audio:MAX98357A", "Package_DFN_QFN:TQFN-16-1EP_3x3mm_P0.5mm_EP1.23x1.23mm_ThermalVias", "MAX98357A",
         {1: "GPIO21", 2: None, 3: "GND", 4: "AMP_SD", 5: None, 6: None, 7: "+5V_EXT", 8: "+5V_EXT", 9: "SPK_P", 10: "SPK_N", 11: "GND", 12: None, 13: None, 14: "GPIO19", 15: "GND", 16: "GPIO18", 17: "GND"}, g, "MAX98357AETE+T")
    r("634k 1%", "AMP_ON", "AMP_SD", g), r("100k 1%", "AMP_ON", "GND", g)                  # with the chip's own 100k: left and right mixed
    c("10u 25V", "+5V_EXT", "GND", g, C0805), small("+5V_EXT", 1, g)
    plug("J46", "SPEAKER", ("SPK_P", "SPK_N"), g, "Connector_JST:JST_PH_B2B-PH-K_1x02_P2.00mm_Vertical")
    part("MK1", "Sensor_Audio:ICS-43434", "Sensor_Audio:InvenSense_ICS-43434-6_3.5x2.65mm", "ICS-43434", {1: "GPIO19", 2: "GND", 3: "GND", 4: "GPIO18", 5: "+3V3", 6: "GPIO20"}, g, "ICS-43434")
    small("+3V3", 1, g), r("100k 1%", "GPIO20", "GND", g)


def imu():
    g = "IMU on its own I2C bus (GPIO12/13), it stretches the clock"
    part("U13", "own:BNO086", "Package_LGA:LGA-28_5.2x3.8mm_P0.5mm", "BNO086",
         {3: "+3V3_SENS", 28: "+3V3_SENS", 2: "GND", 25: "GND", 4: "IMU_BOOTN", 5: "GND", 6: "GND", 9: "IMU_CAP", 10: "IMU_CLKSEL", 26: None, 27: None, 11: "IMU_NRST", 18: "IMU_CSN", 17: "GND",
          19: "GPIO13", 20: "GPIO12", 14: "IMU_INT", 15: "ENV_SCL", 16: "ENV_SDA", **{n: None for n in (1, 7, 8, 12, 13, 21, 22, 23, 24)}}, g, "BNO086")
    r("10k", "IMU_BOOTN", "+3V3_SENS", g), r("10k", "IMU_CLKSEL", "+3V3_SENS", g), r("10k", "IMU_CSN", "+3V3_SENS", g), r("10k", "GPIO23", "CM5_3V3", g)      # CLKSEL high: internal clock
    for net in ("GPIO12", "GPIO13", "ENV_SCL", "ENV_SDA"):
        r("5.1k", net, "+3V3_SENS", g)                                                  # never from a supply that stays on: through them the IMU would live on while switched off
    small("IMU_CAP", 1, g), small("+3V3_SENS", 2, g)


def computer():
    g = "Compute Module 5"
    CM5.update({n: "GND" for n in (1, 2, 7, 8, 13, 14, 22, 23, 32, 33, 42, 43, 52, 53, 59, 60, 65, 66, 71, 74, 98, 107, 108, 113, 114, 119, 120, 125, 126, 131, 132, 137, 138, 144, 150, 155, 156, 161, 162,
                                   167, 168, 173, 174, 179, 180, 185, 186, 191, 192, 197, 198)})
    CM5.update({n: "+5V_CM5" for n in (77, 79, 81, 83, 85, 87)})
    CM5.update({84: "CM5_3V3", 86: "CM5_3V3", 78: "CM5_3V3", 16: "FAN_TACHO", 19: "FAN_PWM", 92: "CM5_BTN", 93: "NRPIBOOT", 94: "CC1_CM5", 96: "CC2_CM5", 95: "NLED_PWR", 21: "NLED_ACT", 99: "PMIC_EN", 76: "RTC_BAT",
                97: "CAM_GPIO0", 100: "CAM_GPIO1", 80: "CAM_SCL", 82: "CAM_SDA", 102: "GND", 103: "USB_N", 105: "USB_P", 109: "PERST", 110: "CLK_UP_P", 112: "CLK_UP_N", 111: "VBUS_EN",
                116: "RX_UP_P", 118: "RX_UP_N", 122: "TX_UP_P", 124: "TX_UP_N"})
    header = {36: 0, 35: 1, 58: 2, 56: 3, 54: 4, 34: 5, 30: 6, 37: 7, 39: 8, 40: 9, 44: 10, 38: 11, 31: 12, 28: 13, 55: 14, 51: 15, 29: 16, 50: 17, 49: 18, 26: 19, 27: 20, 25: 21, 46: 22, 47: 23, 45: 24, 41: 25, 24: 26, 48: 27}
    other = {2: "SDA", 3: "SCL", 7: "MCU_INT", 16: "MCU_RUN_PI", 24: "SWDIO_PI", 25: "SWCLK_PI"}
    CM5.update({pin: other.get(n, "GPIO%d" % n) for pin, n in header.items()})
    for k, pins in enumerate(((115, 117), (121, 123), (133, 135), (139, 141))):
        CM5.update({pins[0]: "CAM_D%d_N" % k, pins[1]: "CAM_D%d_P" % k})
    CM5.update({127: "CAM_C_N", 129: "CAM_C_P", 128: "SSRX_N", 130: "SSRX_P", 134: "USBA_P", 136: "USBA_N", 140: "SSTX_N", 142: "SSTX_P", 163: "USBB_P", 165: "USBB_N",
                157: "SSRXB_N", 159: "SSRXB_P", 169: "SSTXB_N", 171: "SSTXB_P"})
    for pin, net in ((170, "D2_P"), (172, "D2_N"), (176, "D1_P"), (178, "D1_N"), (182, "D0_P"), (184, "D0_N"), (188, "CK_P"), (190, "CK_N"), (151, "CEC"), (153, "HPD"), (199, "SDA"), (200, "SCL")):
        CM5[pin] = "HDMI_" + net
    part("M1", "own:CM5", "own:CM5_landscape", "CM5, 8 GB, eMMC", {n: CM5.get(n) for n in range(1, 201)}, g, "CM5108032")
    big("+5V_CM5", 2, g), small("+5V_CM5", 4, g), small("CM5_3V3", 1, g)
    CC = (("CC1_CM5",), ("CC2_CM5",))
    for (net,) in CC:
        r("5.1k", net, "GND", g, fit=False)                                             # only there if the module asks for a 5 A supply; else PSU_MAX_CURRENT=5000
    part("SW4", "Switch:SW_Push", BUTTON, "CM5 USB BOOT", {1: "NRPIBOOT", 2: "GND"}, g, "B3U-1000P")
    for net in ("PWR", "ACT"):                                                          # the module's own lights
        r("1k", "NLED_" + net, "CM5LED_" + net, g)
        part("D", "Device:LED", LED, "CM5 %s green" % net, {1: "CM5LED_" + net, 2: "CM5_3V3"}, g)
    plug("J47", "RTC BATTERY 3 V", ("RTC_BAT", "GND"), g), plug("J48", "CM5 BUTTON", ("CM5_BTN", "GND"), g, PADS)
    plug("J49", "FAN", ("+5V_EXT", "FAN_PWM", "GND", "FAN_TACHO"), g, "Connector_JST:JST_SH_BM04B-SRSS-TB_1x04-1MP_P1.00mm_Vertical", True)
    r("10k", "FAN_PWM", "CM5_3V3", g)
    for a, b in (("SWDIO_PI", "SWDIO"), ("SWCLK_PI", "SWCLK")):                         # the computer programs the controller
        r("330", a, b, g)
    # GPIO16 high = reset. Not a resistor: the switched-off module would hold the always-on controller in reset (simulate_board.py)
    part("Q3", "Transistor_FET:AO3400A", SOT23, "AO3400A", {1: "MCU_RUN_PI", 2: "GND", 3: "MCU_RUN"}, g, "AO3400A")
    r("100k 1%", "MCU_RUN_PI", "GND", g)
    g = "Camera, USB, HDMI"
    cam = ["GND", "CAM_D0_N", "CAM_D0_P", "GND", "CAM_D1_N", "CAM_D1_P", "GND", "CAM_C_N", "CAM_C_P", "GND", "CAM_D2_N", "CAM_D2_P", "GND", "CAM_D3_N", "CAM_D3_P", "GND",
           "CAM_GPIO0", "CAM_GPIO1", "GND", "CAM_SCL", "CAM_SDA", "+3V3"]
    plug("J50", "CAMERA", cam, g, "Connector_FFC-FPC:Hirose_FH12-22S-0.5SH_1x22-1MP_P0.50mm_Horizontal", True)
    small("+3V3", 1, g)
    part("U14", "own:AP2553W6", SOT236, "AP2553W6", {1: "+5V_EXT", 2: "GND", 3: "VBUS_EN", 4: None, 5: "USB_ILIM", 6: "VBUS_OUT"}, g, "AP2553W6-7")
    r("20k 1%", "USB_ILIM", "GND", g), r("100k 1%", "VBUS_EN", "GND", g), big("VBUS_OUT", 2, g)
    # two sockets, one above the other, as on the Raspberry Pi: each has a USB 3 port of the module for itself, both share U14's 1.2 A
    part("J51", "own:USB3_A_X2", "Connector_USB:USB3_A_Molex_48406-0001_Horizontal_Stacked", "2 x USB 3",
         {**{n: "GND" for n in (4, 7, 13, 16, "SH")}, 1: "VBUS_OUT", 10: "VBUS_OUT",
          2: "USBB_N", 3: "USBB_P", 5: "SSRXB_N", 6: "SSRXB_P", 8: "SSTXB_N", 9: "SSTXB_P",
          11: "USBA_N", 12: "USBA_P", 14: "SSRX_N", 15: "SSRX_P", 17: "SSTX_N", 18: "SSTX_P"}, g, "48406-0003")
    for a in "AB":
        part("U%d" % (15 + "AB".index(a)), "Power_Protection:USBLC6-2SC6", SOT236, "USBLC6-2SC6", {1: "USB%s_P" % a, 6: "USB%s_P" % a, 3: "USB%s_N" % a, 4: "USB%s_N" % a, 2: "GND", 5: "VBUS_OUT"}, g, "USBLC6-2SC6")

    # micro HDMI as on the Raspberry Pi 5, so its cable fits; the module already has the pull-ups
    part("J55", "Connector:HDMI_D_1.4", "Connector_Video:HDMI_Micro-D_Molex_46765-1xxx", "HDMI",
         {1: "HDMI_HPD", 2: None, 3: "HDMI_D2_P", 4: "GND", 5: "HDMI_D2_N", 6: "HDMI_D1_P", 7: "GND", 8: "HDMI_D1_N", 9: "HDMI_D0_P", 10: "GND", 11: "HDMI_D0_N", 12: "HDMI_CK_P", 13: "GND", 14: "HDMI_CK_N",
          15: "HDMI_CEC", 16: "GND", 17: "HDMI_SCL", 18: "HDMI_SDA", 19: "HDMI_5V", "SH": "GND"}, g, "0467651001")
    part("U18", "own:AP2553W6", SOT236, "AP2553W6", {1: "+5V_EXT", 2: "GND", 3: "CM5_3V3", 4: None, 5: "HDMI_ILIM", 6: "HDMI_5V"}, g, "AP2553W6-7")
    for ref, lanes in (("U19", ("D2_P", "D2_N", "D1_P", "D1_N")), ("U24", ("CK_N", "CK_P", "D0_P", "D0_N"))):      # all four channels are alike: the order that needs no crossing
        a = {1: lanes[0], 2: lanes[1], 4: lanes[2], 5: lanes[3]}
        part(ref, "Power_Protection:TPD4E02B04DQA", "Package_SON:USON-10_2.5x1.0mm_P0.5mm", "TPD4E02B04",
             {**{n: "HDMI_" + net for n, net in a.items()}, **{10: "HDMI_" + a[1], 9: "HDMI_" + a[2], 7: "HDMI_" + a[4], 6: "HDMI_" + a[5]}, 3: "GND", 8: "GND"}, g, "TPD4E02B04DQAR")
    r("100k 1%", "HDMI_ILIM", "GND", g), c("10u 25V", "HDMI_5V", "GND", g, C0805)


def pcie():
    g = "PCIe switch: one lane from the CM5, one each to Hailo and NVMe"
    v, w = "+3V3", "+1V0"
    by_name = {"PERP0": "TX_UP_P", "PERN0": "TX_UP_N", "PETP0": "SW_TX0_P", "PETN0": "SW_TX0_N", "PERP1": "HA_RX_P", "PERN1": "HA_RX_N", "PETP1": "SW_TX1_P", "PETN1": "SW_TX1_N",
               "PERP2": "NV_RX_P", "PERN2": "NV_RX_N", "PETP2": "SW_TX2_P", "PETN2": "SW_TX2_N", "REFCLKI_P": "CLK_UP_P", "REFCLKI_N": "CLK_UP_N", "REFCLKP": "CLK_SW_P", "REFCLKN": "CLK_SW_N",
               "IREF": "SW_IREF", "REXT": "SW_REXT", "REXT_GND": "SW_REXT_GND", "PERST_L": "PERST", "DWNRST_L1": "HA_PERST", "DWNRST_L2": "NV_PERST", "SLOTCLK": "SW_SLOTCLK",
               "SMBCLK": "SW_SMBCLK", "SMBDATA": "SW_SMBDATA", "PWR_SAV": "SW_PWRSAV", "TMS": "SW_TMS", "TRST_L": "SW_TRST", **{"TEST%d" % n: "SW_TEST%d" % n for n in range(1, 7)},
               **{"REFCLKO_%s%d" % (p, n): "SW_CLK%d_%s" % (n, p) for n in range(3) for p in "PN"},
               "AVDD": w, "VDDC": w, "VDDCAUX": w, "AVDDH": v, "VDDR": v, "CVDDR": v, "VAUX": v, "AGND": "GND", "CGND": "GND", "VSS": "GND"}
    part("U17", "own:PI7C9X2G304EL", "own:Diodes_aQFN136", "PI7C9X2G304EL", {p: by_name.get(n) for p, n, _ in SYMBOLS["PI7C9X2G304EL"]}, g, "PI7C9X2G304ELZXAE")
    for a, b in (("SW_TX0", "RX_UP"), ("SW_TX1", "HA_TX"), ("SW_TX2", "NV_TX")):         # what the switch sends; the other side has its own capacitors
        for p in "PN":
            c("220n", "%s_%s" % (a, p), "%s_%s" % (b, p), g)
    for n, target in enumerate(("CLK_SW0", "HA_CLK", "NV_CLK")):                         # clock outputs as in the data sheet's test: 33.2 in series, 49.9 to ground
        for p in "PN":
            r("33.2 1%", "SW_CLK%d_%s" % (n, p), "%s_%s" % (target, p), g), r("49.9 1%", "%s_%s" % (target, p), "GND", g)
    for p in "PN":
        c("100n 50V", "CLK_SW0_" + p, "CLK_SW_" + p, g)
    r("475 1%", "SW_IREF", "GND", g), r("1.43k 1%", "SW_REXT", "SW_REXT_GND", g)
    for net in ("SW_SLOTCLK", "SW_SMBCLK", "SW_SMBDATA", "SW_TEST1", "SW_TEST2"):
        r("5.1k", net, v, g)
    for net in ("SW_PWRSAV", "SW_TMS", "SW_TRST", "SW_TEST3", "SW_TEST4", "SW_TEST5", "SW_TEST6"):
        r("330", net, "GND", g)
    small(w, 10, g), small(v, 10, g), c("10u 25V", w, "GND", g, C0805), c("10u 25V", v, "GND", g, C0805)
    for ref, value, p in (("J53", "HAILO-10H (M.2 key M 2280)", "HA"), ("J54", "NVMe (M.2 key M 2242)", "NV")):
        nets = {n: "GND" for n in ("MP", 1, 3, 9, 15, 21, 27, 33, 39, 45, 51, 57, 71, 73, 75)}
        nets.update({n: v for n in (2, 4, 12, 14, 16, 18, 70, 72, 74)})
        nets.update({41: p + "_RX_N", 43: p + "_RX_P", 47: p + "_TX_N", 49: p + "_TX_P", 50: p + "_PERST", 53: p + "_CLK_N", 55: p + "_CLK_P"})
        pins = [n for n in range(1, 76) if not 59 <= n <= 66]
        part(ref, "own:M2_KEY_M", "Connector_PCBEdge:TE_M.2_M_2x38-1MP_P0.5mm", value, {n: nets.get(n) for n in pins + ["MP"]}, g, "1-2199230-6")
        big(v, 2, g, 1), small(v, 2, g)
    # last, so that no other part changes its number
    guard("U25", "GCM", "+5V_PI", "+5V_CM5", "8.25k 1%", "Guard: the module never gets more than 5.8 V")      # opens at 5.58 V; the module stands 6.0
    guard("U26", "G33", "+3V3_RAW", "+3V3", "15k 1%", "Guard: Hailo, NVMe and the module's pins never get more than 3.8 V")      # opens at 3.61 V
    big("VIN", 1, "Battery, fuse, reverse protection, charger")
    # the guards do not empty what is behind them: the module's 5 V and the cards' 3.3 V must be gone before the next start
    r("1k", "+5V_CM5", "GND", "Guard: the module never gets more than 5.8 V"), r("330", "+3V3", "GND", "Guard: Hailo, NVMe and the module's pins never get more than 3.8 V")
    # idles high from the board's 3.3 V: straight at the module's pin it fed the switched-off module, and the robot never went off
    r("5.1k", "IMU_INT", "GPIO5", "IMU on its own I2C bus (GPIO12/13), it stretches the clock")
    # sound, lights, fan, USB and HDMI all have a line to the module: broken by too much voltage they could pass it on. Behind U25 they would be too much for one chip
    g = "Guard: 5 V for sound, lights, fan, USB, HDMI"
    guard("U27", "GEX", "+5V_PI", "+5V_EXT", "8.25k 1%", g, "1k"), r("1k", "+5V_EXT", "GND", g)      # opens at 5.58 V; 3.3 A, they take 2.7 A at most
    # What the robot went off for could not be told afterwards (2026-12-31): a load, or the pack and its plug? The voltage across F1 is the current,
    # without another resistor in the way. 2.2k: a battery the wrong way round drives less than 5 mA into the chip's pins. They and its 92k make it read 5 % low
    g = "Battery current, and time to write it down"
    part("U28", "own:INA238", "Package_SO:MSOP-10_3x3mm_P0.5mm", "INA238",
         {1: "+3V3_MCU", 2: "GND", 3: None, 4: "CHG_SDA", 5: "CHG_SCL", 6: "+3V3_MCU", 7: "GND", 8: "VIN", 9: "BATI_N", 10: "BATI_P"}, g, "INA238AIDGSR")      # 0x44 (the legs have 0x40 to 0x43) on the charger's bus
    r("2.2k", "BAT", "BATI_P", g), r("2.2k", "BAT_F", "BATI_N", g), c("100n 50V", "BATI_P", "BATI_N", g), small("+3V3_MCU", 1, g)
    # when the battery is gone the converters empty VIN within a millisecond; the diode keeps this for the controller alone
    part("D", "Diode:BAT54C", SOT23, "BAT54C", {1: "VIN", 2: "VIN", 3: "VIN_MCU"}, g, "BAT54C,215")
    part("C", "Device:C_Polarized", "Capacitor_SMD:CP_Elec_6.3x5.8", "100u 16V", {1: "VIN_MCU", 2: "GND"}, g)
    sensors()


def sensors():
    """From the robot's failures up to 2027-01-02: after an undervoltage the IMU hung and held its I2C bus low. Neither its reset nor switching the robot
    off at the charger helped, only ten seconds without 3.3 V; and on the shared bus it took servos and display with it."""
    g = "Supply of IMU and distance sensor: GPIO23 low switches both off"
    part("U29", "Regulator_Linear:TLV75533PDBV", SOT235, "TLV75533P", {1: "+5V_EXT", 2: "GND", 3: "GPIO23", 4: None, 5: "+3V3_SENS"}, g, "TLV75533PDBVR")      # empties its output when off
    c("1u 25V", "+5V_EXT", "GND", g, C0603), c("10u 25V", "+3V3_SENS", "GND", g, C0805)
    r("10k", "GPIO23", "GND", g)                                                         # with the 10k to the module's 3.3 V: 1.65 V, on as long as software does nothing; off with the module
    r("10k", "IMU_NRST", "+3V3_SENS", g), small("IMU_NRST", 1, g)                        # a clean start every time the supply comes
    g = "Distance sensor above the camera: Pololu 3419 (VL53L8CX), its own I2C bus (GPIO0/1)"
    # stands upright in the socket at the front edge, looks forward. On the module SPI/I2C has to be joined to GND beside it. No interrupt: every GPIO is taken, software asks
    plug("J56", "TOF", (None, None, "+3V3_SENS", "GND", "GPIO0", "GPIO1", None, None, None), g, "Connector_PinSocket_2.54mm:PinSocket_1x09_P2.54mm_Vertical")
    r("5.1k", "GPIO0", "+3V3_SENS", g), r("5.1k", "GPIO1", "+3V3_SENS", g), small("+3V3_SENS", 1, g)
    g = "Buffer: a device on the I2C plugs cannot block the controller's bus"
    part("U30", "own:TCA4307", "Package_SO:VSSOP-8_3x3mm_P0.65mm", "TCA4307",
         {8: "+3V3", 4: "GND", 1: "+3V3", 5: "EXT_READY", 6: "SDA", 3: "SCL", 7: "SDA_EXT", 2: "SCL_EXT"}, g, "TCA4307DGKR")      # held low for 40 ms: cuts it off and clocks it free
    r("10k", "EXT_READY", "+3V3", g), r("2.2k", "SDA_EXT", "+3V3", g), r("2.2k", "SCL_EXT", "+3V3", g), small("+3V3", 1, g)


battery()
supplies()
for number, leg_name in enumerate(LEGS):
    leg("U%d" % (20 + number), leg_name, "Leg " + leg_name, ("GND", "+3V3_MCU", "CHG_SDA", "CHG_SCL")[number])      # its INA3221: 0x40 + number
controller()
panel()
headers()
sound()
imu()
computer()
pcie()
for leg_name in LEGS:                                                            # last, so that the other capacitors keep their numbers
    small("+3V3_MCU", 1, "Leg " + leg_name)                                     # at its INA3221
FLAGS = ("GND", "BAT", "VBUS", "+3V3_RAW", "+5V_PI", "+5V_SERVO", "+1V0", "+1V1", "VREG_AVDD", "RTC_BAT", "VIN_MCU")      # nets fed through a passive part or a plug


def nets():
    out = {}
    for p in PARTS:
        for pin, net in p["nets"].items():
            if net:
                out.setdefault(net, []).append("%s.%s" % (p["ref"], pin))
    return out


if __name__ == "__main__":
    refs = [p["ref"] for p in PARTS]
    assert len(set(refs)) == len(refs), "a reference is used twice: %s" % {r for r in refs if refs.count(r) > 1}
    assert len(SWITCH_LANDS) == len(set(SWITCH_LANDS)) == 136
    print("%d parts, %d nets, nets with one pin: %s" % (len(PARTS), len(nets()), {n: v for n, v in nets().items() if len(v) < 2} or "none"))
