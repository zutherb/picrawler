"""The servo board: every part, what its pins connect to and where it sits.

make_schematic.py and make_board.py turn this into the KiCad files, so change
the circuit here and not in KiCad. Positions in mm from the upper left corner,
y down, seen from above. Values follow the data sheets (README.md).
"""
BOARD = (92.0, 61.0)
HOLES = [(3.5, 3.5), (61.5, 3.5), (3.5, 52.5), (61.5, 52.5)]     # Raspberry Pi HAT pattern
LEGS = ("RF", "LF", "LR", "RR")
CHANNELS = {"RF": (9, 10, 11), "LF": (3, 4, 5), "LR": (0, 1, 2), "RR": (6, 7, 8)}     # Picrawler.PIN_LIST

R0402, R0603 = "Resistor_SMD:R_0402_1005Metric", "Resistor_SMD:R_0603_1608Metric"
C0402, C0603 = "Capacitor_SMD:C_0402_1005Metric", "Capacitor_SMD:C_0603_1608Metric"
C1206 = "Capacitor_SMD:C_1206_3216Metric"
XH3 = "Connector_JST:JST_XH_B3B-XH-A_1x03_P2.50mm_Vertical"

# own symbols: name -> [(pin, name, type)], first half drawn left, second half right
SYMBOLS = {
    "TPS56837H": [("8", "VIN", "power_in"), ("1", "EN", "input"), ("10", "MODE", "passive"), ("5", "SS", "passive"), ("3", "AGND", "power_in"),
                  ("7", "BOOT", "passive"), ("6", "SW", "power_out"), ("2", "FB", "input"), ("4", "PG", "open_collector"), ("9", "PGND", "power_in")],
    "TPS259470L": [("5", "IN", "power_in"), ("1", "EN", "input"), ("2", "OVLO", "input"), ("7", "DVDT", "passive"), ("8", "GND", "power_in"),
                   ("6", "OUT", "power_out"), ("9", "ILM", "passive"), ("10", "ITIMER", "passive"), ("3", "AUXOFF", "open_collector"), ("4", "~{FLT}", "open_collector")],
    "AO4407A": [("5", "D", "passive"), ("6", "D", "passive"), ("7", "D", "passive"), ("8", "D", "passive"),
                ("1", "S", "passive"), ("2", "S", "passive"), ("3", "S", "passive"), ("4", "G", "input")],
    "W25Q16JVSS": [("1", "~{CS}", "input"), ("6", "CLK", "input"), ("5", "IO0", "bidirectional"), ("4", "GND", "power_in"),
                   ("8", "VCC", "power_in"), ("2", "IO1", "bidirectional"), ("3", "IO2", "bidirectional"), ("7", "IO3", "bidirectional")],
}
PARTS = []


def part(ref, symbol, footprint, value, nets, at, turn=0, mpn="", group="", fit=True):
    """nets: {pin: net}; None = deliberately open."""
    PARTS.append(dict(ref=ref, symbol=symbol, footprint=footprint, value=value, nets={str(k): v for k, v in nets.items()},
                      at=at, turn=turn, mpn=mpn, group=group, fit=fit))


def two(ref, symbol, footprint, value, a, b, at, turn=0, mpn="", group="", fit=True):
    part(ref, symbol, footprint, value, {1: a, 2: b}, at, turn, mpn, group, fit)


def power():
    g = "Battery in, fuse, reverse protection, 5 V for the servos"
    # pack -> J1; J2 -> Fusion HAT+, which goes on charging the pack and needs the cell tap
    for ref, x in (("J1", 68.5), ("J2", 81.0)):
        part(ref, "Connector_Generic:Conn_01x03", XH3, "PACK" if ref == "J1" else "TO FUSION HAT+",
             {1: "GND", 2: "CELL_TAP", 3: "BAT"}, (x, 56.5), group=g, mpn="B3B-XH-A")
    two("F1", "Device:Fuse", "Fuse:Fuse_Littelfuse-NANO2-451_453", "7 A", "BAT", "BAT_F", (87.0, 48.0), 90, "0451007.MRL", g)
    part("Q1", "servo:AO4407A", "Package_SO:SOIC-8_3.9x4.9mm_P1.27mm", "AO4407A",
         {1: "VIN", 2: "VIN", 3: "VIN", 4: "Q_GATE", 5: "BAT_F", 6: "BAT_F", 7: "BAT_F", 8: "BAT_F"}, (87.0, 37.5), 270, "AO4407A", g)
    two("R1", "Device:R", R0603, "100k", "Q_GATE", "GND", (82.3, 41.0), 90, group=g)
    part("U1", "servo:TPS56837H", "servo:TI_RPA0010A", "TPS56837H",
         {1: "BUCK_EN", 2: "FB", 3: "GND", 4: "BUCK_PG", 5: "SS", 6: "SW", 7: "BOOT", 8: "VIN", 9: "GND", 10: "MODE"},
         (76.0, 33.5), 0, "TPS56837HRPAR", g)
    for i, y in enumerate((29.2, 26.8, 24.4)):
        two("C%d" % (i + 1), "Device:C", C1206, "22u 25V", "GND", "VIN", (76.4, y), group=g, mpn="GRM31CR61E226KE15L")
    two("C4", "Device:C", C0402, "100n 50V", "GND", "VIN", (76.4, 30.9), group=g)
    two("C5", "Device:C", C0402, "100n", "BOOT", "SW", (78.6, 35.2), 90, group=g)
    two("C6", "Device:C", C0402, "22n", "SS", "GND", (72.8, 35.6), 180, group=g)
    two("R2", "Device:R", R0402, "30.1k", "MODE", "GND", (73.0, 30.9), 180, group=g)
    two("R3", "Device:R", R0402, "30k 1%", "+5V_SERVO", "FB", (70.6, 33.9), group=g)
    two("C7", "Device:C", C0402, "150p", "+5V_SERVO", "FB", (70.6, 34.9), group=g)
    two("R4", "Device:R", R0402, "4.12k 1%", "FB", "GND", (70.6, 32.9), group=g)
    two("R5", "Device:R", R0402, "1k", "EN_5V", "BUCK_EN", (70.6, 31.2), group=g)
    two("R6", "Device:R", R0402, "10k", "BUCK_EN", "GND", (70.6, 30.2), group=g)
    two("L1", "Device:L", "Inductor_SMD:L_Coilcraft_XAL7070-XXX", "4.7u", "SW", "+5V_SERVO", (77.0, 41.5), 270, "XAL7070-472MEC", g)
    for i, x in enumerate((63.8, 66.5, 69.2)):
        two("C%d" % (8 + i), "Device:C", C1206, "22u 25V", "+5V_SERVO", "GND", (x, 44.5), 270, "GRM31CR61E226KE15L", g)
    for i, x in enumerate((63.8, 66.5, 69.2)):
        two("C%d" % (11 + i), "Device:C", C1206, "22u 25V", "+5V_SERVO", "GND", (x, 38.5), 90, "GRM31CR61E226KE15L", g)


def leg(n, name):
    """One leg: fuse with current signal, bulk capacitor, light, three servos."""
    g, x, k = "Leg %s" % name, 12.5 + 12.0 * n, 20 + 10 * n
    out = "+5V_%s" % name
    part("U%d" % (n + 3), "servo:TPS259470L", "servo:TI_RPW0010A", "TPS259470L",
         {1: "EN_%s" % name, 2: "GND", 3: None, 4: "FLT", 5: "+5V_SERVO", 6: out, 7: "DVDT_%s" % name, 8: "GND",
          9: "ILM_%s" % name, 10: "ITIMER_%s" % name}, (x, 38.5), 0, "TPS259470LRPWR", g)
    two("R%d" % k, "Device:R", R0402, "1.3k 1%", "ILM_%s" % name, "GND", (x + 2.9, 38.2), group=g)          # 3334 / 1300 = 2.56 A
    two("R%d" % (k + 1), "Device:R", R0402, "10k", "ILM_%s" % name, "ADC_%s" % name, (x + 2.9, 37.2), group=g)
    two("C%d" % k, "Device:C", C0402, "100n", "ADC_%s" % name, "GND", (x + 2.9, 36.2), group=g)
    two("C%d" % (k + 1), "Device:C", C0402, "100n", "ITIMER_%s" % name, "GND", (x + 2.9, 35.2), group=g)      # about 80 ms over the limit
    two("C%d" % (k + 2), "Device:C", C0402, "10n", "DVDT_%s" % name, "GND", (x + 2.9, 39.9), group=g)
    two("R%d" % (k + 2), "Device:R", R0402, "100k", "EN_%s" % name, "GND", (x - 3.0, 37.2), 180, group=g)
    two("C%d" % (k + 3), "Device:C", C0603, "1u 25V", "+5V_SERVO", "GND", (x - 0.6, 35.0), 90, group=g)
    part("C%d" % (k + 4), "Device:C_Polarized", "Capacitor_SMD:CP_Elec_6.3x5.8", "100u 16V", {1: out, 2: "GND"}, (x, 45.0), 0, "", g)
    two("R%d" % (k + 3), "Device:R", R0402, "1k", out, "LED_%s" % name, (x + 4.6, 48.9), 90, group=g)
    two("D%d" % (n + 1), "Device:LED", "LED_SMD:LED_0603_1608Metric", "green", "GND", "LED_%s" % name, (x + 5.75, 45.6), 90, group=g)
    for i, ch in enumerate(CHANNELS[name]):
        px = x - 2.54 + 2.54 * i
        two("R%d" % (60 + ch), "Device:R", R0402, "220", "PWM%d" % ch, "SERVO%d" % ch, (px, 49.6), 270, group=g)
        part("J%d" % (10 + ch), "Connector_Generic:Conn_01x03", "Connector_PinHeader_2.54mm:PinHeader_1x03_P2.54mm_Vertical",
             "SERVO %d" % ch, {1: "SERVO%d" % ch, 2: out, 3: "GND"}, (px, 52.4), group=g)


def controller():
    g, x, y = "Controller", 18.0, 21.5
    nets = {n: "+3V3" for n in (1, 10, 22, 33, 42, 43, 44, 48, 49)}
    nets.update({45: "+1V1", 23: "+1V1", 50: "+1V1", 19: "GND", 57: "GND", 20: "XIN", 21: "XOUT", 24: "SWCLK", 25: "SWDIO", 26: "RUN",
                 46: "USB_DM", 47: "USB_DP", 51: "QSPI_D3", 52: "QSPI_CLK", 53: "QSPI_D0", 54: "QSPI_D2", 55: "QSPI_D1", 56: "QSPI_CS"})
    gpio = {0: 2, 1: 3, 2: 4, 3: 5, 4: 6, 5: 7, 6: 8, 7: 9, 8: 11, 9: 12, 10: 13, 11: 14, 12: 15, 13: 16, 14: 17, 15: 18, 16: 27, 17: 28,
            18: 29, 19: 30, 20: 31, 21: 32, 22: 34, 23: 35, 24: 36, 25: 37, 26: 38, 27: 39, 28: 40, 29: 41}
    # in the order in which the legs lie on the board, so that the traces do not cross; pulses come from the PIO, any pin will do
    use = {0: "SDA", 1: "SCL", 2: "INT", 19: "FLT", 20: "LED_BAT1", 21: "LED_BAT2", 22: "LED_CHARGE", 23: "EN_5V", 24: "BUCK_PG", 25: "LED_MCU"}
    for i, name in enumerate(LEGS):
        for k, net in enumerate(["EN_%s" % name] + ["PWM%d" % ch for ch in CHANNELS[name]]):
            use[3 + 4 * i + k] = net
        use[26 + i] = "ADC_%s" % name                       # tells whose fuse tripped: they share the FLT line
    nets.update({gpio[n]: net for n, net in use.items()})
    part("U2", "MCU_RaspberryPi:RP2040", "Package_DFN_QFN:QFN-56-1EP_7x7mm_P0.4mm_EP3.2x3.2mm_ThermalVias", "RP2040", nets, (x, y), 0, "RP2040", g)
    part("U7", "servo:W25Q16JVSS", "Package_SO:SOIC-8_5.3x5.3mm_P1.27mm", "W25Q16JVSS",
         {1: "QSPI_CS", 2: "QSPI_D1", 3: "QSPI_D2", 4: "GND", 5: "QSPI_D0", 6: "QSPI_CLK", 7: "QSPI_D3", 8: "+3V3"}, (15.0, 9.5), 90, "W25Q16JVSSIQ", g)
    part("Y1", "Device:Crystal_GND24", "Crystal:Crystal_SMD_3225-4Pin_3.2x2.5mm", "12 MHz", {1: "XIN", 2: "GND", 3: "XTAL", 4: "GND"},
         (18.2, 30.2), 0, "ABM8-272-T3", g)
    two("R7", "Device:R", R0402, "1k", "XOUT", "XTAL", (21.6, 28.4), 270, group=g)
    two("C80", "Device:C", C0402, "15p", "XIN", "GND", (15.0, 30.2), 270, group=g)
    two("C81", "Device:C", C0402, "15p", "XTAL", "GND", (21.6, 30.8), 270, group=g)
    around = ((12.6, 18.6, 180), (12.6, 22.8, 180), (13.2, 26.6, 90), (24.0, 25.0, 0), (23.4, 17.9, 0), (22.5, 15.4, 90), (18.7, 15.4, 90))
    for i, (cx, cy, turn) in enumerate(around):
        two("C%d" % (82 + i), "Device:C", C0402, "100n", "+3V3", "GND", (cx, cy), turn, group=g)
    two("C89", "Device:C", C0402, "1u", "+3V3", "GND", (21.5, 15.4), 90, group=g)       # regulator in
    two("C90", "Device:C", C0402, "1u", "+1V1", "GND", (20.5, 15.4), 90, group=g)       # regulator out
    two("C91", "Device:C", C0402, "100n", "+1V1", "GND", (17.7, 15.4), 90, group=g)
    two("C92", "Device:C", C0402, "100n", "+1V1", "GND", (18.6, 27.6), 0, group=g)
    two("C93", "Device:C", C0402, "100n", "+3V3", "GND", (10.0, 13.6), 0, group=g)      # flash
    two("C94", "Device:C", C0603, "10u", "+3V3", "GND", (7.2, 26.8), 0, group=g)
    two("R8", "Device:R", R0402, "1k", "QSPI_CS", "BOOTSEL", (22.0, 11.5), 0, group=g)
    part("SW1", "Switch:SW_Push", "Button_Switch_SMD:SW_SPST_B3U-1000P", "BOOTSEL", {1: "BOOTSEL", 2: "GND"}, (26.5, 8.6), 0, "B3U-1000P", g)
    two("R9", "Device:R", R0402, "10k", "+3V3", "RUN", (24.0, 27.0), 0, group=g)
    two("R10", "Device:R", R0402, "1k", "LED_MCU", "LED_A", (27.4, 20.9), 0, group=g)
    two("D5", "Device:LED", "LED_SMD:LED_0603_1608Metric", "yellow", "GND", "LED_A", (30.8, 20.9), 180, group=g)


def panel():
    """Power button and battery lights, as on the Fusion HAT+."""
    g = "Button and battery lights"
    # In parallel to the Fusion HAT+'s own button, over two wires; touches no other net of this board.
    part("SW2", "Switch:SW_Push", "Button_Switch_SMD:SW_Push_1P1T_NO_E-Switch_TL3301NxxxxxG", "POWER", {1: "PWR_BTN_A", 2: "PWR_BTN_B"},
         (68.0, 22.0), 0, "TL3301NF160QG", g)
    part("J8", "Connector_Generic:Conn_01x02", "Connector_PinHeader_2.54mm:PinHeader_1x02_P2.54mm_Vertical", "HAT BUTTON",
         {1: "PWR_BTN_A", 2: "PWR_BTN_B"}, (78.5, 19.5), 90, group=g)
    for i, (net, colour) in enumerate((("BAT1", "green"), ("BAT2", "green"), ("CHARGE", "orange"))):
        x = 64.0 + 4.0 * i
        two("R%d" % (13 + i), "Device:R", R0402, "1k", "LED_" + net, "LED_%s_A" % net, (x, 14.6), 180, group=g)
        two("D%d" % (6 + i), "Device:LED", "LED_SMD:LED_0603_1608Metric", colour, "GND", "LED_%s_A" % net, (x, 16.4), 180, group=g)


def connectors():
    g, socket = "Connectors", "Connector_PinSocket_2.54mm:PinSocket_1x%02d_P2.54mm_Vertical"
    part("J3", "Connector_Generic:Conn_01x06", "Connector_PinHeader_2.54mm:PinHeader_1x06_P2.54mm_Vertical", "RASPBERRY PI",
         {1: "GND", 2: "+3V3", 3: "SDA", 4: "SCL", 5: "INT", 6: "RUN"}, (3.2, 12.0), group=g)
    part("J4", "Connector_Generic:Conn_01x03", "Connector_PinHeader_2.54mm:PinHeader_1x03_P2.54mm_Vertical", "PROGRAMMING",
         {1: "SWCLK", 2: "GND", 3: "SWDIO"}, (3.2, 30.5), group=g)
    part("J7", "Connector_Generic:Conn_01x02", "Connector_PinHeader_2.54mm:PinHeader_1x02_P2.54mm_Vertical", "USB D- D+",
         {1: "USB_DM", 2: "USB_DP"}, (26.4, 13.4), group=g, fit=False)
    part("J5", "Connector_Generic:Conn_01x10", socket % 10, "BNO085 MODULE",          # order printed on the GY-BNO08X boards: check yours
         {1: "+3V3", 2: "GND", 3: "SCL", 4: "SDA", 5: "GND", 6: None, 7: None, 8: "+3V3", 9: "GND", 10: "GND"}, (67.2, 3.0), 90, group=g)
    part("J6", "Connector_Generic:Conn_01x04", socket % 4, "OLED MODULE",             # GND VCC SCL SDA: check yours
         {1: "GND", 2: "+3V3", 3: "SCL", 4: "SDA"}, (43.0, 6.0), 90, group=g)
    two("R11", "Device:R", R0402, "4.7k", "+3V3", "SDA", (7.4, 17.4), 0, group=g, fit=False)
    two("R12", "Device:R", R0402, "4.7k", "+3V3", "SCL", (7.4, 19.4), 0, group=g, fit=False)


power()
for number, leg_name in enumerate(LEGS):
    leg(number, leg_name)
controller()
panel()
connectors()
FLAGS = ("GND", "BAT", "+3V3", "VIN", "+5V_SERVO")            # nets fed through a passive part or a plug

if __name__ == "__main__":
    nets = {}
    for p in PARTS:
        for pin, net in p["nets"].items():
            nets.setdefault(net, []).append("%s.%s" % (p["ref"], pin))
    refs = [p["ref"] for p in PARTS]
    assert len(set(refs)) == len(refs), "a reference is used twice: %s" % {r for r in refs if refs.count(r) > 1}
    lonely = {n: v for n, v in nets.items() if n and len(v) < 2}
    print("%d parts, %d nets, nets with one pin: %s" % (len(PARTS), len(nets) - 1, lonely or "none"))
