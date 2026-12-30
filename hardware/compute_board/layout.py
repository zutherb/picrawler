"""Placement study of the compute board, to scale: python hardware/compute_board/layout.py -> layout.svg

Both sides seen from above (the lower side through the board), mm, origin at
the corner that matches the Raspberry Pi's. Stops if two parts of one side
overlap or stick out. Printed at 100 % it is life-size: cut it out and
hold it to the robot. Sizes with (e) are estimates until parts are chosen.
"""
import pathlib

BOARD = (92.0, 61.0)                                            # today's top plate, scaled from a photo (e)
HOLES = [(3.5, 3.5), (61.5, 3.5), (3.5, 52.5), (61.5, 52.5)]     # Raspberry Pi HAT pattern, fits today's standoffs
KEEP = 3.1                                                      # radius around a hole's middle
M2_EXTRA = 8.0                                                  # connector and screw beyond the card (e)
# name: x, y, width, height, colour
TOP = {
    "CM5 55 x 40": (1.5, 8.0, 55.0, 40.0, "#7fb685"),
    "NVMe 2230": (59.0, 7.0, 22.0, 30.0 + M2_EXTRA, "#7ea6e0"),
    "IMU": (85.8, 24.0, 5.2, 3.8, "#ffb020"),
    "servos 0-11": (7.0, 51.5, 31.0, 8.5, "#8d99ae"),
    "D0-D3, I2C (e)": (39.5, 51.5, 18.5, 8.5, "#c9b6e4"),
    "camera, USB, fan, sound (e)": (65.5, 49.0, 25.5, 11.0, "#c9b6e4"),
    "socket": (65.3, 45.6, 10.2, 2.6, "#444444"),               # 4 pins for the display
    "USB-C": (82.5, 7.0, 9.0, 9.0, "#c9b6e4"),
}
ABOVE = {                                                       # second floor of the upper side
    "OLED 0.96 in": (56.7, 20.5, 27.5, 28.0, "none"),
}
BOTTOM = {
    "Hailo-10H 2280": (2.0, 7.5, 80.0 + M2_EXTRA, 22.0, "#7ea6e0"),
    "5 V servos (e)": (2.0, 31.5, 22.0, 17.0, "#e58f8f"),
    "5 V computer (e)": (25.0, 31.5, 22.0, 17.0, "#e58f8f"),
    "3.3 V (e)": (48.0, 31.5, 16.0, 17.0, "#e58f8f"),
    "PCIe switch": (66.0, 31.0, 10.0, 10.0, "#7fb685"),
    "servo MCU": (78.0, 31.0, 12.0, 10.0, "#7fb685"),
    "4 leg fuses (e)": (39.5, 50.0, 18.5, 10.0, "#ffb020"),
    "charger (e)": (66.0, 42.5, 24.0, 11.0, "#e58f8f"),
    "battery (e)": (68.0, 54.5, 22.0, 6.0, "#8d99ae"),
    "servo pins": (7.0, 51.5, 31.0, 8.5, "#d5d9e0"),
}


def check(side):
    parts = list(side.items())
    for i, (name, (x, y, w, h, _)) in enumerate(parts):
        assert x >= 0 and y >= 0 and x + w <= BOARD[0] and y + h <= BOARD[1], "%s sticks out" % name
        for hx, hy in HOLES:
            dx, dy = max(x - hx, 0, hx - x - w), max(y - hy, 0, hy - y - h)
            assert (dx * dx + dy * dy) ** 0.5 >= KEEP, "%s covers a hole" % name
        for other, (a, b, c, d, _) in parts[i + 1:]:
            assert x + w <= a or a + c <= x or y + h <= b or b + d <= y, "%s and %s overlap" % (name, other)


def draw(side, title, top):
    out = ['<text x="0" y="%.1f" font-size="4" font-weight="bold">%s</text>' % (top - 2, title),
           '<rect x="0" y="%.1f" width="%.1f" height="%.1f" rx="3" fill="#f4f1ea" stroke="#444" stroke-width=".4"/>' % (top, *BOARD)]
    out += ['<circle cx="%.1f" cy="%.1f" r="1.4" fill="#fff" stroke="#444" stroke-width=".3"/>' % (x, top + BOARD[1] - y) for x, y in HOLES]
    for name, (x, y, w, h, colour) in side.items():
        yy = top + BOARD[1] - y - h
        line = 'stroke="#c00" stroke-width=".5" stroke-dasharray="2 1"' if colour == "none" else 'stroke="#444" stroke-width=".2"'
        out.append('<rect x="%.1f" y="%.1f" width="%.1f" height="%.1f" fill="%s" %s/>' % (x, yy, w, h, colour, line))
        if name == "socket":
            continue
        small = w < 9
        out.append('<text x="%.1f" y="%.1f" font-size="%s" text-anchor="middle">%s</text>' % (
            x + w / 2, yy - 1 if small else yy + 4 if colour == "none" else yy + h / 2 + 0.8, min(2.8, 2.8 if small else w / len(name) * 1.7), name))
    return out


if __name__ == "__main__":
    check(TOP)
    check(BOTTOM)
    check(ABOVE)
    body = draw({**TOP, **ABOVE}, "Upper side (dashed: display, one floor up)", 8) + draw(BOTTOM, "Lower side, seen through the board", 80)
    text = '<svg xmlns="http://www.w3.org/2000/svg" viewBox="-3 0 98 145" width="98mm" height="145mm" font-family="Helvetica, Arial">' \
           '<rect x="-3" y="0" width="98" height="145" fill="#fff"/>%s</svg>\n' % "".join(body)
    pathlib.Path(__file__).with_name("layout.svg").write_text(text, encoding="utf-8")
    print("everything fits on %.0f x %.0f mm" % BOARD)
