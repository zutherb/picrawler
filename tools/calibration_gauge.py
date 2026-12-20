"""Printable calibration gauge (A4 PDF) for examples/0_calibration.py.

    python3 tools/calibration_gauge.py [out.pdf]     # default docs/calibration-gauge.pdf

The calibration helper puts every leg tip at [60, 0, -30] in the leg's own
frame (picrawler/kinematics.py): x points straight out to the side, y
forward, z down from the femur joint; x and y count from the hip axis (the
vertical axis of the hip servo). Seen from above, each tip sits 60 mm out
from its hip axis, at a right angle to the body's long side; seen from the
side, 30 mm below the femur joint's axle.

No body measurements are needed: one cut-out strip per leg goes under the
hip axis, a height card stands next to the leg. Standard library only, the
PDF is written by hand (vector lines, Helvetica). Print at 100 %.
"""
import math
import os
import sys

MM = 72 / 25.4                       # PDF points per mm
PAGE_W, PAGE_H = 210 * MM, 297 * MM  # A4
CALI = (60, 0, -30)                  # examples/0_calibration.py: crawler.do_step([[60, 0, -30]]*4)
LEGS = (("RF", "right front"), ("LF", "left front"), ("LR", "left rear"), ("RR", "right rear"))


class Page:
    """PDF content stream in mm, origin bottom left."""

    def __init__(self):
        self.ops = []

    def raw(self, op):
        self.ops.append(op)

    def width(self, mm):
        self.raw("%.3f w" % (mm * MM))

    def gray(self, g):
        self.raw("%.2f G %.2f g" % (g, g))

    def dash(self, on=None, off=None):
        self.raw("[%.2f %.2f] 0 d" % (on * MM, off * MM) if on else "[] 0 d")

    def line(self, x1, y1, x2, y2):
        self.raw("%.3f %.3f m %.3f %.3f l S" % (x1 * MM, y1 * MM, x2 * MM, y2 * MM))

    def rect(self, x, y, w, h):
        self.raw("%.3f %.3f %.3f %.3f re S" % (x * MM, y * MM, w * MM, h * MM))

    def circle(self, cx, cy, r, fill=False):
        k = 0.5523 * r
        pts = [(cx + r, cy), (cx + r, cy + k, cx + k, cy + r, cx, cy + r),
               (cx - k, cy + r, cx - r, cy + k, cx - r, cy), (cx - r, cy - k, cx - k, cy - r, cx, cy - r),
               (cx + k, cy - r, cx + r, cy - k, cx + r, cy)]
        ops = ["%.3f %.3f m" % (pts[0][0] * MM, pts[0][1] * MM)]
        for p in pts[1:]:
            ops.append(" ".join("%.3f" % (v * MM) for v in p) + " c")
        self.raw(" ".join(ops) + (" f" if fill else " S"))

    def cross(self, cx, cy, size):
        self.line(cx - size, cy, cx + size, cy)
        self.line(cx, cy - size, cx, cy + size)

    def text(self, x, y, s, size=3.2, bold=False, angle=0):
        s = s.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
        font = "/F2" if bold else "/F1"
        c, si = math.cos(math.radians(angle)), math.sin(math.radians(angle))
        self.raw("BT %s %.2f Tf %.4f %.4f %.4f %.4f %.3f %.3f Tm (%s) Tj ET"
                 % (font, size * MM, c, si, -si, c, x * MM, y * MM, s))

    def pdf(self):
        stream = "\n".join(self.ops).encode("latin-1")
        objs = [
            b"<< /Type /Catalog /Pages 2 0 R >>",
            b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
            ("<< /Type /Page /Parent 2 0 R /MediaBox [0 0 %.2f %.2f] /Contents 4 0 R "
             "/Resources << /Font << /F1 5 0 R /F2 6 0 R >> >> >>" % (PAGE_W, PAGE_H)).encode(),
            b"<< /Length %d >>\nstream\n" % len(stream) + stream + b"\nendstream",
            b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>",
            b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica-Bold /Encoding /WinAnsiEncoding >>",
        ]
        out, offsets = bytearray(b"%PDF-1.4\n"), []
        for i, body in enumerate(objs, 1):
            offsets.append(len(out))
            out += b"%d 0 obj\n" % i + body + b"\nendobj\n"
        xref = len(out)
        out += b"xref\n0 %d\n0000000000 65535 f \n" % (len(objs) + 1)
        out += b"".join(b"%010d 00000 n \n" % o for o in offsets)
        out += b"trailer\n<< /Size %d /Root 1 0 R >>\nstartxref\n%d\n%%%%EOF\n" % (len(objs) + 1, xref)
        return bytes(out)


def leg_strip(p, x, y, code, name):
    """Top-view strip, 90 x 34 mm, lower left corner at (x, y)."""
    reach, height = math.hypot(CALI[0], CALI[1]), 34
    p.gray(0)
    p.width(0.2)
    p.dash(2, 1.5)
    p.rect(x, y, 90, height)                         # cut line
    p.dash()
    hx, hy = x + 12, y + 17                          # hip axis
    p.width(0.3)
    p.circle(hx, hy, 3)
    p.cross(hx, hy, 5)
    p.width(0.15)
    p.line(hx, y + 3, hx, y + height - 3)            # parallel to the body's long side
    p.width(0.3)
    p.line(hx + 3, hy, hx + reach - 4, hy)
    fx = hx + reach                                  # foot tip
    p.width(0.4)
    p.circle(fx, hy, 2.5)
    p.cross(fx, hy, 6)
    p.circle(fx, hy, 0.5, fill=True)
    p.text(x + 2, y + height - 5, "%s  %s" % (code, name), 3.4, bold=True)
    p.text(hx + 1.5, y + 2.5, "hip axis", 2.4)
    p.text(hx - 6.5, y + 5, "parallel to body", 2.2, angle=90)
    p.text(hx + 16, hy + 1.5, "%d mm" % reach, 2.6)
    p.text(fx - 6, y + 2.5, "foot tip", 2.4)


def height_card(p, x, y):
    """Side view: stands on the table next to the leg."""
    w, h, z = 40, 60, -CALI[2]
    p.gray(0)
    p.width(0.2)
    p.dash(2, 1.5)
    p.rect(x, y, w, h)
    p.dash()
    p.width(0.4)
    p.line(x, y + z, x + w, y + z)
    p.circle(x + w - 8, y + z, 2.5)
    p.cross(x + w - 8, y + z, 4)
    p.width(0.15)
    for mm in range(0, h - 4, 5):
        p.line(x, y + mm, x + (4 if mm % 10 else 7), y + mm)
    p.text(x + 9, y + h - 6, "height card", 3.4, bold=True)
    p.text(x + 9, y + z + 1.5, "femur axle", 2.6)
    p.text(x + 9, y + 2, "table / foot tip", 2.6)
    p.text(x + 9, y + z / 2, "%d mm" % z, 2.6)


def build():
    p = Page()
    p.gray(0)
    p.text(15, 280, "PiCrawler calibration gauge", 6, bold=True)
    p.text(15, 273, "for examples/0_calibration.py, leg tips at [x, y, z] = [%d, %d, %d] mm" % CALI, 3.4)
    lines = [
        "Print at 100 % (no \"fit to page\"); the bar below must measure 100 mm. Cut along the dashed lines.",
        "Top view: put a strip flat under each leg, the hip circle under the screw of the hip servo (the",
        "vertical axis the whole leg swings around), the thin line parallel to the body's long side, the",
        "strip pointing straight out. The leg tip belongs on the cross, 60 mm out, at a right angle.",
        "Side view: stand the height card on the table next to the leg; the femur joint's axle (the servo",
        "at the end of the short upper segment) is level with the upper line, 30 mm above the tip.",
        "Keys in the helper: 1-4 leg, W/S forward/back, A/D in/out, R/F up/down, SPACE saves.",
    ]
    for i, s in enumerate(lines):
        p.text(15, 264 - 5 * i, s, 3)
    # 100 mm scale bar
    p.width(0.4)
    p.line(15, 222, 115, 222)
    p.width(0.25)
    for mm in range(0, 101, 10):
        p.line(15 + mm, 222, 15 + mm, 225 if mm % 50 else 227)
    p.text(118, 221, "100 mm: check after printing", 3)
    for i, (code, name) in enumerate(LEGS):
        col, row = i % 2, i // 2
        leg_strip(p, 15 + col * 96, 170 - row * 42, code, name)
    height_card(p, 15, 25)
    p.text(62, 75, "Leg numbers in the helper's sketch:", 3, bold=True)
    for i, s in enumerate(("1  right front   2  left front", "3  left rear      4  right rear",
                           "The four strips are the same; the names only help sorting.",
                           "Left legs: turn the strip so it points out to the left.")):
        p.text(62, 69 - 5 * i, s, 3)
    return p.pdf()


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    out = argv[0] if argv else os.path.join(os.path.dirname(__file__), "..", "docs", "calibration-gauge.pdf")
    with open(out, "wb") as f:
        f.write(build())
    print("wrote %s" % os.path.normpath(out))


if __name__ == "__main__":
    main()
