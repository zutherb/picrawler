"""The display's other modes, switched with a short press of a HAT button.

    status    render.render(): battery, CPU, RAM, storage (the default)
    network   QR code to the web UI, network name, IP, signal
    voice     last thing heard and what the robot answered or did
    temps     CPU, NVMe and TPU/Hailo temperature
    off       dark (night, burn-in)

render_power() overlays all of them while the power button is held (a
countdown) and while the robot shuts down. Every function returns a
128x64 mode-"1" image and takes the burn-in shift like render.render().
"""
from .render import HEIGHT, WIDTH, draw_temp, draw_wifi, font, level, make_image
from .sysinfo import wifi_bars

MODES = ("status", "network", "voice", "temps", "off")
TITLES = {"status": "Status", "network": "Network", "voice": "Voice", "temps": "Temperatures", "off": "Display off"}
LINE_H = 11


def next_mode(mode, modes=MODES):
    """The mode after `mode`, wrapping around; the first one for an unknown mode."""
    return modes[(modes.index(mode) + 1) % len(modes)] if mode in modes else modes[0]


def blank(image=None):
    from PIL import ImageDraw
    image = image or make_image()
    ImageDraw.Draw(image).rectangle((0, 0, WIDTH - 1, HEIGHT - 1), fill=0)
    return image


def wrap(draw, fnt, text, width, lines):
    """Up to `lines` lines of `text` that fit `width` pixels; the last one
    ends in "..." if text is left over."""
    words, out, line = (text or "").split(), [], ""
    for word in words:
        candidate = (line + " " + word).strip()
        if draw.textlength(candidate, font=fnt) <= width:
            line = candidate
            continue
        if line:
            out.append(line)
        line = word
        while draw.textlength(line, font=fnt) > width:      # a single overlong word
            cut = len(line)
            while cut > 1 and draw.textlength(line[:cut], font=fnt) > width:
                cut -= 1
            out.append(line[:cut])
            line = line[cut:]
    if line:
        out.append(line)
    if len(out) > lines:
        out = out[:lines]
        last = out[-1]
        while last and draw.textlength(last + "...", font=fnt) > width:
            last = last[:-1]
        out[-1] = last + "..."
    return out


def draw_title(draw, fnt, dx, dy, text):
    draw.text((dx, dy), text, font=fnt, fill=1)
    draw.line((dx, dy + LINE_H, dx + WIDTH - 2, dy + LINE_H), fill=1)


def qr_matrix(text):
    """Rows of 0/1 for a QR code of `text`, or None without the segno package."""
    try:
        import segno
    except ImportError:
        return None
    return [list(row) for row in segno.make(text, error="l", micro=False).matrix]


def wifi_qr_text(ssid, psk):
    """The Wi-Fi QR payload phones understand (join without typing)."""
    def esc(value):
        return "".join("\\" + ch if ch in '\\;,:"' else ch for ch in value)
    return "WIFI:T:WPA;S:%s;P:%s;;" % (esc(ssid), esc(psk))


def render_network(info, url=None, shift=(0, 0), image=None, hotspot=None):
    """QR code on the left (2 px per module), name, IP and signal on the right.

    The QR code opens the web UI; in hotspot mode with no phone connected
    yet it joins the hotspot instead (hotspot = (ssid, psk))."""
    from PIL import ImageDraw
    image = blank(image)
    draw = ImageDraw.Draw(image)
    fnt = font()
    dx, dy = shift
    ip = info.get("ip")
    network = info.get("network") or {}
    join = network.get("mode") == "hotspot" and not network.get("clients") and hotspot and hotspot[0] and hotspot[1]
    if join:
        matrix = qr_matrix(wifi_qr_text(*hotspot))
    else:
        matrix = qr_matrix(url.format(ip=ip)) if url and ip else None
    text_x = dx
    if matrix:
        scale = 2 if len(matrix) * 2 <= HEIGHT - 2 else 1
        top = dy + (HEIGHT - 1 - len(matrix) * scale) // 2
        # light quiet zone around the dark modules (scanners need it)
        draw.rectangle((dx, top - 2, dx + len(matrix) * scale + 3, top + len(matrix) * scale + 1), fill=1)
        for r, row in enumerate(matrix):
            for c, dark in enumerate(row):
                if dark:
                    x, y = dx + 2 + c * scale, top + r * scale
                    draw.rectangle((x, y, x + scale - 1, y + scale - 1), fill=0)
        text_x = dx + len(matrix) * scale + 8
    width = WIDTH - 2 - text_x
    if network.get("mode") == "hotspot":
        name, extra = (hotspot[0] if join else "Hotspot"), "%d client(s)" % (network.get("clients") or 0)
    else:
        name, extra = network.get("connection") or "Wi-Fi", None
    y = dy + 2
    for line in wrap(draw, fnt, name, width, 1 if ip and draw.textlength(ip, font=fnt) > width else 2):
        draw.text((text_x, y), line, font=fnt, fill=1)
        y += LINE_H
    ip_text = ip or "no network"
    if ip and draw.textlength(ip, font=fnt) > width:
        # 192.168.178.142 next to the QR code: split after the second dot
        head, _, tail = ip.partition(".")
        mid, _, rest = tail.partition(".")
        ip_lines = [head + "." + mid + ".", rest]
    else:
        ip_lines = [ip_text]
    for line in ip_lines:
        draw.text((text_x, y), line, font=fnt, fill=1)
        y += LINE_H
    if extra:
        draw.text((text_x, y), extra, font=fnt, fill=1)
    else:
        wifi = info.get("wifi")
        draw_wifi(draw, text_x, y, wifi_bars(wifi[1] if wifi else None))
    if matrix:
        draw.text((text_x, dy + HEIGHT - LINE_H - 1), "scan: join" if join else "scan: web UI", font=fnt, fill=1)
    return image


def render_speech(heard, reply, shift=(0, 0), image=None):
    """'>' what the microphone heard, '<' what the robot answered."""
    from PIL import ImageDraw
    image = blank(image)
    draw = ImageDraw.Draw(image)
    fnt = font()
    dx, dy = shift
    draw_title(draw, fnt, dx, dy, "Voice")
    if not heard and not reply:
        draw.text((dx, dy + 2 * LINE_H), "nothing heard yet", font=fnt, fill=1)
        return image
    y = dy + LINE_H + 3
    width = WIDTH - 2 - 8
    heard_lines = wrap(draw, fnt, heard or "-", width, 2)
    for i, line in enumerate(heard_lines):
        draw.text((dx, y), ">" if i == 0 else " ", font=fnt, fill=1)
        draw.text((dx + 8, y), line, font=fnt, fill=1)
        y += LINE_H - 1
    for i, line in enumerate(wrap(draw, fnt, reply or "-", width, 4 - len(heard_lines))):
        draw.text((dx, y), "<" if i == 0 else " ", font=fnt, fill=1)
        draw.text((dx + 8, y), line, font=fnt, fill=1)
        y += LINE_H - 1
    return image


def render_temps(info, shift=(0, 0), image=None, thresholds=None, blink=False):
    """One row per sensor: name on the left, degrees on the right (inverted when hot)."""
    from PIL import ImageDraw
    image = blank(image)
    draw = ImageDraw.Draw(image)
    fnt = font()
    dx, dy = shift
    draw_title(draw, fnt, dx, dy, "Temperatures")
    rows = [("CPU", info.get("temp")), ("NVMe", info.get("nvme_temp")), ((info.get("accelerator") or "TPU").split("-")[0], info.get("tpu_temp"))]
    y = dy + LINE_H + 5
    for name, value in rows:
        draw.text((dx, y), name, font=fnt, fill=1)
        if value is None:
            draw.text((dx + WIDTH - 2 - draw.textlength("--", font=fnt), y), "--", font=fnt, fill=1)
        elif name == "CPU":
            draw_temp(draw, fnt, dx + WIDTH - 2, y, round(value), thresholds, blink)
        else:
            text = "%d" % round(value)
            hot = level("temp", value, thresholds) != "ok"
            x = dx + WIDTH - 2 - 6 - draw.textlength(text, font=fnt)
            if hot:
                draw.rectangle((x - 2, y, dx + WIDTH - 2, y + LINE_H - 2), fill=1)
            draw.text((x, y), text, font=fnt, fill=0 if hot else 1)
            draw.ellipse((dx + WIDTH - 6, y + 1, dx + WIDTH - 3, y + 4), outline=0 if hot else 1)
        y += LINE_H + 3
    return image


def render_title(mode, shift=(0, 0), image=None):
    """The mode's name, centered, shown for a moment after switching."""
    from PIL import ImageDraw
    image = blank(image)
    draw = ImageDraw.Draw(image)
    fnt = font()
    dx, dy = shift
    text = TITLES.get(mode, mode)
    x = dx + (WIDTH - draw.textlength(text, font=fnt)) // 2
    draw.rectangle((dx + 8, dy + 20, dx + WIDTH - 10, dy + 42), outline=1)
    draw.text((x, dy + 26), text, font=fnt, fill=1)
    return image


def render_power(state, remaining_s=None, shift=(0, 0), image=None):
    """Countdown while the power button is held, then 'Shutting down'."""
    from PIL import ImageDraw
    image = blank(image)
    draw = ImageDraw.Draw(image)
    fnt = font()
    dx, dy = shift
    if state == "holding":
        lines = ["Power off in", "%d" % max(1, int(-(-(remaining_s or 0) // 1))), "release to cancel"]
    else:
        lines = ["Sitting down,", "shutting down"]
    y = dy + (HEIGHT - len(lines) * (LINE_H + 4)) // 2
    for i, line in enumerate(lines):
        big = state == "holding" and i == 1
        x = dx + (WIDTH - draw.textlength(line, font=fnt)) // 2
        if big:
            draw.rectangle((x - 6, y - 2, x + draw.textlength(line, font=fnt) + 5, y + LINE_H), fill=1)
        draw.text((x, y), line, font=fnt, fill=0 if big else 1)
        y += LINE_H + 4
    return image
