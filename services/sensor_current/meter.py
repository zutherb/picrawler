"""From single readings to what is published: mean and peak of a short window, and the charge counted."""

GAP_S = 1.0                 # a longer pause (module unplugged) is not counted with the last current


class Meter:

    def __init__(self):
        self.out_mah = self.in_mah = self.out_wh = 0.0       # since the service started
        self._last = None
        self._window = []

    def feed(self, amps, volts, over, now):
        if self._last is not None and 0 < now - self._last <= GAP_S:
            hours = (now - self._last) / 3600.0
            if amps > 0:
                self.out_mah += 1000.0 * amps * hours
                self.out_wh += amps * (volts or 0.0) * hours
            else:
                self.in_mah -= 1000.0 * amps * hours
        self._last = now
        self._window.append((amps, volts, over))

    def message(self):
        """The window since the last message as one payload, or None without a reading."""
        if not self._window:
            return None
        window, self._window = self._window, []
        amps = [a for a, _, _ in window]
        volts = [v for _, v, _ in window if v is not None]
        a, v = sum(amps) / len(amps), sum(volts) / len(volts) if volts else None
        msg = {"a": round(a, 3), "a_max": round(max(amps), 3), "v": round(v, 3) if volts else None,
               "v_min": round(min(volts), 3) if volts else None,
               "w": round(sum(x * y for x, y, _ in window if y is not None) / len(volts), 2) if volts else None,
               "out_mah": round(self.out_mah, 1), "in_mah": round(self.in_mah, 1), "out_wh": round(self.out_wh, 3)}
        if any(over for _, _, over in window):
            msg["over"] = True                              # more than the module can show: the real current is higher
        return msg
