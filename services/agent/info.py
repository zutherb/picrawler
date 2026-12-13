"""Information tools: arithmetic, the time and the weather.

The tools return an InfoResult: English text for a model (as every tool),
plus the key and values the spoken reply is made from (spoken()), so the
small command model never has to write numbers itself. Everything here is
pure except Weather's fetch, which is injected (default: a plain urllib GET
of Open-Meteo, no API key; it only learns the configured coordinates).
"""
import ast
import datetime
import json
import math
import operator
import urllib.request

OPEN_METEO = ("https://api.open-meteo.com/v1/forecast?latitude=%.4f&longitude=%.4f"
              "&current=temperature_2m,weather_code"
              "&daily=weather_code,temperature_2m_max,temperature_2m_min,precipitation_probability_max"
              "&timezone=auto&forecast_days=2")
WEATHER_TIMEOUT_S = 4.0
WEATHER_CACHE_S = 600.0
# [location] auto = true: where the robot is, from its public IP (city level,
# good enough for weather). Sends nothing but the request itself; looked up
# once per process, retried after GEOIP_RETRY_S when it failed.
GEOIP_URL = "https://ipinfo.io/json"
GEOIP_RETRY_S = 600.0
MAX_EXPRESSION = 80
MAX_VALUE = 1e12


class InfoResult(str):
    """English text for the model; .key and .values for spoken()."""

    def __new__(cls, text, key, **values):
        obj = super().__new__(cls, text)
        obj.key = key
        obj.values = values
        return obj


# --- calculate -------------------------------------------------------------

OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv,
       ast.Pow: operator.pow}
SYMBOLS = {ast.Add: "+", ast.Sub: "-", ast.Mult: "*", ast.Div: "/", ast.Pow: "^"}


class CalcError(ValueError):
    pass


def _evaluate(node):
    if isinstance(node, ast.Expression):
        return _evaluate(node.body)
    if isinstance(node, ast.Constant) and type(node.value) in (int, float):
        return node.value
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
        value = _evaluate(node.operand)
        return -value if isinstance(node.op, ast.USub) else value
    if isinstance(node, ast.BinOp) and type(node.op) in OPS:
        left, right = _evaluate(node.left), _evaluate(node.right)
        if isinstance(node.op, ast.Pow) and (abs(right) > 12 or abs(left) > 1e6):
            raise CalcError("too large")
        if isinstance(node.op, ast.Div) and right == 0:
            raise ZeroDivisionError
        value = OPS[type(node.op)](left, right)
        if isinstance(value, complex) or abs(value) > MAX_VALUE:
            raise CalcError("too large")
        return value
    raise CalcError("not arithmetic")


def _show(node):
    """The expression as it is read out: a + b * c, parentheses kept where needed."""
    if isinstance(node, ast.Expression):
        return _show(node.body)
    if isinstance(node, ast.Constant):
        return number(node.value)
    if isinstance(node, ast.UnaryOp):
        return "-" + _show(node.operand)
    inner = [_show(n) if not isinstance(n, ast.BinOp) or _rank(n) >= _rank(node) else "(%s)" % _show(n)
             for n in (node.left, node.right)]
    return "%s %s %s" % (inner[0], SYMBOLS[type(node.op)], inner[1])


def _rank(node):
    return {ast.Add: 1, ast.Sub: 1, ast.Mult: 2, ast.Div: 2, ast.Pow: 3}[type(node.op)]


def number(value):
    """17, 2.5, 0.3333: integers without a point, at most four decimals."""
    if isinstance(value, float) and value.is_integer():
        value = int(value)
    if isinstance(value, int):
        return str(value)
    return ("%.4f" % value).rstrip("0").rstrip(".")


def calculate(expression):
    """Evaluate plain arithmetic (+ - * / ^ and parentheses); never eval()."""
    text = str(expression or "").strip()[:MAX_EXPRESSION]
    for a, b in (("×", "*"), ("÷", "/"), (":", "/"), ("^", "**"), (",", "."), ("x", "*")):
        text = text.replace(a, b)
    text = text.rstrip("=?! ")
    try:
        tree = ast.parse(text, mode="eval")
        value = _evaluate(tree)
    except ZeroDivisionError:
        return InfoResult("Cannot divide by zero.", "calc_div_zero")
    except (SyntaxError, CalcError, OverflowError, ValueError, RecursionError):
        return InfoResult("Cannot calculate %r: only numbers with + - * / ^ work." % text, "calc_bad")
    if isinstance(value, float) and (math.isnan(value) or math.isinf(value)):
        return InfoResult("Cannot calculate %r." % text, "calc_bad")
    shown = _show(tree)
    return InfoResult("%s = %s" % (shown, number(value)), "calc", expr=shown, value=number(value))


# --- time and date ---------------------------------------------------------

DAYS_EN = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
MONTHS_EN = ["January", "February", "March", "April", "May", "June", "July", "August", "September", "October",
             "November", "December"]
DAYS_DE = ["Montag", "Dienstag", "Mittwoch", "Donnerstag", "Freitag", "Samstag", "Sonntag"]
MONTHS_DE = ["Januar", "Februar", "März", "April", "Mai", "Juni", "Juli", "August", "September", "Oktober",
             "November", "Dezember"]


def current_time(what="time", now=None):
    """The local time or date. now: a datetime (tests), default the clock."""
    now = now or datetime.datetime.now()
    values = dict(hour=now.hour, minute=now.minute, weekday=now.weekday(), day=now.day, month=now.month,
                  year=now.year)
    if str(what).lower() == "date":
        return InfoResult("Today is %s, %d %s %d." % (DAYS_EN[now.weekday()], now.day, MONTHS_EN[now.month - 1],
                                                     now.year), "date", **values)
    return InfoResult("It is %02d:%02d." % (now.hour, now.minute), "time", **values)


# --- weather ---------------------------------------------------------------

# WMO weather interpretation codes (Open-Meteo): code -> (English, German)
WMO = {0: ("clear sky", "klarer Himmel"), 1: ("mainly clear", "überwiegend klar"),
       2: ("partly cloudy", "teilweise bewölkt"), 3: ("overcast", "bedeckt"), 45: ("fog", "Nebel"),
       48: ("freezing fog", "gefrierender Nebel"), 51: ("light drizzle", "leichter Nieselregen"),
       53: ("drizzle", "Nieselregen"), 55: ("heavy drizzle", "starker Nieselregen"),
       56: ("freezing drizzle", "gefrierender Nieselregen"), 57: ("freezing drizzle", "gefrierender Nieselregen"),
       61: ("light rain", "leichter Regen"), 63: ("rain", "Regen"), 65: ("heavy rain", "starker Regen"),
       66: ("freezing rain", "gefrierender Regen"), 67: ("freezing rain", "gefrierender Regen"),
       71: ("light snow", "leichter Schneefall"), 73: ("snow", "Schneefall"), 75: ("heavy snow", "starker Schneefall"),
       77: ("snow grains", "Schneegriesel"), 80: ("light rain showers", "leichte Regenschauer"),
       81: ("rain showers", "Regenschauer"), 82: ("heavy rain showers", "heftige Regenschauer"),
       85: ("snow showers", "Schneeschauer"), 86: ("heavy snow showers", "starke Schneeschauer"),
       95: ("thunderstorm", "Gewitter"), 96: ("thunderstorm with hail", "Gewitter mit Hagel"),
       99: ("thunderstorm with hail", "Gewitter mit Hagel")}


def default_fetch(url, timeout=WEATHER_TIMEOUT_S):
    req = urllib.request.Request(url, headers={"User-Agent": "picrawler-agent"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def parse_geoip(data):
    """ipinfo.io ({"loc": "lat,lon", "city"}) or ipapi.co/ipwho.is style
    ({"latitude", "longitude", "city"}) -> (lat, lon, city). Raises on junk."""
    if data.get("loc"):
        lat, lon = (float(v) for v in str(data["loc"]).split(","))
    else:
        lat, lon = float(data["latitude"]), float(data["longitude"])
    if not (-90 <= lat <= 90 and -180 <= lon <= 180):
        raise ValueError("coordinates out of range")
    return lat, lon, str(data.get("city") or "")


def _round(value):
    return None if value is None else int(round(float(value)))


def parse_forecast(data, day):
    """Open-Meteo JSON -> values for day 0 (today, with the current
    temperature) or 1 (tomorrow). Raises KeyError/IndexError/TypeError on a
    malformed answer."""
    daily = data["daily"]
    values = dict(code=int(daily["weather_code"][day]), high=_round(daily["temperature_2m_max"][day]),
                  low=_round(daily["temperature_2m_min"][day]),
                  rain=_round((daily.get("precipitation_probability_max") or [None, None])[day]))
    if day == 0 and data.get("current"):
        values["now"] = _round(data["current"].get("temperature_2m"))
    return values


class Weather:
    """weather(day) for a fixed place, or (auto) the place of the public IP;
    answers cached for WEATHER_CACHE_S."""

    def __init__(self, latitude=None, longitude=None, place="", fetch=None, mono=None, auto=False,
                 geoip_url=GEOIP_URL):
        import time
        self.latitude, self.longitude, self.place = latitude, longitude, place or ""
        self.auto, self.geoip_url = auto, geoip_url
        self._fetch = fetch or default_fetch
        self._mono = mono or time.monotonic
        self._cache = None              # (time, data)
        self._geo_failed = None         # time of the last failed IP lookup

    def _locate(self, now):
        """Fill latitude/longitude from the IP; False if that failed."""
        if self._geo_failed is not None and now - self._geo_failed < GEOIP_RETRY_S:
            return False
        try:
            lat, lon, city = parse_geoip(self._fetch(self.geoip_url))
        except Exception as e:                           # offline, rate limit, odd answer
            self._geo_failed = now
            print("agent: location from IP failed: %s" % e, flush=True)
            return False
        self.latitude, self.longitude = lat, lon
        self.place = self.place or city
        print("agent: location from IP: %s (%.2f, %.2f)" % (self.place or "?", lat, lon), flush=True)
        return True

    def __call__(self, day="today"):
        index = 1 if str(day).lower() in ("tomorrow", "morgen", "1") else 0
        when = ("today", "tomorrow")[index]
        now = self._mono()
        if (self.latitude is None or self.longitude is None) and self.auto and not self._locate(now):
            return InfoResult("The location could not be found from the network.", "weather_offline")
        if self.latitude is None or self.longitude is None:
            return InfoResult("No location is configured, so no weather.", "weather_no_place")
        if self._cache is None or now - self._cache[0] > WEATHER_CACHE_S:
            try:
                self._cache = (now, self._fetch(OPEN_METEO % (self.latitude, self.longitude)))
            except Exception as e:                       # offline, timeout, bad answer
                return InfoResult("The weather service cannot be reached (%s)." % e, "weather_offline")
        try:
            v = parse_forecast(self._cache[1], index)
        except (KeyError, IndexError, TypeError, ValueError):
            self._cache = None
            return InfoResult("The weather service sent no usable forecast.", "weather_offline")
        sky = WMO.get(v["code"], ("unknown", "unbekannt"))[0]
        parts = ["Weather %s%s: %s" % (when, " in %s" % self.place if self.place else "", sky)]
        if v.get("now") is not None:
            parts.append("now %d °C" % v["now"])
        parts.append("low %s °C, high %s °C" % (v["low"], v["high"]))
        if v["rain"] is not None:
            parts.append("chance of rain %d %%" % v["rain"])
        return InfoResult(", ".join(parts) + ".", "weather", day=when, place=self.place, **v)


# --- spoken replies --------------------------------------------------------

SPOKEN_OPS = {"de": {"+": "plus", "-": "minus", "*": "mal", "/": "geteilt durch", "^": "hoch"},
              "en": {"+": "plus", "-": "minus", "*": "times", "/": "divided by", "^": "to the power of"}}
FIXED = {
    "de": {"calc_div_zero": "Durch null kann man nicht teilen.",
           "calc_bad": "Das kann ich nicht ausrechnen.",
           "weather_no_place": "Ich weiß nicht, wo ich bin. Für das Wetter muss ein Ort eingestellt sein.",
           "weather_offline": "Ich komme gerade nicht an den Wetterdienst."},
    "en": {"calc_div_zero": "You can't divide by zero.",
           "calc_bad": "I can't work that out.",
           "weather_no_place": "I don't know where I am. The weather needs a location to be set.",
           "weather_offline": "I can't reach the weather service right now."},
}


def _spoken_number(text, language):
    """'-2.5' -> 'minus 2,5' (de) / 'minus 2.5' (en)."""
    text = str(text)
    sign = "minus " if text.startswith("-") else ""
    text = text.lstrip("-")
    return sign + (text.replace(".", ",") if language == "de" else text)


def _spoken_expr(expr, language):
    ops = SPOKEN_OPS[language]
    # parentheses are not read out: "(2 + 3) * 4" -> "2 plus 3 mal 4"
    return " ".join(ops[t] if t in ops else _spoken_number(t.strip("()"), language) for t in expr.split())


def _degrees(value, language):
    return "%s Grad" % _spoken_number(value, "de") if language == "de" else "%s degrees" % _spoken_number(value, "en")


def spoken(result, language):
    """The reply to say for an InfoResult, in `language` (de/en); None for any other result."""
    if not isinstance(result, InfoResult):
        return None
    language = language if language in FIXED else "en"
    key, v = result.key, result.values
    if key in FIXED[language]:
        return FIXED[language][key]
    if key == "calc":
        if language == "de":
            return "%s ist %s." % (_spoken_expr(v["expr"], "de"), _spoken_number(v["value"], "de"))
        return "%s is %s." % (_spoken_expr(v["expr"], "en"), _spoken_number(v["value"], "en"))
    if key == "time":
        if language == "de":
            return "Es ist %d Uhr%s." % (v["hour"], " %d" % v["minute"] if v["minute"] else "")
        hour = v["hour"] % 12 or 12
        return "It's %d:%02d %s" % (hour, v["minute"], "a.m." if v["hour"] < 12 else "p.m.")
    if key == "date":
        if language == "de":
            return "Heute ist %s, der %d. %s %d." % (DAYS_DE[v["weekday"]], v["day"], MONTHS_DE[v["month"] - 1],
                                                   v["year"])
        return "Today is %s, %s %d, %d." % (DAYS_EN[v["weekday"]], MONTHS_EN[v["month"] - 1], v["day"], v["year"])
    if key == "weather":
        de = language == "de"
        sky = WMO.get(v["code"], ("unknown", "unbekannt"))[1 if de else 0]
        when = {"today": ("Heute", "Today"), "tomorrow": ("Morgen", "Tomorrow")}[v["day"]][0 if de else 1]
        head = "%s%s: %s" % (when, (" in %s" % v["place"]) if v["place"] else "", sky)
        parts = [head]
        if v.get("now") is not None:
            parts.append(("gerade %s" if de else "now %s") % _degrees(v["now"], language))
        parts.append(("%s bis %s" if de else "%s to %s") % (_spoken_number(v["low"], language),
                                                            _degrees(v["high"], language)))
        if v.get("rain") is not None:
            parts.append(("Regenrisiko %d Prozent" if de else "chance of rain %d percent") % v["rain"])
        return ", ".join(parts) + "."
    return None
