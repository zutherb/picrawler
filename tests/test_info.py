import datetime
import unittest

from services.agent import info
from services.agent.functiongemma import INFO_DECLARATIONS, confirmation, prefix
from services.agent.info import InfoResult, Weather, calculate, current_time, spoken

FORECAST = {"current": {"temperature_2m": 4.6, "weather_code": 61},
            "daily": {"weather_code": [61, 3], "temperature_2m_max": [7.8, 5.2], "temperature_2m_min": [1.9, -2.4],
                      "precipitation_probability_max": [70, 10]}}


class CalculateTest(unittest.TestCase):

    def test_arithmetic(self):
        self.assertEqual(calculate("17 * 3"), "17 * 3 = 51")
        self.assertEqual(calculate("(2 + 3) * 4"), "(2 + 3) * 4 = 20")
        self.assertEqual(calculate("10 / 4").values["value"], "2.5")
        self.assertEqual(calculate("1 / 3").values["value"], "0.3333")
        self.assertEqual(calculate("2 ^ 10").values["value"], "1024")
        self.assertEqual(calculate("7 × 6").values["value"], "42")
        self.assertEqual(calculate("-4 + 1").values["value"], "-3")
        self.assertEqual(calculate("2,5 * 2").values["value"], "5")

    def test_refuses_anything_else(self):
        for bad in ("__import__('os')", "2 ** 999999", "9 ^ 13", "abs(-1)", "a + 1", "", "1e308 * 1e308"):
            self.assertIn(calculate(bad).key, ("calc_bad",), bad)
        self.assertEqual(calculate("5 / 0").key, "calc_div_zero")

    def test_spoken(self):
        self.assertEqual(spoken(calculate("17 * 3"), "de"), "17 mal 3 ist 51.")
        self.assertEqual(spoken(calculate("10 / 4"), "de"), "10 geteilt durch 4 ist 2,5.")
        self.assertEqual(spoken(calculate("2 - 5"), "en"), "2 minus 5 is minus 3.")
        self.assertEqual(spoken(calculate("5 / 0"), "de"), "Durch null kann man nicht teilen.")
        self.assertIsNone(spoken("Walked 2 steps forward.", "de"))


class TimeTest(unittest.TestCase):
    NOW = datetime.datetime(2026, 12, 12, 14, 5)

    def test_time_and_date(self):
        self.assertEqual(current_time("time", self.NOW), "It is 14:05.")
        self.assertEqual(spoken(current_time("time", self.NOW), "de"), "Es ist 14 Uhr 5.")
        self.assertEqual(spoken(current_time("time", self.NOW.replace(minute=0)), "de"), "Es ist 14 Uhr.")
        self.assertEqual(spoken(current_time("time", self.NOW), "en"), "It's 2:05 p.m.")
        self.assertEqual(spoken(current_time("date", self.NOW), "de"), "Heute ist Samstag, der 12. Dezember 2026.")
        self.assertEqual(spoken(current_time("date", self.NOW), "en"), "Today is Saturday, December 12, 2026.")


class WeatherTest(unittest.TestCase):

    def test_today_tomorrow_and_cache(self):
        calls = []
        t = [0.0]

        def fetch(url):
            calls.append(url)
            return FORECAST

        w = Weather(52.52, 13.405, "Berlin", fetch=fetch, mono=lambda: t[0])
        today = w("today")
        self.assertEqual(spoken(today, "de"),
                         "Heute in Berlin: leichter Regen, gerade 5 Grad, 2 bis 8 Grad, Regenrisiko 70 Prozent.")
        self.assertEqual(spoken(w("tomorrow"), "en"),
                         "Tomorrow in Berlin: overcast, minus 2 to 5 degrees, chance of rain 10 percent.")
        self.assertEqual(len(calls), 1)
        self.assertIn("latitude=52.5200", calls[0])
        t[0] = info.WEATHER_CACHE_S + 1
        w("today")
        self.assertEqual(len(calls), 2)

    def test_no_place_and_offline(self):
        self.assertEqual(Weather()("today").key, "weather_no_place")

        def down(url):
            raise OSError("network unreachable")

        result = Weather(1, 2, fetch=down)("today")
        self.assertEqual((result.key, spoken(result, "de")),
                         ("weather_offline", "Ich komme gerade nicht an den Wetterdienst."))
        self.assertEqual(Weather(1, 2, fetch=lambda url: {"daily": {}})("today").key, "weather_offline")


class WeatherFromIpTest(unittest.TestCase):

    def test_location_from_ip_once(self):
        urls = []

        def fetch(url):
            urls.append(url)
            return {"city": "Hamburg", "loc": "53.5511,9.9937"} if url == info.GEOIP_URL else FORECAST

        w = Weather(auto=True, fetch=fetch, mono=lambda: 0.0)
        self.assertEqual(spoken(w("today"), "de")[:18], "Heute in Hamburg: ")
        w("tomorrow")
        self.assertEqual(urls.count(info.GEOIP_URL), 1)
        self.assertIn("latitude=53.5511", urls[1])

    def test_other_service_format_and_configured_name(self):
        w = Weather(auto=True, place="Zuhause", mono=lambda: 0.0,
                    fetch=lambda url: {"latitude": 48.1, "longitude": 11.6, "city": "München"}
                    if url == info.GEOIP_URL else FORECAST)
        self.assertEqual(w("today").values["place"], "Zuhause")

    def test_lookup_failure_retries_later(self):
        t, urls = [0.0], []

        def fetch(url):
            urls.append(url)
            if url == info.GEOIP_URL and len(urls) == 1:
                raise OSError("offline")
            return {"loc": "1,2"} if url == info.GEOIP_URL else FORECAST

        w = Weather(auto=True, fetch=fetch, mono=lambda: t[0])
        self.assertEqual(w("today").key, "weather_offline")
        self.assertEqual(w("today").key, "weather_offline")     # no new lookup yet
        self.assertEqual(len(urls), 1)
        t[0] = info.GEOIP_RETRY_S + 1
        self.assertEqual(w("today").key, "weather")
        self.assertEqual(Weather(auto=True, mono=lambda: 0.0,
                                 fetch=lambda url: {"loc": "999,0"})("today").key, "weather_offline")


class FunctionGemmaInfoTest(unittest.TestCase):

    def test_declarations_only_with_info(self):
        self.assertNotIn("calculate", prefix())
        self.assertIn("declaration:calculate{", prefix(info=True))
        self.assertEqual([d[0] for d in INFO_DECLARATIONS], ["calculate", "current_time", "weather"])

    def test_fixed_reply_from_the_result(self):
        result = calculate("6 * 7")
        self.assertIsInstance(result, InfoResult)
        self.assertEqual(confirmation([("calculate", {"expression": "6 * 7"})], [result], "de"), "6 mal 7 ist 42.")
        self.assertIsNone(confirmation([("calculate", {})], ["plain text"], "de"))
