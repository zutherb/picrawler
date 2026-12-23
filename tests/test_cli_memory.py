import os
import tempfile
import unittest

from services.cli import memory
from services.cli.__main__ import parser

STAT = "anon 104857600\nfile 52428800\nkernel 1048576\n"
MEMINFO = "MemTotal:        8000000 kB\nMemAvailable:    6000000 kB\nCached:          1000000 kB\n" \
          "SwapTotal:       2097152 kB\nSwapFree:        2097152 kB\n"


class MemoryTest(unittest.TestCase):

    def test_parse(self):
        self.assertEqual(memory.parse_stat(STAT)["anon"], 100 * memory.MB)
        info = memory.parse_meminfo(MEMINFO)
        self.assertEqual(info["MemTotal"], 8000000 * 1024)
        system = memory.system_row(info)
        self.assertEqual((system["used"], system["swap"]), (2000000 * 1024, 0))

    def test_unit_row_and_render(self):
        row = memory.unit_row("picrawler-agent.service", {"memory.current": "167772160\n", "memory.peak": "209715200",
                                                          "memory.stat": STAT, "memory.swap.current": None})
        self.assertEqual((row["current"], row["peak"], row["anon"], row["file"], row["swap"]),
                         (160 * memory.MB, 200 * memory.MB, 100 * memory.MB, 50 * memory.MB, None))
        small = memory.unit_row("mosquitto.service", {"memory.current": "10485760", "memory.stat": ""})
        system = memory.system_row(memory.parse_meminfo(MEMINFO))
        table = memory.render([small, row], system)
        lines = table.splitlines()
        self.assertTrue(lines[1].startswith("agent "))               # biggest first
        self.assertIn("170", lines[3])                               # sum of current
        self.assertIn("1953 MB used", table)
        csv = memory.render([row], system, csv=True).splitlines()
        self.assertEqual(csv[1], "picrawler-agent.service,160.0,200.0,100.0,50.0,")

    def test_collect_walks_slices(self):
        with tempfile.TemporaryDirectory() as root:
            for rel in ("picrawler-body.service", "system-picrawler\\x2dsensor.slice/picrawler-sensor@imu.service",
                        "ssh.service"):
                d = os.path.join(root, rel)
                os.makedirs(d)
                with open(os.path.join(d, "memory.current"), "w") as f:
                    f.write("1048576\n")
            self.assertEqual(sorted(r["unit"] for r in memory.collect(root)),
                             ["picrawler-body.service", "picrawler-sensor@imu.service"])
            self.assertEqual(len(memory.collect(root, everything=True)), 3)

    def test_parser(self):
        args = parser().parse_args(["memory", "--csv"])
        self.assertEqual((args.command, args.csv, args.all), ("memory", True, False))


if __name__ == "__main__":
    unittest.main()
