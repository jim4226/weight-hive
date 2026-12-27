from fractions import Fraction
import json
from pathlib import Path
import subprocess
import sys
import unittest

from decide import Counts, compare, unit


class DryRun(unittest.TestCase):
    def setUp(self):
        self.a = Counts(50, 6, 1)
        self.b = Counts(200, 10, 20)

    def test_relevance_coverage_and_wrong_routing(self):
        pick, rates, calls = compare(self.a, self.b)
        self.assertEqual(pick, "call")
        self.assertEqual(calls, Fraction(3, 8))
        self.assertEqual(rates["write"], Fraction(1, 40))
        self.assertEqual(rates["call"], Fraction(3, 80))
        self.assertEqual(compare(self.a, self.b, coverage=0)[0], "write")
        self.assertEqual(compare(self.a, self.b, false_calls=1)[0], "write")
        self.assertEqual(compare(self.a, self.b, share=0.1, cost=0.2)[0], "leave")

    def test_exact_tie_order_and_transfer(self):
        self.assertEqual(compare(self.a, self.b, share=1, coverage=1)[0], "call")
        self.assertEqual(compare(self.b, self.a, share=0.1)[0], "write")
        self.assertEqual(compare(self.b, self.b, share=0)[0], "leave")
        self.assertEqual(compare(self.a, self.a, share=0.5)[0], "write")
        self.assertEqual(compare(self.a, self.b, share=Fraction(2, 3), coverage=0.75)[0], "call")

    def test_units_and_counts(self):
        self.assertEqual(unit("0.25"), Fraction(1, 4))
        self.assertEqual(unit(".25"), Fraction(1, 4))
        self.assertEqual(unit("1e-1"), Fraction(1, 10))
        for bad in ("75%", -1, 2, float("nan"), "1/0", "1e900000", None):
            with self.assertRaises(ValueError):
                unit(bad)
        for bad in [(0, 0, 0), (False, 0, 0), (20, 4, 17), (5, 3, -1), (1, 1, 0.0)]:
            with self.assertRaises(ValueError):
                Counts(*bad)

    def test_runs_offline_without_dependencies_and_fails_closed(self):
        root = Path(__file__).resolve().parents[1]
        cmd = [
            sys.executable,
            "-I",
            "-S",
            "-O",
            str(root / "decide.py"),
            "--json",
            "--match-counts",
            "50",
            "6",
            "1",
            "--other-counts",
            "200",
            "10",
            "20",
        ]
        result = subprocess.run(cmd, capture_output=True, check=True)
        record = json.loads(result.stdout)
        self.assertEqual(record["selected"], "call")
        self.assertNotIn("replay_pp", record)
        for args in [["--check"], ["--study", "readers"], ["--share", "52"], ["--cost", "1/0"]]:
            bad = subprocess.run(cmd + args, capture_output=True)
            self.assertEqual(bad.returncode, 2)
            self.assertNotIn(b"Traceback", bad.stderr)
