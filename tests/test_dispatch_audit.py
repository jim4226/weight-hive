"""Exercise runtime accounting even with assertions disabled or tools unavailable."""

import unittest
import json
from tools import audit_dispatch as a


class DispatchArchive(unittest.TestCase):
    def setUp(self):
        self.data = json.loads((a.ROOT / "results/dispatch/summary.json").read_bytes())
        self.orig = json.loads((a.ROOT / "results/carry/summary.json").read_bytes())

    def test_counts(self):
        a.validate(self.data, self.orig)
        self.data["results"]["bank"]["methods"]["gate"]["calls"] += 1
        with self.assertRaises(ValueError):
            a.validate(self.data, self.orig)

    def test_timing_types(self):
        self.data["results"]["readers"]["elapsed_ns"][1][2] = True
        with self.assertRaises(ValueError):
            a.validate(self.data, self.orig)

    def test_paired_median(self):
        r = dict(
            n=8,
            methods={"gate": {"calls": 4}},
            elapsed_ns=[[100, 0, 104], [180, 0, 101], [120, 0, 128]],
        )
        s = a.stats(r, "gate")
        self.assertEqual(s["extra_ns"], 1)
        self.assertEqual(s["ns"], 13)
        self.assertEqual(s["wins"], 1)
