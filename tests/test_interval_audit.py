"""Consistency checks for aggregate-only interval reports."""

import json
import unittest
from tools import audit_interval as a


class Audit(unittest.TestCase):
    def setUp(self):
        self.doc = json.loads((a.ROOT / "results/interval/summary.json").read_bytes())
        self.old = json.loads((a.ROOT / "results/reader/speed.json").read_bytes())

    def test_report(self):
        a.validate(self.doc, self.old)
        r = self.doc["results"]["original"]
        self.assertEqual(a.report(r, "tight")["extra"], 0)
        self.assertEqual(a.report(r, "top3")["extra"], 6558)

    def test_cannot_beat_floor(self):
        r = self.doc["results"]["refit"]
        r["calls"]["tight"] = r["changed"] - 1
        with self.assertRaises(ValueError):
            a.validate(self.doc, self.old)

    def test_partial_checks_are_counted(self):
        self.doc["results"]["additional"]["partial_pairs"]["tight"] = 0
        with self.assertRaises(ValueError):
            a.validate(self.doc, self.old)

    def test_changed_result(self):
        self.doc["results"]["additional"]["disagreements"] = 1
        with self.assertRaises(ValueError):
            a.validate(self.doc, self.old)

    def test_impossible_time(self):
        self.doc["results"]["original"]["elapsed_ns"][0][1] = 0
        with self.assertRaises(ValueError):
            a.validate(self.doc, self.old)
