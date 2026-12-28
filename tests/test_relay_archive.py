"""Negative tests for the specialist transfer report."""

from copy import deepcopy
import json
import unittest
from tools import audit_relay as audit


class RecordTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.src = json.loads((audit.PATH / "summary.json").read_bytes())
        cls.row = cls.src["groups"]["additional"]["every"][0]
        cls.config = audit.protocol()

    def test_actual_calls_per_session_are_checked_in_both_arms(self):
        for policy, arm in (("once", 0), ("simple", 1), ("drop", 0), ("repeat", 1)):
            r = deepcopy(self.row)
            r[policy][arm][2] -= 1
            with self.assertRaises(ValueError):
                audit.check_row(r, self.config["METHODS"])

    def test_more_calls_than_budget(self):
        r = deepcopy(self.row)
        r["four"][1][2] = 4 * 66 * r["sessions"] + 1
        with self.assertRaises(ValueError):
            audit.check_row(r, self.config["METHODS"])

    def test_local_model_cannot_depend_on_the_assignment(self):
        r = deepcopy(self.row)
        r["local"][0][1] -= 1
        with self.assertRaises(ValueError):
            audit.check_row(r, self.config["METHODS"])

    def test_corrupted_prior_counts(self):
        prev = json.loads((audit.earlier.PATH / "summary.json").read_bytes())
        base = prev["groups"]["every"][0]
        audit.reference(self.row, base, "every", "additional")
        base["guard_dense"][0][1] -= 1
        with self.assertRaises(ValueError):
            audit.reference(self.row, base, "every", "additional")

    def test_denominators_anchored_by_correct_and_incorrect_keys(self):
        mix = self.config["combine"]
        row = self.row
        for s in ("once", "four", "live"):
            x, y = row[s]
            self.assertEqual(mix(row, s, 1), x)
            self.assertEqual(mix(row, s, 0), [v / 66 for v in y])
            half = mix(row, s, 0.5)
            self.assertAlmostEqual(half[1], (66 * x[1] + y[1]) / 132)
