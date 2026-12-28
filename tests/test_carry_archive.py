"""Negative checks of call budgets and direct and controller archives."""

from copy import deepcopy
import json
import unittest

from tools import audit_carry as audit


class CarryArchiveTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.groups = json.loads((audit.PATH / "summary.json").read_bytes())["groups"]
        cls.previous = json.loads((audit.previous.PATH / "summary.json").read_bytes())["groups"]
        cls.methods = audit.protocol()["METHODS"]

    def test_wrong_key_arm_cannot_spend_an_extra_first_call(self):
        source = self.groups["additional"]["quarter"][0]
        ref = self.previous["additional"]["quarter"][0]
        audit.group(source, self.methods, ref)
        r = deepcopy(source)
        r["carry"][1][2] += 1
        with self.assertRaises(ValueError):
            audit.group(r, self.methods, ref)

    def test_historical_policy_is_fixed(self):
        r = deepcopy(self.groups["original"]["every"][0])
        r["live"][0][1] -= 1
        with self.assertRaises(ValueError):
            audit.group(r, self.methods, self.previous["original"]["every"][0])

    def test_missing_live_request_in_known_key_run(self):
        r = deepcopy(self.groups["bank"][0])
        r["live"][2] -= 1
        with self.assertRaises(ValueError):
            audit.group(r, self.methods)

    def test_direct_disagreement_at_least_net_change(self):
        r = deepcopy(self.groups["readers"][0])
        r["carry"][1] = 0
        r["carry"][0] = r["live"][0] - 1
        with self.assertRaises(ValueError):
            audit.group(r, self.methods)

    def test_call_budget_and_no_call_reference(self):
        for method, count in (("retry", 5), ("prior", 1), ("live", 0), ("carry", 2)):
            with self.assertRaises(ValueError):
                audit.budget(32, 1, method, count)
