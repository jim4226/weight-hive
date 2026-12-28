"""Negative cases for the standard-library record verifier."""

from copy import deepcopy
import math
import unittest

from tools import audit_pulse as audit


def row():
    first = [100.0, 101.0, 102.0]
    loss = 100.0 + math.log(3) - math.log(1 + math.exp(-1) + math.exp(-2))
    m = {k: [400.0, 600, 0, 0] for k in audit.METHODS}
    m["mix"][0] = 4 * loss
    m["write"][0] = 404.0
    m["call"][0] = 408.0
    return dict(
        metrics=m,
        route=[[i] * 3 for i in range(4)],
        actions=[[288, 0, 0] for _ in range(4)],
        losses=[first.copy() for _ in range(4)],
        posterior=[[96.0] * 3 for _ in range(4)],
    )


class Audit(unittest.TestCase):
    def test_recover_joint_probability(self):
        r = row()
        self.assertLess(audit.check(r), 1e-9)
        # Keep the three column totals identical while changing their joint evidence.
        r["losses"][0][1] -= 1
        r["losses"][1][1] += 1
        with self.assertRaisesRegex(ValueError, "probability mismatch"):
            audit.check(r)

    def test_reject_malformed_episodes(self):
        for key, value in (
            ("route", [0, 0, 4]),
            ("actions", [0, 288, 0]),
            ("actions", [288, 1, 0]),
            ("posterior", [0, 200, 88]),
            ("posterior", [100, 100, 99]),
            ("losses", [100, 100, float("nan")]),
        ):
            r = row()
            r[key][0] = value
            with self.subTest(key=key), self.assertRaises(ValueError):
                audit.check(r)
        for counts in (
            [400, 1000, 399, 0],
            [400, 600, 600, 600],
            [401, 600, 0, 0],
            [400, True, 0, 0],
        ):
            r = row()
            r["metrics"]["base"] = counts
            with self.assertRaises(ValueError):
                audit.check(r)

    def test_intervention_check_does_not_hide_mismatch(self):
        raw = [
            [t, b, k, 0.0, 0.0, True] for t in (0, 143, 287) for b in (False, True) for k in (1, 2)
        ]
        changed = deepcopy(raw)
        changed[7][-1] = False
        self.assertFalse(audit.physical(changed)[7][-1])
        raw[0][0] = True
        with self.assertRaises(ValueError):
            audit.physical(raw)
