import unittest
from fractions import Fraction as F
from prospect import matched, plan


class MatchedStates(unittest.TestCase):
    def test_same_audit_and_known_tie_break(self):
        # New gain cancels a replay loss. Fork wins on the first probe.
        best, actions = matched.actions([1, 0, 5, 7, 8, 6, 1, 2, 10, 9])
        self.assertEqual(best, 2)
        self.assertEqual(actions, {"observed": 0, "no_veto": 1, "rule": 2, "local": 2})
        self.assertRaises(ValueError, matched.actions, [1, 1, 5, 7, 8, 6, 1, 2, 10, 9])
        self.assertEqual(matched.actions([1, 0] + [5] * 8)[0], 0)
        self.assertEqual(matched.actions([1, 1, 5, 6, 8, 8, 5, 6, 7, 7])[0], 1)

    def test_preexisting_fork_is_in_old_denominator(self):
        row = [4, 12, 1, -66]
        self.assertEqual(matched.impact(1, row, 2), (F(1, 12), F(1, 8), F(-1, 8)))
        self.assertEqual(matched.impact(2, row, 2), (F(1, 12), 0, 0))
        self.assertEqual(matched.impact(1, [0, 0, 0, 0], 0), (0, None, 0))
        self.assertRaises(ValueError, matched.impact, 1, row, 0)

    def test_synthetic_sum_and_bad_fork_count(self):
        common = dict(commitment="test", protocol="test", model="simulated")
        rows = [[2, 2, 0, 5, 1, 1, 1, 5, 2, 1]] * 44
        panel = [[[1] * 11] * 5] * len(plan.TRAJECTORIES)
        a = dict(
            **common,
            runs=[dict(panel=panel, effects=[[9, 0, 0, -12] for _ in rows])] * 80,
        )
        b = dict(**common, runs=[dict(decisions=[rows] * len(plan.TRAJECTORIES))] * 80)
        record = matched.summarize(a, b)
        self.assertEqual(record["effects"]["observed"]["local"], 18.75)
        self.assertEqual(record["signs"]["fork_on_new"]["loss"], 3520)
        self.assertEqual(record["effects"]["rule"]["panel"], 0.0)
        a["runs"][0]["effects"][4][2] = 2
        self.assertRaises(ValueError, matched.summarize, a, b)


if __name__ == "__main__":
    unittest.main()
