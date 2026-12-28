"""Independent accounting checks for hidden judgments. Everything here is synthetic."""

from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from prospect import analysis as an, grade, plan


class Scoring(unittest.TestCase):
    def test_missing_commitment_stops_before_scoring(self):
        with TemporaryDirectory() as p:
            here = Path(p)
            for f, g in (("a", "b"), ("b", "a")):
                (here / f).write_text("{}")
                with self.assertRaises(FileNotFoundError):
                    grade.answers(here / f, here / g)
                (here / f).unlink()

    def test_footprint(self):
        # Only key 7 has frozen itself at t=2. A new write can still affect
        # the other three earlier tasks, even when rejected at arrival.
        p = len(plan.TRAJECTORIES)
        tr = np.zeros((p, 44, 10), np.uint8)
        tr[plan.TRAJECTORIES.index("checked"), 2, 1] = 2
        alts = np.zeros((44, 2, 55, 48), np.uint8)
        alts[4, 0, 0, :6] = 1
        alts[4, 0, 2, :8] = 1
        alts[4, 1, 4, :3] = 1
        alts[4, 1, 46, :13] = 1
        a = dict(alternatives=alts, decisions=tr)
        key = np.zeros((55, 48), np.uint8)
        rows = grade.shadow_outcomes(a, key, list(range(44, 55)), list(range(44)))
        self.assertEqual(rows[4], [-3, 6, 3, -13])

    def test_averaging_and_pairing(self):
        n = len(plan.STATIC)
        seed = [[24] * 55 for _ in range(n)]
        counts = dict(
            controls=dict(correct=[seed, seed], both=[[12] * 55] * n, letter_b=[[5] * 55] * 2),
            runs=[],
        )
        # In the final panel each task succeeds on one extra row only in one orientation.
        for f, s, j, panel, seq in an.ORDERED:
            last = ([[24] * 11] * 4) + [[24 + j] * 11]
            old = [[24] * 44] * 4 + [[12] * 44]
            counts["runs"].append(
                dict(panel=[last] * len(an.PANEL), old=[old] * len(plan.TRAJECTORIES))
            )
        fresh, ret, end, stats = an.collect_scores(counts)
        self.assertEqual(end["base"], [50.0] * 55)
        self.assertAlmostEqual(stats["new"]["checked"][4] - 50.0, 100 / 96)
        self.assertEqual(stats["order_pairs"]["model"]["both_wrong"], 25.0)
        self.assertEqual(fresh["checked"][4], [100 * 49 / 96] * 55)
        corrupted = deepcopy(counts)
        corrupted["runs"][0]["panel"][0][0][0] = 10
        with self.assertRaises(ValueError):
            an.collect_scores(corrupted)

    def test_arm_safety(self):
        good = [1, 0, 5, 11, 12, 13, 4, 10, 13, 12]
        an.test_moves("checked", good, 1, 1, 3)
        with self.assertRaises(ValueError):
            an.test_moves("checked", [1, 1] + good[2:], 1, 1, 3)
        an.test_moves("share", [1, 1] + good[2:], 1, 1, 3)
        an.test_moves("fork_checked", [2, 2] + good[2:], 1, 1, 3)
        with self.assertRaises(ValueError):
            an.test_moves("model", [1, 0] + good[2:], 1, 1, 3)
        with self.assertRaises(ValueError):
            an.align(25, 25, 26, 48)

    def test_constant(self):
        c = an.contrast([1.5] * 55, [2.5] * 55)
        self.assertEqual(c["interval"], [-1.0, -1.0])
        self.assertEqual(c["worse"], 55)
