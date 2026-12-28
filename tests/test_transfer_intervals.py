"""Sustained transfer and reconstruction of panel changes."""

import unittest

from replaycheck.trajectory import summarize, trajectory


class TestTrajectory(unittest.TestCase):
    def test_strict_improvement_and_mapping_pairs(self):
        first = [0, 1, 2, 3]
        paths = [first, first, [1, 1, 2, 3], first, [2, 1, 2, 2], [2, 3, 4, 1]]
        values = summarize(paths)
        self.assertEqual(values["improved"], 4)
        self.assertEqual(values["improved_every_interval"], 3)
        self.assertEqual(values["unchanged"], 1)
        self.assertEqual(values["declined"], 1)
        self.assertEqual(values["improved_in_both"], 2)
        self.assertEqual(values["improved_every_interval_in_both"], 1)
        with self.assertRaises(ValueError):
            summarize(paths[:-1])

    def test_parent_updates_and_tamper(self):
        rows = [[0, s] for s in (0, 1, 2) * 10]
        counts = dict(
            panel=[[v, 1, 2, 0, 0, 0, 0] for v in (0, 3, 7, 10)],
            tasks=[[0, 0, 0, 1] for _ in rows],
        )
        self.assertEqual(trajectory(rows, counts), [3, 6, 10, 13])
        counts["panel"][1][0] += 1
        with self.assertRaisesRegex(ValueError, "shared edits"):
            trajectory(rows, counts)


if __name__ == "__main__":
    unittest.main()
