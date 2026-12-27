"""No redundant inferences for policies that select the same physical patch."""

import unittest

import numpy as np

from forwarding.live import needed


class LivePlan(unittest.TestCase):
    def test_schedule(self):
        bank = np.arange(18, dtype=float).reshape(3, 3, 2)
        regions = np.array([0, 1, 0, 2, 1, 2])
        options = {
            "local": np.array([2, 2, 0]),
            "one": np.array([1, 0, 0]),
            "none": np.zeros(3, int),
        }
        schedule, assignment = needed(bank, regions, options)
        self.assertEqual(len(schedule), 3)
        self.assertEqual(assignment["one"][2], assignment["local"][0])
        self.assertEqual(assignment["none"][1], assignment["local"][2])
        self.assertEqual(sorted([int(idx.sum()) for _, idx in schedule.values()]), [2, 6, 6])
        for tag, route in options.items():
            for row, g in enumerate(regions):
                delta, mask = schedule[assignment[tag][g]]
                self.assertTrue(mask[row])
                expected = bank[route == 1].sum(0)
                if route[g] == 2:
                    expected += bank[g]
                np.testing.assert_array_equal(delta, expected)
