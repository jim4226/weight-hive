"""Synthetic tests of the exploratory save-on-veto comparison."""

import unittest
import numpy as np

from prospect.edit import Views
from replaycheck import branching as b, design as d, play


class FavorShare:
    @staticmethod
    def choose(parent, counts):
        return d.SHARE


class TestFallback(unittest.TestCase):
    def test_veto_scope(self):
        for save in (False, True):
            for old in (-2, 0, 3):
                self.assertEqual(b.rule(d.KEEP, 1, old, save), d.KEEP)
                self.assertEqual(b.rule(d.FORK, 1, old, save), d.FORK)
                for v in (0, 1, 2):
                    self.assertEqual(b.rule(v, 0, old, save), d.KEEP)
                expected = d.SHARE if old >= 0 else (d.FORK if save else d.KEEP)
                self.assertEqual(b.rule(d.SHARE, 1, old, save), expected)

    def test_synthetic_replay(self):
        spec = next(d.runs())
        f, s, j, _, order = spec
        x = {k: Views(np.ones((2, 48, 1)), np.zeros((2, 48))) for k in order}
        y = {k: np.full(48, (1-i % 2), dtype=np.uint8) for i, k in enumerate(order)}
        voter = FavorShare()
        base = play.run("original", f, s, order, j, x, y, voter, 8., (1, 2))
        for a in b.ARMS:
            hist = b.history(a, spec, x, y, voter, 8.)
            self.assertEqual(hist[0].row[1], d.SHARE)
            self.assertEqual(hist[1].row[-2:], [16, 0])
            self.assertEqual(hist[1].row[1], d.FORK if a.endswith("save") else d.KEEP)
            np.testing.assert_array_equal(hist[2].before, hist[0].candidate)
            if a == "sample_keep":
                self.assertEqual([i.row[:10] for i in hist], [i.row[:10] for i in base])
        with self.assertRaises(ValueError):
            b.history(b.ARMS[1], spec, {}, y, voter, 8.)

    def test_full_pool_omits_protected(self):
        view = Views(np.ones((2, 48, 1)), np.zeros((2, 48)))
        opts = {i: view for i in (0, 1)}
        y = {i: np.full(48, i) for i in opts}
        for j, expected in ((0, [16, 0]), (1, [0, 16])):
            r = b.full_counts(opts, y, [0, 1], {1}, j, np.asarray([-1]), np.asarray([1]))
            self.assertEqual(r, expected)


if __name__ == "__main__":
    unittest.main()
