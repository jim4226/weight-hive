"""Tiny synthetic fits for the shared speech correction comparison."""

from copy import deepcopy
import unittest

import numpy as np

from forwarding import refinement as refine
from scope.edits import Coordinates, Head, ridge


class RefinementTests(unittest.TestCase):
    def test_primal_and_dual_paths_match_separate_ridge(self):
        rng = np.random.default_rng(45)
        for width in (5, 21):
            x, y = rng.normal(size=(16, width)), rng.normal(size=(16, 8))
            for penalty, w in refine.ridge_path(x, y):
                np.testing.assert_allclose(w, ridge(x, y, penalty), atol=1e-11)
        with self.assertRaises(ValueError):
            list(refine.ridge_path(x, y[:-1]))

    def test_stronger_penalty_breaks_ties(self):
        self.assertEqual(refine.choose([4, 5, 6, 2, 6, 3, 0]), 4)

    def setUp(self):
        rng = np.random.default_rng(42)
        fit = (rng.normal(size=(36, 8)), rng.normal(size=(36, 52)))
        self.raw = (rng.normal(size=(14, 8)), rng.normal(size=(14, 52)))
        self.early = np.arange(36) < 20
        self.y = np.eye(4)[np.arange(36) % 4]
        self.tune = np.arange(14) % 4
        self.coords = tuple(Coordinates.fit(fit[0][:20], fit[1][:20], n) for n in (10, 52))
        self.train = refine.encode(self.coords, fit)
        self.valid = refine.encode(self.coords, self.raw)
        self.head = Head.train(self.train[0][:20], self.y[:20], 0.05)
        errors = self.y - self.head(self.train[0])
        errors[self.early] = 0
        self.write = ridge(self.train[1], errors, 0.05)

    def test_tune_replay_and_unmodified_head(self):
        saved = deepcopy(self.head)
        table, state = refine.tune(self.head, self.write, self.train, self.valid,
                                   self.y, self.early, self.tune)
        predictions, patches = refine.predictions(self.head, self.write, self.coords,
                                                 self.raw, self.valid, state, 10.0)
        self.assertEqual(set(predictions), {"initial", "write", *refine.MODELS})
        self.assertEqual(set(patches), set(refine.EDITS))
        self.assertEqual(table["correct"]["narrow_late"][refine.GRID.index(0.05)],
                         table["controls"]["write"])
        for key in refine.MODELS:
            winner = table["chosen"][key]
            self.assertEqual(winner["correct"], max(table["correct"][key]))
            self.assertEqual(winner["correct"], int((predictions[key] == self.tune).sum()))
        for p in patches.values():
            self.assertLessEqual(p["rank"], 3)
            self.assertLess(p["max_score_error"], 1e-10)
            self.assertEqual(p["norm"] / 10, p["relative_norm"])
        np.testing.assert_array_equal(saved.w, self.head.w)
        np.testing.assert_array_equal(saved.bias, self.head.bias)

    def test_changed_original_and_inconsistent_lift_fail(self):
        with self.assertRaisesRegex(ValueError, "all-write"):
            refine.tune(self.head, -self.write, self.train, self.valid,
                        self.y, self.early, self.tune)
        wrong = self.head(self.valid[0]) - self.valid[1] @ self.write
        with self.assertRaisesRegex(ValueError, "Physical patch"):
            refine.replay(self.head, self.coords[0], self.write, self.raw, wrong, 10)


if __name__ == "__main__":
    unittest.main()
