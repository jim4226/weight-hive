"""Guard tests for training-free specialist routing and a one-layer equivalence."""

import unittest

import numpy as np

from forwarding.budget import ask_at, calibrate, comparison, fold, selective, shuffle_within
from scope.edits import Head
from scope.gate import ask_tools


class Watch:
    def __init__(self):
        self.seen = []
        self.w = np.eye(2)

    def __call__(self, x):
        self.seen.extend(x[:, 0].tolist())
        return x


class RoutingTest(unittest.TestCase):
    def test_label_free(self):
        choice = calibrate([1, 5, 12, 2], [1, 2, 10, 20], [1, 12, 10, 20])
        self.assertEqual(choice, {"threshold": 5.0, "changes": 1, "rows": 4, "calls": 3})
        self.assertEqual(
            ask_at([5, 5.01, 1, 0], choice["threshold"]).tolist(), [True, False, True, True]
        )

    def test_no_reversals(self):
        decision = calibrate([0, 1], [1, 1], [1, 1])
        self.assertIsNone(decision["threshold"])
        self.assertFalse(ask_at([0, 2], None).any())

    def test_nonfinite(self):
        for x in (np.inf, -1, np.nan):
            with self.assertRaises(ValueError):
                calibrate([x], [1], [0])
            with self.assertRaises(ValueError):
                ask_at([1], x)

    def test_skipped_rows_cannot_reach_tools(self):
        tools = [Watch(), Watch()]
        s = np.array([[0, 1], [2, 1], [10, 2], [1, 3]], float)
        y, use = selective(s, np.arange(8).reshape(4, 2), np.array([1, 0, 1, 0]), tools, 0.25, 1)
        self.assertEqual(tools[0].seen, [2])
        self.assertEqual(tools[1].seen, [0])
        np.testing.assert_array_equal(y[~use], s[~use])

    def test_skip_is_not_guaranteed(self):
        s = np.array([[2.0, 1.0]])
        x = np.array([[0.0, 50.0]])
        triggered, _ = selective(s, x, np.array([0]), [Watch()], 0.25, 1.0)
        skipped, _ = selective(s, x, np.array([0]), [Watch()], 0.25, 0.5)
        self.assertNotEqual(triggered.argmax(), skipped.argmax())

    def test_folding_all_logits(self):
        rng = np.random.default_rng(910)
        x = rng.normal(size=(20, 5))
        group = np.arange(20) % 3
        shared, *tools = [Head(rng.normal(size=(5, 4)), rng.normal(size=4)) for _ in range(4)]
        all_rows = np.ones(len(group), dtype=bool)
        for w in (0, 0.25, 1):
            compiled = fold(shared, tools, w)
            full = shared(x) * (1 - w) + ask_tools(tools, x, group, all_rows) * w
            np.testing.assert_allclose(ask_tools(compiled, x, group, all_rows), full, atol=1e-12)

    def test_matched_call_counts(self):
        group = np.arange(301) % 5
        use = (np.arange(301) % 7) < 3
        perm = shuffle_within(use, group, 111)
        self.assertTrue((perm != use).any())
        np.testing.assert_array_equal(np.bincount(group[perm]), np.bincount(group[use]))

    def test_interval_unit(self):
        y = np.array([1, 2, 2, 3, 1, 0])
        group = np.array([0, 0, 1, 1, 2, 2])
        pred = {"one": y, "two": np.array([0, 0, 1, 1, 0, 1]), "three": y.copy()}
        out = comparison(pred, y, group, [("one", "two"), ("one", "three")], draws=40)
        self.assertEqual(out["one_minus_two"]["fixed"], 6)
        self.assertEqual(out["one_minus_two"]["low"], 1.0)
        self.assertEqual(out["one_minus_three"]["disagree"], 0)
        with self.assertRaises(ValueError):
            comparison(pred, y, np.array([0, 0, 1, 2, 2, 2]), [("two", "one")], draws=40)
