"""Unit tests for weight updates and temporal separation with no model assets."""

import unittest

import numpy as np

from rejection.play import Demo
from rejection.reserve import comparison, stats
from rejection.ridge import update as revision, train as fit_ridge
from rejection.policy import Learner, replay, ridge, tune
from rejection.study import summarize


class TestRejection(unittest.TestCase):
    def setUp(self):
        self.eye = np.eye(3)
        self.m = Learner(self.eye)
        self.x = np.array([[1.0, 0.0, 0.0], [0.8, 0.6, 0.0], [0.0, 0.0, 1.0]])

    def test_ridge_reduces_to_original_for_unit_rows(self):
        rng = np.random.default_rng(34)
        features = rng.normal(size=(93, 3))
        features /= np.linalg.norm(features, axis=1, keepdims=True)
        truth = rng.integers(0, 3, len(features))
        m, ids = replay(self.eye, features, truth)
        w, pred = revision(self.eye, features, truth, 1.0)
        np.testing.assert_array_equal(pred, ids["reject"])
        np.testing.assert_array_equal(w, m["reject"].params()[0])

    def test_ridge_keeps_scale_and_replays_only_its_errors(self):
        w = self.eye * 0.75
        y = np.array([1, 0, 2])
        fitted, ids = revision(w, self.x, y, 0.5)
        np.testing.assert_array_equal(ids, [0, 0, 2])
        np.testing.assert_array_equal(fitted[1:], w[1:])
        np.testing.assert_allclose(fitted[0], w[0] - 0.5 * self.x[0] / 17)
        states, _, _, idx = fit_ridge(w, self.x, y, self.x, y)
        self.assertEqual(idx, 0)
        np.testing.assert_array_equal(states[0], w)

    def test_demo_switch_and_undo(self):
        d = Demo(self.eye, ["a", "b", "c"])
        x = np.array([[0.710, 0.700, 0.0]])
        x /= np.linalg.norm(x)
        self.assertFalse(d.revert())
        rival, initial = d.margin(x, "a")
        self.assertEqual(rival, "b")
        self.assertGreater(initial, 0)
        self.assertEqual(d.view(x, "skip")["rejections"], 0)
        self.assertEqual(d.view(x, "no"), dict(original="a", current="a", after="b", rejections=1))
        self.assertEqual(d.view(x, "yes")["rejections"], 1)
        self.assertAlmostEqual(d.margin(x, "a")[1], initial - 1 / 17)
        self.assertTrue(d.revert())
        self.assertEqual(d.margin(x, "a")[1], initial)
        self.assertFalse(d.revert())
        self.assertEqual(d.view(x, "skip")["current"], "a")
        with self.assertRaises(ValueError):
            d.view(x, "label b")

    def test_only_rejected_choice_changes(self):
        ids = self.m.issue(self.x)
        np.testing.assert_array_equal(ids, [0, 0, 2])
        ids[:] = 1
        self.m.update(np.array([False, False, True]))
        w, z = self.m.params()
        expected = self.eye.copy()
        expected[0] -= self.x[:2].sum(0) / 18
        np.testing.assert_allclose(w, expected)
        np.testing.assert_array_equal(self.m.n, [2, 0, 0])
        np.testing.assert_array_equal(self.m.parent, self.eye)
        self.assertEqual(z, 0.0)

    def test_nearest_mistake_and_penalty(self):
        a = self.x.copy()
        self.m.issue(a)
        a[:] = 0
        self.m.update(np.array([False, False, True]))
        w, s = self.m.params("scalar")
        np.testing.assert_array_equal(w, self.eye)
        np.testing.assert_allclose(s, [-2 / 18, 0.0, 0.0])
        self.assertEqual(self.m.params("recent")[1], 0.0)
        expect = self.eye.copy()
        expect[0] -= self.x[1] * 2 / 18
        np.testing.assert_allclose(self.m.params("recent")[0], expect)
        np.testing.assert_array_equal(self.m.params("recent", 0.0)[0], self.eye)

    def test_reserve_calibration_and_paired_count(self):
        self.assertEqual(stats(dict(fixed=0, broken=0)), 1.0)
        self.assertEqual(stats(dict(fixed=3, broken=3)), 1.0)
        self.assertEqual(stats(dict(fixed=5, broken=0)), 1 / 16)
        self.assertEqual(stats(dict(fixed=1, broken=6)), 0.125)
        models = [self.eye * (i + 1) for i in range(8)]
        params, k, dev = comparison(
            self.eye, models, np.array([0, 0, 0]), self.x, np.array([0, 0, 2])
        )
        self.assertEqual(k, 0)
        np.testing.assert_array_equal(params["quarter"][0], models[5])
        np.testing.assert_array_equal(params["full"][0], models[7])
        np.testing.assert_array_equal(dev["s0"], [0, 0, 2])

    def test_replay_cannot_see_future_bits(self):
        a = np.repeat([[0.710, 0.700, 0.0]], 64, axis=0)
        a /= np.linalg.norm(a, axis=1, keepdims=True)
        truth = np.full(64, 1)
        _, ids = replay(self.eye, a, truth)
        truth[32:] = 0
        _, again = replay(self.eye, a, truth)
        for k, v in ids.items():
            np.testing.assert_array_equal(v, again[k])
            np.testing.assert_array_equal(v[:32], np.zeros(32, dtype=int))
        self.assertTrue((ids["reject"][32:] == 1).all())
        self.assertTrue((ids["confirm"] == 0).all())

    def test_update_order_and_type(self):
        with self.assertRaises(ValueError):
            self.m.update()
        self.m.issue(self.x)
        with self.assertRaises(ValueError):
            self.m.issue(self.x)
        for wrong in (np.ones(3, dtype=int), np.array([True]), None):
            with self.assertRaises(ValueError):
                self.m.update(wrong)
        self.m.update(np.ones(3, dtype=bool))
        with self.assertRaises(ValueError):
            self.m.update(np.ones(3, dtype=bool))
        with self.assertRaises(ValueError):
            self.m.issue(np.zeros_like(self.x))
        with self.assertRaises(ValueError):
            self.m.issue(np.tile(self.x, (11, 1)))

    def test_signed_and_confirm(self):
        for k, u in [("confirm", self.x[1] / 17), ("signed", (self.x[1] - self.x[0]) / 18)]:
            m = Learner(self.eye, k)
            m.issue(self.x)
            m.update(np.array([False, True, True]))
            np.testing.assert_allclose(m.params()[0][0], self.eye[0] + u)

    def test_development_tie(self):
        outputs, index = tune(self.m, self.x, np.array([0, 0, 2]))
        self.assertTrue(all(i == 0 for i in index.values()))
        self.assertEqual(len(outputs), 24)
        np.testing.assert_allclose(ridge(self.eye, np.arange(3), 3), self.eye / 2)

    def test_criterion_requires_both_gain_and_comparisons(self):
        y = np.zeros(21, dtype=int)
        a, b = y + 1, y.copy()
        t = dict(frozen=a, confirm=a, scalar=a, recent=a, reject=b)

        def go():
            return summarize({}, a, {}, t, y)["passed"]

        self.assertTrue(go())
        t["reject"][0] = 1
        self.assertFalse(go())
        t["reject"][0] = 0
        t["recent"] = y
        self.assertFalse(go())
