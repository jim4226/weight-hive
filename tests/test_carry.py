"""Test the side information, cold-start and accounting boundaries of the carry experiment."""

import unittest

import numpy as np

from carry import model, bench, data
from carry.runtime import Memory
from handoff.examples import Examples
from handoff.policy import softmax
from relay.study import score_group


class FitTests(unittest.TestCase):
    def test_excluded_advice_cannot_affect_its_own_prior(self):
        rng = np.random.default_rng(31)
        z = rng.normal(size=(48, 3))
        owner = np.arange(48) % 4
        a = z + rng.normal(size=z.shape)
        b = a.copy()
        b[owner == 2] += np.array([10, 50, -50])
        x = model.cross_fit(z, a, owner, 4)
        y = model.cross_fit(z, b, owner, 4)
        np.testing.assert_array_equal(x[2].weights, y[2].weights)
        np.testing.assert_array_equal(x[2].bias, y[2].bias)
        self.assertEqual(x[2].rho, y[2].rho)
        self.assertEqual(x[2].width, y[2].width)
        self.assertFalse(np.allclose(x[0].weights, y[0].weights))

    def test_retention_matches_explicit_ordered_pairs(self):
        rng = np.random.default_rng(11)
        owner = np.arange(40) % 4
        residual = rng.normal(size=(4, 4))[owner] + rng.normal(size=(40, 4))
        p = [
            (i, j)
            for i, k in enumerate(owner)
            for j, key in enumerate(owner)
            if k == key and i != j
        ]
        ratio = sum(residual[i] @ residual[j] for i, j in p) / sum(
            residual[i] @ residual[i] for i, j in p
        )
        self.assertGreater(ratio, 0)
        self.assertAlmostEqual(model.retention(residual, owner), np.clip(ratio, 0, 1))

    def test_constant_and_canceling_residuals(self):
        self.assertEqual(model.retention(np.array([[3.0, -3.0], [3.0, -3.0]]), [1, 1]), 1)
        self.assertEqual(model.retention(np.array([[3.0, -3.0], [-3.0, 3.0]]), [1, 1]), 0)
        self.assertEqual(model.retention(np.zeros((4, 3)), [1, 1, 2, 2]), 0)
        np.testing.assert_allclose(
            model.reuse_fraction(np.array([0.0, 0.5, 0.5, 1.0]), np.array([1, 1, 3, 0])),
            [0, 0.5, 0.75, 0],
        )

    def test_bounds_for_bounded_errors(self):
        rng = np.random.default_rng(4)
        q = rng.normal(size=(300, 5))
        part = rng.uniform(0.05, 1, 300)
        other = (1 - part[:, None]) * softmax(rng.normal(size=q.shape))
        correction = rng.normal(size=q.shape) * 0.25
        before = other + part[:, None] * softmax(q)
        after = other + part[:, None] * softmax(q + correction)
        can_flip = model.close_race(other, part, softmax(q), np.ptp(correction, axis=1))
        flipped = before.argmax(1) != after.argmax(1)
        self.assertTrue(flipped.any())
        self.assertFalse((flipped & ~can_flip).any())
        self.assertTrue((~can_flip).any())

    def test_centered_scores_and_gauge(self):
        rng = np.random.default_rng(2)
        a, b = rng.normal(size=(2, 40, 4))
        k = np.arange(40) % 5
        x = model.fit(a, b, k)
        y = model.fit(a + 4, b - 3, k)
        np.testing.assert_allclose(x.predict(a), y.predict(a + 2), atol=1e-10)

    def test_validation_errors(self):
        with self.assertRaises(ValueError):
            model.fit(np.ones((3, 2)), np.zeros((3, 4)), [0, 1, 2])
        with self.assertRaises(ValueError):
            model.cross_fit(np.ones((3, 2)), np.ones((3, 2)), np.array([0, 1, 1]), 3)


class PathTests(unittest.TestCase):
    def test_sparse_replay_matches_earlier_study(self):
        rng = np.random.default_rng(171)
        d = Examples(
            rng.normal(size=(7, 5)),
            np.array([0, 0, 0, 0, 1, 1, 2]),
            np.arange(7) % 5,
            rng.normal(size=(3, 5)),
            rng.normal(size=(3, 5, 5)),
        )
        table = data.readers(d)
        order = np.array([[0, 1, 2, 3], [4, 5, -1, -1], [6, -1, -1, -1]])
        maps = model.cross_fit(d.common, table.advice(np.arange(7), d.readers), d.readers, 3)
        for rate in [1, 4, 0]:
            rule = np.eye(5) * 0.8
            a = score_group(order, d, rule, rate)
            b = bench.group(order, table, bench.stack(maps), rule, rate)
            for name in ("once", "live"):
                np.testing.assert_allclose(a[name], b[name], atol=1e-12)
            self.assertEqual(b["carry"][0][2], 3)
            self.assertEqual(b["prior"][0][2], 0)

    def test_labels_do_not_reach_native_forecasts(self):
        rng = np.random.default_rng(97)
        k = np.arange(240) % 3
        z = rng.normal(size=(240, 4))
        y = rng.integers(0, 4, 240)
        profiles = rng.normal(size=(3, 4))
        table = data.Scores(z, k, y, 3, lambda ids, who: z[ids] + profiles[who])
        maps = model.cross_fit(z, z + profiles[k], k, 3)
        before = bench.direct(table, maps)
        table.y = (y + 1) % 4
        after = bench.direct(table, maps)
        for a, b in zip(before, after):
            self.assertEqual(a["prior"][2], 0)
            self.assertEqual(a["live"][2], a["n"])
            self.assertEqual(a["once"][2], a["sessions"])
            for m in Memory.METHODS:
                self.assertEqual(a[m][1:], b[m][1:])

    def test_actual_calls_obey_cap(self):
        agent = Memory(1, 2, "retry")
        for turn in range(14):
            _, idx = agent.score(
                np.array([0]),
                np.zeros((1, 2)),
                np.zeros((1, 2)),
                np.zeros(1),
                np.full(1, 10.0),
                lambda r: np.zeros((len(r), 2)),
            )
            self.assertEqual(len(idx), int(turn < 4))
        self.assertEqual(agent.count[0], 4)

    def test_residual_only_adjusts_the_next_request(self):
        agent = Memory(1, 2, "carry")
        kwargs = dict(
            rows=np.array([0]), z=np.zeros((1, 2)), rho=np.array([0.25]), width=np.array([0.0])
        )
        first, _ = agent.score(
            **kwargs, common=np.array([[0.1, -0.1]]), fetch=lambda r: np.array([[1.1, -1.1]])
        )
        second, _ = agent.score(**kwargs, common=np.array([[-0.2, 0.2]]), fetch=self.fail)
        np.testing.assert_allclose(first, [[1.1, -1.1]])
        np.testing.assert_allclose(second, [[0.05, -0.05]])

    def test_bad_scores_do_not_enter_memory(self):
        a = Memory(1, 3, "carry")
        with self.assertRaises(ValueError):
            a.score(
                np.array([0]),
                np.zeros((1, 3)),
                np.zeros((1, 3)),
                np.array([0.5]),
                np.array([1.0]),
                lambda r: np.full((1, 3), np.nan),
            )
        self.assertEqual(a.count[0], 0)
