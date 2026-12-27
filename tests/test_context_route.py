"""Synthetic checks for the activation router. No study data or model needed."""

import math
import unittest

import numpy as np

from forwarding.context_route import fit, score, threshold


def design(raw):
    parts = [a / np.linalg.norm(a, axis=1, keepdims=True) for a in raw]
    return np.column_stack(parts) / np.sqrt(2)


class ContextRouteTests(unittest.TestCase):
    def test_primal_and_dual_match_an_augmented_least_squares_problem(self):
        rng = np.random.default_rng(341)
        for n, d, m in ((12, 2, 3), (2, 5, 8)):
            groups = [(rng.normal(size=(k, d)), rng.normal(size=(k, m))) for k in (n, 3, 2)]
            frozen = [(r.copy(), z.copy()) for r, z in groups]
            state = fit(*groups)
            x = np.vstack([design(g) for g in groups])
            y = np.r_[np.ones(n), -np.ones(5)]
            # The final column is the intercept. Its penalty row is zero.
            full = np.column_stack((x, np.ones(len(x))))
            penalty = np.sqrt(0.1) * np.eye(d + m, d + m + 1)
            answer, *_ = np.linalg.lstsq(np.vstack((full, penalty)),
                                         np.r_[y, np.zeros(d + m)], rcond=None)
            got = np.r_[state["residual"], state["z"], state["intercept"]]
            np.testing.assert_allclose(got, answer, atol=1e-12)
            self.assertTrue(all(isinstance(v, np.ndarray) and v.dtype == np.float64
                                for v in state.values()))
            for raw, saved in zip(groups, frozen, strict=True):
                for a, b in zip(raw, saved, strict=True):
                    np.testing.assert_array_equal(a, b)
            trial = rng.normal(size=(4, d)), rng.normal(size=(4, m))
            pred = score(state, trial)
            self.assertEqual(pred.dtype, np.float64)
            self.assertEqual(pred.shape, (4,))
            np.testing.assert_allclose(pred, design(trial) @ answer[:-1] + answer[-1], atol=1e-12)

    def test_intercept_gives_every_row_equal_weight(self):
        def repeated(n):
            return np.ones((n, 2)), np.ones((n, 3))

        state = fit(repeated(1), repeated(2), repeated(5))
        np.testing.assert_allclose(score(state, repeated(3)), -0.75, atol=1e-12)
        self.assertAlmostEqual(float(state["intercept"]), -0.75)

    def test_each_row_and_block_can_be_rescaled_independently(self):
        a = np.eye(2, dtype=np.float32)
        pos, neg, prose = (a[:1], a[:1]), (a[1:], a[1:]), (a[1:], a[:1])
        state = fit(pos, neg, prose)
        expected = score(state, (a, a))
        self.assertGreater(expected[0], 0)
        self.assertLess(expected[1], 0)
        scaled = a * np.array([[1e-200], [1e200]]), a * np.array([[1e200], [1e-200]])
        np.testing.assert_allclose(score(state, scaled), expected)

    def test_malformed_activations_or_state_rejected(self):
        raw = np.ones((2, 2)), np.ones((2, 3))
        state = fit(raw, raw, raw)
        for bad in (None, raw[0], (raw[0],), (np.ones(2), raw[1]), (raw[0], raw[1][:1]),
                    (np.zeros((2, 2)), raw[1]), (np.full((2, 2), np.nan), raw[1]),
                    (raw[0], np.full((2, 3), np.inf)), (raw[1], raw[0]),
                    (np.empty((0, 2)), np.empty((0, 3)))):
            with self.assertRaises(ValueError):
                fit(raw, bad, raw)
            with self.assertRaises(ValueError):
                score(state, bad)
        for bad in ({}, dict(state, intercept=np.ones(1)), dict(state, intercept=np.nan),
                    dict(state, z=np.ones(4)), dict(state, residual=np.full(2, np.inf))):
            with self.assertRaises(ValueError):
                score(bad, raw)

    def test_cutoff_is_the_lowest_feasible_float(self):
        rng = np.random.default_rng(771)
        for n in (1, 27, 99, 100, 101, 199, 200, 1600):
            for scores in (rng.normal(size=n), rng.integers(-6, 0, size=n), np.zeros(n)):
                original = scores.copy()
                cutoff = threshold(scores)
                self.assertIs(type(cutoff), float)
                boundary = float(sorted(scores, reverse=True)[n // 100])
                self.assertEqual(cutoff, math.nextafter(boundary, math.inf))
                self.assertLessEqual(int(np.sum(scores >= cutoff)), n // 100)
                self.assertGreater(int(np.sum(scores >= boundary)), n // 100)
                np.testing.assert_array_equal(scores, original)

    def test_ties_at_budget_are_excluded_without_a_positive_floor(self):
        values = np.full(200, -5.0, dtype=np.float32)
        values[:4] = [-1, -2, -2, -2]
        cutoff = threshold(values)
        self.assertEqual(cutoff, math.nextafter(-2.0, math.inf))
        self.assertEqual(int((values.astype(np.float64) >= cutoff).sum()), 1)
        self.assertLess(cutoff, 0)

    def test_invalid_validation_scores(self):
        for bad in ([], 0.0, [[1.0]], [np.inf], [np.nan], [False], [1j]):
            with self.assertRaises(ValueError):
                threshold(bad)


if __name__ == "__main__":
    unittest.main()
