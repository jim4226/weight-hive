import unittest

import numpy as np
from scipy.special import softmax

from forwarding.curvature import fisher, lifts, rms_logits_drift, paired, length, norm_ratio
from scope.edits import Coordinates


class CurvatureTests(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(527)
        self.word = self.rng.normal(size=(63, 11))
        self.raw = self.rng.normal(size=(31, 11))

    def test_fisher_matches_a_finite_difference_of_the_full_kl(self):
        x = self.raw
        v = self.word
        h = fisher(x, v, 0.01, len(v))
        direction = self.rng.normal(size=11)
        expect = direction @ h @ direction

        def probability(s):
            return softmax((s / length(s, 0.01)) @ v.T, axis=1)

        a = probability(x)

        def kl(t):
            b = probability(x + t * direction)
            return np.mean(np.sum(a * np.log(a / b), axis=1))

        step = 1e-4
        estimate = (kl(step) + kl(-step)) / step**2
        np.testing.assert_allclose(estimate, expect, rtol=2e-6)

    def test_metric_preserves_outputs_and_minimizes_the_cost(self):
        n = self.rng.normal(size=(11, 3))
        saved = self.rng.normal(size=(11, 4))
        q = fisher(self.raw, self.word, 0.01, 8) + 0.25 * np.eye(11)
        chosen = lifts(n, saved, q)
        for m in chosen.values():
            np.testing.assert_allclose(n.T @ m, np.eye(3), atol=1e-11)
        for name in ("weighted", "protected"):
            np.testing.assert_allclose(saved.T @ chosen[name], 0, atol=1e-11)
        a, b = chosen["protected"], chosen["weighted"]
        self.assertLess(np.sum(b * (q @ b)), np.sum(a * (q @ a)))
        self.assertGreater(np.linalg.norm(b), np.linalg.norm(a))
        with self.assertRaises(ValueError):
            lifts(n, n, q)

    def test_factored_logits_match_a_direct_pass(self):
        x = self.raw
        scores = self.rng.normal(size=(len(x), 5))
        b = self.rng.normal(size=(11, 5))
        got = rms_logits_drift(x, {"trial": (scores, b)}, self.word, 0.003)["trial"]
        y = x + scores @ b.T
        original = softmax((x / length(x, 0.003)) @ self.word.T, axis=1)
        target = softmax((y / length(y, 0.003)) @ self.word.T, axis=1)
        kl = np.sum(original * np.log(original / target), axis=1)
        np.testing.assert_allclose(kl, got["kl"], atol=1e-10)
        self.assertEqual(got["flips"], int(np.sum(original.argmax(1) != target.argmax(1))))

    def test_score_lift_norm_matches_dense(self):
        r = self.raw
        z = self.rng.normal(size=(len(r), 23))
        coord = Coordinates.fit(r, z, 17)
        h = self.rng.normal(size=(11, 5))
        h -= h.mean(axis=1, keepdims=True)
        m = self.rng.normal(size=(17, 5))
        left = np.linalg.pinv(h / coord.scale[:, None]).T
        got = norm_ratio(coord, m, left, 3.0)
        self.assertAlmostEqual(got, np.linalg.norm(coord.raw_delta(h, m)) / 3.0)

    def test_four_translations_per_draw(self):
        ids = np.tile(np.arange(9), 4)
        output = paired(ids, np.ones(36), np.zeros(36))
        self.assertEqual(set(output.values()), {-1.0})
        with self.assertRaises(ValueError):
            paired(ids[:-1], np.ones(35), np.zeros(35))
