"""Synthetic comparisons to recomputing the whole vocabulary after each edit."""

import unittest
from unittest.mock import patch

import numpy as np
from scipy.special import log_softmax

from forwarding import context_metric as metric


def direct(x, vocab, eps):
    normalized = x / np.sqrt(np.mean(x**2, axis=1, keepdims=True) + eps)
    return log_softmax(normalized @ vocab.T, axis=1)


class ContextMetricTest(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(3084)
        self.x = rng.normal(size=(39, 11))
        self.vocab = rng.normal(size=(103, 11))
        self.y = rng.integers(len(self.vocab), size=len(self.x))
        self.eps = 0.003
        self.s = rng.normal(size=(len(self.x), 3))
        self.b = rng.normal(size=(11, 3))

    def evaluate(self, changes):
        return metric.evaluate(self.x, changes, self.vocab, self.eps, self.y)

    def test_direct_full_vocabulary_and_shared_projection_reuse(self):
        pair = ("second", "setting")
        edits = {
            "one": (self.s, self.b),
            pair: (-self.s, self.b),
            "low": (self.s[:, :1], self.b[:, :1]),
        }
        with patch.object(metric.np, "matmul", wraps=np.matmul) as matmul:
            result = self.evaluate(edits)
        shapes = [(call.args[0].shape, call.args[1].shape) for call in matmul.call_args_list]
        self.assertEqual([a for a, b in shapes if b == (11, 103)], [(16, 11), (16, 11), (7, 11)])
        self.assertEqual(shapes.count(((103, 11), (11, 3))), 1)
        self.assertEqual(set(result), {"original", *edits})
        p = direct(self.x, self.vocab, self.eps)
        for key, values in result.items():
            changed = self.x
            if key != "original":
                scores, basis = edits[key]
                changed = self.x + scores @ basis.T
            q = direct(changed, self.vocab, self.eps)
            kl = (np.exp(p) * (p - q)).sum(axis=1)
            self.assertEqual(set(values), {"top", "loss", "kl"})
            for x in values.values():
                self.assertEqual(x.shape, (len(self.x),))
            self.assertTrue((values["kl"] >= 0).all())
            np.testing.assert_array_equal(values["top"], q.argmax(1))
            np.testing.assert_allclose(values["loss"], -q[np.arange(len(q)), self.y], atol=1e-12)
            np.testing.assert_allclose(values["kl"], kl, atol=1e-12, rtol=1e-12)

    def test_zero_effect_exactly_preserves_outputs_even_in_mixed_batch(self):
        self.x = self.x.astype(np.float32)
        scores = self.s.copy()
        scores[1::2] = 0
        scores[16:32] = 0
        out = self.evaluate(
            {
                "zero_scores": (np.zeros_like(self.s), self.b),
                "zero_basis": (self.s, np.zeros_like(self.b)),
                "partial": (scores, self.b),
            }
        )
        original = out["original"]
        np.testing.assert_array_equal(original["kl"], np.zeros(len(self.x)))
        same = (scores == 0).all(1)
        for key in original:
            for name in ("zero_scores", "zero_basis"):
                np.testing.assert_array_equal(out[name][key], original[key])
                self.assertFalse(np.shares_memory(out[name][key], original[key]))
            np.testing.assert_array_equal(out["partial"][key][same], original[key][same])
        self.assertEqual(set(self.evaluate({})), {"original"})

    def test_exactly_cancelled_residual_is_uniform(self):
        changed = self.evaluate({"cancel": (self.x, -np.eye(self.x.shape[1]))})["cancel"]
        np.testing.assert_array_equal(changed["top"], np.zeros(len(self.x)))
        np.testing.assert_allclose(changed["loss"], np.log(len(self.vocab)), atol=1e-14)

    def test_underflowed_token_still_has_finite_log_loss(self):
        x = np.array([[1.0, 0.0], [0.0, 0.0]])
        vocab = np.array([[4000, 0], [-4000, 0], [0, 0]], dtype=float)
        edits = {"flip": (np.array([[-2.0], [1.0]]), np.array([[1.0], [0.0]]))}
        truth = np.array([1, 0], dtype=np.uint32)
        out = metric.evaluate(x, edits, vocab, 0.5, truth)
        np.testing.assert_allclose(out["original"]["loss"], [8000, np.log(3)])
        np.testing.assert_allclose(out["flip"]["kl"], [8000, 4000 - np.log(3)])
        np.testing.assert_array_equal(out["flip"]["top"], [1, 0])

    def test_invalid_shapes_truth_and_values(self):
        for changes in (
            {"original": (self.s, self.b)},
            {"trial": (self.s[:-1], self.b)},
            {"trial": (self.s, self.b[:-1])},
            {"trial": (self.s, self.b[:, 1:])},
            {"trial": (self.s, np.full_like(self.b, np.inf))},
        ):
            with self.assertRaises(ValueError):
                self.evaluate(changes)
        for truth in (
            self.y[:-1],
            self.y[:, None],
            self.y.astype(float),
            self.y - 104,
            self.y + 103,
        ):
            with self.assertRaises(ValueError):
                metric.evaluate(self.x, {}, self.vocab, self.eps, truth)
        for eps in (0, -1, float("nan"), float("inf"), [1], True):
            with self.assertRaises(ValueError):
                metric.evaluate(self.x, {}, self.vocab, eps, self.y)
        with self.assertRaises(ValueError):
            metric.evaluate(self.x, {}, self.vocab[:, 1:], self.eps, self.y)
        self.vocab[0, 0] = np.nan
        with self.assertRaises(ValueError):
            self.evaluate({})


if __name__ == "__main__":
    unittest.main()
