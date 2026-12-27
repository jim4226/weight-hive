"""Keep unrelated readouts fixed, and reject genuinely incompatible edits."""

import unittest
from types import SimpleNamespace

import numpy as np
import torch

from forwarding.protection import Constraint
from forwarding.retention import change_counts, insert
from forwarding.retention_live import language_change


class ProtectedEdits(unittest.TestCase):
    def test_preserves_all_readouts_and_new_intent(self):
        rng = np.random.default_rng(821)
        old = rng.normal(size=(19, 10))
        new = rng.normal(size=(19, 4))
        change = rng.normal(size=(19, 7))
        c = Constraint.build(new, old)
        protected = c.preserve(change)
        np.testing.assert_allclose(old.T @ protected, 0, atol=1e-10)
        np.testing.assert_allclose(new.T @ protected, new.T @ change, atol=1e-10)
        self.assertEqual(c.protected_rank, 10)

    def test_redundant_heads(self):
        h = np.eye(5)
        c = Constraint.build(h[:, 2:4], np.column_stack([h[:, 0], h[:, 1], h[:, 0]]))
        self.assertEqual(c.protected_rank, 2)
        actual = c.preserve(np.ones((5, 1)))
        np.testing.assert_array_equal(actual.ravel(), [0, 0, 1, 1, 0])

    def test_conflicting_readout_is_rejected(self):
        rng = np.random.default_rng(31)
        old = rng.normal(size=(18, 7))
        c = Constraint.build(old, old)
        with self.assertRaisesRegex(ValueError, "Keep this edit local"):
            c.preserve(rng.normal(size=(18, 13)))
        np.testing.assert_allclose(c.preserve(np.zeros((18, 13))), 0)

    def test_mixed_conflict(self):
        old = np.eye(5)[:, :3]
        new = np.eye(5)[:, 2:]
        c = Constraint.build(new, old)
        with self.assertRaises(ValueError):
            c.preserve(np.ones((5, 1)))
        self.assertTrue(np.all(np.isfinite(c.preserve(np.eye(5)[:, 3:]))))

    def test_new_and_saved_columns(self):
        x = np.array([[0, 2], [1, 1]])
        z = np.array([[8, 1, 9], [0, 2, 1]])
        r, same = insert((x, z), np.array([1]), np.array([[1], [-1]]))
        np.testing.assert_array_equal(r, [[1, 1], [3, -1]])
        np.testing.assert_array_equal(same, z)
        np.testing.assert_array_equal(x, [[0, 2], [1, 1]])

    def test_change_vs_hit(self):
        d = change_counts(np.array([1, 2, 0]), np.array([3, 4, 5]), np.array([1, 4, 1]))
        self.assertEqual(d, {"before": 1, "after": 1, "changed": 3, "fixed": 1, "broken": 1})

    def test_vocabulary_mask(self):
        h = torch.nn.Linear(2, 3, bias=False)
        with torch.no_grad():
            h.weight.copy_(torch.tensor([[0.0, 1.0], [1.0, 0.0], [99.0, 99.0]]))
        m = SimpleNamespace(
            torch=torch,
            dev="cpu",
            pace=lambda: None,
            weight=h.weight,
            model=SimpleNamespace(lm_head=h),
            core=SimpleNamespace(norm=torch.nn.Identity()),
            tokenizer=SimpleNamespace(get_vocab=lambda: {"a": 0, "b": 1}),
        )
        a = np.array([[0, 1.0], [2, 1.0]])
        same = language_change(m, a, a)
        self.assertEqual(same["mean_kl_nats"], 0)
        self.assertEqual(same["top_changed"], 0)
        diff = language_change(m, a, a[::-1].copy())
        self.assertEqual(diff["top_changed"], 2)
        self.assertAlmostEqual(diff["mean_kl_nats"], float(np.tanh(0.5)), places=10)
