"""Synthetic equivalence, rounding, and dispatch checks for reader specialists."""

import unittest
from itertools import product
from unittest.mock import patch

import numpy as np

from perspective import certify as c


def direct(a, readers, bank):
    """Exhaustively evaluate each row with an independent matrix-vector expression."""
    with np.errstate(under="ignore", over="ignore"):
        p = np.exp(a - a.max(axis=1, keepdims=True))
        p /= p.sum(axis=1, keepdims=True)
        return a + np.stack([bank[r].T @ x for r, x in zip(readers, p, strict=True)])


class CertificateTest(unittest.TestCase):
    def compare(self, a, readers, bank):
        bound = c.make_bounds(bank)
        full = c.always(a, readers, bank)
        independent = direct(a, readers, bank)
        np.testing.assert_allclose(full, independent, rtol=1e-13, atol=1e-14)
        truth = independent.argmax(axis=1)
        np.testing.assert_array_equal(full.argmax(axis=1), truth)
        previous = np.ones(len(a), dtype=bool)
        for flag in (False, True):
            labels, calls = c.route(a, readers, bank, bound, tighten=flag)
            self.assertEqual(calls.dtype, bool)
            self.assertEqual(labels.dtype.kind, "i")
            np.testing.assert_array_equal(labels, truth)
            self.assertFalse(np.any(calls & ~previous))
            self.assertFalse(np.any((a.argmax(axis=1) != truth) & ~calls))
            previous = calls

    def test_bound_orientation_and_negative_differences(self):
        bank = np.array([[[7, 3, 5], [5, 3, 8], [1, -2, 10]]], dtype=float)
        bound = c.make_bounds(bank)
        for j, k in product(range(3), repeat=2):
            self.assertEqual(bound[0, j, k], max(row[k] - row[j] for row in bank[0]))
        self.assertEqual(bound[0, 0, 1], -2)
        self.assertEqual(bound[0, 1, 0], 4)

    def test_exhaustive_binary_matrices_and_logits(self):
        bank = np.array(list(product((-1.0, 0.0, 1.0), repeat=4))).reshape(-1, 2, 2)
        logits = np.array(list(product(range(-2, 3), repeat=2)), dtype=float)
        self.compare(
            np.repeat(logits, len(bank), axis=0), np.tile(np.arange(len(bank)), len(logits)), bank
        )

    def test_tighter_margin_and_specialist_call_isolation(self):
        bank = np.array([[[0, 0], [0, 4]]], dtype=float)
        a = np.array([[5, 0], [2, 0], [0.1, 0], [0, 0]], dtype=float)
        readers = np.zeros(len(a), dtype=int)
        bound = c.make_bounds(bank)
        for tighten, selected in ((False, [1, 2, 3]), (True, [2, 3])):
            with patch.object(c, "_apply", wraps=c._apply) as apply:
                labels, calls = c.route(a, readers, bank, bound, tighten=tighten)
                apply.assert_called_once()
                np.testing.assert_array_equal(apply.call_args.args[0], a[selected])
                np.testing.assert_array_equal(np.flatnonzero(calls), selected)
                np.testing.assert_array_equal(labels, [0, 0, 1, 1])
        with patch.object(c.np, "exp", side_effect=AssertionError("Unexpected softmax")):
            c.route(a[:1], readers[:1], bank, bound, tighten=True)

    def test_ties_and_large_common_offset_can_flip_the_winner(self):
        a = np.array([[0, 1], [0, 1], [1, 1], [1, np.nextafter(1.0, 2.0)]])
        bank = np.array([[[1, 0], [1, 0]], [[1e250] * 2] * 2, [[0, 0]] * 2], dtype=float)
        readers = np.array([0, 1, 2, 2])
        self.compare(a, readers, bank)
        for flag in (False, True):
            labels, calls = c.route(a, readers, bank, c.make_bounds(bank), tighten=flag)
            self.assertTrue(calls.all())
            np.testing.assert_array_equal(labels, [0, 0, 0, 1])

    def test_mixed_scales_noncontiguous_arrays_and_chunking(self):
        rng = np.random.default_rng(813)
        scales = np.array([1e-300, 1e-11, 1e-3, 1, 8, 1e10, 1e200, 1e300])
        bank = rng.normal(size=(len(scales), 7, 7)) * scales[:, None, None]
        readers = rng.integers(0, len(bank), size=5000)
        a = rng.normal(size=(len(readers), 7)) * rng.choice(scales, size=(len(readers), 1))
        a[::5, 1] = a[::5, 0]
        with patch.object(c, "CHUNK", 31):
            self.compare(a[:, ::-1], readers, bank[:, :, ::-1])

    def test_extreme_scores_and_unrepresentable_outputs(self):
        tiny = np.nextafter(0.0, 1.0)
        small = np.array([[[0.0, 0.0], [0.0, tiny]]])
        with np.errstate(all="raise"):
            labels, calls = c.route([[0, 0]], [0], small, c.make_bounds(small), tighten=True)
            self.assertEqual((labels[0], calls[0]), (0, True))
        m = np.finfo(float).max
        logits = np.array([[m, -m], [-m, m]])
        self.compare(logits, np.array([0, 0]), np.zeros((1, 2, 2)))
        with self.assertRaises(ValueError):
            c.make_bounds([[[m, -m], [0, 0]]])
        bank = np.full((1, 2, 2), m)
        with self.assertRaises(ValueError):
            c.always(logits, [0, 0], bank)
        with self.assertRaises(ValueError):
            c.route(logits, [0, 0], bank, c.make_bounds(bank))

    def test_shape_reader_and_finiteness_checks(self):
        a = np.eye(2)
        readers = np.zeros(2, dtype=int)
        bank = a[None]
        bounds = c.make_bounds(bank)
        for bad in (a, np.empty((0, 2, 2)), np.zeros((1, 2, 3)), np.full_like(bank, np.inf)):
            with self.assertRaises(ValueError):
                c.make_bounds(bad)
        for x, r, m in (
            (a[0], readers, bank),
            (a[:, :1], readers, bank),
            (a, [0], bank),
            (a, [[0], [0]], bank),
            (a, [0, 1], bank),
            (a, [-1, 0], bank),
            (a, [0.0, 0.0], bank),
            (a, [True, True], bank),
            (np.full_like(a, np.nan), readers, bank),
            (a, readers, np.full_like(bank, -np.inf)),
        ):
            with self.assertRaises(ValueError):
                c.always(x, r, m)
            with self.assertRaises(ValueError):
                c.route(x, r, m, bounds)
        for bad in (a, np.full_like(bank, np.nan), np.zeros((2, 2, 2))):
            with self.assertRaises(ValueError):
                c.route(a, readers, bank, bad)
        with self.assertRaises(ValueError):
            c.route(a, readers, bank, bounds, tighten="False")


if __name__ == "__main__":
    unittest.main()
