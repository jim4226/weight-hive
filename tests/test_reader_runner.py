"""Synthetic tests for the additional reader call certificate."""

from itertools import product
import math
import unittest
from unittest.mock import patch

import numpy as np

from perspective import runner
from perspective.certify import always


def scalar(gate, scores, g):
    """Scalar implementation with the early exits intended for a CPU loop."""
    width = len(scores)
    order = sorted(range(width), key=lambda i: -scores[i])
    j, r = order[:2]
    scale = max(gate.scale[g], max(abs(x) for x in scores))
    if scale > np.finfo(float).max / 8:
        return True
    guard = (64 * (width + 2) * np.finfo(float).eps) * scale
    if scores[j] - scores[r] > gate.gap[g, j] + guard:
        return False
    c = math.exp(scores[r] - scores[j])
    u = math.exp(scores[order[2]] - scores[j]) if width > 2 else 0.0
    matrix = gate.bank[g]
    for k in range(width):
        if k == j or scores[j] - scores[k] > gate.leader[g, j, k] + guard:
            continue
        tau = (scores[j] - scores[k]) - guard

        def value(i):
            return (matrix[i, k] - matrix[i, j]) - tau

        fixed = value(j) + c * value(r)
        if width > 2:
            fixed += u * value(order[2])
        if fixed >= 0:
            return True
        rest = sum(max(0, value(i)) for i in range(width) if i not in order[:3])
        if fixed + u * rest >= 0:
            return True
    return False


class RunnerTests(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(463921)

    def test_maximum_over_every_tail_vertex(self):
        # For each rival, enumerate the relaxed ratio box independently.
        for width in (2, 3, 4, 7):
            matrix = self.rng.normal(size=(width, width))
            for a in self.rng.normal(size=(10, width)):
                order = np.argsort(-a, kind="stable")
                j, r = order[:2]
                t = order[2] if width > 2 else r
                c = np.exp(a[r] - a[j])
                u = np.exp(a[t] - a[j]) if width > 2 else 0.
                tail = order[3:]
                vertices = np.array(list(product((0., u), repeat=len(tail))))
                weights = np.empty((len(vertices), width))
                weights[:, order[:3]] = [1., c, u][:width]
                weights[:, tail] = vertices
                rivals = order[1:]
                tau = a[j] - a[rivals]
                v = matrix[:, rivals] - matrix[:, j, None]
                exact = (weights @ v) / weights.sum(1, keepdims=True)
                centered = weights @ (v - tau)
                args = [np.full(len(rivals), x) for x in (j, r, t, c, u)]
                with patch.object(runner, "CHUNK", 2):
                    bound = runner._upper(matrix, *args[:3], rivals, *args[3:], tau)
                np.testing.assert_allclose(bound, centered.max(0), atol=1e-13, rtol=1e-13)
                np.testing.assert_array_equal(bound < 0, exact.max(0) < tau)
                p = np.exp(a - a.max())
                p /= p.sum()
                self.assertTrue(np.all(p @ v <= exact.max(0) + 1e-13))

    def test_direct_softmax_and_early_exit_agree(self):
        for width in (2, 3, 6, 28):
            n = 640
            bank = self.rng.normal(size=(3, width, width))
            gate = runner.compile_bank(bank)
            scores = self.rng.normal(size=(n, width))
            before = scores.copy()
            ids = self.rng.integers(3, size=n)
            enabled = np.array([True, False, True])
            flags = runner.calls(gate, scores, ids, enabled)
            self.assertEqual(flags.dtype, np.bool_)
            np.testing.assert_array_equal(scores, before)
            np.testing.assert_array_equal(flags, [enabled[g] and scalar(gate, a, g)
                                                   for g, a in zip(ids, scores)])
            _, previous = gate.predict(scores, ids, mode="cascade")
            self.assertFalse(np.any(flags & ~previous))
            self.assertFalse(np.any(flags & ~enabled[ids]))
            p = np.exp(scores - scores.max(1, keepdims=True))
            p /= p.sum(1, keepdims=True)
            updated = scores + (p[:, :, None] * bank[ids]).sum(1)
            changed = (scores.argmax(1) != updated.argmax(1)) & enabled[ids]
            self.assertFalse(np.any(changed & ~flags))
            if width <= 3:
                # No unknown ratio remains for these ordinary, separated scores.
                np.testing.assert_array_equal(changed, flags)

    def test_third_place_is_known_even_if_it_hurts_the_rival(self):
        # A unit gain on row zero could change the winner if the negative
        # contribution from the third-place class could be discarded.
        matrix = np.zeros((4, 4))
        matrix[0, 1], matrix[2, 1] = 1, -4
        gate = runner.compile_bank(matrix[None])
        scores = np.array([[0, -0.1, -0.2, -1], [0, -0.1, -9, -10]])
        ids = [0, 0]
        _, previous = gate.predict(scores, ids, mode="cascade")
        np.testing.assert_array_equal(previous, [True, True])
        np.testing.assert_array_equal(runner.calls(gate, scores, ids, [True]), [False, True])
        np.testing.assert_array_equal(always(scores, ids, gate.bank).argmax(1), [0, 1])

    def test_tail_still_requires_a_call(self):
        matrix = np.zeros((4, 4))
        matrix[3, 1] = 8
        gate = runner.compile_bank(matrix[None])
        scores = np.array([[0, -0.2, -0.3, -0.4], [0, -0.2, -9, -10]])
        flags = runner.calls(gate, scores, [0, 0], [True])
        np.testing.assert_array_equal(flags, [True, False])
        np.testing.assert_array_equal(always(scores, [0, 0], gate.bank).argmax(1), [1, 0])

    def test_ties_roundoff_and_extreme_scales(self):
        matrix = np.array([[0., 1.], [0., 1.]])
        gate = runner.compile_bank(matrix[None])
        a = [[1, 0], [math.nextafter(1, 2), 0], [math.nextafter(1, 0), 0], [1.01, 0]]
        np.testing.assert_array_equal(runner.calls(gate, a, [0] * 4, [True]), [True] * 3 + [False])
        matrix = self.rng.normal(size=(2, 7, 7))
        gate = runner.compile_bank(matrix)
        scores = self.rng.normal(size=(2500, 7))
        scores[1::5] *= 1e-15
        scores[2::5] += 1e16
        scores[3::5] *= 1e4
        scores[4::5] = np.round(scores[4::5])
        scores[0] = np.linspace(-1, 1, 7) * 9e307
        ids = np.zeros(len(scores), dtype=np.uint8)
        flags = runner.calls(gate, scores, ids, [True, False])
        self.assertTrue(flags[0])
        want = always(scores, ids, matrix).argmax(1)
        np.testing.assert_array_equal(scores[~flags].argmax(1), want[~flags])
        self.assertFalse(runner.calls(gate, scores, ids, [False, False]).any())

    def test_validation_and_snapshot(self):
        bank = np.zeros((2, 3, 3))
        gate = runner.compile_bank(bank)
        bank[:] = np.nan
        self.assertTrue(np.isfinite(gate.bank).all())
        self.assertFalse(gate.bank.flags.writeable)
        with self.assertRaises(ValueError):
            runner.compile_bank(bank)
        with self.assertRaises(ValueError):
            runner.compile_bank(np.zeros((1, 2, 3)))
        a, ids, active = np.zeros((3, 3)), [0, 1, 1], [True, False]
        for invalid in (
            (a.T[:2], ids, active), (a[:, :2], ids, active), (a, [-1, 0, 1], active),
            (a, [0, 1, 2], active), (a, [0., 0., 1.], active), (a, ids, [True] * 3),
            (a, ids, [0, 1]), (np.full_like(a, np.inf), ids, active),
        ):
            with self.assertRaises(ValueError):
                runner.calls(gate, *invalid)


if __name__ == "__main__":
    unittest.main()
