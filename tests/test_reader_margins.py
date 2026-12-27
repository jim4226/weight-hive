import itertools
import unittest

import numpy as np

from perspective.certify import always, make_bounds
from perspective.margins import STRATEGIES, Gate, compile_matrix, envelope, prefixes


class Margins(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(92345)

    def test_prefix_envelope_equals_vertex_maximum(self):
        # Exhaust all corners of the K-1 dimensional box, independently of sorting.
        for k in (2, 3, 6, 8):
            matrix = self.rng.normal(size=(k, k))
            for j in range(k):
                rows = list(itertools.product((0.0, 1.0), repeat=k - 1))
                for gap in [0, 0.01, 0.3, 4.0, 1000]:
                    weights = np.insert(np.asarray(rows) * np.exp(-gap), j, 1.0, axis=1)
                    updates = (weights / weights.sum(axis=1, keepdims=True)) @ matrix
                    maximum = (updates - updates[:, j, None]).max(axis=0)
                    result = envelope(*prefixes(matrix, j), gap)
                    np.testing.assert_allclose(maximum, result, atol=1e-12, rtol=1e-12)

    def test_gap_is_upper_endpoint_and_leader_tightens_the_plain_bound(self):
        bank = self.rng.normal(size=(5, 7, 7))
        gate = Gate.compile(bank)
        self.assertTrue((gate.leader <= make_bounds(bank) + 1e-14).all())
        for g, matrix in enumerate(bank):
            for j, gap in enumerate(gate.gap[g]):
                gains = envelope(*prefixes(matrix, j), gap)
                self.assertLessEqual(gains.max(), gap + 1e-13)
                self.assertAlmostEqual(gains.max(), gap, places=12)

    def test_integer_input_does_not_truncate_thresholds(self):
        m = np.array([[0, 0], [0, 1]])
        leader, gap = compile_matrix(m)
        self.assertEqual(leader[0, 1], 0.5)
        self.assertAlmostEqual(gap[0], 0.40105814, places=6)
        for mode in STRATEGIES:
            got, called = Gate.compile(m[None]).predict([[0.1, 0]], [0], mode=mode)
            self.assertTrue(called[0])
            self.assertEqual(got[0], 1)

    def test_exact_labels_near_ties_and_extreme_scales(self):
        for k in [2, 7, 28]:
            n = 3048
            a = self.rng.normal(size=(n, k))
            a[1::4] *= 1e-15
            a[2::4] *= 20
            a[3::4] += 1e16
            a[0] = np.linspace(-1, 1, k) * 9e307
            r = self.rng.integers(4, size=n)
            bank = self.rng.normal(size=(4, k, k)) * np.array([1, 20, 1e-14, 1e3])[:, None, None]
            want = always(a, r, bank).argmax(1)
            gate = Gate.compile(bank)
            flags = {}
            for mode in STRATEGIES:
                got, flags[mode] = gate.predict(a, r, mode=mode)
                np.testing.assert_array_equal(want, got)
                self.assertTrue(flags[mode][0])
            np.testing.assert_array_equal(flags["cascade"], flags["gap"] & flags["leader"])

    def test_the_unconditional_maximum_can_be_misleading(self):
        # A very large boost for the rival on row 1 is offset by the leading row.
        gate = Gate.compile(np.array([[[0, -2], [0, 2]]]))
        self.assertEqual(gate.leader[0, 0, 1], 0)
        self.assertEqual(gate.gap[0, 0], 0)
        for mode in STRATEGIES:
            got, call = gate.predict([[0.1, 0], [0, 0]], [0, 0], mode=mode)
            np.testing.assert_array_equal(call, [False, True])
            np.testing.assert_array_equal(got, [0, 0])

    def test_immutable_snapshot_and_invalid_inputs(self):
        bank = self.rng.normal(size=(1, 4, 4))
        gate = Gate.compile(bank)
        bank[:] = np.nan
        self.assertTrue(np.isfinite(gate.bank).all())
        with self.assertRaises(ValueError):
            gate.bank[0, 1, 1] = 2
        for a, reader in [([[0] * 3], [0]), ([[0] * 4], [-1]), ([[np.nan] * 4], [0])]:
            with self.assertRaises(ValueError):
                gate.predict(a, reader)
        with self.assertRaises(ValueError):
            Gate.compile(np.full((1, 3, 3), 1e307))
        with self.assertRaises(ValueError):
            Gate.compile(bank)
        with self.assertRaises(ValueError):
            gate.predict([[0] * 4], [0], mode="x")
        with self.assertRaises(ValueError):
            envelope(np.ones(4), np.ones((4, 4)), -1)
