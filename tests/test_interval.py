"""The fast path must return the same class as evaluating every enabled specialist."""

import shutil
import subprocess
import tempfile
import unittest

import numpy as np

from interval import guard, run
from perspective.certify import always


class Bounds(unittest.TestCase):
    def test_bucket_edges(self):
        edges = np.arange(769) / 32
        x = np.concatenate(
            [
                edges,
                np.nextafter(edges[1:], 0),
                np.nextafter(edges, 100),
                np.linspace(0, 30, 60001),
                [1000.0, 1e300],
            ]
        )
        lo, hi = guard.weights(x, tight=False)
        left, right = guard.weights(x, tight=True)
        truth = np.exp(-x)
        for a, b in [(lo, left), (left, truth), (truth, right), (right, hi)]:
            self.assertTrue(np.all(a <= b + 3e-15))
        for v in ([-1], [np.nan], [np.inf]):
            with self.assertRaises(ValueError):
                guard.weights(v, tight=True)

    def test_exhaustive_two_class_signs(self):
        x = (
            np.array(np.meshgrid(*([[-3.0, -0.4, 0.0, 0.4, 3.0]] * 4)))
            .reshape(4, -1)
            .T.reshape(-1, 2, 2)
        )
        experts = np.repeat(np.arange(len(x)), 27)
        v = np.array([-100, -24, -2, -1, -0.5, -0.1, -1 / 32, -1e-14, 0])
        v = np.tile(np.r_[v, -v, np.linspace(-4, 4, 9)], len(x))
        a = np.column_stack((v, np.zeros(len(v))))
        self.compare(x, a, experts, np.ones(len(x), bool))

    def test_random_distributions_and_disabled_experts(self):
        rng = np.random.default_rng(75)
        for k in (2, 3, 14, 28, 36):
            b = rng.normal(size=(4, k, k))
            ids = np.arange(2048) % 4
            scores = rng.normal(size=(len(ids), k)) * rng.choice(
                [0.1, 1, 10, 28], size=(len(ids), 1)
            )
            self.compare(b, scores, ids, np.array([1, 1, 0, 1], bool))

    def compare(self, bank, scores, ids, enabled):
        g = guard.Gate.compile(bank)
        intended = np.where(enabled[ids], always(scores, ids, bank).argmax(1), scores.argmax(1))
        first = None
        for tight in (False, True):
            winner, mask, pairs = guard.predict(g, scores, ids, enabled, tight=tight)
            np.testing.assert_array_equal(winner, intended)
            np.testing.assert_array_equal(winner[~mask], scores[~mask].argmax(1))
            self.assertFalse((mask & ~enabled[ids]).any())
            self.assertTrue(np.all(pairs < len(bank[0])))
            self.assertFalse((pairs[~enabled[ids]] > 0).any())
            if first is not None:
                self.assertFalse((mask & ~first).any())
            first = mask

    def test_extreme_scores_and_ties_request_advice(self):
        g = guard.Gate.compile(np.zeros((1, 3, 3)))
        a = np.array([[1e130, -1e130, 1.0], [2.0, 2.0, -3.0], [1, 1 - 1e-13, 0.0], [1.0, 0.5, 0.1]])
        keys = np.zeros(4, int)
        on = np.array([True])
        mask, _ = guard.calls(g, a, keys, on)
        np.testing.assert_array_equal(mask, [1, 1, 1, 0])
        for inputs in [
            (a, keys - 1, on),
            (a, keys, np.array([1])),
            (np.full_like(a, np.inf), keys, on),
            (a[:, :2], keys, on),
        ]:
            with self.assertRaises(ValueError):
                guard.calls(g, *inputs)
        with self.assertRaises(ValueError):
            guard.calls(g, a, keys, on, tight="yes")

    @unittest.skipUnless(shutil.which("g++"), "Optional CPU comparison needs g++")
    def test_native_pair_and_call_bits(self):
        with tempfile.TemporaryDirectory() as tmp:
            exe, _ = run.build(tmp)
            report, buf = run.prepare(*run.toy())

            def go(b):
                return subprocess.run([str(exe)], input=b, capture_output=True, timeout=40)

            res = go(buf)
            self.assertEqual(res.returncode, 0, res.stderr)
            self.assertEqual(len(res.stdout.splitlines()), 16)
            self.assertGreater(report["partial_pairs"]["tight"], 0)
            self.assertGreater(report["calls"]["top3"], report["calls"]["tight"])
            for index, mask, msg in [(-1, 1, b"column"), (-report["n"] * 2 - 1, 128, b"callback")]:
                b = bytearray(buf)
                b[index] ^= mask
                self.assertIn(msg, go(b).stderr)
