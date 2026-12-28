"""Check local timing inputs and the reference, including failure cases."""

import shutil
import subprocess
import tempfile
import unittest

import numpy as np

from dispatch import run


class Dispatch(unittest.TestCase):
    def test_margin_exclusion_and_no_changes(self):
        z = np.array([[0.0, 2.0], [0.0, 1.0], [0.0, 4.0], [2.0, 0.0]])
        s = z.copy()
        s[2, 0] = 5
        keys = np.array([0, 0, 1, 1])
        np.testing.assert_array_equal(run.limits(z, s, keys, 2), [4.0, -1.0])
        s[3, 1] = 30
        np.testing.assert_array_equal(run.limits(z, s, keys, 2), [4.0, -1.0])
        with self.assertRaises(ValueError):
            run.limits(z, s, keys, 3)
        s[1, 0] = np.nan
        with self.assertRaises(ValueError):
            run.limits(z, s, keys, 2)

    def test_gap_counts_ties(self):
        np.testing.assert_array_equal(
            run.gap(np.array([[1, 1, 0], [-4, -1, -3], [8, 6, 7]])), [0, 2, 1]
        )

    def test_consumers_do_not_receive_labels(self):
        d, m, t = run.toy()
        a = run.reference(d, m, t)
        buf = run.payload(d, m, t, *a)
        d.y.fill(-10)
        self.assertEqual(run.payload(d, m, t, *run.reference(d, m, t)), buf)
        self.assertEqual(a[1].sum(), 16)
        self.assertTrue(np.all(a[2][0] >= 4))
        np.testing.assert_array_equal(a[2][1, a[0]] >= 4, a[1].astype(bool))
        self.assertEqual(np.sum(a[2][2] >= 4), 379)
        self.assertEqual(np.sum(a[2][3] >= 4), 404)

    def test_bad_permutation_and_features(self):
        d, m, t = run.toy()
        order, start, bits = run.reference(d, m, t)
        with self.assertRaises(ValueError):
            run.payload(d, m, t, np.zeros_like(order), start, bits)
        d.aux[0, 0] = np.inf
        with self.assertRaises(ValueError):
            run.payload(d, m, t, order, start, bits)

    @unittest.skipUnless(shutil.which("g++"), "Optional native benchmark needs g++")
    def test_native_checks_every_decision_and_call(self):
        d, m, t = run.toy()
        with tempfile.TemporaryDirectory() as tmp:
            exe, _ = run.compile_binary(tmp)
            order, start, bits = run.reference(d, m, t)
            buf = run.payload(d, m, t, order, start, bits)

            def go(data):
                return subprocess.run([str(exe)], input=data, capture_output=True, timeout=20)

            passed = go(buf)
            self.assertEqual(passed.returncode, 0, passed.stderr)
            self.assertEqual(len(passed.stdout.splitlines()), 16)
            for bad in [buf[:-2], buf + b"x"]:
                self.assertNotEqual(go(bad).returncode, 0)
            for row, bit in [(0, 4), (2, 1), (3, 4)]:
                mutated = bits.copy()
                mutated[row, -1] ^= bit
                err = go(run.payload(d, m, t, order, start, mutated))
                self.assertNotEqual(err.returncode, 0)
                self.assertIn(b"mismatch", err.stderr)
