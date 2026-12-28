"""No cached activations, task inputs or answers are needed for these checks."""

import itertools
import unittest
from unittest.mock import patch

import numpy as np

from keyless import run, select
from prospect import plan


class Routing(unittest.TestCase):
    def test_calibration(self):
        # Compare with exhaustive leave-one-source-out scoring, including ties.
        rng = np.random.default_rng(20)
        for k, dim in itertools.product(range(2, 8), (1, 9)):
            for _ in range(12):
                x = rng.integers(-4, 6, size=(k, dim, k))
                own = np.eye(k, dtype=bool)[:, None, :]
                winner = np.argmax(x, axis=-1) == np.arange(k)[:, None]
                best = x.max(-1)
                miss = np.where(own, -np.inf, x).max(-1)

                def rate(t, best=best, winner=winner, miss=miss):
                    return np.sum((best > t) & winner) + np.sum(miss <= t)

                options = [-np.inf, *np.unique([best, miss])]
                expected = max(options, key=lambda t: (rate(t), t))
                self.assertEqual(select.calibrate(x), expected)

    def test_cutoff_tie_and_precedence(self):
        # Absent key has a perfectly good alternative. Decline all ties.
        c = np.ones((3, 2, 3))
        r, g = select.route([2, 0], c, np.array([[1.0, 2.0, 1.0], [1.0, 3.0, 2.0]]))
        np.testing.assert_array_equal(r, [2, 2])
        np.testing.assert_array_equal(g, [3, 2])
        self.assertRaises(ValueError, select.route, [2, 2], c, np.ones((4, 3)))
        self.assertRaises(ValueError, select.route, [2], c, np.ones((4, 3)))

    def test_no_access_to_future_or_unseen_sources(self):
        rng = np.random.default_rng(11)
        c = rng.random((12, 4, 12))
        q = rng.random((24, 12))
        bank = [7, 4, 11, 0]
        a = select.route(bank, c, q)
        hide = np.array([i not in bank for i in range(12)])
        c[hide] = np.nan
        c[:, :, hide] = np.nan
        q[:, hide] = np.nan
        b = select.route(bank, c, q)
        np.testing.assert_array_equal(a, b)

    def test_unit_scale_and_body(self):
        x = np.array([[[2.0, 0.0], [0.0, 0.5]]])
        d = np.sqrt(0.5)
        np.testing.assert_allclose(select.centroid(x), [[d, d]])
        self.assertRaises(ValueError, select.unit, np.zeros((2, 1)))
        z = select.lexical(["TEST   A! ", " test a!", "b"])
        np.testing.assert_array_equal(z[0], z[1])
        self.assertEqual(z[2].sum(), 3)
        np.testing.assert_array_equal(run.body(["T"])[0], run.body(["t"])[1])

    def test_instruction_control_and_masks(self):
        names = ["x", "y", "z"]
        calibration = np.repeat(np.eye(3)[:, None, :], 2, axis=1)
        request = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
        with patch.object(run, "FALLBACK", 3):
            a = run.select_rows(
                [2, 0], names, ["y", "z", "x"], [(calibration, request)] * 2
            )
            np.testing.assert_array_equal(a[1], [3, 2, 0])
            np.testing.assert_array_equal(a[2], [0, 2, 2])
            np.testing.assert_array_equal(a[3], [0, 3, 2])
            expected = np.array([1, 2, 0])
            bits = np.zeros_like(a)
            run.valid([2, 0], expected, a, bits)
            b = bits.copy()
            b[4, 0] = 1
            self.assertRaises(ValueError, run.valid, [2, 0], expected, a, b)
            bad = a.copy()
            bad[3, 0] = 2
            self.assertRaises(ValueError, run.valid, [2, 0], expected, bad, bits)
            bad = a.copy()
            bad[4, 0] = 1
            self.assertRaises(ValueError, run.valid, [2, 0], expected, bad, bits)

    def test_grouping(self):
        sizes = [2 + 2 * (i % 2) for i in range(run.N)]
        owner = run.owners(sizes)
        gold = {i: [1] * n for i, n in zip(plan.STUDY, sizes, strict=True)}
        z = np.full((80, 4, 6, len(owner)), run.PAD, dtype=np.uint8)
        p = z.copy()
        for ix, stage, j, bank, panel in run.episodes():
            mask = (
                np.ones(len(owner), dtype=bool) if stage == 3 else np.isin(owner, panel)
            )
            z[ix, stage][:, mask] = run.FALLBACK
            p[ix, stage][:, mask] = j
            if stage == 3:
                known = np.isin(owner, bank)
                z[ix, stage, 1, known] = owner[known]
                p[ix, stage, 1, known] = 1
        with patch.object(run, "lengths", return_value=sizes):
            rows = run.counts({"pred": p, "route": z}, gold)
        for row, n in zip(rows, sizes, strict=True):
            self.assertEqual(row["return"][0], [32 * n, 0, 0])
            self.assertEqual(row["return"][1], [64 * n, 64 * n, 64 * n])
            self.assertEqual(row["new"], [[[8 * n, 0, 0]] * 6] * 4)
