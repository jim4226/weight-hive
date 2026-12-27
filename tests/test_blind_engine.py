"""A toy causal model exercises the complete preview and counterfactual paths."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

from blind import engine as e
from articles import features


class Toy:
    def __init__(self):
        g = torch.Generator().manual_seed(487)
        self.h = torch.randn((27, 6), generator=g)
        self.z = torch.randn((6, 9), generator=g)
        self.table = torch.randn((27, 6), generator=g)
        self.records = []
        self.eps = 1e-6

    def indices(self, x):
        return x

    def get(self, core, ids, *, keys=True):
        self.records.append(ids.shape)
        h = self.h[ids].cumsum(1)
        return h, h @ self.z if keys else None


class TestEngine(unittest.TestCase):
    def setUp(self):
        self.v = Toy()
        self.e = SimpleNamespace(dev="cpu", core=None, pace=lambda: None)
        self.rng = np.random.default_rng(1234)
        repeat = patch.object(features, "extract", side_effect=self.v.get)
        repeat.start()
        self.addCleanup(repeat.stop)
        pair = self.rng.integers(27, size=(2, 4, 128))
        self.support, self.queries, self.owner = e.anonymize(pair, self.rng)
        self.tool = e.enroll(self.e, self.v, self.support)

    def test_no_answer_in_preview(self):
        raw = self.queries[:, :32]
        a = e.preview(self.e, self.v, self.tool, raw)
        self.assertEqual(self.v.records, [(2, 128), (4, 32), (4, 288)])
        b = e.preview(self.e, self.v, self.tool, raw[::-1])
        for name in a:
            self.assertEqual(a[name].shape, (4, 6))
            np.testing.assert_allclose(a[name], b[name][::-1])
        with self.assertRaises(ValueError):
            e.preview(self.e, self.v, self.tool, self.queries)
        with self.assertRaises(ValueError):
            e.enroll(self.e, self.v, self.queries)

    def test_preview_predicts_only_visible_next_tokens(self):
        ids = torch.as_tensor(self.queries[:, :32])
        r, z = self.v.get(None, ids)
        on = r + e.STEP * self.tool.alter(z)
        gain = e.prefix_advantage(self.v, ids, r, on)
        on[:, -1] = 100
        np.testing.assert_equal(gain, e.prefix_advantage(self.v, ids, r, on))
        dense = self.tool.change.dense(e.STEP)[0]
        torch.testing.assert_close(z @ dense.T, e.STEP * self.tool.alter(z), rtol=1e-5, atol=2e-5)

    def test_reset(self):
        other = e.enroll(self.e, self.v, self.support)
        self.support[:] = 0
        self.assertTrue(torch.equal(other.enrollment, self.tool.enrollment))
        self.assertGreater(int(other.enrollment.sum()), 0)
        self.assertEqual(int(self.owner.sum()), 2)
        sizes = self.tool.bytes_used()
        self.assertEqual(sizes["delta"], 192 * (9 + 6) * 4)
        self.assertEqual(sizes["memory"], 192 * (6 * 4 + 8))
        self.assertEqual(sizes["text"], 256 * 8)

    def test_both_routes_without_tokens_in_aggregate(self):
        with patch("blind.engine.fit.predict", return_value=(None, np.full(384, 0.1))):
            scores = e.alternatives(self.e, self.v, self.tool, self.queries, None)
        np.testing.assert_allclose(scores["adaptive"], scores["cache"])
        self.assertEqual(len(scores), 9)
        for m in scores.values():
            self.assertEqual(m.shape, (4, 4))
            np.testing.assert_equal(m[:, 1] - m[:, 2] + m[:, 3], scores["leave"][:, 1])
            self.assertGreater(m[:, 0].min(), 0)
            self.assertLessEqual(m[:, 1:].max(), 96)
        self.assertEqual(self.v.records[-2:], [(4, 128), (4, 384)])
