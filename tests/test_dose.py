"""Shape, norm, chronology, source overlap and inference tests on fabricated inputs."""

import json
from unittest import TestCase
from unittest.mock import patch

import numpy as np
import torch

from articles import features
from dose import engine, source, outcome

if __package__:
    from .test_blind_reuse import tiny
else:
    from test_blind_reuse import tiny


class Balance(TestCase):
    def test_frobenius(self):
        dense = torch.randn(4, 10, 6, generator=torch.Generator().manual_seed(448))
        local, common = engine.scales(dense)
        target = np.linalg.norm(dense.numpy().astype(float), axis=(1, 2)).mean()
        for x in dense * local[:, None, None]:
            self.assertAlmostEqual(np.linalg.norm(x.numpy()), target, places=10)
        self.assertAlmostEqual(float((dense.sum(0).double() * common).norm()), target, places=10)
        for bad in (dense * 0, dense * float("inf"), dense[:3]):
            with self.assertRaises(ValueError):
                engine.scales(bad)

    def test_lag_and_row_isolation(self):
        cost = torch.tensor(
            [
                [[0.0, 1.0, 2.0], [2.0, 0.0, 4.0], [0.0, 8.0, 0.0]],
                [[3.0, 4.0, 8.0], [1.0, 2.0, 6.0], [0.0, 1.0, 4.0]],
            ]
        )
        base = engine.lagged_weights(cost)
        for i in range(3):
            truth = torch.softmax(-cost[:, :i].double().sum(1), dim=1)
            torch.testing.assert_close(base[:, i], truth)
            changed = cost.clone()
            changed[0, i:] *= 1000.0
            estimate = engine.lagged_weights(changed)
            torch.testing.assert_close(base[0, : i + 1], estimate[0, : i + 1])
            torch.testing.assert_close(base[1], estimate[1])
        torch.testing.assert_close(engine.lagged_weights(cost + 23), base)

    def test_equal_blend(self):
        r = torch.full((1, 2, 4), 2.0)
        w = torch.tensor([[[0.5, 0.5, 0.0], [0.0, 0.0, 1.0]]])
        result = engine.mixing(w, r, 2 * r)
        self.assertTrue(torch.all(result[0, 0] == 1))
        self.assertTrue(torch.all(result[0, 1] == 4))

    def test_duplicate_filter(self):
        def p(k):
            return np.arange(k * 512, (k + 1) * 512, dtype=np.int64)

        def name(k):
            return f"src-{k}"

        group = [(name(k), p(2 * k), p(2 * k + 1)) for k in range(7)]
        # Previous and future openings, plus an internal repeat and a cross-repeat.
        group[2][2][25:89] = p(0)[:64]
        group[4][2][10:74] = p(10)[:64]
        group[1][2][128:192] = group[1][2][5:69]
        group[5][2][128:192] = group[6][2][2:66]
        result = source._exclude(group)
        self.assertEqual([v[0] for v in result], [name(0), name(3)])

    def test_small_real_attention_path(self):
        rt = tiny()
        ids = np.random.default_rng(883).integers(0, 41, (6, 4, 128))
        vocab = features.Vocabulary(rt)
        a = engine.measure(rt, vocab, ids, 55)
        with patch.object(outcome, "DRAWS", 80):
            stats = outcome.report(dict(manuals=[a], articles=[a]))["all"]
        self.assertEqual(sum(stats["actions"]), 2304)
        self.assertEqual(stats["targets"], 2304)
        self.assertEqual(set(a["rows"][0]["metrics"]), set(outcome.METHODS))
        self.assertLess(stats["largest_norm_discrepancy"], 1e-5)
        self.assertEqual(
            stats["contrasts"]["call_over_write"]["net"],
            stats["methods"]["call"]["all"]["correct"]
            - stats["methods"]["write"]["all"]["correct"],
        )
        ids[:, 2:, -1] = (ids[:, 2:, -1] + 5) % 41
        b = engine.measure(rt, vocab, ids, 55)
        for x, y in zip(a["rows"], b["rows"]):
            for k in ("nearest", "gated", "weight", "actions", "large_fraction"):
                self.assertEqual(x[k], y[k])
        json.dumps(a, allow_nan=False)
        self.assertTrue(rt.restored())
