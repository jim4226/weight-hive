"""Independent probability and timing checks with generated data and a tiny Qwen."""

from __future__ import annotations

import json
import math
import unittest
from unittest.mock import patch

import numpy as np
import torch

from articles import features
from veto import engine, outcome, rules, source

if __package__:
    from .test_blind_reuse import tiny
else:
    from test_blind_reuse import tiny


class Veto(unittest.TestCase):
    def setUp(self):
        self.pre = torch.full((3, 31, 7), 2.0, dtype=torch.double)
        self.pre[1, :, 4] = 1.9
        self.pre[2, :, 6] = 1.5
        self.near = torch.tensor([3, 1, 0])
        self.choice = rules.select(self.pre, self.near)

    def test_eligible_and_side_effects(self):
        self.assertEqual(self.choice["best"].tolist(), [3, 4, 6])
        self.assertEqual(self.choice["fixed"]["preview"].tolist(), [0, 0, 6])
        self.assertEqual(self.choice["fixed"]["check"].tolist(), [0, 0, 0])
        self.assertEqual(self.choice["fixed"]["preview_call"].tolist(), [2, 2, 6])
        self.assertEqual(self.choice["fixed"]["check_write"].tolist(), [1, 1, 1])
        for pre, near in (
            (self.pre[:, :30], self.near),
            (self.pre, torch.tensor([3, 1, 4])),
            (self.pre, self.near.float()),
            (-self.pre, self.near),
            (self.pre * float("nan"), self.near),
        ):
            with self.assertRaises(ValueError):
                rules.select(pre, near)

    def test_cumulative_probability_is_shifted_and_independent(self):
        loss = torch.ones((3, 96, 7), dtype=torch.double)
        w0, _, _, _ = rules.policy(self.choice, loss)
        loss[0, 2, 3] += 4
        w1, pick, _, _ = rules.policy(self.choice, loss)
        for k in w0:
            self.assertTrue(torch.equal(w0[k][:, :3], w1[k][:, :3]))
            self.assertTrue(torch.equal(w0[k][1:], w1[k][1:]))
        self.assertAlmostEqual(w0["revisit"][0, 0, 3].item(), 1 / 3, places=12)
        self.assertAlmostEqual(
            w0["revisit"][1, 0, 4].item(), 1 / (1 + 2 * math.exp(-3.1)), places=12
        )
        self.assertAlmostEqual(w1["revisit"][0, 3, 3].item(), 1 / (1 + 2 * math.exp(4)), places=12)
        self.assertAlmostEqual(w1["frozen"][0, 3, 3].item(), 1 / 3, places=12)
        self.assertEqual(pick[0].tolist(), [0] * 96)
        self.assertAlmostEqual(float(w1["all_routes"][0, 0, 1]), 1 / 9, places=12)

    def test_first_decisive_choice_is_irreversible(self):
        w = torch.tensor(
            [
                [[0.8, 0.2], [0.01, 0.99], [1.0, 0.0]],
                [[1.0, 0.0], [0.5, 0.5], [0.0, 1.0]],
                [[0.78, 0.22], [0.016, 0.984], [0.24, 0.76]],
            ],
            dtype=torch.double,
        )
        got, steps, last = rules.freeze_at_confidence(w)
        self.assertEqual(steps.tolist(), [1, 0, 3])
        self.assertEqual(last.tolist(), [1, 0, -1])
        self.assertTrue(torch.equal(w[2], got[2]))
        self.assertTrue(torch.equal(got[1], w[1, 0].expand(3, -1)))
        self.assertEqual(got[0].tolist(), [[0.8, 0.2], [0.0, 1.0], [0.0, 1.0]])

    def test_independent_scalar_mixture(self):
        rt = tiny()
        vocab = features.Vocabulary(rt)
        z = torch.randn(3, 96, 7, 16, generator=torch.Generator().manual_seed(67))
        y = torch.arange(96).repeat(3, 1) % 41
        loss, winner = engine._losses(vocab, z, y)
        p, _, _, _ = rules.policy(self.choice, loss)
        scored = engine._mixtures(vocab, z, loss, p)
        for i, expert in enumerate((3, 4, 6)):
            odds = 0.5 * math.exp(float(self.pre[i, :, 0].sum() - self.pre[i, :, expert].sum()))
            for j in range(96):
                a, b = [
                    features.probabilities(z[i, j, u], vocab.table, vocab.eps) for u in (0, expert)
                ]
                q = (a.double() + b.double() * odds) / (1 + odds)
                self.assertEqual(int(scored["revisit"][1][i, j]), int(q.argmax()))
                self.assertAlmostEqual(
                    float(scored["revisit"][0][i, j]), -math.log(q[y[i, j]]), places=5
                )
                odds *= float(b[y[i, j]]) / float(a[y[i, j]])
        self.assertEqual(winner.shape, (3, 96, 7))

    def test_duplicates_against_later_guard(self):
        rng = np.random.default_rng(43820)
        pairs = [
            (str(i), rng.integers(0, 1000, 1024), rng.integers(0, 1000, 512)) for i in range(6)
        ]
        pairs[5][1][920:984] = pairs[0][2][:64]
        pairs[2][2][:64] = pairs[3][2][:64]
        pairs[4][2][:64] = pairs[4][2][90:154]
        self.assertEqual([x for x, _ in source.clean(pairs)], ["1", "5"])

    def test_full_pass_last_token_no_effect_on_choice(self):
        rt = tiny()
        vocab = features.Vocabulary(rt)
        ids = np.random.default_rng(132).integers(0, 41, (6, 4, 128))
        rows = engine.measure(rt, vocab, ids, 103)
        ids[:, 2:, -1] = (ids[:, 2:, -1] + 1) % 41
        after = engine.measure(rt, vocab, ids, 103)
        for a, b in zip(rows, after, strict=True):
            self.assertEqual(set(a["metrics"]), set(outcome.METHODS))
            for k in a.keys() - {"metrics", "options"}:
                self.assertEqual(a[k], b[k])
            for key in ("leave", "call", "write", "forced", "preview", "identity"):
                self.assertIn(a["metrics"][key], a["options"])
        with patch.object(outcome, "DRAWS", 80):
            report = outcome.report(dict(manuals=[rows], articles=[rows]), rules.THRESHOLD)
        self.assertEqual(report["new"]["targets"], 768)
        self.assertEqual(report["all"]["targets"], 2304)
        self.assertEqual(
            report["all"]["contrasts"]["revisit_over_preview"]["net"],
            report["all"]["methods"]["revisit"]["correct"]
            - report["all"]["methods"]["preview"]["correct"],
        )
        self.assertTrue(rt.restored())
        json.dumps(rows, allow_nan=False)
