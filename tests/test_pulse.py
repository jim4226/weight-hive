"""Checks that do not open the benchmark or require a GPU."""

import math
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch
import torch.nn.functional as F

from articles import features
from pulse import engine, memory as mem, outcome, source

if __package__:
    from .test_blind_reuse import tiny
else:
    from test_blind_reuse import tiny


class Updates(unittest.TestCase):
    def setUp(self):
        g = torch.Generator().manual_seed(91)

        def v(*shape):
            return torch.randn(*shape, generator=g, dtype=torch.float64)

        self.vocab = SimpleNamespace(table=v(23, 7) * 0.5, eps=1e-6)
        self.z = v(2, 4, 103, 19)
        self.r = v(2, 4, 103, 7)
        self.y = torch.randint(23, (2, 4, 103), generator=g)
        self.h = engine.warm(self.z, self.r, self.y, self.vocab)
        self.z1 = self.z[:, :, 96]
        self.r1 = self.r[:, :, 96]
        self.label = self.y[:, :, 96]
        self.mass = torch.zeros(3, 2, 4, dtype=torch.double)
        self.start = self.h.banks()[1]

    def forecast(self):
        return mem.predict(
            self.h.banks(), self.start, self.h, self.z1, self.r1, self.mass, self.vocab
        )

    def test_scales_and_predictions_against_direct_merge(self):
        write, call, _ = self.h.banks()
        result = self.forecast()
        for b in range(2):
            delta = write.dense(b)
            torch.testing.assert_close(result.raw[1, b], self.r1[b] + self.z1[b] @ delta.T)
            for lane in range(4):
                for position, offset in zip((2, 5, 6, 7), range(4)):
                    correction = call.dense(b, (lane + offset) % 4)
                    torch.testing.assert_close(
                        correction.norm(), delta.norm(), rtol=1e-10, atol=1e-12
                    )
                    torch.testing.assert_close(
                        result.raw[position, b, lane],
                        self.r1[b, lane] + correction @ self.z1[b, lane],
                    )
        for k in (3, 4):
            torch.testing.assert_close(result.raw[k], result.raw[2])
        torch.testing.assert_close(
            result.log_probs.exp().sum(-1), torch.ones(13, 2, 4, dtype=torch.double)
        )

    def test_adapted_gradients_against_autograd(self):
        pred = self.forecast()
        _, _, g = pred.observe(self.label, self.vocab)
        x = pred.raw[:3].detach().clone().requires_grad_()
        logits = features.normalize(x, self.vocab.eps) @ self.vocab.table.T
        score = (
            F.log_softmax(logits, dim=-1)
            .gather(-1, self.label[None, :, :, None].expand(3, -1, -1, 1))
            .sum()
        )
        (expected,) = torch.autograd.grad(score, x)
        torch.testing.assert_close(g, expected, rtol=1e-12, atol=1e-12)
        self.assertFalse(torch.equal(g[1], g[2]))

    def test_feedback_delay_and_no_other_lanes_in_call(self):
        other = self.label.clone()
        other[:, 0] = (other[:, 0] + 1) % 23
        states = []
        for y in (self.label, other):
            h = engine.warm(self.z, self.r, self.y, self.vocab)
            mass = self.mass.clone()
            out = []
            stats = engine.new_stats(2, "cpu")
            engine.tick(
                h.banks(),
                self.start,
                h,
                self.z1,
                self.r1,
                y,
                mass,
                torch.arange(4)[None].expand(2, -1),
                self.vocab,
                stats,
                probe=out.append,
            )
            self.assertTrue(torch.equal(stats["table"][:, 2], stats["table"][:, -1]))
            self.assertTrue(torch.equal(stats["table"][:, 0], stats["table"][:, -2]))
            states.append((out[0], h.banks()))
        (a, (u, p, _)), (b, (v, q, _)) = states
        self.assertTrue(torch.equal(a.log_probs, b.log_probs))
        self.assertFalse(torch.equal(u.dense(0), v.dense(0)))
        self.assertFalse(torch.equal(p.dense(0, 0), q.dense(0, 0)))
        for i in (1, 2, 3):
            self.assertTrue(torch.equal(p.dense(0, i), q.dense(0, i)))

    def test_cache_same_token_more_than_once(self):
        self.h.tokens.fill_(7)
        out = self.forecast()
        expected = out.probs[:3:2] * (1 - mem.CACHE_MASS)
        expected[..., 7] += mem.CACHE_MASS
        torch.testing.assert_close(out.log_probs[8:10].exp(), expected, atol=1e-12, rtol=1e-12)

    def test_initial_profile_stays_fixed_and_mixture_identity(self):
        before = self.start.dense(0, 2).clone()
        stats = engine.new_stats(2, "cpu")
        for i in range(96, 103):
            engine.tick(
                self.h.banks(),
                self.start,
                self.h,
                self.z[:, :, i],
                self.r[:, :, i],
                self.y[:, :, i],
                self.mass,
                (torch.arange(4)[None] + 1).repeat(2, 1) % 4,
                self.vocab,
                stats,
            )
        self.assertTrue(torch.equal(stats["table"][:, 5], stats["table"][:, -1]))
        self.assertTrue(torch.equal(before, self.start.dense(0, 2)))
        self.assertFalse(torch.equal(before, self.h.banks()[1].dense(0, 2)))
        self.assertFalse(torch.equal(self.h.own, self.h.fixed_gradient))
        expected = (math.log(3) - self.mass.logsumexp(0)).sum(1)
        torch.testing.assert_close(expected, stats["table"][:, 11, 0])


class RollingStudy(unittest.TestCase):
    def setUp(self):
        self.rt = tiny()
        self.rt.weight = self.rt.core.layers[-1].mlp.down_proj.weight
        self.vocab = features.Vocabulary(self.rt)
        self.data = np.random.default_rng(901).integers(0, 41, (2, 4, 4, 128))

    def test_rollout_and_report(self):
        rec = engine.measure(self.rt, self.vocab, self.data)
        self.assertEqual(len(rec["checks"]), 12)
        self.assertTrue(self.rt.restored())
        for _, _, _, diff, gap, same in rec["checks"]:
            self.assertTrue(diff < 1e-5 and gap < 2e-5 and same)
        for record in rec["rows"]:
            base = record["metrics"]["base"][1]
            for _, hits, good, bad in record["metrics"].values():
                self.assertEqual(hits, base + good - bad)
            for a in record["actions"]:
                self.assertEqual(sum(a), 288)
        rows = [dict(reset=r, full=t) for r, t in zip(rec["rows"][:2], rec["rows"][2:])]
        with patch.object(outcome, "DRAWS", 80):
            report = outcome.report({k: rows for k in outcome.DOMAINS})
        self.assertEqual(report["full"]["all"]["targets"], 4 * 1152)

    def test_unseen_tokens_cannot_change_first_forecast_or_lookup(self):
        altered = self.data.copy()
        altered[:, :, 1, 32:] = (altered[:, :, 1, 32:] + 12) % 41
        trials = []
        for seq in (self.data, altered):
            z, r, y, route, _ = engine.inputs(self.rt, self.vocab, seq)
            h = engine.warm(z, r, y, self.vocab)
            banks = h.banks()
            pred = mem.predict(
                banks, banks[1], h, z[:, :, 96], r[:, :, 96], torch.zeros(3, 4, 4), self.vocab
            )
            trials.append((pred.log_probs, route))
        self.assertTrue(torch.equal(trials[0][0], trials[1][0]))
        self.assertTrue(torch.equal(trials[0][1], trials[1][1]))

    def test_range_and_earlier_duplicate_filter(self):
        self.assertEqual(source.START, 3 * 512)
        a = np.arange(512, dtype=np.int32)
        b = a.copy() + 20000
        c = b.copy() + 6000
        b[80:144] = a[:64]
        pairs = [("manuals", a, b), ("articles", a, c)]
        self.assertEqual([k for k, x in source.clean(pairs)], ["articles"])
        with self.assertRaises(ValueError):
            source.select(None, 0)
