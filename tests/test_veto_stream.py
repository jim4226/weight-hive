"""Verify the streaming protocol, its forecast barrier and its aggregated audit."""

import json
from copy import deepcopy
from unittest import TestCase

import numpy as np
import torch

from articles import features
from veto import engine, online, stream
from tools import audit_veto

if __package__:
    from .test_blind_reuse import tiny
else:
    from test_blind_reuse import tiny


class Protocol(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = tiny()
        cls.vocab = features.Vocabulary(cls.model)
        cls.x = np.random.default_rng(293).integers(0, 41, (6, 4, 128))
        cls.plan = audit_veto.protocol()
        cls.example = engine.measure(cls.model, cls.vocab, cls.x, 901)

    def test_independent_likelihood_identity_and_mutations(self):
        for row in self.example:
            self.assertLess(audit_veto.validate(row, self.plan), 1e-9)
        for tag in (
            "revisit",
            "restart",
            "nearby",
            "all",
            "identity",
            "preview",
            "write",
            "call",
            "check",
        ):
            with self.subTest(method=tag), self.assertRaises(ValueError):
                r = deepcopy(self.example[0])
                r["metrics"][tag][0] += 1
                audit_veto.validate(r, self.plan)
        for k, v in (
            ("best", 0),
            ("nearest", False),
            ("extra", 101),
            ("owner", 5),
            ("start", None),
        ):
            with self.subTest(key=k), self.assertRaises(ValueError):
                audit_veto.validate(dict(self.example[1], **{k: v}), self.plan)

    def test_streaming_replay_and_unmodified_model(self):
        counts = stream.group(self.model, self.vocab, self.x, 901, self.example)
        self.assertEqual(len(counts), 3)
        for cell in counts:
            self.assertEqual(set(cell["scores"]), set(online.COLUMNS))
            self.assertLess(cell["max_gain_error"], 1e-4)
            self.assertEqual(sum(cell["branches"].values()), 0)
            for got in cell["scores"].values():
                self.assertLess(got[1], 1e-4)
                self.assertEqual(got[0], 0)
        self.assertTrue(self.model.restored())
        json.dumps(counts, allow_nan=False)

    @torch.inference_mode()
    def test_cannot_consume_a_token_without_a_forecast(self):
        pre = torch.tensor(self.x[4, 0, :32].copy())[None]
        hist = torch.tensor(self.x[:4, :2].copy()).reshape(4, 256)
        with self.assertRaises(ValueError):
            online.Feed(
                self.model, self.vocab, pre, hist, torch.tensor([0]), torch.zeros(4, 16, 48)
            )
        m = torch.randn(4, 16, 48, generator=torch.Generator().manual_seed(14)) * 0.001
        feed = online.Feed(self.model, self.vocab, pre, hist, torch.tensor([0]), m)
        v = torch.tensor([7])
        with self.assertRaises(RuntimeError):
            feed.observe(v)
        self.assertEqual(tuple(feed.forecast().shape), (1, len(online.COLUMNS)))
        with self.assertRaises(RuntimeError):
            feed.forecast()
        with self.assertRaises(ValueError):
            feed.observe(v.repeat(2))
        self.assertTrue(torch.isfinite(feed.observe(v)).all())
        with self.assertRaises(RuntimeError):
            feed.observe(v)
        self.assertEqual(feed.tick, 1)
