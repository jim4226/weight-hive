"""No-network inference tests using a tiny Qwen2 with locally generated weights."""

from unittest import TestCase
from unittest.mock import patch

import numpy as np
import torch

from articles import adapt, features
from blind import live
from shelf import engine, place, service

if __package__:
    from .test_blind_reuse import tiny
else:
    from test_blind_reuse import tiny


class Service(TestCase):
    def setUp(self):
        self.rt = tiny()
        self.rt.weight = self.rt.core.layers[-1].mlp.down_proj.weight
        self.rt.original = self.rt.weight.detach().clone()
        self.vocab = features.Vocabulary(self.rt)
        gen = np.random.default_rng(834)
        self.support = gen.integers(0, 41, (4, 2, 128))
        self.query = gen.integers(0, 41, (4, 128))
        self.update, self.profiles = engine.learn(self.rt, self.vocab, self.support)
        self.cos = engine.inspect_prefix(self.rt, self.query[:, :32], self.profiles)[0]

    def device(self, mask, cutoff=-1):
        return service.installed(self.rt, self.update, self.profiles, mask, engine.STEP, cutoff)

    @torch.inference_mode()
    def test_all_masks_recover_the_unedited_route(self):
        ids, r, z = engine._take(self.rt, self.query)
        y = self.vocab.indices(ids[:, 32:])
        table = list(engine._subsets(r[:, 31:127], z[:, 31:127], self.update))
        for mask in range(-1, 16):
            with self.device(mask) as tool:
                got = tool.score(self.vocab, self.query[:1])
                np.testing.assert_allclose(got["cosine"], self.cos[0], atol=1e-6)
                route = int(place.routes(self.cos, -1)[0])
                self.assertEqual(got["route"], route)
                self.assertEqual(got["call"], mask >= 0 and not (mask & route))
                self.assertEqual(self.rt.restored(), mask <= 0)
                key = 0 if mask < 0 else mask | route
                loss, top = adapt.measures(table[key][:1], y[:1], self.vocab)
                np.testing.assert_allclose(got["loss"], loss[0].numpy(), atol=2e-6)
                np.testing.assert_array_equal(got["top"], top[0].numpy())
            self.assertTrue(self.rt.restored())

    def test_only_prefix_before_gate(self):
        calls = []
        cached = live._cached

        def traced(core, ids, keys, past=None):
            calls.append((ids.size(1), past is not None))
            return cached(core, ids, keys, past)

        with self.device(3, 1.0) as tool, patch.object(live, "_cached", traced):
            pending = tool.open(self.query[:1, :32])
            self.assertEqual(calls, [(32, False)])
            self.assertEqual(pending.route, 0)
            got = pending.finish(self.vocab, self.query[:1, 32:])
            self.assertEqual(calls, [(32, False), (95, True)])
            self.assertFalse(got["call"])
            with self.assertRaises(RuntimeError):
                pending.finish(self.vocab, self.query[:1, 32:])

    def test_force_abort_and_stale_cache(self):
        with self.assertRaisesRegex(RuntimeError, "explicit exit"):
            with self.device(6) as tool:
                pending = tool.open(self.query[:1, :32])
                raise RuntimeError("explicit exit")
        self.assertTrue(self.rt.restored())
        with self.assertRaises(RuntimeError):
            pending.finish(self.vocab, self.query[:1, 32:])
        with self.assertRaises(RuntimeError):
            tool.score(self.vocab, self.query[:1])

    def test_reject_nesting_and_bad_boundaries(self):
        with self.device(0) as tool:
            with self.assertRaises(RuntimeError), self.device(3):
                pass
            with self.assertRaises(ValueError):
                tool.open(self.query[:1])
            with self.assertRaises(ValueError):
                tool.score(self.vocab, self.query[:2])
        self.assertTrue(self.rt.restored())
