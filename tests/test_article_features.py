"""Autograd, temporal alignment, and context controls for the interleaved test."""

import unittest
from types import SimpleNamespace

import numpy as np
import torch

from articles.features import Vocabulary, capture, extract, gradient, normalize


class Dummy(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.proj = torch.nn.Identity()
        self.norm = torch.nn.Identity()
        self.norm.weight = torch.ones(3)
        self.layers = [SimpleNamespace(mlp=SimpleNamespace(down_proj=self.proj))]

    def forward(self, input_ids, use_cache):
        features = input_ids.double().unsqueeze(-1)
        z = self.proj(features.expand(-1, -1, 3))
        if z.min() < 0:
            raise RuntimeError("Bad input")
        return self.norm(z.cumsum(1))


class TestArticles(unittest.TestCase):
    def test_gradient(self):
        g = torch.Generator().manual_seed(6745)
        r = torch.randn((26, 12), generator=g, dtype=torch.double, requires_grad=True)
        w = torch.randn((48, 12), generator=g, dtype=torch.double)
        t = torch.randint(48, (26,), generator=g)
        objective = torch.log_softmax(normalize(r, 1e-6) @ w.T, 1)[torch.arange(26), t].sum()
        (expected,) = torch.autograd.grad(objective, r)
        torch.testing.assert_close(
            gradient(r.detach(), w, 1e-6, t), expected, rtol=1e-11, atol=1e-13
        )

    def test_instruction_boundary(self):
        c = Dummy()
        core = SimpleNamespace(
            dev="cpu",
            eps=1e-6,
            pace=lambda: None,
            core=c,
            tokenizer=SimpleNamespace(get_vocab=lambda: {"start": 1, "end": 7}),
            model=SimpleNamespace(lm_head=SimpleNamespace(weight=torch.randn(8, 3))),
        )
        terms = Vocabulary(core)
        x = np.ones((4, 4, 128), dtype=int)
        x[0, 2, 32] = 7
        out = capture(core, x, terms)
        self.assertEqual(out.target[0, 2, 0], 1)
        self.assertEqual(out.residual[0, 2, 0, 0], 32)
        self.assertEqual(out.retained[0, 2, 0, 0], 288)
        self.assertEqual(out.residual[0, 2, 1, 0], 39)
        self.assertEqual(out.inputs[0, 2, 1, 0], 7)
        self.assertEqual(out.residual[0, 2, -1, 0], 133)
        self.assertEqual(out.target.numel(), 4 * 4 * 96)
        with self.assertRaises(ValueError):
            terms.indices(torch.tensor([2, 6]))
        with self.assertRaises(ValueError):
            capture(core, x[:, :2], terms)

    def test_hooks_removed_even_on_error(self):
        c = Dummy()
        with self.assertRaises(RuntimeError):
            extract(c, -torch.ones(3, 2))
        self.assertFalse(c.norm._forward_pre_hooks)
        self.assertFalse(c.proj._forward_pre_hooks)
