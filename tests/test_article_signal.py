"""Check the memory distribution and causal feature boundary."""

import unittest
from types import SimpleNamespace

import torch
from torch.nn import functional as f

from articles import features, signal


class TestSignal(unittest.TestCase):
    def setUp(self):
        g = torch.Generator().manual_seed(110)
        self.r = torch.randn((12, 9), generator=g, dtype=torch.double)
        self.z = torch.randn((12, 20), generator=g, dtype=torch.double)
        self.previous = torch.randn((29, 9), generator=g, dtype=torch.double)
        self.target = torch.randint(18, (12,), generator=g)
        # Repeats are common in a real article.
        self.words = torch.randint(13, (29,), generator=g)
        self.vocab = SimpleNamespace(
            table=torch.randn((18, 9), generator=g, dtype=torch.double), eps=1e-6
        )

    def read(self, target=None, delta=None):
        return signal.observe(
            self.r,
            self.z,
            self.previous,
            self.words,
            self.vocab,
            self.target if target is None else target,
            delta=delta,
        )

    def test_target_does_not_change_routes(self):
        s = self.read()
        t = self.read((self.target + 1) % 18)
        self.assertEqual(s.signals.shape, (12, len(signal.COLUMNS)))
        for key in ("weight", "earlier", "top", "peak", "signals", "ids"):
            torch.testing.assert_close(getattr(s, key), getattr(t, key), rtol=0, atol=0)
        self.assertFalse(torch.equal(s.loss, t.loss))

    def test_sparse_blend_matches_full_vocabulary(self):
        weights = torch.softmax(
            signal.BETA * f.normalize(self.r, dim=1) @ f.normalize(self.previous, dim=1).T, dim=1
        )
        p = weights @ f.one_hot(self.words, 18).double()
        for amount in (0.0, 0.1, torch.linspace(1e-4, 0.9999, 12, dtype=torch.double)):
            m = torch.as_tensor(amount, dtype=torch.double).expand(12)[:, None]
            for delta in (0.0, 0.3 * self.previous[:12]):
                record = self.read(delta=delta)
                pred = features.probabilities(self.r + delta, self.vocab.table, self.vocab.eps)
                full = p * m + (1 - m) * pred
                got, top = signal.blend(record, amount)
                truth = -full.gather(1, self.target[:, None]).flatten().log()
                torch.testing.assert_close(top, full.argmax(1))
                torch.testing.assert_close(got, truth, rtol=1e-10, atol=1e-10)
                torch.testing.assert_close(
                    record.memory, p.gather(1, self.target[:, None]).flatten()
                )

    def test_empty_support_and_bad_amount(self):
        r = self.read(torch.full((12,), 17))
        self.assertTrue((r.memory == 0).all())
        for mass in (-0.01, 1.0, float("nan")):
            with self.assertRaises(ValueError):
                signal.blend(r, mass)
        # No matching key. The cache can only reduce the probability.
        loss, _ = signal.blend(r, 0.5)
        torch.testing.assert_close(loss - r.loss, torch.full_like(loss, 2).log())

    def test_only_previous_token_ids_enter_the_cache(self):
        raw = features.Features(
            self.r.view(2, 2, 3, -1), self.z.view(2, 2, 3, -1), self.target.view(2, 2, -1), self.r
        )
        records = signal.collect(raw, 1, self.vocab)
        for i, row in enumerate(records):
            self.assertEqual(row.ids.tolist(), torch.unique(raw.target[i, 0]).tolist())
        loss, top = signal.mix(records, torch.full((2, 3), 0.1))
        self.assertEqual(loss.shape, top.shape)
        with self.assertRaises(ValueError):
            signal.collect(raw, 0, self.vocab)


if __name__ == "__main__":
    unittest.main()
