"""Small CPU reference for adapting the model and blending a separate cache."""

import unittest
from types import SimpleNamespace

import torch
from torch.nn import functional as F

from articles import adapt as alg
from articles import features


class Adaptive(unittest.TestCase):
    def setUp(self):
        gen = torch.Generator().manual_seed(41056)
        self.y = torch.randint(11, (4, 4, 13), generator=gen)
        self.r = torch.randn((4, 4, 13, 5), generator=gen, dtype=torch.double)
        self.z = torch.randn((4, 4, 13, 8), generator=gen, dtype=torch.double)
        self.table = torch.randn((11, 5), generator=gen, dtype=torch.double)
        self.vocab = SimpleNamespace(eps=1e-6, table=self.table)
        self.f = features.Features(self.r, self.z, self.y, self.r)
        self.g = features.gradients(self.f, self.vocab, limit=7)

    def test_dense_receives_the_same_delta_as_local_tools(self):
        for kind in ("unit", "raw", "center"):
            for block in (1, 2, 3):
                upd = alg.at(self.f, self.g, block, kind)
                strength = 0.12
                dense = upd.dense(strength)
                changes = upd.proposals(self.z[:, block]) * strength
                expected = self.z[:, block] @ dense.transpose(1, 2)
                torch.testing.assert_close(expected, alg.own(changes))
                torch.testing.assert_close(self.z[:, block] @ dense.sum(0).T, changes.sum(1))
                for i in range(4):
                    torch.testing.assert_close(changes[:, i], self.z[:, block] @ dense[i].T)
                if kind == "center":
                    key = F.normalize(alg.history(self.z, block), dim=-1).mean(1)
                    torch.testing.assert_close(
                        dense @ key.unsqueeze(-1), torch.zeros(4, 5, 1, dtype=torch.double)
                    )

    def test_no_feedback_from_current_or_later_text(self):
        for block in (1, 2, 3):
            delta = alg.at(self.f, self.g, block, "center").dense(0.25)
            z, r, y = self.z.clone(), self.r.clone(), self.y.clone()
            z[:, block:] = 47
            r[:, block:] = -31
            y[:, block:] = 0
            other = features.Features(r, z, y, r)
            later = features.gradients(other, self.vocab, limit=7)
            torch.testing.assert_close(alg.at(other, later, block, "center").dense(0.25), delta)
        with self.assertRaises(ValueError):
            alg.at(self.f, self.g, 0, "unit")

    def test_caching_repeated_tokens_with_ragged_batches(self):
        r = self.r[:, 2]
        y = self.y[:, 2]
        past = alg.history(self.r, 2)
        tokens = alg.history(self.y, 2)
        sim = F.normalize(r, dim=-1) @ F.normalize(past, dim=-1).transpose(-2, -1)
        weights = torch.softmax(sim * 12, dim=-1)
        cache = weights @ F.one_hot(tokens, 11).double()
        target = cache.gather(2, y[:, :, None]).squeeze(-1)
        torch.testing.assert_close(alg.cache_mass(r, y, past, tokens, 12), target)
        before = features.probabilities(r, self.table, 1e-6)
        expected = 0.75 * before + 0.25 * cache
        for limit in (1, 5, 13, 24, 39, 150):
            loss, top = alg.measures(
                r, y, self.vocab, extra=(tokens, weights, 0.25), max_tokens=limit
            )
            torch.testing.assert_close(top, expected.argmax(2))
            torch.testing.assert_close(loss, -expected.gather(2, y[:, :, None]).squeeze(-1).log())

    def test_invalid_update(self):
        with self.assertRaises(ValueError):
            alg.at(self.f, self.g, 1, "none")
        with self.assertRaises(ValueError):
            alg.own(torch.zeros(3, 4, 13, 5))


if __name__ == "__main__":
    unittest.main()
