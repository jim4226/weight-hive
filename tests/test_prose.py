import unittest
from types import SimpleNamespace

import numpy as np
import torch

from forwarding.prose import sample, interval, measure


class ProseCheck(unittest.TestCase):
    def test_duplicate_prefixes_are_all_removed(self):
        x = [[1, 2, 3], [1, 2, 4], [5, 6, 7, 8], [9, 10, 11], [1, 2]]
        a, b, n = sample(x, 2, 2)
        self.assertEqual(n, 2)
        self.assertEqual(set(map(tuple, np.column_stack([a, b]))), {(5, 6, 7), (9, 10, 11)})
        with self.assertRaises(ValueError):
            sample(x, 3, 2)

    def test_constant_difference(self):
        self.assertEqual(set(interval(np.full(8, -1.0)).values()), {-1.0})
        with self.assertRaises(ValueError):
            interval([np.nan])

    def test_live_readout_uses_ids_and_full_valid_token_distribution(self):
        scores = torch.tensor([40.0, 2.0, 33.0, -1.0, 3.0, 59.0])
        m = SimpleNamespace(
            torch=torch,
            dev="cpu",
            pace=lambda: None,
            core=lambda input_ids, use_cache: SimpleNamespace(
                last_hidden_state=input_ids[..., None]
            ),
            model=SimpleNamespace(lm_head=lambda x: scores[None, :].repeat(len(x), 1)),
        )
        text = np.zeros((18, 3), dtype=int)
        valid = [1, 3, 4]
        targets = np.full(18, 4)
        first, mem = measure(m, text, targets, valid)
        second, _ = measure(m, text, targets, valid, mem)
        self.assertEqual(first["hits"], 18)
        np.testing.assert_allclose(second["kl"], 0, atol=1e-11)
        wanted = np.log(1 + np.exp(-1) + np.exp(-4))
        np.testing.assert_allclose(first["loss"], wanted, atol=1e-11)
        scores[4] = -2
        third, _ = measure(m, text, targets, valid, mem)
        self.assertEqual(third["hits"], 0)
        self.assertTrue((third["kl"] > 0).all())
        self.assertGreater(third["loss"].mean(), first["loss"].mean())
