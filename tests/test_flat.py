"""A single matrix should reproduce the partitioned output under equal evidence."""

import unittest
from types import SimpleNamespace

import numpy as np
from hive.flat import replay, normalize
from hive.heads import Heads


class TestFlat(unittest.TestCase):
    def test_unpartitioned_model(self):
        rng = np.random.default_rng(622)
        a = normalize(rng.normal(size=(20, 14))).astype(np.float32)
        x = normalize(rng.normal(size=(384, 14))).astype(np.float32)
        y = rng.integers(16, size=384)
        query = normalize(rng.normal(size=(80, 14))).astype(np.float32)
        for m in ("trust", "confirmed"):
            bank = Heads(SimpleNamespace(prototypes=a), guard=True)
            count = 0
            for row in replay(a, x, y, query, m):
                n = row["through"]
                pred = bank.begin(x[n - 32 : n])
                right = pred == y[n - 32 : n]
                bit = right if m == "confirmed" else np.ones(32, dtype=bool)
                count += int(((pred < 16) & bit).sum())
                bank.finish(bit)
                self.assertEqual(row["correct"], int(right.sum()))
                self.assertEqual(row["retained"], count)
                if "answer" in row:
                    np.testing.assert_array_equal(row["answer"], bank.predict(query))


if __name__ == "__main__":
    unittest.main()
