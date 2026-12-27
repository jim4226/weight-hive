"""Prefix-only routing features on synthetic token sequences and residuals."""

from collections import Counter
import unittest

import numpy as np

from blind import signals


class BlindSignalTests(unittest.TestCase):
    def test_named_values(self):
        self.assertEqual(signals.COLUMNS, ("lexical", "activation", "coverage", "bigram", "peak"))
        past = np.eye(2).repeat(128, axis=0)
        query = np.tile([1.0, 0.0], (32, 1))
        summary = signals.prepare(np.tile([0, 1], 128), past)
        values = signals.extract(summary, np.tile([0, 2], 16), query)
        self.assertEqual(values.shape, (5,))
        self.assertEqual(values.dtype, np.float64)
        np.testing.assert_allclose(values, [0.5, 1 / np.sqrt(2), 0.5, 0.0, 1.0], atol=1e-14)

    def test_sparse_counts_and_changing_row_scales(self):
        rng = np.random.default_rng(2935)
        # IDs would collide if they had been converted to a floating-point key.
        history = rng.integers(10, size=256) + 2**62
        ids = rng.integers(14, size=32) + 2**62
        h, q = rng.normal(size=(256, 9)), rng.normal(size=(32, 9))
        x, y = Counter(history), Counter(ids)
        dot = sum(x[k] * y[k] for k in x)
        length = np.sqrt(sum(v * v for v in x.values()) * sum(v * v for v in y.values()))
        pairs = {(history[i], history[i + 1]) for i in range(255) if i != 127}
        hits = sum((a, b) in pairs for a, b in zip(ids, ids[1:]))

        def direction(a):
            rows = a / np.linalg.norm(a, axis=1, keepdims=True)
            return rows.sum(0) / np.linalg.norm(rows.sum(0))

        mean = direction(q)
        expected = [
            dot / length,
            direction(h) @ mean,
            len(x.keys() & y.keys()) / len(y),
            hits / 31,
            max(direction(chunk) @ mean for chunk in np.split(h, 8)),
        ]
        h *= np.logspace(-250, 250, 256)[:, None]
        q *= np.logspace(250, -250, 32)[:, None]
        with np.errstate(invalid="raise", divide="raise", over="raise"):
            actual = signals.extract(signals.prepare(history, h), ids, q)
        np.testing.assert_allclose(actual, expected, atol=1e-14, rtol=1e-14)

    def test_adjacent_pairs_skip_the_reset_and_allow_repeated_hits(self):
        summary = signals.prepare(np.arange(256), np.ones((256, 1)))
        query = -np.ones((32, 1))
        miss = signals.extract(summary, np.tile([127, 128], 16), query)
        hit = signals.extract(summary, np.tile([126, 127], 16), query)
        self.assertEqual(miss[3], 0)
        self.assertEqual(hit[3], 16 / 31)
        self.assertEqual(hit[1], -1)
        self.assertEqual(hit[4], -1)

    def test_zero_direction_and_no_overlap(self):
        history = np.tile(np.array([[1, 0], [-1, 0]]), (128, 1))
        summary = signals.prepare(np.arange(256), history)
        for x in (np.zeros((32, 2)), np.ones((32, 2))):
            result = signals.extract(summary, np.arange(300, 332), x)
            np.testing.assert_array_equal(result, np.zeros(5))

    def test_storage_is_private_to_the_summary(self):
        ids, hidden = np.arange(256), np.ones((256, 896), dtype=np.float32)
        summary = signals.prepare(ids, hidden)
        self.assertEqual(signals.state_bytes(summary), 72672)
        for value in vars(summary).values():
            self.assertFalse(value.flags.writeable)
            self.assertFalse(np.shares_memory(value, ids))
            self.assertFalse(np.shares_memory(value, hidden))
        before = signals.extract(summary, ids[:32], hidden[:32])
        ids[:] = -1
        hidden[:] = np.nan
        after = signals.extract(summary, np.arange(32), np.ones((32, 896)))
        np.testing.assert_array_equal(after, before)
        repeated = signals.prepare(np.zeros(256, int), np.ones((256, 8)))
        self.assertEqual(signals.state_bytes(repeated), 16 + 16 + 9 * 8 * 8)

    def test_reject_future_tokens_misalignment_and_invalid_values(self):
        summary = signals.prepare(np.arange(256), np.ones((256, 3)))
        for n, fn in ((256, signals.prepare), (32, lambda i, x: signals.extract(summary, i, x))):
            ids, x = np.arange(n), np.ones((n, 3))
            for bad, hidden in (
                (np.arange(n + 1), np.ones((n + 1, 3))),
                (ids, np.ones((n + 1, 3))),
                (ids[:-1], x),
                (ids, x[:, :0]),
                (ids[None], x),
                (ids, x[None]),
                (-ids, x),
                (ids.astype(bool), x),
                (ids.astype(float), x),
                (np.full(n, 2**63, dtype=np.uint64), x),
                (ids, x.astype(complex)),
                (ids, x * np.nan),
                (ids, x * np.inf),
            ):
                with self.subTest(n=n, shape=bad.shape), self.assertRaises(ValueError):
                    fn(bad, hidden)
        with self.assertRaises(ValueError):
            signals.extract(summary, np.arange(32), np.ones((32, 4)))


if __name__ == "__main__":
    unittest.main()
