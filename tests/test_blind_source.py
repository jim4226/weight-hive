"""Reconstruct both article selections using synthetic ordinals only."""

from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np

from articles import source as original
from blind import source


def examples():
    return np.arange(602 * 512, dtype=np.int64).reshape(602, 4, 128)


class BlindSourceTests(unittest.TestCase):
    def test_exact_prior_sample_and_shuffled_complement(self):
        # Match the original selector on the same eligible set, independently
        # of the new loader's index arithmetic.
        articles, rows, tokenizer = examples(), object(), object()
        path = Path("synthetic")
        with (
            patch.object(original, "_rows", return_value=rows) as read,
            patch.object(original, "_eligible", return_value=list(articles)) as eligible,
        ):
            development, held = source.select(tokenizer, path)
            read.assert_called_once_with(path)
            eligible.assert_called_once_with(rows, tokenizer)
            old_dev, old_eval, count = original.select(tokenizer, path)
            again = source.select(tokenizer, path)
        self.assertEqual(count, 602)
        self.assertEqual(development.shape, (32, 2, 4, 128))
        self.assertEqual(held.shape, (77, 2, 4, 128))
        self.assertEqual(development.dtype, np.int64)
        self.assertEqual(held.dtype, np.int64)
        np.testing.assert_array_equal(development.reshape(64, 4, 128), old_dev)
        old = np.concatenate([old_dev, old_eval])[:, 0, 0] // 512
        np.testing.assert_array_equal(
            old, np.random.default_rng(290471).choice(602, 448, replace=False)
        )
        unused = sorted(set(range(602)) - set(old))
        expected = np.random.default_rng(510413).permutation(unused)
        np.testing.assert_array_equal(held, articles[expected].reshape(77, 2, 4, 128))
        self.assertEqual(set(old) & set(expected), set())
        np.testing.assert_array_equal(np.sort(np.r_[old, expected]), np.arange(602))
        for x, y in zip((development, held), again):
            np.testing.assert_array_equal(x, y)

    def test_fail_closed_on_different_draw_or_population(self):
        for n in (448, 600, 601, 603):
            with self.subTest(n=n), self.assertRaises(ValueError):
                source._indices(n)
        for module, key in (
            (source, "SEED"),
            (original, "SEED"),
            (original, "EVALUATION"),
            (original, "CALIBRATION"),
            (original, "WIDTH"),
            (original, "BLOCKS"),
        ):
            with patch.object(module, key, getattr(module, key) + 1), self.assertRaises(ValueError):
                source._indices(602)
        for pin in ("DEV_SHA", "PRIOR_SHA", "EVAL_SHA"):
            with (
                patch.object(source, pin, "0" * 64),
                self.assertRaisesRegex(ValueError, "sampling"),
            ):
                source._indices(602)

    def test_reject_invalid_tokens(self):
        values = examples()
        for bad in (values[:, :, :-1], values.astype(float), -values):
            with (
                patch.object(original, "_rows", return_value=None),
                patch.object(original, "_eligible", return_value=bad),
                self.assertRaisesRegex(ValueError, "tokens"),
            ):
                source.select(None)

    def test_original_verification_error_propagates(self):
        with (
            patch.object(original, "_rows", side_effect=ValueError("Changed archive")),
            patch.object(original, "_eligible") as eligible,
            self.assertRaisesRegex(ValueError, "Changed archive"),
        ):
            source.select(None)
        eligible.assert_not_called()


if __name__ == "__main__":
    unittest.main()
