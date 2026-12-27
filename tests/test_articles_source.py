"""Synthetic article boundaries and duplicate checks, with no download or model."""

from hashlib import sha256
from io import BytesIO
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np

from articles import source


class SyntheticTokenizer:
    def encode(self, text, *, add_special_tokens):
        if add_special_tokens:
            raise ValueError("Special tokens are forbidden")
        return [int(s) for s in text.split()]


def body(start, count=512):
    return " ".join(map(str, range(start, start + count)))


class ArticleSourceTest(unittest.TestCase):
    def test_sections_are_omitted_and_short_articles_never_join(self):
        rows = [
            " = A = \n",
            body(0, 200),
            " = = Section = = ",
            "",
            body(200, 312),
            " = B = ",
            body(1000, 511),
            " = C = ",
            body(2000, 1),
        ]
        expected = ("a", body(0, 200) + "\n\n" + body(200, 312))
        self.assertEqual(list(source._articles(rows))[0], expected)
        result = source._eligible(rows, SyntheticTokenizer())
        self.assertEqual(len(result), 1)
        np.testing.assert_array_equal(result[0], np.arange(512).reshape(4, 128))

    def test_reject_unknown_boundaries(self):
        for rows in (["orphan"], ["= A =", "text", "= B = =", "text"]):
            with self.subTest(rows=rows), self.assertRaises(ValueError):
                list(source._articles(rows))

    def test_remove_all_owners_of_repeated_titles_and_windows(self):
        rows = [
            "= Ａ-b =",
            body(0),
            "= a_B =",
            body(1000),
            "= C =",
            body(2000),
            "= D =",
            body(3000, 384) + " " + body(2007, 128),
            "= E =",
            body(4000, 384) + " " + body(4000, 128),
            "= F =",
            body(5000, 513),
        ]
        result = source._eligible(rows, SyntheticTokenizer())
        self.assertEqual(len(result), 1)
        np.testing.assert_array_equal(result[0].ravel(), np.arange(5000, 5512))

    def test_deterministic_sampling_without_replacement(self):
        rows = [part for i in range(450) for part in (f"= {i} =", body(1000 * i))]
        with patch.object(source, "_rows", return_value=rows):
            cal, test, count = source.select(SyntheticTokenizer())
        self.assertEqual(count, 450)
        self.assertEqual(cal.shape, (64, 4, 128))
        self.assertEqual(test.shape, (384, 4, 128))
        self.assertEqual(cal.dtype, np.int64)
        self.assertEqual(test.dtype, np.int64)
        drawn = np.concatenate((cal, test))[:, 0, 0] // 1000
        self.assertEqual(len(set(drawn)), 448)
        expected = np.random.default_rng(290471).choice(count, 448, replace=False)
        np.testing.assert_array_equal(drawn, expected)
        with patch.object(source, "_rows", return_value=rows[:2]), self.assertRaises(ValueError):
            source.select(SyntheticTokenizer())

    def test_reject_invalid_bytes_and_refuse_to_replace_a_bad_cache(self):
        with (
            patch.object(source, "ARCHIVE_SIZE", 3),
            patch.object(source, "ARCHIVE_SHA", sha256(b"abc").hexdigest()),
        ):
            self.assertEqual(source._verified(BytesIO(b"abc")), b"abc")
            for data in (b"ab", b"abcx", b"xyz"):
                with self.subTest(size=len(data)), self.assertRaises(ValueError):
                    source._verified(BytesIO(data))
        with (
            patch.object(Path, "exists", return_value=True),
            patch.object(Path, "open", return_value=BytesIO(b"bad")),
            patch.object(source, "urlopen") as download,
            self.assertRaises(ValueError),
        ):
            source.prepare()
        download.assert_not_called()

    def test_invalid_download_never_staged(self):
        with (
            patch.object(Path, "exists", return_value=False),
            patch.object(source, "urlopen", return_value=BytesIO(b"bad")) as download,
            patch.object(source, "NamedTemporaryFile") as stage,
            self.assertRaises(ValueError),
        ):
            source.prepare()
        self.assertIn("/train-", download.call_args.args[0])
        stage.assert_not_called()
