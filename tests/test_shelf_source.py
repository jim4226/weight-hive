"""Synthetic tests only. No archive downloads, model files or dataset cache."""

from hashlib import sha256
from io import BytesIO
from pathlib import Path
import stat
import unittest
from unittest.mock import patch
import warnings
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

import numpy as np

from shelf import source


def numbered(start, count):
    return " ".join(map(str, range(start, start + count)))


def manual(text):
    return "Synthetic title\n***************\n\n" + text


class Numbers:
    def encode(self, text, *, add_special_tokens):
        if add_special_tokens:
            raise AssertionError("Unexpected special tokens")
        return [int(x) for x in text.split()]


def packed(rows):
    data = BytesIO()
    with ZipFile(data, "w", compression=ZIP_DEFLATED) as z:
        for name, text in rows:
            z.writestr(name, text)
    return data.getvalue()


class ShelfTests(unittest.TestCase):
    def test_only_first_eligible_contiguous_span_reaches_shelf(self):
        first, second = numbered(1, 250), numbered(500, 300)
        chosen = numbered(1000, 400) + "\n\n\n   " + numbered(1400, 130)
        text = manual(
            "**Source code:** file.py\n\n"
            + first
            + "\n\nA paragraph\nwith a network mention.\n\n"
            + second
            + "\n\nA reference to https://example.invalid\n\n"
            + chosen
            + "\n\nUntrusted data\n\n"
            + numbered(3000, 512)
        )
        self.assertEqual(list(source._spans(text)), [first, second, chosen, numbered(3000, 512)])
        np.testing.assert_array_equal(source._prefix(text, Numbers()), np.arange(1000, 1512))
        shorter = manual(first + "\n\nsecurity\n\n" + second)
        self.assertIsNone(source._prefix(shorter, Numbers()))
        with self.assertRaises(ValueError):
            list(source._spans("Missing heading\n\n" + chosen))

    def test_exclusions_are_boundaries(self):
        for term in (
            "encryption",
            "medical",
            "biology",
            "malicious",
            "HTTP",
            "socket",
            "sha256",
            "protein",
            "authentication",
            "Source code:",
            "www.example.test",
        ):
            with self.subTest(term=term):
                text = manual("1\n\nexcluded " + term + "\n\n2")
                self.assertEqual(list(source._spans(text)), ["1", "2"])

    def test_all_duplicate_owners_even_across_block_boundaries(self):
        a, b, c, d, e, f = np.arange(6 * 512).reshape(6, 512)
        b[125:189] = a[-64:]
        c[40:104] = b[300:364]
        d[-64:] = d[:64]
        f[191:254] = e[:63]
        rows = [manual(" ".join(map(str, row))) for row in (a, b, c, d, e, f)]
        rows[-1] += " " + numbered(0, 64)  # Outside the selected 512.
        kept = source._eligible(rows, Numbers())
        np.testing.assert_array_equal(kept, np.stack((e, f)).reshape(2, 4, 128))

    def test_groups_cover_exactly_the_complete_part_of_the_permutation(self):
        rows = [manual(numbered(i * 1000, 515)) for i in range(149)]
        with (
            patch.object(source, "_manuals", return_value=rows) as read,
            patch.object(source, "urlopen", side_effect=AssertionError("Unexpected download")),
        ):
            groups, count = source.select(Numbers(), Path("synthetic"))
        read.assert_called_once_with(Path("synthetic"))
        self.assertEqual(count, 149)
        self.assertEqual(groups.shape, (24, 6, 4, 128))
        self.assertEqual(groups.dtype, np.int64)
        indexes = np.random.default_rng(78731).permutation(149)[:144]
        expected = (indexes[:, None] * 1000 + np.arange(512)).reshape(24, 6, 4, 128)
        np.testing.assert_array_equal(groups, expected)
        with patch.object(source, "_manuals", return_value=rows[:143]):
            with self.assertRaisesRegex(ValueError, "144.*143"):
                source.select(Numbers())

    def test_invalid_token_ids(self):
        for bad in ([-1] * 512, [True] * 512, [1.0] * 512, [[1]] * 512, [2**63] * 512):
            with patch.object(Numbers, "encode", return_value=bad), self.assertRaises(ValueError):
                source._prefix(manual("content"), Numbers())

    def test_pinned_allowlist_order_and_read_only_listed_text(self):
        self.assertEqual(source.ALLOWED, tuple(sorted(set(source.ALLOWED))))
        self.assertEqual(len(source.ALLOWED), 216)
        encoded = ("\n".join(source.ALLOWED) + "\n").encode()
        self.assertEqual(
            sha256(encoded).hexdigest(),
            "c12e3597119e94e64a552d031c08eae1b635868ea08d214079936658d45126fe",
        )
        names = ("unit/a.txt", "unit/b.txt")
        data = packed(
            [
                (source.ROOT, b""),
                (source.ROOT + names[1], b"second"),
                (source.ROOT + "other.txt", b"\xff"),
                (source.ROOT + names[0], b"first"),
            ]
        )
        with (
            patch.object(source, "ALLOWED", names),
            patch.object(source, "ARCHIVE_SIZE", len(data)),
            patch.object(source, "ARCHIVE_SHA", sha256(data).hexdigest()),
            patch.object(Path, "open", return_value=BytesIO(data)),
        ):
            self.assertEqual(list(source._manuals(Path("synthetic"))), ["first", "second"])

    def test_unexpected_members_and_limits(self):
        name = source.ROOT + "unit.txt"
        link = ZipInfo(source.ROOT + "link.txt")
        link.external_attr = (stat.S_IFLNK | 0o777) << 16
        ok = [(name, b"manual")]
        with patch.object(source, "ALLOWED", ("unit.txt",)):
            for extra in (
                name,
                source.ROOT + "../outside.txt",
                "/root.txt",
                source.ROOT + "x.py",
                link,
            ):
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", UserWarning)
                    raw = packed(ok + [(extra, b"data")])
                with ZipFile(BytesIO(raw)) as archive, self.assertRaises(ValueError):
                    source._members(archive)
            with ZipFile(BytesIO(packed([]))) as archive, self.assertRaises(ValueError):
                source._members(archive)
            with ZipFile(BytesIO(packed(ok))) as archive:
                for limit in ("MAX_ENTRIES", "MAX_TOTAL", "MAX_MANUAL"):
                    with patch.object(source, limit, 0), self.assertRaises(ValueError):
                        source._members(archive)

    def test_offline_verification_precedes_parsing_and_bad_download_never_staged(self):
        with (
            patch.object(source, "ARCHIVE_SIZE", 3),
            patch.object(source, "ARCHIVE_SHA", sha256(b"abc").hexdigest()),
        ):
            self.assertEqual(source._verified(BytesIO(b"abc")), b"abc")
            for bad in (b"ab", b"abcd", b"def"):
                with self.assertRaises(ValueError):
                    source._verified(BytesIO(bad))
        with (
            patch.object(Path, "exists", return_value=True),
            patch.object(Path, "open", side_effect=lambda *args: BytesIO(b"bad")),
            patch.object(source, "urlopen") as download,
            patch.object(source, "ZipFile") as parse,
        ):
            with self.assertRaises(ValueError):
                source.prepare(Path("synthetic"))
            with self.assertRaises(ValueError):
                source.select(Numbers(), Path("synthetic"))
            download.assert_not_called()
            parse.assert_not_called()
        with (
            patch.object(Path, "exists", return_value=False),
            patch.object(source, "urlopen", return_value=BytesIO(b"bad")) as download,
            patch.object(source, "NamedTemporaryFile") as stage,
            self.assertRaises(ValueError),
        ):
            source.prepare(Path("synthetic"))
        download.assert_called_once_with(source.SOURCE, timeout=90)
        stage.assert_not_called()


if __name__ == "__main__":
    unittest.main()
