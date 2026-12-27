"""Synthetic GoEmotions fixtures only. No network or local dataset required."""

import csv
import hashlib
import io
import unittest
from collections import defaultdict
from dataclasses import FrozenInstanceError, replace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from perspective import data

CLASSES = [chr(97 + i) for i in range(26)] + ["aa", "ab"]


def rating(who, choices=(0,), *, source="abc", text="Sample input", unclear=False):
    bits = [int(i in choices) for i in range(28)]
    return [text, source, "", "", "", "", "", who, unclear, *bits]


def fixture(rows, classes=CLASSES):
    out = io.StringIO(newline="")
    csv.writer(out).writerows([[*data.HEADER, *classes], *rows])
    out.seek(0)
    return out


def selected(rows, minimum=1):
    texts, votes = {}, defaultdict(dict)
    data.read_csv(fixture(rows), texts, votes)
    n, groups = data.partition(texts, votes, minimum)
    return n, [row for group in groups.values() for row in group]


class ReaderDataTest(unittest.TestCase):
    def test_single_choices_conflicts_and_dense_ordinals(self):
        rows = [
            rating(12, (27,)),
            rating(12, (27,)),
            rating(4, (3,)),
            rating(9, (0,)),
            rating(9, (1,)),
            rating(9, (0,)),
            rating(2, (0, 12)),
            rating(3, ()),
            rating(6, unclear=True),
            rating(12, (4, 5)),
            rating(4, (), unclear=True),
        ]
        expected = selected(rows)
        self.assertEqual(selected(reversed(rows)), expected)
        n, items = expected
        self.assertEqual((n, len(items)), (2, 1))
        self.assertEqual(items[0].votes, ((0, 3), (1, 27)))
        self.assertEqual(selected([rating(2), rating(2)]), (0, []))
        with self.assertRaises(FrozenInstanceError):
            items[0].text = ""

    def test_duplicate_text_even_when_one_copy_has_no_eligible_ratings(self):
        self.assertEqual(data.normalized("Straße___Ａ! ②"), "strasse a 2")
        rows = [rating(w, text="Straße___Ａ! ②") for w in (8, 10)]
        rows.append(rating(4, (), source="other", text="strasse A/2", unclear=True))
        rows.extend(rating(w, source="keep", text="Two,\nlines!") for w in (8, 10))
        n, items = selected(rows)
        self.assertEqual((n, len(items), items[0].text), (2, 1, "Two,\nlines!"))

    def test_thresholds_iterate_until_stable(self):
        # Dropping the last reader orphans d and then makes the third reader ineligible.
        assignments = {"a": [1, 2], "b": [1, 2], "c": [2, 3], "d": [3, 4], "e": [4]}
        rows = [rating(w, source=k, text=k) for k, readers in assignments.items() for w in readers]
        n, items = selected(rows, minimum=2)
        self.assertEqual(n, 2)
        self.assertEqual({item.text for item in items}, {"a", "b"})

    def test_bad_schema_fields_and_id_collisions(self):
        cases = [rating(1)[:-1], rating(1) + [0]]
        for field, bad in ((0, "  "), (1, ""), (7, "-1"), (7, "01"), (8, "?"), (12, 2)):
            row = rating(1)
            row[field] = bad
            cases.append(row)
        for i, row in enumerate(cases):
            with self.subTest(case=i), self.assertRaises(ValueError):
                selected([row])
        with self.assertRaises(ValueError):
            selected([rating(1), rating(2, text="Changed", unclear=True)])
        with self.assertRaises(ValueError):
            data.read_csv(fixture([], ["x"] * 28), {}, {})

    def test_boundary_bits_and_fingerprint(self):
        for i, cut in enumerate((45, 70, 80)):
            first = (cut * 2**64 + 99) // 100
            self.assertEqual(data.stage(f"{first - 1:016x}" + "f" * 48), data.STAGES[i])
            self.assertEqual(data.stage(f"{first:016x}" + "0" * 48), data.STAGES[i + 1])
        one = data.Item("line\none", "0" * 64, ((0, 0), (1, 1)))
        for change in ({"key": "f" * 64}, {"text": "line one"}, {"votes": ((0, 1), (1, 0))}):
            other = replace(one, **change)
            self.assertNotEqual(data.fingerprint([one]), data.fingerprint([other]))
            self.assertNotEqual(data.fingerprint([one, other]), data.fingerprint([other, one]))

    def test_pinned_download_split_and_offline_recheck(self):
        name = "synthetic.csv"
        rows = [rating(w, source=f"x{i}", text=f"row {i}") for i in range(200) for w in (40, 12)]
        payload = fixture(rows).getvalue().encode()
        files = {name: (len(payload), hashlib.sha256(payload).hexdigest())}

        def response(content):
            stream = io.BytesIO(content)
            stream.status = 200
            stream.geturl = lambda: data.URL + name
            return stream

        with (
            TemporaryDirectory() as tmp,
            patch.object(data, "FILES", files),
            patch.object(data, "urlopen") as fetch,
        ):
            root = Path(tmp)
            for invalid in (payload[:-1], payload + b"!", b"!" + payload[1:]):
                fetch.return_value = response(invalid)
                with self.assertRaises(ValueError):
                    data.prepare(root)
                self.assertFalse((root / name).exists())
            fetch.return_value = response(payload)
            data.prepare(root)
            fetch.reset_mock()
            data.prepare(root)
            labels, n, groups = data.load(root)
            self.assertEqual((labels, n), (tuple(CLASSES), 2))
            expected = {k: [] for k in data.STAGES}
            for i in range(200):
                key = hashlib.sha256(f"wh-perspective-1:x{i}".encode()).digest()
                t = int.from_bytes(key[:8], "big") / 2**64
                k = (
                    "fit"
                    if t < 0.45
                    else "feedback"
                    if t < 0.70
                    else "tune"
                    if t < 0.80
                    else "test"
                )
                expected[k].append(key.hex())
            for name_part, items in groups.items():
                self.assertEqual([x.key for x in items], sorted(expected[name_part]))
            (root / name).write_bytes(b"invalid")
            with self.assertRaises(ValueError):
                data.load(root)
            with self.assertRaises(ValueError):
                data.prepare(root)
            fetch.assert_not_called()


if __name__ == "__main__":
    unittest.main()
