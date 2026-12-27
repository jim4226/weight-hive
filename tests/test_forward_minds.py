"""Offline tests for the MInDS-14 text-only loader and stratified holdout."""

import csv
from collections import Counter
import io
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from zipfile import ZipFile

from forwarding import minds
from hive.intent_data import normalized
from scope.data import Entry


class LoaderTests(unittest.TestCase):
    def test_refuse_entire_archive_and_wrong_offsets_before_reading(self):
        with TemporaryDirectory() as folder, patch.object(minds, "urlopen") as fetch:
            response = fetch.return_value.__enter__.return_value
            for status in (200, 206):
                response.status = status
                response.headers = {"Content-Range": "bytes 0-50/100"}
                with self.assertRaises(ValueError):
                    minds.prepare(folder)
            response.read.assert_not_called()
            self.assertEqual(fetch.call_args.args[0].get_header("Range"), "bytes=261-469793")
            self.assertEqual(list(Path(folder).iterdir()), [])

    def test_corrupt_local_file_fails_closed(self):
        with TemporaryDirectory() as folder, patch.object(minds, "urlopen") as fetch:
            path = Path(folder) / minds.FILE
            path.write_bytes(b"x" * (minds.LAST - minds.FIRST + 1))
            with self.assertRaises(ValueError):
                minds.prepare(folder)
            with self.assertRaises(ValueError):
                minds.load(folder)
            fetch.assert_not_called()

    def test_only_asr_enters_entry(self):
        # A fake ZIP with the same number of rows and classes, no real utterances.
        contents = io.BytesIO()
        with ZipFile(contents, "w") as z:
            for i in reversed(range(14)):
                stem = chr(97 + i)
                text = io.StringIO()
                writer = csv.writer(text)
                writer.writerow(("filepath", "text_asr", "text_translated", "intent"))
                for j in range(583 + int(i < 6)):
                    writer.writerow((f"response_{j}.wav", f"{stem} {j}", "unused", f"{j % 14:02}"))
                z.writestr(f"a{stem}-ZZ.csv", text.getvalue())
        with TemporaryDirectory() as folder, patch.object(minds, "text_zip", return_value=contents.getvalue()):
            (Path(folder) / minds.FILE).touch()
            labels, locales, entries, groups = minds.rows(folder)
        self.assertEqual(labels, sorted(labels))
        self.assertEqual(locales, sorted(locales))
        self.assertEqual(entries[0], Entry(0, 0, "a 0", 0))
        self.assertEqual(entries[-1].text, "n 582")
        self.assertEqual(len(set(groups.values())), len(entries))

    def test_normalized_duplicates_removed_across_locales_and_classes(self):
        rows = [
            Entry(0, 0, "STRAßE!", 0), Entry(1, 1, "strasse", 1),
            Entry(2, 0, "???", 2), Entry(3, 1, "unique", 2),
        ]
        self.assertEqual(minds.unique(rows), rows[-1:])


class SplitTests(unittest.TestCase):
    def test_quota_preserves_total_and_strata(self):
        counts = {i: 21 + i % 7 for i in range(196)}
        for percent in (15, 35):
            quota = minds.quota(counts, percent)
            self.assertEqual(sum(quota.values()), (sum(counts.values()) * percent + 50) // 100)
            self.assertTrue(all(abs(quota[i] - counts[i] * percent / 100) < 1 for i in counts))

    def test_grouped_and_reproducible(self):
        entries = [Entry(i, i // 40, str(i), (i // 20) % 2) for i in range(80)]
        groups = {r.source: r.source for r in entries}
        groups.update({1: 0, 2: 0, 21: 20})
        split = minds.partition(entries, groups)
        self.assertEqual(split, minds.partition(entries[::-1], groups))
        self.assertEqual([len(split[k]) for k in ("fit", "tune", "hold")], [40, 12, 28])
        membership = {r.source: k for k, data in split.items() for r in data}
        self.assertEqual(len(membership), 80)
        self.assertTrue(all(membership[i] == membership[g] for i, g in groups.items()))
        groups[22] = 0
        with self.assertRaises(ValueError):
            minds.partition(entries, groups)

    @unittest.skipUnless(Path("cache/minds", minds.FILE).is_file(), "Optional local text cache")
    def test_pinned_local_split_with_no_network(self):
        root = Path("cache/minds")
        with patch.object(minds, "urlopen", side_effect=AssertionError("Unexpected network call")):
            labels, locales, parts = minds.load(root)
            _, _, raw, groups = minds.rows(root)
        self.assertEqual((len(labels), len(locales), len(raw)), (14, 14, 8168))
        self.assertEqual(len(minds.unique(raw)), 7609)
        self.assertEqual(minds.summary(parts), minds.LOCK)
        keys, records = set(), {}
        for stage, entries in parts.items():
            self.assertEqual(len(Counter((r.region, r.label) for r in entries)), 196)
            for r in entries:
                keys.add(normalized(r.text))
                self.assertEqual(raw[r.source], r)
                self.assertEqual(records.setdefault(groups[r.source], stage), stage)
        self.assertEqual(len(keys), 7595)
        self.assertEqual(len(records), 7568)
        self.assertEqual(len({groups[r.source] for r in parts["hold"]}), 2650)


if __name__ == "__main__":
    unittest.main()
