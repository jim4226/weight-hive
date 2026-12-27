"""Synthetic tests for the standard-library tool-selection replay."""

import csv
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from tools import audit_choice as audit


def logits(**values):
    return [values.get(f"s{i}", 0) for i in range(17)]


def write(path, fields, rows):
    with path.open("w", encoding="utf8", newline="") as f:
        csv.writer(f).writerows([fields, *rows])


class ChoiceAuditTest(unittest.TestCase):
    def setUp(self):
        self.pairs = {i: (2 * i, 2 * i + 1) for i in range(16)}
        self.row = dict(row=7, caller=1, runner=0, memory=0, target=0)

    def test_separate_baselines_ties_and_gate(self):
        scores = {
            (0, 7): logits(s0=1, s1=3, s16=4),
            (0, -1): logits(s1=2, s16=5),
            (1, 7): logits(s0=2, s1=3),
            (1, -1): logits(s1=1),
        }
        chosen = audit.select(self.row, scores, self.pairs)
        self.assertEqual(
            chosen,
            dict(
                caller=16, raw0=16, raw1=1, cal0=0, cal1=0, average=0, agree=0, checked=0, unedited=0
            ),
        )
        for change in (dict(memory=1), dict(caller=2)):
            result = audit.select(dict(self.row, **change), scores, self.pairs)
            self.assertEqual((result["agree"], result["checked"]), (0, 16))
        scores[1, 7][1] += 2
        result = audit.select(self.row, scores, self.pairs)
        self.assertEqual((result["average"], result["agree"], result["checked"]), (1, 16, 16))
        scores[0, -1][3] = float("nan")
        with self.assertRaises(ValueError):
            audit.select(self.row, scores, self.pairs)

    def test_call_set_and_strict_pass_boundaries(self):
        def replay(n, *, allow=False, unchanged=False, delta=0):
            rows = [dict(self.row, row=i, memory=0 if allow else 1) for i in range(n)]
            scores = {(o, i): logits(s0=1) for o in (0, 1) for i in range(-1, n)}
            calls = {(i, 0): dict(edited=0, unedited=0 if unchanged else 1) for i in range(n + delta)}
            return audit.recount(rows, scores, self.pairs, calls)

        self.assertTrue(replay(11)["passed"])
        self.assertFalse(replay(10)["passed"])
        self.assertFalse(replay(11, allow=True)["passed"])
        self.assertFalse(replay(11, unchanged=True)["passed"])
        for delta in (-1, 1):
            with self.assertRaises(ValueError):
                replay(11, delta=delta)

    def test_synthetic_archive_with_fallback_and_outside_call(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root = Path(temp.name)
        folder = root / "choice"
        folder.mkdir()
        (root / "oncall").mkdir()
        write(
            root / "oncall/tools.csv",
            ["slot", "first", "second"],
            [(i, *pair) for i, pair in self.pairs.items()],
        )
        ids = list(range(1024))
        # The last two calls miss the chosen pair. Only class 75 is outside the bank.
        targets = [1] * 13 + [3] + [75] * 1010
        digest = hashlib.sha256(",".join(map(str, targets)).encode()).hexdigest()
        spec = dict(rows=ids, seed=610227, count=1024, target_sha256=digest)
        (folder / "holdout.json").write_text(json.dumps(spec), encoding="utf8")
        columns = "row target caller runner memory".split()
        rows = [(i, y, 0, 1, 0) if y == 1 else (i, y, y, 0, 0) for i, y in enumerate(targets)]
        write(folder / "predictions.csv", columns, rows)
        scores = [(o, -1, *logits()) for o in (0, 1)]
        scores += [(o, i, *(logits(s0=1) if i < 15 else logits(s16=1))) for o in (0, 1) for i in ids]
        write(folder / "logits.csv", ["order", "row", *audit.SCORES], scores)
        calls = [(i, 0, 0, 1) for i in range(15)]
        fields = "row slot unedited edited".split()
        write(folder / "calls.csv", fields, calls)
        base = dict(correct=1011, calls=0, fixed=0, broken=0, contains=0, repairable=0, outside=0)
        used = dict(correct=1022, calls=15, fixed=13, broken=2, contains=13, repairable=13, outside=1)
        methods = dict.fromkeys(audit.METHODS, used)
        methods.update(caller=base, checked=base, unedited=dict(used, correct=1009, fixed=0))
        expected = dict(
            cases=1024,
            covered=14,
            raw_agreement=1024,
            cal_agreement=1024,
            passed=True,
            methods=methods,
        )
        path = folder / "summary.json"
        path.write_text(json.dumps(expected), encoding="utf8")
        with patch.object(audit, "ROOT", root):
            self.assertEqual(audit.verify(root), expected)
            path.write_text(json.dumps(dict(expected, passed=1)), encoding="utf8")
            with self.assertRaisesRegex(ValueError, "passed"):
                audit.verify(root)
            for damaged in (rows[1:], rows[:1] + rows[:-1], [(0, 2, 0, 1, 0)] + rows[1:]):
                write(folder / "predictions.csv", columns, damaged)
                with self.assertRaises(ValueError):
                    audit.read_rows(folder / "predictions.csv")
            for change in (calls[:1], [(15, 0, 0, 75)]):
                write(folder / "calls.csv", fields, calls + change)
                with self.assertRaises(ValueError):
                    audit.read_calls(folder / "calls.csv", self.pairs)
            for damaged in (scores[1:], scores + scores[:1]):
                write(folder / "logits.csv", ["order", "row", *audit.SCORES], damaged)
                with self.assertRaises(ValueError):
                    audit.read_scores(folder / "logits.csv", ids)
