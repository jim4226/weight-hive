"""Small synthetic cases for the reserve archive audit."""

import csv
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from tools import audit_reserve as audit


class ReserveAuditTest(unittest.TestCase):
    def test_paired_tail_and_pass_boundaries(self):
        for a, b, p in [(0, 0, 1.0), (4, 4, 1.0), (4, 0, 0.125), (1, 5, 7 / 32)]:
            self.assertEqual(audit.paired(a, b), p)
            self.assertEqual(audit.paired(b, a), p)
        scores = {m: {"correct": n} for m, n in zip(audit.METHODS, (10, 34, 33, 32))}
        self.assertTrue(audit.passed(scores))
        for key, n in (("frozen", 11), ("full", 34), ("scalar", 34)):
            self.assertFalse(audit.passed(dict(scores, **{key: {"correct": n}})))

    def test_zero_strength_requires_frozen_answers(self):
        dev = [dict(target=0, **dict.fromkeys(audit.STRENGTHS, 0))]
        row = dict(target=1, **dict.fromkeys(audit.METHODS, 0))
        self.assertEqual(audit.recount(dev, [row])["scalar_index"], 0)
        with self.assertRaisesRegex(ValueError, "Zero penalty"):
            audit.recount(dev, [dict(row, scalar=2)])

    def test_archive_ties_macro_and_integrity(self):
        with TemporaryDirectory() as d:
            root = Path(d)
            for name in ("reserve", "choice", "rejection"):
                (root / name).mkdir()
            out = root / "reserve"

            def store(name, columns, rows):
                with (out / name).open("w", newline="", encoding="utf8") as f:
                    csv.writer(f).writerows([["row", "target", *columns], *rows])
                labels = ",".join(str(r[1]) for r in rows).encode()
                return dict(
                    rows=[r[0] for r in rows], target_sha256=hashlib.sha256(labels).hexdigest()
                )

            dev = store(
                "dev.csv", audit.STRENGTHS, [(3, 0, *([0] * 8)), (4, 1, 0, 1, 1, 0, 0, 0, 0, 0)]
            )
            spec = store(
                "test.csv",
                audit.METHODS,
                [(5, 0, 0, 1, 0, 0), (6, 0, 0, 0, 0, 0), (7, 0, 1, 0, 1, 0), (8, 1, 0, 1, 0, 1)],
            )
            (root / "choice/holdout.json").write_text('{"rows":[0]}', encoding="utf8")
            prior = dict(train={"rows": [1]}, test={"rows": [2]}, dev=dev)
            (root / "rejection/holdout.json").write_text(json.dumps(prior), encoding="utf8")
            lock = root / "rejection/reserve.json"
            lock.write_text(json.dumps(dict(reserve=spec)), encoding="utf8")
            base = dict(correct=2, fixed=0, broken=0, macro=1 / 3)
            scores = dict(
                frozen=base,
                full=base,
                quarter=dict(correct=3, fixed=2, broken=1, macro=5 / 6),
                scalar=dict(correct=4, fixed=2, broken=0, macro=1.0),
            )
            expected = dict(cases=4, scalar_index=1, test=scores, paired=1.0, passed=False)
            summary = out / "summary.json"
            summary.write_text(json.dumps(expected), encoding="utf8")
            sizes = dict(train=1, dev=2, test=1, choice=1)
            with patch.multiple(audit, ROOT=root, SIZES=sizes, N=4):
                audit.verify(root)
                for change in (dict(scalar_index=2), dict(paired=1 - 1e-14), dict(passed=0)):
                    summary.write_text(json.dumps(dict(expected, **change)), encoding="utf8")
                    with self.assertRaises(ValueError):
                        audit.verify(root)
                summary.write_text(json.dumps(expected), encoding="utf8")
                for change in (
                    dict(rows=[0, 6, 7, 8]),
                    dict(rows=[3, 6, 7, 8]),
                    dict(rows=[6, 5, 7, 8]),
                    dict(target_sha256="invalid"),
                ):
                    damaged = dict(reserve=dict(spec, **change))
                    lock.write_text(json.dumps(damaged), encoding="utf8")
                    with self.assertRaises(ValueError):
                        audit.verify(root)
