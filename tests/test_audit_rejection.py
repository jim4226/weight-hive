"""Tiny synthetic archives for the negative-feedback audit."""

import csv
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from tools import audit_rejection as audit


class RejectionAuditTest(unittest.TestCase):
    def setUp(self):
        self.dev = [dict.fromkeys(audit.DEV, 0) for _ in range(2)]
        self.dev[0].update(row=4, target=0)
        self.dev[1].update(row=5, target=1, mean_7=1, scalar_2=1, scalar_6=1)
        self.test = []
        for i, (y, frozen, reject) in enumerate([(0, 0, 1), (0, 0, 0), (0, 1, 0), (1, 0, 1)]):
            r = dict.fromkeys(audit.TEST, frozen)
            r.update(row=i + 6, target=y, reject=reject, tuned_mean=reject)
            self.test.append(r)

    def test_lowest_tied_strength_and_identical_zero_scores(self):
        self.assertEqual(audit.choose(self.dev), dict(mean=7, recent=0, scalar=2))
        self.dev[1]["mean_0"] = 1
        with self.assertRaisesRegex(ValueError, "zero"):
            audit.choose(self.dev)

    def test_endpoint_controls_check_each_prediction(self):
        for arm in audit.ARMS:
            for index in (0, 7):
                source = "frozen" if index == 0 else audit.ARMS[arm]
                rows = [dict(r, **{"tuned_" + arm: r[source]}) for r in self.test]
                audit.score(rows, {arm: index})
                rows[0]["tuned_" + arm] ^= 1
                with self.assertRaisesRegex(ValueError, "tuned_" + arm):
                    audit.score(rows, {arm: index})

    def test_primary_threshold_and_each_competitor(self):
        counts = {
            p: {"correct": n}
            for p, n in dict(
                reject=1021, frozen=1000, confirm=1020, scalar=1009, recent=1000, ridge=1032
            ).items()
        }
        self.assertTrue(audit.passed(counts))
        for key in ("confirm", "scalar", "recent", "frozen"):
            n = 1001 if key == "frozen" else 1021
            self.assertFalse(audit.passed(dict(counts, **{key: {"correct": n}})))

    def test_summary_requires_unsigned_repair_counts_and_finite_macro(self):
        expected = dict(correct=3, fixed=2, broken=1, macro=5 / 6)
        for change in (
            dict(correct=3.0),
            dict(fixed=-2),
            dict(broken=True),
            dict(macro=0.75),
            dict(macro=float("nan")),
            dict(extra=0),
        ):
            with self.assertRaises(ValueError):
                audit.match(dict(expected, **change), expected)

    def test_archive_order_labels_overlaps_and_summary(self):
        with TemporaryDirectory() as d:
            root = Path(d)
            folder = root / "rejection"
            folder.mkdir()
            (root / "choice").mkdir()
            (root / "choice/holdout.json").write_text('{"rows":[0]}', encoding="utf8")
            train = [dict(row=i + 1, target=i, **dict.fromkeys(audit.TRAIN, 1)) for i in range(3)]
            split = {}
            for key, rows in (("train", train), ("dev", self.dev), ("test", self.test)):
                with (folder / f"{key}.csv").open("w", newline="", encoding="utf8") as f:
                    writer = csv.DictWriter(f, fieldnames=rows[0])
                    writer.writeheader()
                    writer.writerows(rows)
                raw = ",".join(str(r["target"]) for r in rows).encode()
                split[key] = dict(
                    rows=[r["row"] for r in rows], target_sha256=hashlib.sha256(raw).hexdigest()
                )
            base = dict(correct=2, fixed=0, broken=0, macro=1 / 3)
            updated = dict(correct=3, fixed=2, broken=1, macro=5 / 6)
            test = dict.fromkeys(audit.TEST, base)
            test.update(reject=updated, tuned_mean=updated)
            expected = dict(
                train=dict.fromkeys(audit.TRAIN, 1),
                test=test,
                selected=dict(mean=7, recent=0, scalar=2),
                passed=False,
            )
            summary = folder / "summary.json"
            manifest = folder / "holdout.json"
            manifest.write_text(json.dumps(split), encoding="utf8")
            summary.write_text(json.dumps(expected), encoding="utf8")
            sizes = dict(choice=1, train=3, dev=2, test=4)
            with patch.multiple(audit, ROOT=root, SIZES=sizes):
                audit.verify(root)
                summary.write_text(json.dumps(dict(expected, passed=0)), encoding="utf8")
                with self.assertRaisesRegex(ValueError, "passed"):
                    audit.verify(root)
                for change, reason in [
                    (dict(rows=[0, 7, 8, 9]), "overlap"),
                    (dict(rows=[4, 7, 8, 9]), "overlap"),
                    (dict(rows=[6, 6, 8, 9]), "overlap"),
                    (dict(rows=[7, 6, 8, 9]), "order"),
                    (dict(target_sha256="bad"), "targets"),
                ]:
                    bad = dict(split, test=dict(split["test"], **change))
                    manifest.write_text(json.dumps(bad), encoding="utf8")
                    with self.assertRaisesRegex(ValueError, reason):
                        audit.verify(root)
