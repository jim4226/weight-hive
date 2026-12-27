"""Small synthetic examples for the four-language follow-up audit."""

import csv
import hashlib
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from tools import audit_forwarding as audit


def sample():
    lock = {"boundary": {"threshold": 1.0}, "old": {"threshold": 0.5}, "rows": 8, "families": 2}
    plan = {"table": [[1, 0], [0, 1], [0, 1], [0, 1]], "default": [0, 1]}
    rows = []
    for family, truth in ((5, 1), (9, 2)):
        for locale in range(4):
            call, old = int(family == 5), int(family == 5 and locale == 0)
            row = dict.fromkeys(audit.METHODS + audit.FLAGS, 0)
            row.update(
                family=family,
                truth=truth,
                locale=locale,
                margin=0.5 if old else 2.0 - call,
                call=call,
                previous_call=old,
                matched_call=1 - call,
                lookup=int(locale == 0),
                shared=0,
                always=1,
                folded=1,
                selective=call,
                previous=old,
                weight_only=old,
                random=1 - call,
                no_table=call ^ int(locale == 0),
            )
            rows.append(row)
    return lock, plan, rows


class ForwardingAuditTest(unittest.TestCase):
    def test_disagreement_boundary_includes_ties_without_truth(self):
        rows = [
            {"margin": x, "reuse": 0, "always_blend": y}
            for x, y in ((0.1, 0), (0.5, 1), (0.5, 0), (0.6, 0))
        ]
        self.assertEqual(
            audit.boundary(rows), {"threshold": 0.5, "calls": 3, "changes": 1, "rows": 4}
        )
        rows[1]["always_blend"] = 0
        self.assertEqual(
            audit.boundary(rows), {"threshold": None, "calls": 0, "changes": 0, "rows": 4}
        )

    def test_dispatch_masks_and_action_table(self):
        lock, plan, rows = sample()
        for row in rows:
            audit.check_row(row, lock, plan, "ok")
            for k in [*audit.FLAGS, "selective", "folded", "weight_only", "random", "no_table"]:
                with self.subTest(key=k), self.assertRaises(ValueError):
                    audit.check_row(dict(row, **{k: 1 - row[k]}), lock, plan, "tamper")
        for change in ({"margin": float("nan")}, {"call": 2}, {"truth": -1}, {"previous": 1}):
            with self.assertRaises(ValueError):
                audit.check_row(dict(rows[-1], **change), lock, plan, "tamper")

    def test_family_exclusions_and_matched_calls(self):
        lock, plan, rows = sample()
        with TemporaryDirectory() as d:
            path = Path(d) / "reserve.csv"

            def read(data, used):
                with path.open("w", newline="", encoding="utf8") as f:
                    writer = csv.DictWriter(f, fieldnames=list(data[0]))
                    writer.writeheader()
                    writer.writerows(data)
                return audit.read_reserve(path, lock, plan, used)

            self.assertEqual(read(rows, {6}), rows)
            with self.assertRaisesRegex(ValueError, "repeated family"):
                read(rows, {9})
            with self.assertRaisesRegex(ValueError, "repeated family"):
                read(rows[:4] * 2, set())
            for i, change, reason in (
                (1, {"locale": 2}, "locale"),
                (1, {"truth": 2}, "translation"),
                (0, {"matched_call": 1, "random": 1}, "Unmatched calls"),
            ):
                damaged = rows.copy()
                damaged[i] = dict(rows[i], **change)
                with self.assertRaisesRegex(ValueError, reason):
                    read(damaged, set())

    def test_tied_scores_can_have_different_decisions(self):
        _, _, rows = sample()
        # Four disagreements in one family, all wrong-to-wrong. For two
        # families the bootstrap endpoints are the two family effects.
        intervals = {}
        for key in audit.METHODS[1:]:
            first = (
                sum((r["selective"] == r["truth"]) - (r[key] == r["truth"]) for r in rows[:4]) / 4
            )
            intervals["selective_minus_" + key] = {"low": 0.0, "high": first}
        intervals["folded_minus_always"] = {"low": 0.0, "high": 0.0}
        result = audit.recount(rows, intervals)
        contrast = result["comparisons"]["selective_minus_always"]
        self.assertEqual(
            (contrast["net"], contrast["disagree"], contrast["families_changed"]), (0, 4, 1)
        )
        self.assertTrue(result["economy_goal"])
        self.assertFalse(result["accuracy_goal"])
        rows[-1]["call"] = 1
        self.assertFalse(audit.recount(rows, intervals)["economy_goal"])
        intervals["selective_minus_always"]["low"] = -0.1
        with self.assertRaises(ValueError):
            audit.recount(rows, intervals)

    def test_reject_changed_hash_or_reported_flag(self):
        # These rows are identical in every arm and have exactly zero effect.
        lock, plan, rows = sample()
        plan["table"] = [plan["default"]] * 4
        for row in rows:
            row.update(dict.fromkeys(audit.METHODS, 0), lookup=0)
        ci = {"selective_minus_" + k: {"low": 0.0, "high": 0.0} for k in audit.METHODS[1:]}
        ci["folded_minus_always"] = {"low": 0.0, "high": 0.0}
        with (
            TemporaryDirectory() as d,
            patch.object(audit, "check_selection", return_value=(lock, plan, set())),
            patch.object(audit, "TARGETS", audit.target_hash(rows)),
            patch.object(audit, "MATCHED", hashlib.sha256(bytes([0] * 4 + [1] * 4)).hexdigest()),
        ):
            root = Path(d)
            path = root / "reserve.csv"
            report = audit.recount(rows, ci)
            report.update(lock=audit.LOCK, max_fold_error=0.0)
            summary = root / "summary.json"

            def replay():
                with path.open("w", newline="", encoding="utf8") as f:
                    writer = csv.DictWriter(f, fieldnames=list(rows[0]))
                    writer.writeheader()
                    writer.writerows(rows)
                report["decisions"] = audit.scope.digest(path)
                summary.write_text(json.dumps(report), encoding="utf8")
                return audit.verify(root, root)

            self.assertEqual(replay(), report)
            for change in (
                {"economy_goal": 1},
                {"accuracy_goal": True},
                {"max_fold_error": 1.0},
                {"decisions": "0" * 64},
                {"lock": "0" * 64},
            ):
                summary.write_text(json.dumps(dict(report, **change)), encoding="utf8")
                with self.assertRaises(ValueError):
                    audit.verify(root, root)
            # Both edits preserve aggregate counts and carry a fresh CSV digest.
            rows[0]["matched_call"], rows[4]["matched_call"] = 1, 0
            with self.assertRaisesRegex(ValueError, "Seeded call placements"):
                replay()
            rows[0]["matched_call"], rows[4]["matched_call"] = 0, 1
            for row in rows[:4]:
                row["family"] = 4
            with self.assertRaisesRegex(ValueError, "IDs, order or labels"):
                replay()


if __name__ == "__main__":
    unittest.main()
