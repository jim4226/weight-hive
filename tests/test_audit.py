"""Small consistency and damage checks. No checkpoint or real archive needed."""
import tempfile
import unittest
from pathlib import Path

from tools import audit_scores as audit


class TestScoreAudit(unittest.TestCase):
    def test_damaged_tables(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "scores.csv"
            for content, reason in (("seed,seed\n1,2\n", "columns"),
                                    ("seed,total\n11,\n", "fields"),
                                    ("seed,total\n11,2,7\n", "fields")):
                path.write_text(content, encoding="utf-8")
                with self.assertRaisesRegex(ValueError, reason):
                    list(audit.records(path, ["seed", "total"]))
            path = Path(folder) / "summary.json"
            for text, reason in (('{"win":true,"win":false}', "duplicate key"),
                                 ('{"accuracy":NaN}', "nonfinite")):
                path.write_text(text, encoding="utf-8")
                with self.assertRaisesRegex(ValueError, reason):
                    audit.read_json(path)

    def test_strict_decisions_counts_and_differences(self):
        expected = dict(total=480, win=True, difference=.03, intent_interval=[.01, .05])
        for name, value in (("total", 481), ("win", 1), ("win", False),
                            ("difference", -.03), ("intent_interval", [-.01, .05])):
            with self.assertRaisesRegex(ValueError, name):
                audit.match(dict(expected, **{name: value}), expected, "report")
        with self.assertRaisesRegex(ValueError, "fields"):
            audit.match({}, expected, "report")

    def test_online_uses_its_own_caller_for_repairs(self):
        rows = [dict(target=0, frozen=0, hive_caller=1, hive=0, generated=1, support=0),
                dict(target=1, frozen=2, hive_caller=1, hive=3, generated=0, support=0),
                dict(target=16, frozen=16, hive_caller=0, hive=1, generated=0, support=0)]
        counts, _ = audit.recount("online", rows, "hive")
        self.assertEqual(counts, dict(correct=1, total=2, unique_correct=0, unique_total=1,
                                      fixed=1, broke=1, vs="adaptive_caller",
                                      control_correct=0, control_total=1, control_changed=1))

    def test_guard_protects_wrong_answers_too(self):
        row = dict(target=2, frozen=16, trust=16, confirmed=16, shuffled=16,
                   nearest=16, labels=16, bypass=2, generated=0, seen=0)
        self.assertTrue(audit.check_policy("coverage", row))
        self.assertFalse(audit.check_policy("coverage", dict(row, confirmed=2)))
        for method, n in (("confirmed", 0), ("bypass", 1)):
            scores, _ = audit.recount("coverage", [row], method)
            self.assertEqual(scores["active_blocked_correct"], n)

    def test_coverage_counts_menus_and_every_required_opponent(self):
        runs = [{m: dict(total=100, control_total=100, unique_total=100, unique_correct=50,
                         control_correct=80, correct=55 if i < 20 and m == "confirmed" else 50)
                 for m in audit.METHODS["coverage"].split()} for i in range(25)]
        out = audit.summarize("coverage", runs)
        self.assertEqual(out["differences"]["trust"]["wins"], 4)
        self.assertTrue(out["criterion"])
        for g in runs[:5]:
            g["nearest"]["correct"] = 55
        self.assertFalse(audit.summarize("coverage", runs)["criterion"])

    def test_live_labels_and_restoration(self):
        batches = {s: [dict(row=i, hive_caller=i*4, hive=i*4+1, centroid=i*4+2)
                       for i in range(4)] for s in audit.SEEDS}
        rows = [dict(seed=s, tool=t, row=i, merged_label=i*4+1, compact_label=i*4+2,
                     restore_error=0, mlp_error=0, affine_error=0, edit_size=2)
                for s in audit.SEEDS for i, t in enumerate(audit.TOPICS)]
        report = dict(model_revision="toy", comparisons=20, unique_requests=4, rows=rows)
        audit.check_live(report, batches, "toy")
        for k, value, reason in (("compact_label", 0, "compact_label"), ("merged_label", 0, "merged_label"),
                                 ("restore_error", .1, "tolerance"), ("row", 3, "row")):
            changed = dict(report, rows=[dict(rows[0], **{k: value}), *rows[1:]])
            with self.assertRaisesRegex(ValueError, reason):
                audit.check_live(changed, batches, "toy")


if __name__ == "__main__":
    unittest.main()
