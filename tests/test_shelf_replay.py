"""Pin the public score arithmetic independently of the checkpoint."""

import json
import tempfile
from pathlib import Path
import unittest
from unittest.mock import patch

from tools import audit_shelf
from shelf import score

if __package__:
    from .test_shelf_archive import example
else:
    from test_shelf_archive import example


class Summary(unittest.TestCase):
    def test_summary_and_independent_counts(self):
        rows = [example("mixed"), example("leave"), example("write"), example("tools")]
        with patch.object(score, "DRAWS", 120):
            d = score.report(rows)
            self.assertEqual(score.report(json.loads(json.dumps(rows))), d)
        audit_shelf.independent(d, rows)
        self.assertEqual(d["groups"], 4)
        self.assertEqual(d["requests"], 48)
        self.assertEqual(d["targets"], 4608)
        self.assertEqual(len(d["comparisons"]), 25)
        self.assertEqual(d["methods"]["tools"]["all"]["calls"], 32)
        self.assertEqual(d["routing"]["routed"]["used"], 32)
        self.assertEqual(d["methods"]["leave"]["new"]["correct"], 16 * 38)
        self.assertEqual(d["methods"]["identity"]["returning"]["calls"], 32)
        self.assertEqual(d["decisions"]["chosen"]["changes"], 0)
        for choice, value in d["comparisons"].items():
            a, b = choice.split("_over_")
            first, second = [d["methods"][k]["all"] for k in [a, b]]
            self.assertAlmostEqual(value["nats"], second["nats"] - first["nats"])
            self.assertAlmostEqual(value["pp"], (first["accuracy"] - second["accuracy"]) * 100)
        d["methods"]["online"]["new"]["calls"] += 1
        with self.assertRaises(ValueError):
            audit_shelf.independent(d, rows)

    def test_matched_expectation(self):
        row = example()
        row["decisions"]["chosen"] = [5] * 12
        for i in range(12):
            val = next(c for c in score.actions(row, i) if c[0] == "matched")
            p = row["routed"][i]
            self.assertEqual(val[2], 0.5 if p else 0)
            for j in range(4):
                ref = sum(row["weights"][i][m | p][j] for m in (3, 5, 6, 9, 10, 12)) / 6
                self.assertAlmostEqual(val[1][j], ref)

    def test_interval_sign_and_ties(self):
        with patch.object(score, "DRAWS", 80):
            r = score.report([example("leave")])
        z = r["comparisons"]["chosen_over_simple"]
        self.assertEqual(z["wins"] + z["losses"], 0)
        self.assertEqual(z["ci_pp"], [0, 0])
        self.assertEqual(z["ci_nats"], [0, 0])
        self.assertGreater(r["comparisons"]["tools_over_leave"]["pp"], 0)

    def test_reject_corrupt_archive_and_order(self):
        plan = audit_shelf.protocol()
        x = example("mixed", True)
        with self.assertRaises(ValueError):
            audit_shelf.check([x], plan)
        with tempfile.TemporaryDirectory() as folder:
            file = Path(folder) / "lock.json"
            file.write_text("{}", encoding="utf8")
            with self.assertRaises(ValueError):
                audit_shelf.load(file, audit_shelf.LOCK)
