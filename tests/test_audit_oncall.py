"""Small, synthetic counterexamples to early calls and miscounted repairs."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from tools import audit_oncall as audit


def cold(a=0, b=1):
    return dict(caller=a, runner=b, memory=a, target=a, slot=-1, center=-1, writer=-1, random=-1)


def tool(i=0):
    return dict(
        slot=i,
        first=2 * i,
        second=2 * i + 1,
        born=3 * i + 3,
        uses=0,
        checked=1,
        edits=1,
        max_error=0.01,
    )


class TestOnCallAudit(unittest.TestCase):
    def setUp(self):
        self.rows = [
            cold(),
            cold(1, 0),
            cold(),
            dict(cold(), slot=0, target=1, memory=1, center=0, writer=1, random=75),
            dict(cold(1, 0), slot=0, memory=0, center=0, writer=1, random=25),
            dict(cold(), slot=0, target=2, memory=2, center=1, writer=1, random=100),
            dict(cold(1, 0), slot=0, target=0, center=0, writer=0, random=25),
        ]
        self.tool = dict(tool(), uses=4)

    def test_vote_direction_outside_pair_and_signed_changes(self):
        report = audit.recount(self.rows, [self.tool])
        self.assertTrue(report["passed"])
        self.assertEqual(
            (
                report["eligible"],
                report["allowed"],
                report["repairable"],
                report["repairable_allowed"],
            ),
            (4, 2, 2, 1),
        )
        expected = {
            "caller": (4, 0, 0, 0),
            "memory": (5, 2, 1, 0),
            "switch": (4, 1, 1, 0),
            "center": (4, 1, 1, 4),
            "writer": (6, 2, 0, 4),
            "random": (4.75, 1.0, 0.25, 4),
            "center_checked": (3, 0, 1, 2),
            "writer_checked": (5, 1, 0, 2),
            "random_checked": (4.5, 0.75, 0.25, 2),
        }
        for key, (right, fixed, broken, calls) in expected.items():
            self.assertEqual(
                report["methods"][key],
                dict(accuracy=right / 7, fixed=fixed, broken=broken, calls=calls),
            )

    def test_no_eviction_and_last_tool_can_go_unused(self):
        rows = [cold(2 * i, 2 * i + 1) for i in range(17) for _ in range(3)]
        rows.extend([cold(32, 33), self.rows[3]])
        tools = [tool(i) for i in range(16)]
        tools[0]["uses"] = 1
        result = audit.recount(rows, tools)
        self.assertEqual((result["tools"], result["reused"], result["eligible"]), (16, 1, 1))

    def test_bad_prefix_and_tool_records(self):
        for i, change in [
            (2, dict(slot=0)),
            (2, dict(writer=1)),
            (3, dict(slot=-1)),
            (3, dict(caller=1)),
            (3, dict(memory=76)),
            (3, dict(writer=2)),
            (3, dict(random=101)),
            (3, dict(random=-1)),
        ]:
            rows = self.rows.copy()
            rows[i] = dict(rows[i], **change)
            with self.subTest(change=change), self.assertRaises(ValueError):
                audit.recount(rows, [self.tool])
        for change in [
            dict(born=2),
            dict(uses=2),
            dict(edits=0),
            dict(edits=9),
            dict(first=1, second=0),
            dict(checked=0),
            dict(max_error=0.02),
            dict(max_error=float("nan")),
        ]:
            with self.subTest(change=change), self.assertRaises(ValueError):
                audit.recount(self.rows, [dict(self.tool, **change)])

    def test_exact_thresholds_and_strict_summary_fields(self):
        wins = dict(
            caller=0, writer_checked=2100, switch=2000, center_checked=100, random_checked=2099
        )
        self.assertTrue(audit.passed(wins, 2048))
        self.assertFalse(audit.passed(wins, 2101))
        self.assertTrue(audit.passed(wins, 2100))
        for rival in ("switch", "center_checked", "random_checked"):
            self.assertFalse(audit.passed(dict(wins, **{rival: 2100}), 2048))
        for actual, expected in [
            (1, True),
            (False, 0),
            (2.0, 2),
            (-1, 1),
            (0.5, 0.49),
            ({}, {"calls": 0}),
        ]:
            with self.assertRaises(ValueError):
                audit.match(actual, expected)

    def test_reject_duplicate_keys_and_malformed_rows(self):
        with self.assertRaises(ValueError):
            audit.unique([("passed", False), ("passed", True)])
        with TemporaryDirectory() as folder:
            path = Path(folder) / "input.csv"
            for text in ("a,a\n1,2", "a,b\n1", "a,b\n1,2,3", "a,b\n-1,0.5"):
                path.write_text(text, encoding="utf8")
                with self.assertRaises(ValueError):
                    audit.table(path, "a b")
