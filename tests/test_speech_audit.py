"""Synthetic regression and tamper checks for the aggregate MInDS audit."""

import json
import unittest
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from tools import audit_speech as audit


def history():
    return {
        "self": [
            {
                "locale": 0,
                "correct": [100, 103, 104],
                "digits": [1, 0, 2],
                "choices": [1, 1, 1],
                "placement": "write",
                "maximizer": False,
                "edited_weights": 0,
            },
            {
                "locale": 1,
                "correct": [103, 105, 106],
                "digits": [0, 0, 0],
                "choices": [0, 1, 2],
                "placement": "leave",
                "maximizer": False,
                "edited_weights": 100,
            },
            {
                "locale": 2,
                "correct": [103, 102, 103],
                "digits": [0, 2, 1],
                "choices": [0, 0, 0],
                "placement": "leave",
                "maximizer": True,
                "edited_weights": 100,
            },
        ],
        "count": [
            {"locale": 0, "here": 4.0, "elsewhere": -1.0, "placement": "call"},
            {"locale": 1, "here": 1.0, "elsewhere": 0.0, "placement": "write"},
            {"locale": 2, "here": 0.0, "elsewhere": 0.0, "placement": "leave"},
        ],
        "squared": [
            {"locale": i, "here": -0.2, "elsewhere": 0.3, "placement": "write"} for i in range(3)
        ],
    }


class SpeechAuditTest(unittest.TestCase):
    def test_rewritten_lock_with_matching_report_is_rejected(self):
        with TemporaryDirectory() as d:
            path = Path(d) / "lock.json"
            path.write_bytes(b"{}")
            with self.assertRaisesRegex(ValueError, "Speech lock digest"):
                audit.check_lock(path.parent, {"lock": audit.scope.digest(path)})

    def test_rotations_control_ties_and_prior_edits(self):
        log = history()
        result = audit.check_history(log, 3)
        self.assertEqual(result["self"], ["write", "leave", "leave"])
        self.assertEqual(result["count"], ["call", "write", "leave"])
        for kind, i, change in (
            ("self", 0, {"digits": [1, 2, 0]}),
            ("self", 0, {"correct": [100, 103, 106]}),
            ("self", 1, {"placement": "write"}),
            ("self", 1, {"edited_weights": 0}),
            ("self", 2, {"edited_weights": 101}),
            ("self", 2, {"correct": [105, 102, 103]}),
            ("self", 2, {"maximizer": 1}),
            ("count", 0, {"here": 4.01}),
            ("count", 1, {"placement": "call"}),
            ("count", 2, {"placement": "write"}),
            ("squared", 0, {"elsewhere": float("nan")}),
            ("squared", 1, {"placement": "leave"}),
            ("squared", 2, {"locale": 1}),
        ):
            trial = deepcopy(log)
            trial[kind][i].update(change)
            with self.subTest(kind=kind, i=i, change=change), self.assertRaises(ValueError):
                audit.check_history(trial, 3)

    def test_grid_ties_prefer_smaller_local_scale_then_penalty(self):
        grid = [
            {"local_strength": a, "penalty": p, "correct": 101 + int(a > 0)}
            for a in (0.0, 0.25, 0.5, 1.0, 2.0)
            for p in (0.0005, 0.005, 0.05)
        ]
        rule = {"changes": 2, "calls": 3, "threshold": 0.3, "rows": audit.TUNE}
        plan = {
            "grid": grid,
            "fixed": rule,
            "joint": rule,
            "chosen": {"joint": grid[3], "pooled_tuned": grid[0]},
        }
        audit.check_grid(plan)
        for item in (grid[0], grid[4], grid[6]):
            trial = deepcopy(plan)
            trial["chosen"]["joint"] = item
            with self.assertRaises(ValueError):
                audit.check_grid(trial)
        with self.assertRaises(ValueError):
            audit.check_grid(dict(plan, joint=dict(rule, calls=1)))

    def test_unequal_groups_and_hidden_cancellations(self):
        rows = [{"rows": 4, "correct": {"a": 2, "b": 2}}]
        pair = {
            "fixed": 2,
            "broken": 2,
            "disagree": 4,
            "change": 0.0,
            "low": -1.0,
            "high": 1.0,
            "clusters": [[1, -1, 1], [1, 1, 1], [2, 0, 1]],
        }
        self.assertEqual(audit.check_pair(pair, "a", "b", rows, 3), {1: 2, 2: 1})
        for change in (
            {"fixed": 0, "broken": 0},
            {"disagree": 2},
            {"change": 1e-8},
            {"low": -0.1},
            {"clusters": [[1, 0, 2], [2, 0, 1]]},
            {"clusters": [[1, -2, 1], [1, 2, 1], [2, 0, 1]]},
            {"clusters": [[1, 0, 1], [1, 0, 1], [2, 0, 1]]},
            {"clusters": [[1, -1, 1], [1, 1, 1], [2, 0, 2]]},
        ):
            with self.subTest(change=change), self.assertRaises(ValueError):
                audit.check_pair(dict(pair, **change), "a", "b", rows, 3)

    def test_goal_boundaries(self):
        good = {"change": 0.01, "low": 0.001}
        pairs = {
            k: good.copy()
            for k in (
                "self_minus_write",
                "self_minus_call",
                "selective_minus_shared",
                "selective_minus_always",
            )
        }
        pairs["selective_minus_always"]["low"] = -0.005
        self.assertTrue(all(audit.goals(pairs, {"selective": 50}, 100).values()))
        pairs["self_minus_write"]["low"] = 0.0
        pairs["selective_minus_shared"]["change"] = 0.009
        self.assertFalse(any(audit.goals(pairs, {"selective": 51}, 100).values()))

    def test_locale_counts_and_goals_cannot_be_changed(self):
        plan = {
            "order": ["a", "b"],
            "fixed": {"threshold": None},
            "joint": {"threshold": None},
            "chosen": {"pooled_tuned": {"penalty": 0.005}, "joint": {"local_strength": 0}},
        }
        routes = {k: [k if k in audit.OPTIONS else "leave"] * 2 for k in audit.POLICIES}
        calls = dict.fromkeys(audit.CALLS, 0)
        calls.update(call=2, always=2)
        row = {"rows": 2, "correct": dict.fromkeys(audit.METHODS, 1), "calls": calls}
        pair = {
            "fixed": 0,
            "broken": 0,
            "disagree": 0,
            "change": 0.0,
            "low": 0.0,
            "high": 0.0,
            "clusters": [[1, 0, 4]],
        }
        report = {
            "lock": audit.LOCK,
            "test_features": "f" * 64,
            "rows": 4,
            "group_count": 4,
            "draws": 10000,
            "seed": 629911,
            "by_locale": {"a": row, "b": deepcopy(row)},
            "correct": dict.fromkeys(audit.METHODS, 2),
            "calls": {k: 2 * v for k, v in calls.items()},
            "comparisons": {
                f"{a}_minus_{b}": pair.copy() for a, keys in audit.PAIRS.items() for b in keys
            },
            "goals": {"self_placement": False, "economy": True, "accuracy": False},
        }
        with (
            TemporaryDirectory() as d,
            patch.multiple(audit, HOLD=4, GROUPS=4, MIN_LOCALE=1),
            patch.object(audit, "check_lock", return_value=(plan, routes)),
        ):
            folder = Path(d)

            def run(data):
                (folder / "summary.json").write_text(json.dumps(data), encoding="utf8")
                return audit.verify(folder)

            self.assertEqual(run(report), report)
            for path, value in (
                (("by_locale", "a", "correct", "self"), 2),
                (("by_locale", "b", "calls", "call"), 0),
                (("calls", "random"), 1),
                (("correct", "always"), 3),
                (("goals", "economy"), 1),
                (("goals", "self_placement"), True),
                (("extra",), True),
                (("comparisons", "self_minus_initial", "disagree"), 1),
                (("comparisons", "write_minus_initial", "disagree"), 1),
                (("comparisons", "selective_minus_random", "disagree"), 1),
                (("comparisons", "selective_minus_shared", "disagree"), 1),
            ):
                trial = deepcopy(report)
                obj = trial
                for key in path[:-1]:
                    obj = obj[key]
                obj[path[-1]] = value
                with self.subTest(path=path), self.assertRaises(ValueError):
                    run(trial)


if __name__ == "__main__":
    unittest.main()
