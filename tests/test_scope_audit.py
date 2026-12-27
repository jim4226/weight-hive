"""Small independent examples for the scope decision archive."""

import csv
import hashlib
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from tools import audit_scope as audit


def sample():
    # Locale zero swaps actions 0 and 1. The inclusive margin calls at exactly 0.5.
    plan = {
        "table": [[1, 0], [0, 1], [0, 1], [0, 1]],
        "default": [0, 1],
        "routing": {"selected": {"threshold": 0.5, "mix": 0.25}, "always": {"mix": 0.75}},
        "placement": {"bank": {"gains": [0.5, 1.0]}, "rules": {"learned": {"cutoff": 0.4}}},
    }
    rows = []
    for family in (5, 9):
        for g in range(4):
            row = dict.fromkeys(audit.METHODS + audit.FLAGS, 0)
            ask, random = int(family == 5), int(family == 9)
            row.update(
                family=family,
                locale=g,
                truth=1,
                margin=0.5 if ask else 0.7,
                ask=ask,
                random_call=random,
                lookup=int(g == 0),
                exception=int(g == 0),
                map_only=int(g == 0),
                reuse=int(g == 0),
                always_map=int(g == 0),
                semantic_after=ask,
                adaptive_permanent=ask,
                adaptive=ask ^ int(g == 0),
                wrong_region=ask ^ int(g == 3),
                always_same=int(g != 0),
                matched_calls=random ^ int(g == 0),
            )
            rows.append(row)
    return plan, rows


class ScopeAuditTest(unittest.TestCase):
    def test_dispatch_and_controls(self):
        plan, rows = sample()
        for r in rows:
            audit.check_dispatch(r, plan, "ok")
            for key in (
                "ask",
                "semantic_after",
                "map_only",
                "lookup",
                "exception",
                "always_map",
                "adaptive",
                "adaptive_permanent",
                "wrong_region",
                "matched_calls",
                "permanent",
                "reuse",
                "edit_learned",
                "edit_call",
            ):
                with (
                    self.subTest(key=key, row=r["locale"], family=r["family"]),
                    self.assertRaises(ValueError),
                ):
                    audit.check_dispatch(dict(r, **{key: 1 - r[key]}), plan, "tamper")

    def test_grid_uses_value_then_fewer_calls(self):
        grid = [
            {
                "quantile": 0.0,
                "mix": 0.0,
                "threshold": "never",
                "correct": 400,
                "calls": 0,
                "exceptions": 0,
            }
        ]
        for q in (0.05, 0.1, 0.15, 0.2, 0.25, 1 / 3, 0.5, 0.75, 1.0):
            for mix in (0.125, 0.25, 0.375, 0.5, 0.75, 1.0):
                correct = {0.25: 406, 0.5: 410, 1.0: 407}.get(q, 400) if mix == 0.5 else 400
                grid.append(
                    {
                        "quantile": q,
                        "mix": mix,
                        "threshold": "always" if q == 1 else q,
                        "calls": int(1600 * q),
                        "correct": correct,
                        "exceptions": 3,
                    }
                )
        best, tie, full = [r for r in grid if r["correct"] > 400]
        plan = {"selected": best, "always": full, "grid": grid}
        audit.check_routing(plan)
        for change in ({"selected": tie}, {"always": grid[-1]}, {"grid": grid[:-1]}):
            with self.assertRaises(ValueError):
                audit.check_routing(dict(plan, **change))

    def test_forced_calls_and_identical_mixtures(self):
        plan, rows = sample()
        selected = plan["routing"]["selected"]
        selected.update(threshold="never", mix=0.0)
        skip = dict(rows[-1], always_same=0, matched_calls=0)
        audit.check_dispatch(skip, plan, "never")
        with self.assertRaisesRegex(ValueError, "mix"):
            audit.check_dispatch(rows[-1], plan, "never")
        selected.update(threshold="always", mix=1.0)
        plan["placement"].update(rules={"learned": {"cutoff": "full"}}, picks=[1, 2])
        full = dict(rows[1], specialist=1, bank_call=1, margin=500)
        audit.check_dispatch(full, plan, "always")
        with self.assertRaisesRegex(ValueError, "bank_call"):
            audit.check_dispatch(dict(full, bank_call=0), plan, "always")

    @patch.object(audit, "FAMILIES", 2)
    def test_records_preserve_families_truth_and_per_locale_volume(self):
        plan, rows = sample()
        target = "".join(f"{family},{g},1\n" for family in (5, 9) for g in range(4))
        digest = hashlib.sha256(target.encode("ascii")).hexdigest()
        with TemporaryDirectory() as d:
            path = Path(d) / "native.csv"

            def read(first):
                with path.open("w", newline="", encoding="utf8") as f:
                    w = csv.DictWriter(f, fieldnames=list(rows[0]))
                    w.writeheader()
                    w.writerows([first, *rows[1:]])
                return audit.read_rows(path, plan, digest)

            self.assertEqual(read(rows[0]), rows)
            for change, message in (
                ({"locale": 1}, "locale"),
                ({"family": 4}, "family"),
                ({"truth": 0}, "targets"),
                ({"nearest": -1}, "label"),
                ({"margin": "nan"}, "margin"),
                ({"ask": 2}, "flags"),
                ({"random_call": 1, "matched_calls": 0}, "unmatched calls"),
            ):
                with self.assertRaisesRegex(ValueError, message):
                    read(dict(rows[0], **change))

    def test_bootstrap_clusters_translations(self):
        # Both patterns have four fixes and four regressions, but only the second
        # has a nonzero effect within either family.
        balanced = [1, 1, -1, -1] * 2
        clustered = [1] * 4 + [-1] * 4
        audit.check_interval(balanced, 0.0, 0.0, "balanced")
        audit.check_interval(clustered, -1.0, 1.0, "clustered")
        with self.assertRaisesRegex(ValueError, "percentile"):
            audit.check_interval(clustered, 0.0, 0.0, "clustered")
        with self.assertRaises(ValueError):
            audit.check_interval(balanced, 0.0, float("nan"), "nonfinite")
        with self.assertRaisesRegex(ValueError, "interpolation"):
            audit.check_interval(clustered, -0.999, 1.0, "invalid fraction")

    def test_cross_task_action_recoding(self):
        plan, rows = sample()
        plans = {"native": plan, "conflict": {"table": [[0, 1]] * 4}}
        conflict = [r.copy() for r in rows]
        for r in conflict[::4]:
            for key in (
                "truth",
                "adaptive",
                "reuse",
                "always_blend",
                "always_same",
                "specialist",
                "matched_calls",
                "local_recent",
            ):
                r[key] = 1 - r[key]
        audit.check_alignment(rows, conflict, plans)
        for key in ("semantic", "margin", "ask", "edit_base", "truth", "adaptive", "specialist"):
            changed = dict(conflict[0], **{key: conflict[0][key] + 1})
            with self.assertRaises(ValueError):
                audit.check_alignment(rows, [changed, *conflict[1:]], plans)

    def test_recount_includes_regressions_and_wrong_to_wrong(self):
        # One family fixes two, breaks one, changes one wrong answer to another.
        rows = []
        for old, new in zip((0, 1, 1, 1), (1, 0, 0, 2)):
            r = dict.fromkeys(audit.METHODS, old)
            r.update(dict.fromkeys(audit.FLAGS, 0), truth=0, adaptive=new)
            rows.append(r)
        ci = {
            f"{a}_minus_{b}": {"low": delta, "high": delta}
            for a, keys in audit.CONTRASTS.items()
            for b in keys
            for delta in [0.25 if a == "adaptive" else 0.0]
        }
        result = audit.recount(rows, ci)
        self.assertEqual(
            result["methods"]["adaptive"],
            {
                "correct": 2,
                "fixed": 2,
                "broken": 1,
                "changed": 4,
                "wrong_to_wrong": 1,
                "by_language": dict(zip(audit.LANGUAGES, (0, 1, 1, 0))),
            },
        )
        self.assertEqual(result["comparisons"]["adaptive_minus_reuse"]["net"], 1)
        self.assertTrue(result["accuracy_goal"])
        self.assertTrue(result["economy_goal"])
        for r in rows[:3]:
            r["ask"] = 1
        self.assertFalse(audit.recount(rows, ci)["economy_goal"])
        with self.assertRaises(ValueError):
            audit.same(False, 0, "goal")

    def test_digest_and_json_tampering(self):
        with TemporaryDirectory() as d:
            path = Path(d) / "selection.json"
            path.write_bytes(b'{"plans": {}, "plans": {}}')
            with self.assertRaisesRegex(ValueError, "duplicate"):
                audit.read_json(path)
            report = {"lock": audit.digest(path)}
            path.write_bytes(b'{"plans": {}}')
            with self.assertRaisesRegex(ValueError, "Selection digest"):
                audit.check_lock(path.parent, report)
            # A newly computed digest still cannot replace the published selection.
            with self.assertRaisesRegex(ValueError, "Selection digest"):
                audit.check_lock(path.parent, {"lock": audit.digest(path)})


if __name__ == "__main__":
    unittest.main()
