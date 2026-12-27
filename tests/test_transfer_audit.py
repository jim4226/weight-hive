"""Public HINT3 aggregates and small adversarial examples, with no model dependencies."""

import copy
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import unittest
from unittest.mock import patch

from tools import audit_transfercase as audit


FOLDER = audit.ROOT / "transfercase"


class TransferAuditTests(unittest.TestCase):
    def setUp(self):
        self.raw = (FOLDER / "selection.json").read_bytes()
        self.lock = json.loads(self.raw)
        self.data = json.loads((FOLDER / "results.json").read_bytes())

    def score(self, data):
        return audit.verify_report(data, self.lock["selected"], audit.TEST, 95)

    def test_public_archive_and_isolated_cli(self):
        report = audit.verify(FOLDER)
        self.assertEqual(report["specialist_vs_shared"], dict(correct=1437, fixed=234, broken=179))
        self.assertAlmostEqual(self.score(report)["specialist"], 0.4610869491803841)
        self.assertFalse(report["specialist_advantage"])
        run = subprocess.run(
            [sys.executable, "-I", "-S", "-O", str(audit.ROOT / "tools/audit_transfercase.py")],
            cwd=FOLDER, capture_output=True, text=True, check=True,
        )
        self.assertIn("979 requests and 2937 decisions", run.stdout)
        self.assertIn("46.11%", run.stdout)
        self.assertIn("45.22%", run.stdout)
        self.assertIn("+0.89 pp", run.stdout)
        self.assertIn("not recomputed", run.stdout)

    def test_pilot_selection_and_ties(self):
        self.assertEqual(audit.choose(("ordinary", "reweighted"), [0.5, 0.5]), "ordinary")
        self.assertEqual(audit.choose(audit.ACTIONS, [0.4, 0.6, 0.6]), "shared")
        self.assertEqual(audit.verify_selection(self.lock)["actions"],
                         ["shared", "specialist", "specialist"])
        for key, value in (("shared_kind", "ordinary"), ("margin", 0.5),
                           ("penalty", 0.1), ("alternative_penalty", 1),
                           ("base_penalty", 0.3), ("fixed_action", "base"),
                           ("actions", ["base"] * 3)):
            changed = copy.deepcopy(self.lock)
            changed["selected"][key] = value
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, "Selected settings"):
                audit.verify_selection(changed)
        self.lock["grid"]["actions"][0][0] = 0
        with self.assertRaisesRegex(ValueError, "pilot"):
            audit.verify_selection(self.lock)

    def test_different_business_sizes_determine_unique_cell_counts(self):
        row = dict(correct=6, target_correct=2, equal_business=(1 + 2 / 3 + 2 / 5) / 3)
        self.assertEqual(audit.recover(row, (2, 3, 5), 1, "sample"), [2, 2, 2])

    def test_aggregate_edits_are_detected_before_the_integrity_check(self):
        for path, value in (
            ("requests", 978), ("decisions", 2938), ("intents", 96),
            ("methods.policy.correct", 1452), ("methods.policy.fixed", 131),
            ("methods.policy.pooled", 0.4690110239123441),
            ("methods.policy.equal_business", 1453 / 2937),
            ("methods.policy.target", 0.5), ("methods.policy.other", 0.5),
            ("methods.policy.equal_intent", float("nan")),
            ("methods.base.broken", False), ("methods.ordinary.correct", 1345.0),
            ("by_focus.curekart.nearest.equal_business", 0.355662),
            ("by_focus.curekart.ordinary.target_correct", 435),
            ("by_focus.powerplay11.call_rate", 0.2), ("by_focus.sofmattress.calls_on_other", 201),
            ("by_focus.powerplay11.specialist_minus_shared.tie_share", 0.5),
            ("by_focus.curekart.specialist_minus_shared.tie_share", None),
            ("by_focus.curekart.specialist_minus_shared.other", 0.0),
            ("specialist_vs_shared.fixed", 235), ("specialist_vs_shared.correct", 1438),
        ):
            with self.subTest(path=path):
                data = copy.deepcopy(self.data)
                node = data
                *prefix, key = path.split(".")
                for name in prefix:
                    node = node[name]
                node[key] = value
                with self.assertRaises(ValueError):
                    self.score(data)

    def test_policy_cannot_change_to_a_different_valid_batch(self):
        row = self.data["by_focus"]["curekart"]
        row["policy"] = row["specialist"]
        with self.assertRaisesRegex(ValueError, "policy action"):
            self.score(self.data)

    def test_impossible_pairs_despite_balanced_totals(self):
        # A gain in the first business cannot cancel a loss in the second.
        for flips in (0, 2):
            with self.assertRaisesRegex(ValueError, "impossible paired"):
                audit.changes(dict(correct=1, fixed=flips, broken=flips),
                              [0, 1], [1, 0], [1, 1], "sample")
        pair = self.data["specialist_vs_shared"]
        pair.update(fixed=160, broken=105)
        with self.assertRaisesRegex(ValueError, "called pairs"):
            self.score(self.data)

    def test_call_constraints_even_with_matching_call_rate(self):
        row = self.data["by_focus"]["curekart"]
        row.update(calls=115, call_rate=115 / 979)
        with self.assertRaisesRegex(ValueError, "specialist calls"):
            self.score(self.data)
        row.update(calls=400, call_rate=400 / 979, calls_on_other=0)
        with self.assertRaisesRegex(ValueError, "outside calls"):
            self.score(self.data)

    def test_primary_boundary_includes_one_point_but_excludes_zero_lower_bound(self):
        self.assertTrue(audit.passed(0.01, 1e-12))
        self.assertFalse(audit.passed(0.01, 0))
        self.assertFalse(audit.passed(0.02, -0.001))
        self.assertFalse(audit.passed(0.009999, 0.001))

    def test_difference_interval_and_primary_decision(self):
        scores = self.score(self.data)
        for key, value in (("difference", 0.01), ("lower", 0.3), ("upper", float("inf"))):
            data = copy.deepcopy(self.data)
            data["comparisons"]["policy_minus_base"][key] = value
            with self.assertRaises(ValueError):
                audit.verify_comparisons(data, scores, "reweighted")
        for decision in (0, True):
            self.data["specialist_advantage"] = decision
            with self.assertRaisesRegex(ValueError, "decision"):
                audit.verify_comparisons(self.data, scores, "reweighted")

    def test_lock_substitution_source_identity_and_duplicate_keys(self):
        self.lock["selected"]["margin"] = 0.5
        altered = json.dumps(self.lock).encode()
        self.data["lock"] = hashlib.sha256(altered).hexdigest()
        with patch.object(Path, "read_bytes", side_effect=[altered, json.dumps(self.data).encode()]):
            with self.assertRaisesRegex(ValueError, "Selection lock"):
                audit.verify(FOLDER)
        with patch.object(audit, "SOURCES", audit.SOURCES[:-1]):
            with self.assertRaisesRegex(ValueError, "source or protocol"):
                audit.verify(FOLDER)
        with patch.object(Path, "read_bytes", side_effect=[self.raw, b'{"n": 1, "n": 2}']):
            with self.assertRaisesRegex(ValueError, "Duplicate"):
                audit.verify(FOLDER)

    def test_unreconstructable_statistics_still_match_published_record(self):
        for row, key in ((self.data["methods"]["nearest"], "equal_intent"),
                         (self.data["comparisons"]["policy_minus_base"], "lower")):
            original = row[key]
            row[key] = original + 0.0001
            raw = json.dumps(self.data).encode()
            with patch.object(Path, "read_bytes", side_effect=[self.raw, raw]):
                with self.assertRaisesRegex(ValueError, "published archive"):
                    audit.verify(FOLDER)
            row[key] = original
