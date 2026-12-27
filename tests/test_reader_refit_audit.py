"""Tamper checks on synthetic aggregate reader records."""

from copy import deepcopy
import unittest
from unittest.mock import patch

from tools import audit_reader_refit as audit


class RefitAuditTest(unittest.TestCase):
    def test_confidence_bins_match_ece_accuracy_and_counts(self):
        bins = [[0, 0, 0.0] for _ in range(10)]
        bins[5], bins[8] = [2, 1, 1.1], [2, 2, 1.7]
        metric = dict(correct=3, accuracy=0.75, loss=0.5, brier=0.4, ece=0.1, bins=bins)
        audit.check_calibration(metric, 4)
        for key, value in (("accuracy", 0.5), ("correct", 2), ("brier", 0.01), ("ece", 0.01)):
            with self.subTest(field=key), self.assertRaises(ValueError):
                audit.check_calibration(dict(metric, **{key: value}), 4)
        bins[8][2] = 1.99
        with self.assertRaises(ValueError):
            audit.check_calibration(metric, 4)

    def test_disagreements_are_conditioned_on_split_comments(self):
        prior = dict(split=dict(comments=2, rows=5), unanimous=dict(comments=1))
        counts = {2: 2, 3: 1}
        methods = dict(
            blind=dict(correct=0, ties=4, accuracy=0.5),
            table=dict(correct=2, ties=0, accuracy=0.5),
            hard=dict(correct=2, ties=1, accuracy=0.625),
            enabled=dict(correct=3, ties=0, accuracy=0.75),
        )
        comparisons = dict(
            enabled_minus_table=dict(change=0.25, low=-0.25, high=0.75),
            enabled_minus_hard=dict(change=0.125, low=0.0, high=0.25),
        )
        item = dict(comments=2, pairs=4, methods=methods, comparisons=comparisons)
        audit.check_assignment(item, prior, counts)
        for key in ("blind", "hard", "enabled"):
            modified = deepcopy(item)
            modified["methods"][key]["ties"] += 1
            with self.subTest(method=key), self.assertRaises(ValueError):
                audit.check_assignment(modified, prior, counts)
        with self.assertRaises(ValueError):
            audit.check_assignment(dict(item, comments=3), prior, counts)
        comparisons["enabled_minus_table"]["change"] = 0.5
        with self.assertRaises(ValueError):
            audit.check_assignment(item, prior, counts)

    def test_the_replayed_reference_must_match_both_metrics(self):
        baseline = dict(correct=5, loss=1.1)
        audit.reference(baseline, baseline, "baseline")
        for changed in (dict(correct=6, loss=1.1), dict(correct=5, loss=1.2)):
            with self.assertRaises(ValueError):
                audit.reference(changed, baseline, "baseline")

    def test_audit_rejects_changed_contrasts_and_goals_even_without_hashes(self):
        bins = [[0, 0, 0.0] for _ in range(10)]
        bins[5] = [4, 2, 2.0]
        score = dict(correct=2, accuracy=0.5, loss=1.0, brier=0.6, ece=0.0, bins=bins)
        flat = dict(change=0.0, low=0.0, high=0.0)
        pair = dict(fixed=0, broken=0, groups=[[2, 0, 2]], accuracy=flat, loss=flat)
        shared = dict(comments=2, rows=4, draws=10000, seed=943715, features="f", lock="l")
        old = dict(
            **shared,
            methods={name: score for name in ("refit", "refit_table", "enabled")},
            comparisons={"enabled_minus_table": pair},
            unanimous=dict(comments=1, rows=2),
            split=dict(comments=1, rows=2),
        )
        tie = dict(correct=0, ties=1, accuracy=0.5)
        summary = dict(
            **shared,
            reused_test=True,
            methods={name: score for name in audit.METHODS},
            comparisons={name: deepcopy(pair) for name in audit.PAIRS},
            goals=dict(over_offsets=False, over_both=False),
            assignment=dict(
                pairs=1,
                comments=1,
                methods=dict(blind=tie, enabled=tie, table=tie, hard=tie),
                comparisons=dict(enabled_minus_table=flat, enabled_minus_hard=flat),
            ),
        )
        with patch.object(audit.r, "ROWS", 4), patch.object(audit.r, "COMMENTS", 2):
            audit.check_summary(summary, old)
            with self.assertRaises(ValueError):
                audit.check_summary(dict(summary, reused_test=False), old)
            with self.assertRaises(ValueError):
                audit.check_summary(dict(summary, goals=dict(over_offsets=True, over_both=True)), old)
            summary["comparisons"]["enabled_minus_hard"]["fixed"] = 1
            with self.assertRaises(ValueError):
                audit.check_summary(summary, old)
