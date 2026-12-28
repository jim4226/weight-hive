"""Cohort isolation and the combined controller on invented examples."""

import unittest
from unittest.mock import patch
from types import SimpleNamespace
import numpy as np

from single import source, study, outcome


class SeparateComments(unittest.TestCase):
    def test_only_surviving_single_vote_from_established_cohort(self):
        texts = {str(k): f"retained comment {k}" for k in range(201)}
        votes = {k: {43: 3, 25: 4} for k in texts}
        texts.update(a="One new", b="Other new", c="Conflict", d="Repeated", e="repeated")
        votes.update(a={43: 1}, b={217: 2}, c={43: None}, d={25: 1}, e={43: 2})
        previous, keys, fresh = source.eligible(texts, votes)
        self.assertEqual(len(previous), 201)
        self.assertEqual(keys, {25: 0, 43: 1})
        self.assertEqual(fresh, dict(a=(1, 1)))

    def test_absent_readers_and_partial_sessions(self):
        ids = np.repeat(np.arange(62), np.arange(62) + 1)
        rows = list(study.orders(ids))
        self.assertEqual(len(rows), 20)
        out = []
        for group in rows:
            for session in group:
                valid = session[session >= 0]
                self.assertEqual(len(np.unique(ids[valid])), 1)
                out.extend(valid)
        self.assertEqual(sorted(out), list(range(len(ids))))

    def test_same_fresh_and_shared_rows_in_both_paths(self):
        rng = np.random.default_rng(907)
        sample = SimpleNamespace(
            common=rng.normal(size=(70, 3)),
            readers=np.array([2] * 70),
            labels=rng.integers(3, size=70),
            offsets=rng.normal(size=(67, 3)),
            tools=rng.normal(size=(67, 3, 3)),
        )
        order = np.pad(np.arange(70), (0, 26), constant_values=-1).reshape(3, 32)
        rules = {k: np.eye(3) * 0.5 for k in study.online.TYPES}
        cfg = {"rate": 0.5, "fraction": 0.5}
        for period in (1, 4):
            row = study.play(order, sample, rules, cfg, period)
            self.assertEqual(row["n"], 70)
            for k in ("fresh", "guard"):
                np.testing.assert_allclose(row[k], row[k + "_dense"])
            with patch.object(outcome, "DRAWS", 80):
                totals = outcome.report([row] * 2)
            self.assertAlmostEqual(totals["effects"]["guard_dense_over_guard"][0][0], 0.0)
            self.assertEqual(totals["n"], 140)
