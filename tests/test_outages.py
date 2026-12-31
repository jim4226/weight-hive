"""Independent checks for the post hoc frozen-parent stress test."""

from collections import Counter
import gzip
from itertools import combinations, product
import json
from math import comb
import unittest

from replaycheck import design as d, outages as o


def brute_force(bank, lost):
    """Remove physical slots and count the unique accessible tasks."""
    tasks = [i for i, (_, _, copies) in enumerate(bank) for _ in range(copies)]
    histogram = Counter()
    for failed in combinations(range(len(tasks)), lost):
        active = {key for i, key in enumerate(tasks) if i not in failed}
        histogram[tuple(sum(bank[i][j] for i in active) for j in (0, 1))] += 1
    return histogram


class Outages(unittest.TestCase):
    def test_only_practice_rank_controls_storage_and_ties_use_arrival_order(self):
        for values in product((-1, 0, 1), repeat=4):
            for k in (2, 3, 4):
                expected = sorted(range(len(values)), key=values.__getitem__, reverse=True)[:k]
                self.assertEqual(o.allocate(values, k), tuple(expected))
                self.assertEqual(o.allocate(values, k, backup=True), tuple(expected[:-1] + expected[:1]))

    def test_joint_outcome_matches_individual_slot_enumeration(self):
        # Two distinct tasks with identical gains must still count separately.
        for copies in product((1, 2, 3), repeat=3):
            bank = [(2, -1, copies[0]), (-3, 5, copies[1]), (2, -1, copies[2])]
            for lost in range(sum(copies) + 1):
                self.assertEqual(o.distribution(bank, lost), brute_force(bank, lost))

    def test_marginals_can_disagree_with_the_joint_event(self):
        # Exactly one answer order improves in each case. The other order ties.
        sample = o.summarize({((1, 0, 1), (0, 1, 1)): 3}, 1, 2)
        self.assertEqual(sample["cases"], 6)
        self.assertEqual(sample["wins"], dict(fitted=3, reversed=3))
        self.assertEqual(sample["wins_both"], 0)
        self.assertEqual(sample["histories_winning_every_pattern"], 0)

    def test_history_weights_and_failure_patterns_are_separate(self):
        banks = {((5, 3, 2),): 2, ((-1, 1, 1), (4, 6, 1)): 1}
        result = o.summarize(banks, 1, 10)
        self.assertEqual(result["histories"], 3)
        self.assertEqual(result["cases"], 6)
        self.assertEqual(result["wins_both"], 5)
        self.assertEqual(result["histories_winning_every_pattern"], 2)
        self.assertEqual(result["answer_gain"], dict(fitted=23, reversed=19))
        self.assertEqual(result["gain_pp"], dict(fitted=38.333333, reversed=31.666667))
        self.assertEqual(o.summarize(banks, 2, 10)["wins_both"], 0)

    def test_full_capacity_expectation_from_task_survival_probabilities(self):
        # More than 155 million possible failures, without enumerating them.
        bank = ((7, -2, 2),) + tuple((i % 4 - 2, i % 5 - 1, 1) for i in range(28))
        result = o.summarize({bank: 1}, 15, 1440)
        self.assertEqual(result["cases"], comb(30, 15))
        for j, name in enumerate(("fitted", "reversed")):
            expected = sum(row[j]*(comb(30, 15) - comb(30-row[2], 15-row[2])) for row in bank)
            self.assertEqual(result["answer_gain"][name], expected)

    def test_invalid_settings(self):
        for capacity in (-1, 0, 1, 4, 2.0):
            with self.assertRaises(ValueError):
                o.allocate([0, 1, 2], capacity)
        for bad in (-1, 3, 0.5):
            with self.assertRaises(ValueError):
                o.distribution(((0, 0, 2),), bad)
        with self.assertRaises(ValueError):
            o.distribution(((0, 0, 0),), 0)
        with self.assertRaises(ValueError):
            o.summarize({((1, 2, 1),): 1, ((3, 4, 2),): 1}, 1, 10)

    def test_default_results_against_direct_enumeration_of_released_counts(self):
        report = o.analysis(d.OUT, 8, 1)
        for model, layouts in report["models"].items():
            # Read raw arrays directly. No ledger, bank compression or dynamic program.
            with gzip.open(d.OUT / f"{model}-reference-decisions.json.gz") as f:
                decisions = json.load(f)
            with gzip.open(d.OUT / f"{model}-reference-counts.json.gz") as f:
                counts = json.load(f)
            for policy, rows in layouts.items():
                for result in rows:
                    pairs = []
                    robust = 0
                    for spec, log, raw in zip(d.runs(), decisions, counts, strict=True):
                        _, _, j, _, order = spec
                        ranked = sorted(zip(log["gain"], order), key=lambda x: -x[0])
                        selected = [key for _, key in ranked[:8]]
                        if policy == "backup":
                            selected[7] = selected[0]
                        outcomes = []
                        for lost in combinations(range(8), result["missing"]):
                            keys = {key for i, key in enumerate(selected) if i not in lost}
                            outcomes.append(tuple(sum(raw[1][a][i] - raw[0][a][i] for i in keys)
                                                  for a in (j, 1-j)))
                        pairs.extend(outcomes)
                        robust += all(min(pair) > 0 for pair in outcomes)
                    self.assertEqual(result["histories_winning_every_pattern"], robust)
                    self.assertEqual(result["cases"], len(pairs))
                    self.assertEqual(result["wins_both"], sum(min(p) > 0 for p in pairs))
                    for i, name in enumerate(("fitted", "reversed")):
                        self.assertEqual(result["answer_gain"][name], sum(p[i] for p in pairs))
                        self.assertEqual(result["wins"][name], sum(p[i] > 0 for p in pairs))


if __name__ == "__main__":
    unittest.main()
