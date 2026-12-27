"""Compare the subset shortcut with direct application of every small placement."""

import unittest
from collections import Counter
from itertools import product

import numpy as np

from forwarding.enumerate_routes import enumerate_scores, shared_hits
from forwarding.learning import apply
from scope.edits import Batch, Head


class EnumerationTest(unittest.TestCase):
    def check_distribution(self, result, values):
        self.assertEqual(result["policies"], len(values))
        self.assertEqual(result["histogram"], [list(p) for p in sorted(Counter(values).items())])
        self.assertEqual(result["mean_correct"], sum(values) / len(values))
        self.assertEqual(result["best_correct"], max(values))
        endpoints = np.quantile(values, [0.025, 0.975], method="inverted_cdf")
        self.assertEqual(result["central_95"], endpoints.tolist())

    def check_rank(self, result, values, score):
        self.assertEqual(result["lower"], sum(x < score for x in values))
        self.assertEqual(result["tied"], sum(x == score for x in values))
        self.assertEqual(result["higher"], sum(x > score for x in values))

    def test_against_every_direct_route(self):
        rng = np.random.default_rng(277)
        group = np.repeat(np.arange(5), [1, 2, 3, 3, 5])
        rng.shuffle(group)
        truth = rng.integers(0, 4, len(group))
        data = Batch(
            rng.normal(size=(len(group), 3)), rng.normal(size=(len(group), 6)), group, None
        )
        head = Head(rng.normal(size=(3, 4)), rng.normal(size=4))
        bank = rng.normal(size=(5, 6, 4))
        refs = {"one": (1, 1, 2, 0, 2), "two": (2, 2, 0, 1, 1)}
        table, gap = shared_hits(head(data.x), data.z @ bank, group, truth)
        self.assertGreater(gap, 0)
        found = enumerate_scores(table, np.bincount(group), 2, 2, refs)
        direct = {}
        for route in product(range(3), repeat=5):
            scores, calls = apply(head, bank, data, np.array(route))
            direct[route] = (int((scores.argmax(1) == truth).sum()), int(calls.sum()))
        ceiling = max(hit for hit, _ in direct.values())
        self.assertEqual(found["unrestricted"], {"policies": 3**5, "best_correct": ceiling})
        same = [v for k, v in direct.items() if k.count(1) == 2 and k.count(2) == 2]
        values = [hits for hits, cost in same]
        self.check_distribution(found["distribution"], values)
        for name, route in refs.items():
            correct, calls = direct[route]
            result = found["references"][name]
            self.assertEqual((result["correct"], result["calls"]), (correct, calls))
            self.check_rank(result["all"], values, correct)
            matched = [hits for hits, cost in same if cost == calls]
            self.check_distribution(result["same_calls"], matched)
            self.check_rank(result["same_calls"], matched, correct)

    def test_equal_scores_and_duplicate_call_budgets(self):
        base = np.zeros((6, 2))
        table, gap = shared_hits(
            base, np.zeros((3, 6, 2)), np.arange(6) % 3, np.array([0, 1, 0, 0, 1, 1])
        )
        self.assertEqual(gap, 0)
        refs = {"one": [1, 2, 0], "two": [2, 0, 1]}
        result = enumerate_scores(table, np.array([2, 2, 2]), 1, 1, refs)
        self.assertEqual(result["distribution"]["histogram"], [[3, 6]])
        for target in result["references"].values():
            self.assertEqual(target["all"], {"lower": 0, "tied": 6, "higher": 0})
            self.assertEqual(target["same_calls"]["tied"], 6)
        self.assertEqual(result["unrestricted"]["best_correct"], 3)

    def test_oracle_can_keep_only_beneficial_local_effects(self):
        # Writing either patch helps its own locale at the expense of the other.
        table = np.array([[1, 1], [2, 0], [0, 2], [0, 0]])
        for writes, expected in ((0, 2), (2, 0)):
            result = enumerate_scores(table, np.array([2, 2]), writes, 0, {"r": [writes // 2] * 2})
            self.assertEqual(result["distribution"]["histogram"], [[expected, 1]])
            self.assertEqual(result["unrestricted"]["best_correct"], 4)

    def test_reject_unmatched_refs_and_bad_inputs(self):
        table = np.zeros((8, 3), dtype=int)
        sizes = np.ones(3, dtype=int)
        for route in ([1, 2, 2], [1, 2], [1, 2, 3]):
            with self.assertRaises(ValueError):
                enumerate_scores(table, sizes, 1, 1, {"ref": route})
        with self.assertRaises(ValueError):
            enumerate_scores(table, sizes, 2, 2, {})
        with self.assertRaises(ValueError):
            shared_hits(np.array([[np.nan, 0.0]]), np.zeros((1, 1, 2)), [0], [0])


if __name__ == "__main__":
    unittest.main()
