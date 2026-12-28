"""Small exhaustive checks for the independent reference comparisons."""

import heapq
import itertools
import unittest
from unittest.mock import patch

from replaycheck import design as d
from replaycheck.reference_audit import count_audit, frontier, ranked


class ReferenceTest(unittest.TestCase):
    def test_banks_and_exact_expectation(self):
        before = [4, 5, 2, 3, 6]
        after = [3, 3, 7, 3, 8]
        for scores in itertools.product((-1, 0, 1), repeat=5):
            with patch.object(d, "N", 5):
                actual, expected = frontier(before, after, scores)
            for k in range(6):
                bank = []
                for t, v in enumerate(scores):
                    heapq.heappush(bank, (v, -t))
                    if len(bank) > k:
                        heapq.heappop(bank)
                active = {-t for _, t in bank}
                self.assertEqual(active, set(ranked(scores)[:k]))

                def result(retained):
                    return sum(y if i in retained else x
                               for i, (x, y) in enumerate(zip(before, after)))

                self.assertEqual(actual[k], result(active))
                totals = [result(s) for s in itertools.combinations(range(5), k)]
                self.assertEqual(5 * sum(totals), len(totals) * expected[k])

    def test_wrong_length(self):
        with self.assertRaises(ValueError):
            frontier([0], [1], [1])

    def test_count_uses_earliest_max_and_same_gate(self):
        spec = next(d.runs())
        # Parent ties for every count, so count maximization must keep.
        row = [0] * 10
        rec = dict(digest="0"*64, gain=[0]*d.N,
                   log=[[row.copy() for _ in range(d.N)] for _ in range(2)])
        self.assertEqual(count_audit(spec, rec), [0, 0])
        rec["log"][0][0][0] = d.FORK
        with self.assertRaises(ValueError):
            count_audit(spec, rec)
        rec["log"][0][0] = [1, 0, 2, 3, 0, 0, 3, 3, 0, 0]
        rec["log"][1][0] = rec["log"][0][0].copy()
        rec["gain"][0] = 1
        self.assertEqual(count_audit(spec, rec), [0, 0])
        rec["log"][0][0][1] = 1
        with self.assertRaises(ValueError):
            count_audit(spec, rec)


if __name__ == "__main__":
    unittest.main()
