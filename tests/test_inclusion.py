"""Compare exact inclusion with exhaustive ordered samples on tiny populations."""

from fractions import Fraction
from itertools import permutations
from math import comb, perm
import unittest

from replaycheck.inclusion import chances, conditional, contributions


class TestInclusion(unittest.TestCase):
    def test_complete_enumeration(self):
        for scores in ([1], [2, 2, 4, 0], [0, 0, 0, 0, 0], [9, -7, 2, 0, 2, 2]):
            n = len(scores)
            for count in range(1, n+1):
                for k in range(count+1):
                    total = [0] * n
                    for order in permutations(range(n), count):
                        ranked = sorted(order, key=lambda i: -scores[i])
                        for i in ranked[:k]:
                            total[i] += 1
                    expected = [Fraction(v, perm(n, count)) for v in total]
                    self.assertEqual(expected, chances(scores, count, k))

    def test_exact_tied_draws_at_study_size(self):
        # Second derivation. Sample the strictly better keys and the ties
        # separately, then randomize the available slots among sampled ties.
        for n in (36, 37):
            for h in range(n):
                for t in range(1, n-h+1):
                    total = Fraction()
                    for a in range(min(h, 7) + 1):
                        for b in range(t):
                            below = 29-a-b
                            if 0 <= below <= n-h-t:
                                ways = comb(h, a) * comb(t-1, b) * comb(n-h-t, below)
                                total += ways * min(Fraction(1), Fraction(8-a, b+1))
                    self.assertEqual(total/comb(n-1, 29), conditional(n, 30, 8, h, t))

    def test_uniform_vs_ranked_contributions(self):
        # A single key leads every ranking and improves on both fitted
        # orientations, then loses the same amount on a changed mapping.
        ledger = {(j, k): (int(k == 0), int(k == 0), -int(k == 0))
                  for j in (0, 1) for k in range(37)}
        one = Fraction(100*(30-8), 37*30*48)
        self.assertEqual(contributions(ledger, 1), [one] + [0]*36)
        self.assertEqual(contributions(ledger, 2), [-one] + [0]*36)
        with self.assertRaises(ValueError):
            contributions(ledger, 0)
        # Exchanging gains across the two training orientations cancels exactly.
        ledger[1, 0] = (1, -1, 1)
        self.assertEqual(contributions(ledger, 1), [0]*37)

    def test_conditional_extremes(self):
        self.assertEqual(conditional(37, 30, 8, 0, 1), 1)
        self.assertEqual(conditional(37, 30, 8, 36, 1), 0)
        self.assertEqual(conditional(37, 30, 8, 0, 37), Fraction(8, 30))
        for args in [(6, 1, 1, 5, 2), (1, 0, 0, 0, 1), (4, 2, 3, 1, 1)]:
            with self.assertRaises(ValueError):
                conditional(*args)


if __name__ == "__main__":
    unittest.main()
