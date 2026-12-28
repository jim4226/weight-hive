"""Brute-force checks of conditional redraws. No checkpoint or example labels."""

import itertools
import unittest
from fractions import Fraction

from replaycheck import redraw


class Redraw(unittest.TestCase):
    def test_every_small_population(self):
        for items in itertools.combinations_with_replacement((-1, 0, 1), 6):
            for n in range(7):
                subs = list(itertools.combinations(items, n))
                p = Fraction(sum(sum(s) >= 0 for s in subs), len(subs))
                self.assertEqual(
                    redraw.uniform(6, items.count(1), items.count(-1), n), float(p)
                )

    def test_every_permutation_two_rows_three_keys(self):
        # Balanced sampling can select two complete rounds or a partial third key.
        for items in [
            [1, 1, -1, -1, -1, 0],
            [0, 0, -1, 0, 1, 0],
            [1, 0, 1, -1, -1, -1],
        ]:
            groups = [(items[i:i+2].count(1), items[i:i+2].count(-1)) for i in (0, 2, 4)]
            for n in range(7):
                wins = total = 0
                for ranks in itertools.permutations(range(6)):
                    chosen = []
                    while len(chosen) < n:
                        seen = set()
                        for j in ranks:
                            if j not in chosen and j // 2 not in seen:
                                chosen.append(j)
                                seen.add(j // 2)
                            if len(chosen) == n:
                                break
                    wins += sum(items[i] for i in chosen) >= 0
                    total += 1
                self.assertEqual(redraw.spread(groups, 2, n), wins / total)

    def test_one_exposed_key(self):
        # A fresh audit spread over one key uses every row. A single regression vetoes.
        z = redraw.row([(0, 1)], 4, True, False)
        self.assertEqual(z["fresh_original"], .75)
        for name in ("fresh_omit", "fresh_exposed", "all_exposed_rows"):
            self.assertEqual(z[name], 0)

    def test_opposing_keys(self):
        # Exactly eight rows per key. Every balanced draw ties.
        z = redraw.row([(16, 0), (0, 16)], 2, False, True)
        self.assertEqual(z["fresh_exposed"], 1)
        self.assertEqual(z["all_exposed_rows"], 1)
        self.assertLess(z["fresh_original"], 1)
        self.assertEqual(z["fresh_omit"], z["fresh_original"])

    def test_single_loss_probability(self):
        for n in range(1, 30):
            groups = [(0, 1)] + [(0, 0)] * (n-1)
            self.assertAlmostEqual(1 - redraw.spread(groups), 1 / n)
            groups[0] = (0, 16)
            self.assertAlmostEqual(1 - redraw.spread(groups), min(1, 16 / n))

    def test_bounds(self):
        for groups in ([], [(-2, 0)], [(1, 16)], [(1, 0), (5, 5)]):
            with self.assertRaises(ValueError):
                redraw.row(groups, 1, True, True)


if __name__ == "__main__":
    unittest.main()
