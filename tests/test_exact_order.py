"""Compare exact order uncertainty with an exhaustive bootstrap on small strata."""
from collections import Counter
from itertools import product
from math import ceil
import unittest

from replaycheck.exact_order import convolve, endpoints


class TestOrderDistribution(unittest.TestCase):
    def test_all_paired_sequences(self):
        for panels in [((2,),), ((-2, 0, 3),), ((2, 2), (-3, -3, 2), (1, 5)),
                       ((3, 4, 1, -5), (10, -2, 0))]:
            draws = [p for p in panels for _ in p]
            ordered = sorted(map(sum, product(*draws)))
            first, hist = convolve(panels)
            self.assertEqual(Counter(ordered),
                             {first+i: n for i, n in enumerate(hist) if n})
            self.assertEqual(endpoints(first, hist),
                             [ordered[ceil(len(ordered)*p/40) - 1] for p in (1, 39)])

    def test_duplicate_masses_and_exact_boundary(self):
        self.assertEqual(endpoints(-20, [1]*40), [-20, 18])
        self.assertEqual(endpoints(-20, [0, 50, 0]), [-19, -19])
        self.assertEqual(convolve([(3, 3, 3, 3)]*37), (444, [4**148]))

    def test_invalid_input(self):
        for groups in [(), ((),), ((1.0, 2),), ((1, 2), ())]:
            with self.assertRaises(ValueError):
                convolve(groups)
        for arr in [[], [0, 0], [-1, 2]]:
            with self.assertRaises(ValueError):
                endpoints(0, arr)


if __name__ == "__main__":
    unittest.main()
