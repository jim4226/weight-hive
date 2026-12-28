"""Check the appendix variance identity against exact small populations."""

from fractions import Fraction
from itertools import combinations
from math import comb
from statistics import mean, variance
import unittest


def check(width, groups, draws, balanced):
    e = len(groups)
    q, r = divmod(draws, e)
    a = Fraction(draws, e)
    if balanced:
        v = Fraction(r * (e - r), e * e)
    else:
        v = a * Fraction(e - 1, e) * Fraction(width * e - draws, width * e - 1)
    w = mean(variance(g) for g in groups)
    b = variance(mean(g) for g in groups)
    theory = e * ((a - a * a / width) * w + v * (b - w / width))
    ys = [item for g in groups for item in g]
    changes = []
    for subset in combinations(range(e * width), draws):
        counts = [sum(i // width == j for i in subset) for j in range(e)]
        if not balanced or max(counts) - min(counts) <= 1:
            changes.append(sum(ys[i] for i in subset))
    size = comb(e * width, draws)
    if balanced:
        size = comb(e, r) * comb(width, q)**(e-r) * comb(width, q+1)**r
    return size, len(changes), theory, mean((z - mean(changes))**2 for z in changes)


class Variance(unittest.TestCase):
    def test_partial_rounds_and_sign_change(self):
        for signs, expected in [
            ([[1, 1], [-1, -1], [0, 0]], 1),
            ([[1, -1], [1, -1], [1, -1]], -1),
            ([[1, -1], [0, 0], [-1, 0]], -1),
        ]:
            groups = [[Fraction(item) for item in g] for g in signs]
            for n in range(7):
                with self.subTest(groups=signs, n=n):
                    plain, even = [check(2, groups, n, flag) for flag in (False, True)]
                    for size, counted, formula, exact in (plain, even):
                        self.assertEqual(size, counted)
                        self.assertEqual(formula, exact)
                    if 2 <= n <= 4:
                        self.assertGreater((plain[-1] - even[-1]) * expected, 0)


if __name__ == "__main__":
    unittest.main()
