"""Synthetic routing counts only, without model features or evaluation labels."""

import random
import unittest
from collections import defaultdict
from itertools import combinations_with_replacement, product
from statistics import fmean

from keyless import report


def group(n, step=None):
    seen = step is None
    gain = n // 4 if seen else step * n // 16
    base = n // 2
    right = n if seen else 0
    return [
        [base, 0, 0],
        [base + (gain if seen else 0), right, right],
        [base + gain, n, right],
        [base + gain // 2, n // 2, right // 2],
        [base, n, 0],
        [base, 0, 0],
    ]


def toy():
    sizes = [18] + [32] * 54
    return {
        "model": "qwen",
        "commitment": "a" * 64,
        "sizes": sizes,
        "rows": [
            {"new": [group(16 * w, step) for step in range(1, 5)], "return": group(64 * w)}
            for w in sizes
        ],
    }


class Keyless(unittest.TestCase):
    def test_rates_are_per_task_and_routing_is_unconditional(self):
        raw = toy()
        raw["rows"][0]["new"][3][4][0] = 16 * 18
        methods = report.scores(raw)["methods"]
        self.assertEqual(methods["body"]["new"][-1], round(50 + 50 / 55, 4))
        gate = methods["gate"]
        self.assertEqual(gate["new"], [53.125, 56.25, 59.375, 62.5])
        self.assertEqual(gate["return"], 62.5)
        for metric in ("new_call", "return_call", "return_right"):
            self.assertEqual(gate[metric], 50)
        self.assertEqual(gate["new_vs_base"]["delta"], 12.5)
        self.assertEqual(gate["return_vs_base"]["delta"], 12.5)
        self.assertEqual(gate["return_vs_key"], {"delta": -12.5, "interval": [-12.5, -12.5]})

    def test_paired_bootstrap_interpolates(self):
        a = [100 * i / (13 + i) for i in range(55)]
        b = [20 + i / 7 for i in range(55)]
        rng = random.Random(72271)
        d = [x - y for x, y in zip(a, b)]
        draws = sorted(fmean(rng.choices(d, k=55)) for _ in range(10000))
        lower = 0.025 * draws[249] + 0.975 * draws[250]
        upper = 0.975 * draws[9749] + 0.025 * draws[9750]
        self.assertEqual(
            report.contrast(a, b),
            {"delta": round(fmean(d), 4), "interval": [round(lower, 4), round(upper, 4)]},
        )

    def test_invalid_calls_and_hit_changes(self):
        for index, cell in (
            (0, [16, 1, 0]),  # base called
            (1, [24, 32, 31]),  # key missed
            (2, [24, 31, 31]),  # nearest abstained
            (2, [23, 32, 32]),  # correct ID gave a different answer
            (3, [20, 16, 15]),  # rejected more right IDs than rejections
            (3, [19, 2, 2]),  # changed three hits on two calls
            (3, [21, 30, 30]),  # changed three nearest hits on two rejections
            (4, [16, 32, 1]),  # text retrieval depends on the display
            (5, [16, 4, 2]),  # gate added right IDs
            (5, [16, False, 0]),  # reject booleans even when equal to zero
        ):
            cells = group(32)
            cells[index] = cell
            with self.subTest(index=index, cell=cell), self.assertRaises(ValueError):
                report.validate_group(cells, 32, True)

    def test_incompatible_shared_base_and_key(self):
        # Each router is possible alone, but one requires disjoint base and key
        # hits, while the other requires one overlapping hit.
        pair = [[2, 4, 4], [4, 2, 2]]
        other = [[2, 4, 4], [3, 2, 2]]
        self.assertEqual(report.overlaps(4, 2, 2, *pair), 1)
        self.assertEqual(report.overlaps(4, 2, 2, *other), 2)
        with self.assertRaises(ValueError):
            report.validate_group([[2, 0, 0], [2, 4, 4], *pair, *other], 4, True)

    def test_exhaustive_small_binary_tables(self):
        # Brute force the indicator outcomes of three observations. The nearest
        # and keyed predictions must agree on each correctly routed item.
        single = [
            (b, k, h, call, right, h if call else b, call * right, b * k)
            for b, k, h, call, right in product((0, 1), repeat=5)
            if not right or k == h
        ]
        possible = defaultdict(int)
        for rows in combinations_with_replacement(single, 3):
            *case, overlap = map(sum, zip(*rows))
            possible[tuple(case)] |= 1 << overlap
        for case in product(range(4), repeat=7):
            b, k, h, c, r, g, z = case
            self.assertEqual(
                report.overlaps(3, b, k, [h, 3, r], [g, c, z]), possible.get(case, 0), case
            )

    def test_controls_and_task_inventory(self):
        raw = toy()
        raw["rows"][0]["new"][0][2][2] = 1
        with self.assertRaises(ValueError):
            report.validate(raw)
        raw = toy()
        raw["rows"][0]["new"][0][0][0] += 1
        raw["rows"][0]["new"][0][1][0] += 1
        raw["rows"][0]["new"][0][5][0] += 1
        with self.assertRaisesRegex(ValueError, "Frozen accuracy changed"):
            report.validate(raw)
        for key, value in (("sizes", [32] * 55), ("rows", []), ("commitment", "old")):
            with self.assertRaises(ValueError):
                report.validate({**toy(), key: value})


if __name__ == "__main__":
    unittest.main()
