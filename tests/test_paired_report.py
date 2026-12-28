"""Synthetic count checks for the paired dialogue analysis."""

import json
import unittest

from paired import report

OLD = [f"D{i:02d}" for i in range(16)]
HELD = OLD[:6] + OLD[7:]
OUTSIDE = ["A", "B", "C"]
DOMAINS = OUTSIDE + HELD
CHECKED = [9, 6, 7, 5, 3, 9, 0, 0, 15, 13, 7, 12, 14, 15, 9]


def counts(n):
    # No constraint on the canonical first-token diagnostic.
    return [n, n, 2 * n, 2 * n, 32, 0, 0, max(0, n - 8), max(0, 8 - n)]


def fixture():
    rows = []
    for d in DOMAINS:
        for fold in range(4) if d in OUTSIDE else [OLD.index(d) % 4]:
            for seed in range(4):
                n = 7 + fold + seed if d in OUTSIDE else CHECKED[HELD.index(d)]
                rows.append(
                    {
                        "domain": d,
                        "fold": fold,
                        "seed": seed,
                        "arms": {
                            "base": counts(8),
                            "checked": counts(n),
                            "count": counts(6),
                            "share": counts(9),
                        },
                    }
                )
    return rows


class PairedReportTest(unittest.TestCase):
    def test_domain_averages_and_paired_interpolation(self):
        rows = fixture()
        self.assertEqual(len(rows), 108)
        result = report.summarize(rows[::-1], OLD, DOMAINS)
        self.assertEqual(json.loads(json.dumps(result)), result)
        held = result["held"]
        self.assertEqual(held["n_domains"], 15)
        self.assertEqual(held["histories_per_domain"], 4)
        self.assertEqual(held["sums"]["D00"]["checked"]["strict_gains"], 4)
        self.assertEqual(held["denominators_per_domain"]["strict_losses"], 64)
        self.assertEqual(held["denominators_per_domain"]["first_correct"], 128)
        self.assertEqual(held["percent"]["checked"]["strict_both"], 51.66667)
        self.assertEqual(held["percent"]["share"]["strict_single"], 56.25)
        self.assertEqual(held["percent"]["share"]["first_correct"], 0)
        self.assertEqual(held["percent"]["share"]["stopped"], 100)
        # For this vector the lower quantile interpolates between sums
        # -33 and -32 per history. A nearest-rank implementation differs.
        self.assertEqual(
            held["strict_both"],
            {
                "checked_vs_base": {
                    "delta": 1.66667,
                    "interval": [-13.34375, 16.66667],
                },
                "count_vs_base": {"delta": -12.5, "interval": [-12.5, -12.5]},
                "share_vs_base": {"delta": 6.25, "interval": [6.25, 6.25]},
                "checked_vs_count": {
                    "delta": 14.16667,
                    "interval": [-0.84375, 29.16667],
                },
                "checked_vs_share": {
                    "delta": -4.58333,
                    "interval": [-19.59375, 10.41667],
                },
            },
        )

    def test_histories_in_each_domain_stay_together(self):
        rows = fixture()
        for row in rows:
            if row["domain"] in HELD:
                row["arms"]["checked"] = counts(5 + row["seed"])
        contrasts = report.summarize(rows, OLD, DOMAINS)["held"]["strict_both"]
        self.assertEqual(
            contrasts["checked_vs_base"],
            {"delta": -9.375, "interval": [-9.375, -9.375]},
        )

    def test_outside_descriptive_only(self):
        group = report.summarize(fixture(), OLD, DOMAINS)["outside"]
        self.assertEqual(group["n_domains"], 3)
        self.assertEqual(group["histories_per_domain"], 16)
        self.assertEqual(group["denominators_per_domain"]["same_reply"], 256)
        self.assertEqual(group["denominators_per_domain"]["strict_single"], 512)
        self.assertEqual(group["sums"]["A"]["checked"]["strict_losses"], 1)
        self.assertEqual(group["sums"]["A"]["checked"]["strict_gains"], 33)
        self.assertEqual(group["percent"]["checked"]["strict_both"], 62.5)
        self.assertEqual(group["strict_both"]["checked_vs_base"], {"delta": 12.5})
        for estimate in group["strict_both"].values():
            self.assertEqual(set(estimate), {"delta"})

    def test_equal_replies_can_have_one_correct_member(self):
        rows = fixture()
        rows[0]["arms"]["checked"] = [1, 2, 4, 5, 6, 1, 32, 0, 7]
        result = report.summarize(rows, OLD, DOMAINS)
        self.assertEqual(result["outside"]["sums"]["A"]["checked"]["same_reply"], 1)

    def test_domain_sets_and_histories(self):
        rows = fixture()
        for old, domains in (
            (OLD[::-1], DOMAINS),
            (OLD, DOMAINS[:-1]),
            (OLD, DOMAINS[:-1] + ["Z"]),
            (OLD, DOMAINS[:-1] + [DOMAINS[-2]]),
        ):
            with self.subTest(old=old, domains=domains), self.assertRaises(ValueError):
                report.summarize(rows, old, domains)
        with self.assertRaises(ValueError):
            report.summarize(rows[:-1], OLD, DOMAINS)
        with self.assertRaises(ValueError):
            report.summarize([rows[1], *rows[1:]], OLD, DOMAINS)
        for change in ({"domain": "D06"}, {"fold": False}, {"seed": 0.0}, {"extra": 1}):
            with self.subTest(change=change), self.assertRaises(ValueError):
                report.summarize([{**rows[0], **change}, *rows[1:]], OLD, DOMAINS)
        seven = next(r for r in rows if r["domain"] == "D07")
        seven["fold"] = HELD.index("D07") % 4
        with self.assertRaises(ValueError):
            report.summarize(rows, OLD, DOMAINS)

    def test_impossible_counts(self):
        rows = fixture()
        for bad in (
            counts(8)[:-1],
            [3, 3, 5, 6, 32, 0, 0, 0, 5],
            [0, 0, 17, 17, 32, 0, 0, 0, 8],
            [3, 2, 6, 7, 32, 0, 0, 0, 5],
            [3, 5, 9, 10, 32, 0, 0, 0, 5],
            [3, 3, 6, 6, 5, 0, 0, 0, 5],
            [3, 3, 6, 6, 7, 1, 0, 0, 5],
            [3, 3, 8, 8, 8, 1, 0, 0, 5],
            [3, 3, 6, 6, 32, 14, 0, 0, 5],
            [16, 16, 32, 32, 32, 0, 0, 9, 1],
            [0, 0, 0, 0, 32, 0, 0, 1, 9],
            [8, 8, 16, 16, 32, 0, 0, 0, 1],
            [8, 8, 16, 16, 32, 0, 33, 0, 0],
            [8, 8, 16, 16, 32, 0, False, 0, 0],
            [8, 8, 16, 16, 32, 0, -1, 0, 0],
        ):
            rows[0]["arms"]["checked"] = bad
            with self.subTest(counts=bad), self.assertRaises(ValueError):
                report.summarize(rows, OLD, DOMAINS)

    def test_reference_and_arm_set(self):
        rows = fixture()
        rows[1]["arms"]["base"][6] = 1
        with self.assertRaises(ValueError):
            report.summarize(rows, OLD, DOMAINS)
        rows = fixture()
        for row in rows:
            row["arms"]["base"][-2:] = [1, 1]
        with self.assertRaises(ValueError):
            report.summarize(rows, OLD, DOMAINS)
        rows = fixture()
        del rows[0]["arms"]["count"]
        with self.assertRaises(ValueError):
            report.summarize(rows, OLD, DOMAINS)


if __name__ == "__main__":
    unittest.main()
