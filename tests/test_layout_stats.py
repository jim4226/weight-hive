"""CPU checks using synthetic forecasts in memory. No study data required."""

import json
import random
import unittest
from contextlib import redirect_stdout
from copy import deepcopy
from io import StringIO
from pathlib import Path
from statistics import fmean
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

from layoutcheck import grade, stats
from prospect import plan

KEY = np.stack([np.roll(np.arange(48) % 2, i) for i in plan.STUDY]).astype(np.uint8)


def prediction(mode, k):
    fold, _, j, panel, order = stats.RUNS[k - 1]
    offset, step = {"original": (0, 1), "bf16": (2, 2), "fp32": (2, fold % 3)}[mode]
    n = np.arange(48)
    held = KEY[[plan.STUDY.index(i) for i in panel]]
    stages = np.stack([held ^ (n >= 20 + j + offset + t * step) for t in range(5)])
    old = np.zeros((4, 44, 48), np.uint8)
    # FP32 flips two answers per task relative to original, with unchanged accuracy.
    errors = np.roll(n >= (17 if mode == "bf16" else 18), int(mode == "fp32"))
    old[2] = KEY[[plan.STUDY.index(i) for i in order]] ^ errors
    decisions = np.zeros((44, 10), np.uint8)
    if mode == "bf16":
        decisions[:2, :2] = [[1, 1], [2, 0]]
    return {"panel": stages, "old": old, "decisions": decisions}


class Layout(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.reference = [
            {
                "panel": [[20 + j + t] * 11 for t in range(5)],
                "return": [18] * 44,
                "votes": [0] * 44,
                "actions": [0] * 44,
            }
            for _, _, j, _, _ in stats.RUNS
        ]
        with TemporaryDirectory() as folder:
            path = Path(folder)
            protocol, seal = path / "protocol", path / "seal"
            protocol.write_bytes(b"synthetic protocol")
            seal.write_bytes(b"synthetic seal")
            with (
                patch.object(grade.run, "LOCK", protocol),
                patch.object(grade.run, "SEAL", seal),
                patch.object(grade.run, "OUT", path),
                patch.object(grade.run, "verify", return_value=stats.sha(seal)),
                patch.object(grade.run, "load", side_effect=prediction),
                patch.object(grade.study, "answers", return_value=KEY),
                patch.object(stats, "original", return_value=cls.reference),
                redirect_stdout(StringIO()),
            ):
                grade.grade()
            cls.raw = json.loads((path / "counts.json").read_bytes())
            cls.summary = json.loads((path / "summary.json").read_bytes())

    def test_counts_and_denominators(self):
        totals = {
            "votes": 3520,
            "actions": 3520,
            "initial": 42240,
            "final": 42240,
            "returns": 168960,
        }
        self.assertEqual(self.summary["totals"], totals)
        pair = self.summary["pairs"]["bf16-original"]
        self.assertEqual(
            pair["changed"],
            {"votes": 160, "actions": 80, "initial": 1760, "final": 5280, "returns": 3520},
        )
        tied = self.summary["pairs"]["fp32-original"]
        self.assertEqual(tied["return"]["delta"], 0)
        self.assertEqual(tied["changed"]["returns"], 2 * 3520)

    def test_own_baseline_and_paired_intervals(self):
        modes = self.summary["modes"]
        self.assertEqual(
            modes["original"]["panel"], [round(100 * (20.5 + t) / 48, 6) for t in range(5)]
        )
        self.assertEqual(modes["bf16"]["return"], round(100 * 17 / 48, 6))
        self.assertEqual(modes["bf16"]["return_gain"]["delta"], round(-100 * 5.5 / 48, 6))
        self.assertEqual(
            modes["fp32"]["fold_gain"], [round(100 * (i % 3) / 12, 6) for i in range(5)]
        )
        self.assertEqual(
            self.summary["pairs"]["bf16-original"]["gain"]["delta"], round(100 / 12, 6)
        )
        d = [100 * ((i % 5) % 3 - 1) / 12 for i in range(55)]
        rng = random.Random(202612281)
        values = sorted(fmean(rng.choices(d, k=55)) for _ in range(10000))
        self.assertEqual(
            self.summary["pairs"]["fp32-original"]["gain"]["interval"],
            [round(values[i], 6) for i in (249, 9749)],
        )

    def test_impossible_joint_tables(self):
        stats.feasible((24, 24, 24), (0, 48, 48))
        for counts in ((48, 48, 48), (1, 2, 2), (2, 0, 0)):
            with self.assertRaises(ValueError):
                stats.feasible((24, 24, 24), counts)

    def test_reject_changed_original_or_invalid_act(self):
        for tag, key in (("original", "votes"), ("fp32", "actions")):
            with self.subTest(tag=tag), self.assertRaises(ValueError):
                data = deepcopy(self.raw)
                data["runs"][0]["modes"][tag][key][0] = 2
                stats.scores(data, self.reference)

    def test_same_cold_panel_across_orders(self):
        data = deepcopy(self.raw)
        repeat = data["runs"][2]
        for mode in ("bf16", "fp32"):
            repeat["modes"][mode]["panel"][0][0] += 1
            repeat["pairs"][mode + "-original"]["initial"][0] += 1
        with self.assertRaisesRegex(ValueError, "Initial panel changed"):
            stats.scores(data, self.reference)

    def test_failed_verification_blocks_grading(self):
        with (
            patch.object(grade.run, "verify", side_effect=ValueError("stale")),
            patch.object(grade.study, "answers") as read,
        ):
            with self.assertRaisesRegex(ValueError, "stale"):
                grade.grade()
            read.assert_not_called()


if __name__ == "__main__":
    unittest.main()
