"""Tests exercise actual tensor changes and restoration without a Qwen download."""

import json
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

from hive.intent_data import digest
from scope.physical import altered, drift


class PhysicalTest(unittest.TestCase):
    def machine(self):
        original = torch.arange(15, dtype=torch.float32).reshape(3, 5)
        m = SimpleNamespace(
            torch=torch,
            dev="cpu",
            original=original,
            weight=original.clone(),
            core=None,
            pace=lambda: None,
            encode=lambda x: x,
        )
        m.restored = lambda: torch.equal(m.weight, m.original)
        return m

    @staticmethod
    def coordinates():
        return SimpleNamespace(slots=np.array([1, 3]), encode=lambda x, z: (x, z))

    def test_physical_columns(self):
        m = self.machine()

        def read(inputs):
            diff = (m.weight - m.original).numpy()
            np.testing.assert_array_equal(diff[:, [0, 2, 4]], 0)
            np.testing.assert_array_equal(diff[:, [1, 3]], 1)
            return SimpleNamespace(residual=np.ones((len(inputs), 3)), z=np.ones((len(inputs), 5)))

        with patch("scope.physical.FeatureReader") as reader:
            reader.return_value.__enter__.return_value = read
            (_, z), info = altered(m, self.coordinates(), np.ones((3, 2)), ["hello", "world"])
        self.assertEqual(z.shape, (2, 5))
        self.assertTrue(info["restored"])
        self.assertEqual(info["changed_weights"], 6)
        self.assertTrue(m.restored())

    def test_error_rolls_back(self):
        m = self.machine()
        with patch("scope.physical.FeatureReader") as reader:
            reader.return_value.__enter__.side_effect = RuntimeError("deliberate failure")
            with self.assertRaisesRegex(RuntimeError, "deliberate"):
                altered(m, self.coordinates(), np.ones((3, 2)), ["hello"])
        self.assertTrue(m.restored())

    def test_bad_changes(self):
        m = self.machine()
        for a in (0, np.nan, np.inf):
            with self.assertRaises(ValueError):
                altered(m, self.coordinates(), np.full((3, 2), a), ["hello"])
            self.assertTrue(m.restored())

    def test_drift_is_relative(self):
        x = np.arange(15).reshape(3, 5)
        self.assertEqual(drift(x, x + np.array([[1], [2], [3]])), 0)
        with self.assertRaises(ValueError), np.errstate(invalid="ignore"):
            drift(x, np.full_like(x, np.inf, dtype=float))

    def test_archived_aggregate(self):
        root = Path(__file__).resolve().parents[1] / "results" / "scope"
        report = json.loads((root / "physical.json").read_bytes())
        summary = json.loads((root / "summary.json").read_bytes())
        self.assertEqual(report["lock"], digest(root / "selection.json"))
        self.assertIs(report["original_restored"], True)
        self.assertEqual(set(report["tasks"]), {"native", "conflict"})
        for name, entry in report["tasks"].items():
            patch_log = report["patches"][entry["patch"]]
            self.assertIs(patch_log["restored"], True)
            self.assertEqual(patch_log["changed_weights"], 896 * 1024)
            comp = entry["hybrid"]
            self.assertEqual(comp["cases"], summary["tasks"][name]["cases"])
            self.assertEqual(comp["classifier_calls"], summary["tasks"][name]["calls"]["ask"])
            self.assertEqual(comp["lookup_calls"], summary["tasks"][name]["calls"]["exception"])
            self.assertLess(comp["max_combined_score_error"], 1e-4)
            placement = entry["placement"]
            self.assertEqual(placement["cases"], 4 * report["families"])
            for item in (placement["shared"], *placement["tools"].values()):
                self.assertIs(item["restored"], True)
            for part in (comp, placement):
                self.assertEqual(sum(v for k, v in part.items() if k.endswith("mismatches")), 0)
