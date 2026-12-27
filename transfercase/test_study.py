"""Synthetic checks only. No download, checkpoint, or natural-language corpus required."""

from __future__ import annotations

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
import json
from unittest.mock import patch

import numpy as np

from transfercase import capture, data, study
from transfercase.metrics import paired, report, tradeoff
from transfercase.policy import fit, prior_weights, ridge, stages, unit


def fixture():
    random = np.random.default_rng(471)
    owner = np.repeat(np.arange(3), 3)
    y = np.tile(np.arange(9), 7)
    x = np.eye(9)[y] + random.normal(0.0, 0.27, (len(y), 9))
    return x, y, owner


class SourceTests(unittest.TestCase):
    def test_normalization_and_conflicting_labels(self):
        row = data.Request
        train = [
            row(0, 0, "Alpha!", "A"), row(0, 1, "alpha", "A"),
            row(1, 0, "test", "B"), row(2, 0, "TEST", "B"), row(1, 1, "?", "C"),
        ]
        self.assertEqual(data.clean_train(train), train[:1])
        test = [
            row(0, 0, "ALPHA", "A"), row(0, 1, "Test", "B"),
            row(0, 2, "Delta", "B"), row(1, 1, "Delta", data.OUT),
            row(1, 2, "Epsilon", data.OUT), row(2, 0, "Zeta", "C"),
        ]
        self.assertEqual(data.clean_test(test, {r.key for r in train}), test[-1:])

    def test_no_source_access_before_lock(self):
        with TemporaryDirectory() as folder, patch.object(data, "_source") as source:
            with self.assertRaises(FileNotFoundError):
                data.texts("test", Path(folder))
            source.assert_not_called()

    def test_feature_order_and_file_contents_are_bound(self):
        rows = [data.Request(k, 0, str(k), "synthetic") for k in range(2)]
        with TemporaryDirectory() as folder:
            cache = Path(folder)
            dest = cache / "test.npy"
            np.save(dest, np.ones((2, 896)))
            record = dict(source=capture.binding(dest, [r.text for r in rows]))
            (cache / "test-capture.json").write_text(json.dumps(record), encoding="utf8")
            self.assertEqual(capture.checked_test(cache, rows).shape, (2, 896))
            with self.assertRaises(ValueError):
                capture.checked_test(cache, rows[::-1])
            np.save(dest, np.zeros((2, 896)))
            with self.assertRaises(ValueError):
                capture.checked_test(cache, rows)

    def test_split_coverage_and_singletons(self):
        y = np.repeat(np.arange(5), [1, 2, 3, 5, 11])
        base, extra, pilot = stages(y)
        np.testing.assert_array_equal(np.sum([base, extra, pilot], axis=0), np.ones(len(y)))
        np.testing.assert_array_equal(np.bincount(y[base]), [1, 1, 1, 2, 5])
        np.testing.assert_array_equal(np.bincount(y[extra]), [0, 1, 1, 2, 4])
        np.testing.assert_array_equal(np.bincount(y[pilot]), [0, 0, 1, 1, 2])


class WeightTests(unittest.TestCase):
    def test_aggregate_class_weights(self):
        base = np.array([0, 0, 1, 2])
        pooled = np.array([0, 0, 1, 2, 1, 2, 2, 2])
        weights = prior_weights(base, pooled)
        np.testing.assert_allclose(np.bincount(pooled, weights=weights), np.bincount(base))
        np.testing.assert_array_equal(weights[:2], [1, 1])

    def test_weighted_primal_and_dual_against_augmented_system(self):
        x, y, _ = fixture()
        for n in (6, 24):
            w = np.linspace(0.1, 1.0, n)
            ids, actual = ridge(x[:n], y[:n], 0.17, w)
            design = np.column_stack([x[:n], np.ones(n)])
            lhs = design.T @ (w[:, None] * design)
            lhs[:-1, :-1] += 0.17 * np.eye(x.shape[1])
            rhs = design.T @ (w[:, None] * (y[:n, None] == ids))
            np.testing.assert_allclose(actual, np.linalg.solve(lhs, rhs), atol=1e-12)

    def test_evidence_and_gate(self):
        x, y, owner = fixture()
        model, choice, _ = fit(x, y, owner)
        base, extra, _ = stages(y)
        for i, c in enumerate(model.updates):
            mask = base | (extra & (owner[y] == i))
            np.testing.assert_array_equal(c.targets, y[mask])
            np.testing.assert_allclose(c.examples, unit(x[mask] - x[base].mean(0)))
            self.assertTrue(np.all(owner[c.labels] == i))
            weights = None
            if choice["shared_kind"] == "reweighted":
                weights = prior_weights(y[base], y[mask])
            _, explicit = ridge(c.examples, owner[c.targets], choice["penalty"], weights)
            np.testing.assert_allclose(c.gate, explicit, atol=1e-12)

    def test_only_called_rows_change_and_query_order_is_irrelevant(self):
        x, y, owner = fixture()
        model, choice, _ = fit(x, y, owner)
        before = study.fingerprint(model)
        off = model.predict(x, dict(choice, margin=1e6))
        np.testing.assert_array_equal(off["specialist"], off["base"])
        np.testing.assert_array_equal(off["gated_shared"], off["base"])
        on = model.predict(x, dict(choice, margin=-1e6))
        self.assertTrue(on["calls"].all())
        for focus in range(3):
            self.assertTrue(np.all(owner[on["specialist"][focus]] == focus))
        actual = model.predict(x, choice)
        reversed_order = model.predict(x[::-1], choice)
        for key in actual:
            np.testing.assert_array_equal(actual[key], reversed_order[key][:, ::-1])
        self.assertEqual(study.fingerprint(model), before)

    def test_synthetic_lock_and_changed_decision(self):
        x, y, owner = fixture()
        rows = [data.Request(int(owner[k]), i, str(i), str(k)) for i, k in enumerate(y)]
        with TemporaryDirectory() as folder, patch.object(study, "train", return_value=rows):
            cache = Path(folder)
            np.save(cache / "train.npy", np.pad(x, ((0, 0), (0, 887))))
            with patch.object(study, "heldout") as reader:
                lock = study.freeze(cache)
                self.assertEqual(study.check_lock(cache), lock)
                lock["selected"]["margin"] = 1234
                with patch.object(study, "check_lock", return_value=lock):
                    with self.assertRaises(ValueError):
                        study.score(cache)
                reader.assert_not_called()
            with patch.object(study, "heldout", return_value=rows):
                matrix = np.pad(x, ((0, 0), (0, 887)))
                with patch.object(study, "checked_test", return_value=matrix):
                    np.save(cache / "test.npy", matrix)
                    result = study.score(cache)
                    json.dumps(result, allow_nan=False)
                    self.assertEqual(result["decisions"], 3 * len(rows))
            with (cache / "train.npy").open("ab") as out:
                out.write(b"changed")
            with self.assertRaises(ValueError):
                study.check_lock(cache)


class MetricTests(unittest.TestCase):
    def test_stratified_bootstrap_keeps_continuations_together(self):
        business = np.array([0, 1, 1, 2, 2, 2])
        delta = np.zeros((3, len(business)))
        delta[business, np.arange(len(business))] = 1
        for value in paired(delta, business, draws=501).values():
            self.assertAlmostEqual(value, 1 / 3)

    def test_equal_business_vs_pooled_and_traffic_threshold(self):
        x, y, owner = fixture()
        model, choice, _ = fit(x, y, owner)
        keep = np.array([0, 3, 4, 6, 7, 8])
        predictions = model.predict(x[keep], choice)
        truth = y[keep]
        business = owner[truth]
        target = np.arange(3)[:, None] == business
        predictions["base"][:] = np.where(business == 0, truth, -1)
        predictions["specialist"] = np.where(target, truth, -1)
        predictions["shared"] = np.where(target, -1, truth)
        summary = report(predictions, truth, owner)
        self.assertAlmostEqual(summary["methods"]["base"]["equal_business"], 1 / 3)
        self.assertEqual(summary["methods"]["base"]["correct"], 3)
        self.assertAlmostEqual(summary["methods"]["base"]["pooled"], 1 / 6)
        self.assertEqual(summary["methods"]["specialist"]["target"], 1.0)
        self.assertEqual(summary["methods"]["specialist"]["other"], 0.0)
        self.assertEqual(tradeoff(dict(specialist=target, shared=~target), business, 0)["tie_share"], 0.5)


if __name__ == "__main__":
    unittest.main()
