"""Small CPU checks. The five-seed benchmark is separate."""
import json
from pathlib import Path
import tempfile
import unittest

if __package__:
    from . import child, experiment as ex, linear_control
else:
    import child
    import experiment as ex
    import linear_control

import numpy as np
import torch


class TestCalibration(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rng = np.random.default_rng(411)
        cls.parent = ex.train(412, rng, steps=8)
        emit, refit, cls.penalty = ex.exporters(cls.parent, ex.simulate(rng, 8))
        cls.emit, cls.refit = staticmethod(emit), staticmethod(refit)
        cls.support, cls.truth = ex.simulate(rng, 4)

    def test_inputs_and_labels(self):
        self.assertEqual(len(np.intersect1d(ex.ANCHORS, ex.QUERY)), 0)
        self.assertEqual(self.support.shape, (4, 9))
        self.assertEqual(self.truth.shape, (4, 128))
        self.assertIn(self.penalty, ex.PENALTIES)
        self.assertTrue(np.all(np.diff(self.truth, axis=1) > 0))

    def test_an_edit_to_a_copy(self):
        parent = self.parent
        base = parent.base.detach().clone()
        torch.testing.assert_close(parent.emit(parent.anchors), base)
        one, two = (self.emit(row) for row in self.support[:2])
        self.assertEqual(len(one), 104)
        self.assertEqual(one[:64], two[:64])
        self.assertNotEqual(one[64:], two[64:])
        torch.testing.assert_close(parent.base, base)
        self.assertTrue(all(p.device.type == "cpu" for p in parent.parameters()))

    def test_standalone_and_routing(self):
        fresh, wrong, stale, updated = ex.deploy(self.support, self.emit)
        np.testing.assert_array_equal(stale, fresh)
        np.testing.assert_array_equal(wrong, np.roll(fresh, -1, axis=0))
        self.assertFalse(np.array_equal(fresh, updated))
        with torch.no_grad():
            q = torch.tensor(ex.QUERY, dtype=torch.float32)
            ex.require_match(fresh, self.parent(torch.from_numpy(self.support), q).numpy())

    def test_cache_preserves_results_and_counts_first_builds(self):
        for factory in (self.emit, self.refit):
            rows, calls = ex.visits(self.support, factory, reuse=False)
            cached, fewer = ex.visits(self.support, factory, reuse=True)
            self.assertEqual((calls, fewer), (20, 4))
            np.testing.assert_array_equal(rows, cached)
            ex.require_match(rows[0, 0], child.predict(factory(self.support[0]), ex.QUERY.tolist()))

    def test_ridge_solves_the_regularized_problem(self):
        f = self.parent.features(self.parent.anchors).detach().numpy().astype(float)
        base = self.parent.base.detach().numpy()
        for row in self.support:
            w = np.frombuffer(self.refit(row), dtype="<f4")[16:]
            residual = f.T @ (f @ w - row) + self.penalty * (w - base)
            np.testing.assert_allclose(residual, 0, atol=1e-5)

    def test_bad_payload_or_key_fails(self):
        with tempfile.TemporaryDirectory() as store:
            with self.assertRaises(ValueError):
                child.tool_path(store, "../another", 1)
            with self.assertRaises(FileNotFoundError):
                child.tool_path(store, 1, 4).read_bytes()
        with self.assertRaises(ValueError):
            child.predict(child.LAYOUT.pack(*([float("nan")] * 26)), [0])
        with self.assertRaises(ValueError):
            child.predict(bytes(104), [1.1])

    def test_mean_weights_devices_equally(self):
        # Means of device RMSEs and pooled sample RMSE differ here.
        self.assertEqual(ex.rmse([[0, 0], [2, 2]], np.zeros((2, 2))), 1)

    def test_linear_control_is_linear_in_residuals(self):
        emit = linear_control.fit(np.random.default_rng(519), steps=4)
        a, b = self.support[:2]
        grid = [-0.93, 0.07, 0.88]
        def values(row):
            return np.asarray(child.predict(emit(row), grid))
        ex.require_match(values((a + b) / 2), (values(a) + values(b)) / 2)
        ex.require_match(values(ex.ANCHORS), grid)

    def test_published_means_and_pairing(self):
        folder = Path(__file__).parent
        saved = json.loads((folder / "results.json").read_text())
        computed = ex.summarize(saved["runs"])
        for section in ("rmse", "paired"):
            for name, stats in saved[section].items():
                for metric, value in stats.items():
                    self.assertAlmostEqual(value, computed[section][name][metric])
        control = json.loads((folder / "linear-results.json").read_text())
        self.assertEqual([r["seed"] for r in control["runs"]], list(ex.SEEDS))
        self.assertAlmostEqual(control["mean"], np.mean([r["rmse"] for r in control["runs"]]))
        self.assertAlmostEqual(control["linear_minus_emitted"],
                               control["mean"] - saved["rmse"]["emitted"]["mean"])
        with self.assertRaises(ValueError):
            ex.summarize(saved["runs"][:-1])


if __name__ == "__main__":
    unittest.main()
