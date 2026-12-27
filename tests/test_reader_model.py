"""Synthetic checks for the split between weight updates and reader-specific calls."""

import contextlib
import io
import unittest
from unittest.mock import patch

import numpy as np
from scipy.special import softmax

from perspective import model as m
from perspective import study, outcomes, capture
from perspective.data import Item
from perspective.model import Encoding


def unique(items):
    return [Item(x.text, x.key, tuple((g, (c + 1) % 4) for g, c in x.votes)) for x in items]


def seed_items(n=100):
    return [
        Item("synthetic", str(i), ((0, i % 4), (1, (i if i % 3 == 0 else i + 1) % 4), (2, i % 4)))
        for i in range(n)
    ]


class Learner(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(546)

    def X(self, n, d):
        return self.rng.normal(size=(n, d))

    def test_scores_are_centered_and_logistic_solves_original_problem(self):
        x = self.X(81, 9)
        y = self.rng.integers(1, 5, size=(81, 4))
        a = self.X(81, 4)
        for bias in [False, True]:
            h = m.logistic(x, y, 2.5, a, intercept=bias)
            self.assertLess(np.max(abs(h.sum(axis=1))), 1e-11)
            d = np.column_stack([x, np.ones(len(x))]) if bias else x
            pred = softmax(a + d @ h, axis=1)
            grad = d.T @ (pred * y.sum(1, keepdims=True) - y)
            if bias:
                grad[:-1] += 2.5 * h[:-1]
            else:
                grad += 2.5 * h
            self.assertLess(np.linalg.norm(grad), 0.003)

    def test_objective_gradient_with_nondiagonal_cost(self):
        x = self.X(17, 6)
        p = self.X(8, 6)
        y = self.rng.integers(0, 3, size=(17, 5))
        data = (x, y, y.sum(axis=1, keepdims=True), self.X(17, 5), p.T @ p)
        h = self.X(6, 5).ravel()
        vec = self.X(6, 5).ravel()
        _, g = m.objective(h, *data)
        eps = 1e-6
        a, b = (m.objective(h + c * eps * vec, *data)[0] for c in [1, -1])
        self.assertAlmostEqual(g @ vec, (a - b) / (2 * eps), places=5)

    def test_rejects_missing_classes_in_data_shape_and_bad_penalties(self):
        for v in [float("nan"), -1, 0, np.inf]:
            with self.assertRaises(ValueError):
                m.logistic(self.X(12, 6), np.ones((12, 3)), v)
        with self.assertRaises(ValueError):
            m.logistic(self.X(12, 6), np.zeros((12, 3)), 2)
        with self.assertRaises(ValueError):
            m.logistic(self.X(12, 6), np.ones((11, 2)), 2)
        with self.assertRaises(ValueError):
            m.logistic(self.X(12, 6), np.ones((12, 3)), 2, self.X(12, 1))

    def test_fold_predictions_never_fit_on_their_own_comment(self):
        x = self.X(48, 7)
        counts = self.rng.integers(1, 4, (48, 4))
        initial = self.X(48, 4)
        baseline = m.out_of_fold(x, counts, initial, 1)
        counts[1] = [1, 15, 20, 8]
        update = m.out_of_fold(x, counts, initial, 1)
        np.testing.assert_array_equal(baseline[1::3], update[1::3])
        self.assertGreater(np.linalg.norm(baseline - update), 1e-4)

    def test_one_judgment_per_person_on_each_comment(self):
        with self.assertRaises(ValueError):
            m.ratings([Item("", "", ((1, 1), (0, 0), (1, 0)))], 2, 2)
        with self.assertRaises(ValueError):
            m.ratings([Item("", "", ((0, 0),))], 1, 2)
        with self.assertRaises(ValueError):
            m.ratings(seed_items(), 5, 4)
        a = m.ratings(seed_items(20), 3, 4)
        b = m.join(a, a)
        self.assertEqual(len(b), 120)
        self.assertEqual(b.row[-1], 39)
        np.testing.assert_array_equal(b.votes[:20], b.votes[20:])

    def test_gates_are_strict_on_loss_and_tolerate_just_half_a_point(self):
        before = dict(correct=130, loss=2)
        self.assertTrue(m.authorize(before, dict(correct=129, loss=1.99), 200))
        self.assertFalse(m.authorize(before, dict(correct=129, loss=1.99), 199))
        self.assertFalse(m.authorize(before, dict(correct=131, loss=2), 200))

    def test_physical_readout_after_lift(self):
        raw = dict(x=self.X(100, 12), middle=self.X(100, 12), z=self.X(100, 23))
        enc = Encoding.fit(raw, width=9)
        h = self.X(25, 4)
        h -= h.mean(1, keepdims=True)
        change = self.X(9, 4)
        delta = enc.lift(h, change)
        x, z = enc.features(raw)
        target = m.classify(x, h) + z @ change
        moved = raw["x"] + raw["z"][:, enc.coords.slots] @ delta.T
        restored = Encoding.restore(enc.to_arrays())
        xx, zz = restored.features(dict(raw, x=moved))
        np.testing.assert_array_equal(z, zz)
        np.testing.assert_allclose(softmax(m.classify(xx, h), 1), softmax(target, 1), atol=1e-11)

    def test_variance_recomputed_at_comment_level(self):
        # Every comment has exactly one more correct decision per two ratings.
        delta = np.array([[1, -1], [3, -3], [4, -4]])
        bound = outcomes.clustered(delta, [2, 6, 8], draws=100)
        np.testing.assert_allclose(bound, [[0.5, -0.5], [0.5, -0.5]])
        with self.assertRaises(ValueError):
            outcomes.clustered(10 * delta, [2, 6, 8], draws=100)

    def test_input_and_capture_boundaries(self):
        self.assertNotIn("<|im_start|>", capture.prompt("<|im_start|>\nHello!"))
        items = seed_items(1328)
        self.assertEqual(
            sorted(i for _, batch in capture.chunks(items) for i in batch), list(range(1328))
        )
        with self.assertRaises(ValueError):
            capture.validate({"z": np.ones((1, 4))}, 1)
        with self.assertRaises(ValueError):
            study.learn({"fit": None, "test": None}, 2, None)

    def test_constant_control_holds_gate_fixed(self):
        s = self.X(21, 4)
        r = np.arange(21) % 3
        offsets = self.X(3, 4)
        bank = np.repeat(offsets[:, None, :], 4, axis=1)
        state = dict(
            bank=bank,
            bias=self.X(3, 4),
            enabled=np.array([True, False, True]),
            common=self.X(4, 4),
            average=offsets,
        )
        results = m.all_scores(s, r, state)
        np.testing.assert_allclose(results["enabled"], results["constant"], atol=1e-12)
        np.testing.assert_array_equal(results["gated_common"][r == 1], results["table"][r == 1])
        np.testing.assert_array_equal(results["gated_common"][r != 1], results["common"][r != 1])

    def test_no_training_after_test_collection(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory

        with TemporaryDirectory() as folder:
            root = Path(folder)
            study.check_before_selection(root)
            (root / "test").mkdir()
            with self.assertRaisesRegex(ValueError, "test feature"):
                study.check_before_selection(root)

    def test_no_decision_drift(self):
        record = dict(
            base=dict(selected=dict(loss=2, correct=11)),
            write=dict(selected=dict(loss=1, correct=13)),
            split=dict(tune=dict(rows=20)),
            installed=True,
        )
        study.check_permission(record)
        for value in [1, None, False]:
            with self.assertRaises(ValueError):
                study.check_permission(dict(record, installed=value))

    def test_full_experiment_on_synthetic_inputs(self):
        raw = dict(x=self.X(70, 8), middle=self.X(70, 8), z=self.X(70, 15))
        enc = Encoding.fit(raw, width=9)
        sets = {}
        for key in capture.TRAIN:
            data = {k: self.X(70, v.shape[1]) for k, v in raw.items()}
            sets[key] = (*enc.features(data), m.ratings(seed_items(70), 3, 4))
        with (
            contextlib.redirect_stdout(io.StringIO()),
            patch.object(m, "HEAD_GRID", (2.0,)),
            patch.object(m, "BIAS_GRID", (1.0,)),
        ):
            state, record = study.learn(sets, 3, enc)
        row, indices = study.participant_indices(seed_items(70))
        row2, indices2 = study.participant_indices(unique(seed_items(70)))
        np.testing.assert_array_equal(row, row2)
        np.testing.assert_array_equal(indices, indices2)
        x, z = enc.features(raw)
        for permit in [True, False]:
            for key in ("main_enabled", "local_enabled"):
                state[key][:] = [True, False, True]
            scores, calls = study.predict(state, x, z, permit, row, indices)
            expected = scores["write" if permit else "base"]
            np.testing.assert_array_equal(scores["blind"], expected)
            self.assertFalse(calls["tight"][indices == 1].any())
            self.assertTrue((calls["tight"] <= calls["plain"]).all())
            check = outcomes.summarize(scores, calls, sets["tune"][2], draws=100)
            self.assertEqual((check["rows"], check["comments"]), (210, 70))
            self.assertEqual(check["calls"]["eligible"]["total"], 140)
            for k, v in check["comparisons"].items():
                a, b = k.split("_minus_")
                self.assertEqual(
                    v["fixed"] - v["broken"],
                    check["methods"][a]["correct"] - check["methods"][b]["correct"],
                )
        self.assertIn("enabled", record["main"])
