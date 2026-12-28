"""No network, checkpoint, dialogues or hardware needed."""

import json
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from fieldtest import engine as e
from fieldtest import grade, model, run


class RidgeTest(unittest.TestCase):
    def test_factorization_matches_dense_proposal(self):
        rng = np.random.default_rng(892)
        x = rng.normal(size=(16, 8))
        g = rng.normal(size=(16, 11))
        margin = rng.uniform(-2.5, 3.0, size=16)
        initial = e.empty(11, 8)
        d = np.einsum("ih,ip->ihp", g, x).reshape(16, -1)
        k = d @ d.T
        dual = np.linalg.solve(
            k + 0.01 * k.trace() / 16 * np.eye(16), np.maximum(2 - margin, 0)
        )
        target = (d.T @ dual).reshape(11, 8)
        u, s, vt = np.linalg.svd(target, full_matrices=False)
        expected = s[0] * np.outer(u[:, 0], vt[0])
        candidate = e.advance(initial, x, g, margin, 1e3)
        np.testing.assert_allclose(
            candidate.left.T @ candidate.right, expected, atol=1e-11
        )
        self.assertAlmostEqual(candidate.norm(), np.linalg.norm(expected))
        limited = e.advance(candidate, x, g, margin, 0.03)
        self.assertAlmostEqual(limited.norm(), 0.03)
        np.testing.assert_allclose(
            limited.left.T @ limited.right, expected * 0.03 / s[0]
        )
        r = rng.normal(size=(16, 11))
        np.testing.assert_allclose(
            candidate.apply(x, r), r + x @ expected.T, atol=1e-11
        )
        self.assertEqual(initial.norm(), 0)

    def test_exact_zero_and_bad_features(self):
        state, x = e.empty(16, 16), np.eye(16)
        result = e.advance(state, x, x, np.full(16, 2.1), 1.0)
        self.assertEqual(result.norm(), 0)
        with self.assertRaisesRegex(ArithmeticError, "Empty"):
            e.advance(state, x, x * 0, np.zeros(16), 1)
        with self.assertRaisesRegex(ValueError, "Invalid"):
            e.advance(state, x, x, np.full(16, np.nan), 1)


class StreamTest(unittest.TestCase):
    def test_schedule_disjoint_and_complete(self):
        n = np.zeros(16, int)
        for fold, seed, order in e.schedules():
            hold = run.held_ids(fold)
            self.assertEqual(sorted(hold + order), list(range(16)))
            n[hold] += 1
            for step in range(12):
                old = e.old_keys(order, step, fold, seed)
                self.assertEqual(len(set(old)), 16 if step else 0)
                self.assertTrue(all(d in order[:step] and 0 <= p < 16 for d, p in old))
        np.testing.assert_array_equal(n, np.full(16, 4))

    def test_fourth_and_fifth_specialists(self):
        z = np.zeros((2, 16), dtype=bool)
        y = np.ones_like(z)
        keys = [(j % 4, j) for j in range(16)]
        saved = {d: y for d in [2, 0, 1, 3]}
        first, second = e.report(z, y, z, z, saved, keys, saved, 4)
        self.assertEqual(first, [0, 16, 16, 16, 12])
        self.assertEqual(second, first)
        self.assertEqual(e.scores(first), (16, 32, 28))
        self.assertEqual(e.deploy("checked", 2, second), 0)
        self.assertEqual(e.deploy("checked", 1, second), 1)
        self.assertEqual(e.deploy("unchecked", 2, second), 2)
        self.assertEqual(e.deploy("count", 2, [2, 2, 6, 6, 6]), 0)
        self.assertEqual(e.deploy("count", 2, [2, 3, 6, 6, 6]), 2)
        self.assertEqual(e.report(z, y, z, z, saved, keys, saved, 12)[0][-1], 16)

    def test_private_eviction_actual_history(self):
        learner = SimpleNamespace(
            initial=-1,
            fit=lambda state, key: key,
            choose=lambda state, counts: 2,
            hits=lambda state, key, old: (
                np.full((2, 16), key == state),
                np.zeros((2, len(old)), dtype=bool),
            ),
        )
        fold, seed, order = next(e.schedules())
        for policy, slots in (("all", 12), ("local", 4), ("unchecked", 4)):
            h = e.play(learner, policy, fold, seed, order)
            self.assertEqual(list(h.bank), order[-slots:])
            self.assertEqual(h.states, [-1] * 13)

    def test_demos_and_wording_do_not_move_across_inputs(self):
        row = {
            "text": "example request",
            "field": "when",
            "alternate": "day of meeting",
        }
        message = model.prompt(row, True, [(row, "Monday")])
        self.assertIn("Field: when\nValue: Monday", message)
        self.assertTrue(message.endswith("day of meeting\nValue:"))
        self.assertNotIn("Monday", model.prompt(row))
        self.assertNotIn("meeting", model.prompt(row))
        fixed = {i: np.full((2, 32), i).tolist() for i in range(16)}
        ex = {i: np.full((2, 32), 30 + i).tolist() for i in range(16)}
        fold, _seed, order = next(e.schedules())
        base = run.reference(order, fold, fixed)
        examples = run.reference(order, fold, fixed, ex)
        self.assertEqual(base["new"], examples["new"])
        self.assertEqual(base["end"][0][:8], examples["end"][0][:8])
        self.assertNotEqual(base["end"][1][8:], examples["end"][1][8:])
        self.assertEqual(np.shape(base["new"]), (2, 5, 4, 32))
        self.assertEqual(np.shape(base["end"]), (2, 12, 32))

    def test_blocked_before_answer_access(self):
        with (
            patch.object(run, "require_seal", side_effect=ValueError("missing seal")),
            patch.object(run.data, "load") as load,
            patch("sys.argv", ["check"]),
        ):
            with self.assertRaisesRegex(ValueError, "missing seal"):
                grade.main()
            load.assert_not_called()

    def test_grade_uses_order_and_only_train_label_overlap(self):
        fold, seed, order = next(e.schedules())
        y = np.tile(np.arange(16)[:, None], (1, 32))
        labels = np.full((16, 48), 4)
        labels[run.held_ids(fold)] = 8
        fixed = {i: np.stack((y[i], y[i] + 1)).tolist() for i in range(16)}
        arm = run.reference(order, fold, fixed)
        record = {
            "fold": fold,
            "seed": seed,
            "order": order,
            "policies": {"base": arm, "checked": arm},
        }
        overlap = {k: {"n": 0, "base": 0, "checked": 0} for k in ("seen", "unseen")}
        out = grade.counts(record, y, labels, overlap)
        self.assertEqual(overlap["seen"], {"n": 32, "base": 32, "checked": 32})
        self.assertEqual(overlap["unseen"]["checked"], 96)
        self.assertEqual(out["policies"]["base"]["end"], [[32] * 12, [0] * 12])
        self.assertEqual(out, json.loads(json.dumps(out)))
