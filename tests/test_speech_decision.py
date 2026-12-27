"""Synthetic controls for numerical updates, placement and order sensitivity."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from forwarding.budget import fold
from forwarding.learning import apply, early, joint, partial_loss, patch_bank, place
from forwarding.speech_stats import interval, paired
from forwarding.speech_study import pack, unpack
from forwarding.vote import questions, resolve, self_route
from scope.edits import Batch, Head, ridge
from scope.reuse import features


def tiny():
    r = np.random.default_rng(71)
    return Batch(
        r.normal(size=(60, 5)),
        r.normal(size=(60, 7)),
        np.arange(60) % 3,
        np.eye(4)[r.integers(4, size=60)],
    )


class SpeechClassifierTest(unittest.TestCase):
    def test_sum_is_one_ridge_fit(self):
        d = tiny()
        initial = np.arange(60) < 30
        head, bank = patch_bank(d, initial, 3, 0.2)
        error = d.y - head(d.x)
        error[initial] = 0
        np.testing.assert_allclose(bank.sum(0), ridge(d.z, error, 0.2), atol=1e-12)

    def test_correct_local_scope(self):
        h = Head(np.zeros((1, 2)), np.array([1.0, 0.0]))
        b = Batch(
            np.zeros((2, 1)),
            np.array([[1.0], [-1.0]]),
            np.array([0, 1]),
            np.array([[0, 1], [1, 0]]),
        )
        tools = np.array([[[-1, 1]], [[0, 0]]], float)
        for metric in ("count", "squared"):
            routes, events = place(h, tools, b, [0, 1], metric)
            self.assertEqual(events[1]["placement"], "leave")
            self.assertEqual(routes[0], 2 if metric == "squared" else 1)
        out, mask = apply(h, tools, b, np.array([2, 0]))
        np.testing.assert_array_equal(out, b.y)
        self.assertEqual(mask.tolist(), [True, False])

    def test_bad_route(self):
        h = Head(np.zeros((1, 2)), np.array([1.0, 0.0]))
        with self.assertRaises(ValueError):
            apply(h, np.zeros((2, 1, 2)), tiny(), np.array([1, 3]))

    def test_groups_not_split(self):
        rows = [SimpleNamespace(source=i) for i in range(100)]
        decision = early(rows, {i: i // 2 for i in range(100)})
        np.testing.assert_array_equal(decision[::2], decision[1::2])
        self.assertTrue(0 < decision.sum() < 100)

    def test_exact_derivative(self):
        r = np.random.default_rng(11)
        data = tiny()
        w = r.normal(size=(4 * 5 * 4,))
        vec = r.normal(size=w.shape)
        args = (data.x, data.y, data.group, 3, 0.25, 0.02)
        _, grad = partial_loss(w, *args)
        eps = 1e-5
        estimate = (
            partial_loss(w + eps * vec, *args)[0] - partial_loss(w - eps * vec, *args)[0]
        ) / (2 * eps)
        self.assertAlmostEqual(grad @ vec, estimate, places=6)

    def test_joint_compilation(self):
        d = tiny()
        for a in [0, 0.25]:
            m = joint(d, 3, a, 0.005)
            x = features(d)
            archive = {}
            pack(archive, "a", m)
            v = unpack(archive, "a")
            compiled = v.always(x, d.group)
            gated, use = v.selective(x, d.group, v.cutoff(x, d.group))
            np.testing.assert_array_equal(gated.argmax(1), compiled.argmax(1))
            if not a:
                self.assertFalse(use.any())
                np.testing.assert_allclose(compiled, m.common(x))
            with self.assertRaises(ValueError):
                fold(m.common, m.tools, -1)

    def test_letter_order_and_tie(self):
        self.assertEqual(resolve(np.eye(3)[[2, 1, 0]])[0], 2)
        self.assertEqual(resolve(np.eye(3)[[1, 1, 1]])[0], 0)
        for prompt in questions([14, 22, 13], 30):
            self.assertEqual(prompt.count("22 correct"), 1)
            self.assertNotIn("label", prompt)
        with self.assertRaises(ValueError):
            resolve(np.full((3, 3), np.nan))

    def test_current_update_is_not_installed_early(self):
        b = tiny()
        h, bank = patch_bank(b, np.arange(60) < 30, 3, 0.05)
        seen = []

        def choose(machine, coords, head, prior, prompts):
            seen.append(prior.copy())
            return np.eye(3)[[1, 0, 2]], 0

        with patch("forwarding.vote.read", side_effect=choose):
            route, _ = self_route(None, None, h, bank, b, [2, 1, 0])
        np.testing.assert_array_equal(route, [1, 1, 1])
        np.testing.assert_allclose(seen[0], 0)
        np.testing.assert_allclose(seen[1], bank[2])
        np.testing.assert_allclose(seen[2], bank[1] + bank[2])

    def test_unequal_clusters(self):
        y = np.array([0, 1, 0, 1])
        p = paired(y, 1 - y, y, [5, 5, 7, 9])
        self.assertEqual(p["fixed"], 4)
        self.assertEqual(p["clusters"], [[1, 1, 2], [2, 2, 1]])
        self.assertEqual(p["low"], 1.0)
        with self.assertRaises(ValueError):
            interval([[1, -2, 1]])
