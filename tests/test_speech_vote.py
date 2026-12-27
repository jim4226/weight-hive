"""Order effects should cancel only when the assumption actually holds."""

from unittest import TestCase

import numpy as np

from forwarding.rotate import ORDERS, all_orders, choose


class VoteDiagnostic(TestCase):
    def test_all_distinct(self):
        prompts = all_orders([10, 15, 17], 88)
        self.assertEqual(len(set(prompts)), 6)
        for prompt, perm in zip(prompts, ORDERS, strict=True):
            for i, k in enumerate(perm):
                line = prompt.splitlines()[i + 1]
                self.assertTrue(line.startswith(str(i) + ". "))
                self.assertIn(f"{[10, 15, 17][k]} correct", line)

    def test_constant_position_effect_drops_out(self):
        preferred = np.array([0.0, 2.0, 1.0])[ORDERS]
        bias = np.array([18.0, 1.0, -5.0])
        win, scores = choose(preferred + bias)
        self.assertEqual(win, 1)
        np.testing.assert_allclose(scores, [-1, 1, 0], atol=1e-10)

    def test_neutral_option_wording(self):
        preferred = np.array([0, 1, 8])[ORDERS]
        neutral = np.array([90, 0, 0])[ORDERS] + np.array([2, 8, 9])
        self.assertEqual(choose(neutral + preferred)[0], 0)
        self.assertEqual(choose(neutral + preferred, neutral)[0], 2)
        self.assertEqual(choose(neutral, neutral)[0], 0)

    def test_guards(self):
        for bad in (np.zeros((2, 3)), np.full((6, 3), np.inf)):
            with self.assertRaises(ValueError):
                choose(bad)
            with self.assertRaises(ValueError):
                choose(np.ones((6, 3)), bad)
