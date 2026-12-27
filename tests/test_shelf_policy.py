"""Synthetic full-feedback replay with a strict boundary before each outcome."""

import unittest

import numpy as np

from shelf import place, policy


class ShelfPolicyTest(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(8547)
        self.scores = rng.uniform(0.1, 3, 17)
        self.routes = rng.choice([0, 1, 2, 4, 8], 12)
        self.metric = rng.uniform(0, 96, size=(12, 16, 4))
        self.metric[:, :, 0] *= 5

    def test_every_strategy_ignores_current_and_future_outcomes(self):
        reference = policy.run(self.scores, self.routes, self.metric)
        for i in range(12):
            changed = self.metric.copy()
            changed[i:, :, 0] = 1e6
            changed[i:, 15, 0] = 0
            routes = self.routes.copy()
            routes[i:] = 8
            actual = policy.run(self.scores, routes, changed)
            for name, actions in reference.items():
                np.testing.assert_array_equal(actual[name][: i + 1], actions[: i + 1])
        altered = self.metric.copy()
        altered[:, :, 1:] = 0
        replay = policy.run(self.scores, self.routes, altered)
        for name, actions in reference.items():
            np.testing.assert_array_equal(replay[name], actions)

    def test_four_request_prior_and_only_most_recent_for_reactive(self):
        scores = np.full(17, 10.0)
        scores[1 + 1], scores[2 + 1] = 1, 2
        metric = np.full((12, 16, 4), 10 * 96)
        metric[:, 1, 0] = 96
        metric[:, 2, 0] = 0
        metric[7, 1, 0] = 0
        metric[7, 2, 0] = 96
        actions = policy.run(scores, np.zeros(12, dtype=int), metric)
        # After four requests both accumulated costs are eight. Mask 1 wins
        # that tie, and the fifth completed request switches the choice.
        np.testing.assert_array_equal(actions["online"], [1] * 5 + [2] * 7)
        np.testing.assert_array_equal(actions["reactive"], [1] + [2] * 7 + [1] + [2] * 3)
        np.testing.assert_array_equal(actions["chosen"], np.ones(12, dtype=int))

    def test_simple_online_observes_all_three_actions_even_if_unplayed(self):
        scores = np.full(17, 10.0)
        scores[0], scores[1], scores[-1] = 2, 1, 2
        metric = np.zeros((12, 16, 4))
        metric[:, 8, 0] = 96
        actions = policy.run(scores, [8] * 12, metric)
        np.testing.assert_array_equal(actions["simple"], [0] * 12)
        np.testing.assert_array_equal(actions["simple_online"], [0] * 4 + [-1] * 8)

    def test_hidden_winner_is_not_recovered_from_counterfactual_losses(self):
        x = np.tile([1.0, 0.7, 0.3, 0.1], (12, 1))
        routes = place.routes(x, 0.5, hide=[0] * 12)
        metric = np.zeros((12, 16, 4))
        metric[:, :, 0] = 500
        metric[:, 1, 0] = 0  # Unreachable alone when the supplied route is bit 2.
        metric[:, 6, 0] = 96  # Achieved by 4 or 6, favoring the single write.
        actions = policy.run(np.ones(17), routes, metric)
        for name in ("reactive", "online"):
            np.testing.assert_array_equal(actions[name], [-1] + [4] * 11)
        # A shared hit is counted once. Mask zero produces the same subset
        # as writing the routed update and wins the fewer-writes tie.
        metric[:, 2, 0] = 0
        actions = policy.run(np.ones(17), routes, metric)
        np.testing.assert_array_equal(actions["reactive"], [-1] + [0] * 11)

    def test_direct_reference_for_all_five_strategies_without_mutation(self):
        args = (self.scores, self.routes, self.metric)
        before = [a.copy() for a in args]
        actual = policy.run(*args)
        self.assertEqual(set(actual), {"chosen", "simple", "online", "simple_online", "reactive"})
        for a, b in zip(args, before):
            np.testing.assert_array_equal(a, b)
        for actions in actual.values():
            self.assertEqual(actions.shape, (12,))
            self.assertEqual(actions.dtype, np.int64)
        for i in range(12):
            for name, actions in actual.items():
                options = (-1, 0, 15) if name.startswith("simple") else range(-1, 16)
                ranked = []
                for m in options:
                    cost = 4 * self.scores[m + 1]
                    for j in range(i):
                        applied = 0 if m == -1 else m | int(self.routes[j])
                        value = self.metric[j, applied, 0] / 96
                        if name == "reactive":
                            cost = value
                        elif name in ("online", "simple_online"):
                            cost += value
                    ranked.append((cost, bin(max(0, m)).count("1"), m))
                self.assertEqual(actions[i], min(ranked)[2])

    def test_reject_invalid_loss_shape_or_routing(self):
        for bad in (self.scores[:-1], -self.scores, self.scores * np.nan):
            with self.assertRaises(ValueError):
                policy.run(bad, self.routes, self.metric)
        for bad in (self.routes[:-1], [5] * 12, [0.1] * 12):
            with self.assertRaises(ValueError):
                policy.run(self.scores, bad, self.metric)
        for bad in (self.metric[:, :15], self.metric[:, :, 0], -self.metric, self.metric * np.nan):
            with self.assertRaises(ValueError):
                policy.run(self.scores, self.routes, bad)
