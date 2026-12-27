import itertools
import unittest

import numpy as np

from perspective.placement import ACTIONS, Effects, describe, map_scores, summary


def examples():
    r = np.random.default_rng(922)
    n = 90
    owner = np.arange(n) % 4
    clusters = np.arange(n) // 3
    return Effects.from_labels(
        r.integers(3, size=n),
        r.integers(3, size=(n, 4)),
        owner,
        r.integers(3, size=n),
        clusters,
    )


class Placement(unittest.TestCase):
    def test_against_all_actions_and_exact_probability_mass(self):
        batch = examples()
        choice, single = batch.choice()
        best = batch.apply(choice)[0].sum()
        overall = batch.apply(single)[0].sum()
        self.assertGreaterEqual(best, overall)
        for policy in itertools.product(range(3), repeat=4):
            gain, calls = batch.apply(policy)
            expected = np.zeros(len(batch.owner))
            expected_calls = np.zeros_like(expected)
            for i, owner in enumerate(batch.owner):
                for j, action in enumerate(policy):
                    chance = 0.5 if j == owner else 1 / 6
                    if action == 2:
                        expected[i] += chance * batch.diff[i, j]
                    elif action == 1 and owner == j:
                        expected_calls[i] += chance * 0.75
                        expected[i] += chance * 0.75 * batch.diff[i, j]
            np.testing.assert_allclose(expected, gain / batch.scale, atol=1e-14)
            np.testing.assert_allclose(expected_calls, calls * 0.375)
            self.assertLessEqual(gain.sum(), best)
            if min(policy) == max(policy):
                self.assertLessEqual(gain.sum(), overall)

    def test_effects_and_exact_cluster_resampling(self):
        batch = examples()
        choice = batch.choice()
        out = summary(batch, choice, inference=True, draws=215)
        own = batch.own
        away = batch.diff.sum(1) - own
        with_call = 0.375 * own
        with_write = 0.5 * own + 0.5 * away / 3
        expected = with_call - with_write
        groups = expected.reshape((-1, 3)).mean(1)
        gen = np.random.default_rng(out["seed"])
        draws = gen.integers(len(groups), size=(215, len(groups)))
        lo, hi = np.quantile(groups[draws].mean(1), [0.025, 0.975])
        actual = out["intervals"]["call_minus_write"]
        self.assertAlmostEqual(actual["low"], lo)
        self.assertAlmostEqual(actual["high"], hi)
        self.assertAlmostEqual(actual["gain"], expected.mean())
        self.assertAlmostEqual(out["intervals"]["matching"]["gain"], own.mean())
        self.assertAlmostEqual(out["intervals"]["unrelated"]["gain"], away.mean() / 3)
        self.assertEqual(sum(describe(choice)["counts"].values()), len(choice[0]))
        self.assertAlmostEqual(
            out["programs"][ACTIONS[choice[1]]]["accuracy"], out["programs"]["single"]["accuracy"]
        )

    def test_no_benefit_means_leave(self):
        y = np.arange(6) % 2
        batch = Effects.from_labels(y, np.column_stack([y, y]), y, y, np.arange(6))
        choices, single = batch.choice()
        self.assertEqual(single, 0)
        np.testing.assert_array_equal(choices, [0, 0])
        with self.assertRaises(ValueError):
            batch.apply(3)

    def test_reject_lost_group_or_missing_predictions(self):
        y = np.array([0, 1, 0])
        for labels, group in [(y, [1, 1, 1]), (np.array([-1, 1, 2]), y), (y[:2], y)]:
            with self.assertRaises(ValueError):
                Effects.from_labels(y, np.column_stack([y, y]), group, labels, np.arange(3))

    def test_rank_one_lift_through_single_projection(self):
        rand = np.random.default_rng(399)
        selected = rand.normal(size=(40, 11))
        rank_in = rand.normal(size=11)
        weight = rand.normal(size=(16, 5))
        weight -= weight.mean(1, keepdims=True)
        residual = rand.normal(size=(40, 16))
        alts = rand.normal(size=(7, 5))
        got, metrics = map_scores(residual @ weight, selected, rank_in, alts, weight)
        self.assertLess(metrics["lift_error"], 1e-10)
        for k, row in enumerate(alts):
            matrix = np.outer(rank_in, row @ np.linalg.pinv(weight))
            self.assertEqual(np.linalg.matrix_rank(matrix), 1)
            expected = (residual + selected @ matrix) @ weight
            np.testing.assert_array_equal(expected.argmax(1), got[:, k])
        with self.assertRaises(ArithmeticError):
            map_scores(residual @ weight, selected, rank_in, alts, np.zeros_like(weight))
