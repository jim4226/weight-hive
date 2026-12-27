"""A small vocabulary reproduces each policy without any outside files."""

import unittest
from unittest.mock import patch
from types import SimpleNamespace
import torch
import numpy as np

from articles import features, decisions, outcome


class TestDecisions(unittest.TestCase):
    def setUp(self):
        g = torch.Generator().manual_seed(3)
        self.y = torch.randint(13, (4, 4, 96), generator=g)
        self.r = torch.randn((4, 4, 96, 6), generator=g)
        self.z = torch.randn((4, 4, 96, 8), generator=g)
        self.v = SimpleNamespace(table=torch.randn((13, 6), generator=g), eps=1e-6)
        self.f = features.Features(self.r, self.z, self.y, self.r)
        self.g = features.gradients(self.f, self.v)
        self.plan = dict(model=None, long_update=0.001, long_cache=0.025)

    @staticmethod
    def route(_, x):
        return np.arange(len(x)) % 3, np.full(len(x), 0.1)

    def test_cumulative_choice(self):
        self.assertEqual(decisions.choose([[3, 2, 2]]), 1)
        self.assertEqual(decisions.choose([[3, 1, 1], [0, 2, 3]]), 0)
        self.assertEqual(decisions.choose([[3, 1, 1], [3, 2, 1]]), 2)
        with self.assertRaises(ValueError):
            decisions.choose([])

    @patch("articles.decisions.fit.predict", side_effect=route)
    def test_signal_only_features_and_no_future_leak(self, predict):
        prior = [[2, 3, 1]]

        def turn(f, g):
            return decisions.one_turn(f, f, g, g, self.v, 2, prior, self.plan, lambda: None)

        costs, result, control = turn(self.f, self.g)
        data = predict.call_args.args[1].copy()
        y = self.y.clone()
        y[:, 2:] = (y[:, 2:] + 5) % 13
        f = features.Features(self.r, self.z, y, self.r)
        other_scores, other, prices = turn(f, features.gradients(f, self.v))
        self.assertEqual(control, prices)
        self.assertNotEqual(costs, other_scores)
        self.assertEqual(prices["race"], 2)
        np.testing.assert_array_equal(data, predict.call_args.args[1])
        for key in decisions.POLICIES:
            torch.testing.assert_close(result[key][1], other[key][1])
        for first, second in (
            ("memory", "tuned_memory"),
            ("race", "shared"),
            ("mixed", "tuned_mixed"),
        ):
            torch.testing.assert_close(result[first][0], result[second][0])

    @patch("articles.decisions.fit.predict", side_effect=route)
    def test_replay(self, _):
        r = decisions.summarize(self.f, self.f, self.g, self.g, self.v, self.plan, lambda: None)
        d = outcome.report([r, r], draws=100)
        self.assertEqual(d["targets"], 1536)
        self.assertEqual(d["choices"]["signal_tokens"], [512] * 3)
        for k, val in d["methods"].items():
            self.assertEqual(
                val["correct"] - val["repaired"] + val["broken"], d["methods"]["leave"]["correct"]
            )
        diff = d["comparisons"]["local_over_shared"]["nats"]
        self.assertAlmostEqual(diff["low"], diff["high"])
        self.assertAlmostEqual(
            diff["gain"], d["methods"]["shared"]["nats"] - d["methods"]["local"]["nats"]
        )


if __name__ == "__main__":
    unittest.main()
