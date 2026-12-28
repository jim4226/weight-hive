"""Check differentiating through past updates and deploying the same rule."""

from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch
from torch.nn.functional import one_hot

from handoff import engine, policy
from metastep import fit, online, outcome


class MetaTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(251)
        self.x = rng.normal(size=(9, 4))
        self.y = rng.integers(4, size=9)
        self.rule = rng.normal(0, 0.14, size=(4, 4))
        self.order = np.array([[1, 3, 4, -1], [6, 7, -1, -1], [0, 2, 8, 5]])

    def cost(self, rule, order=None):
        return fit.objective(
            torch.tensor(self.x),
            one_hot(torch.tensor(self.y).long(), 4).double(),
            torch.tensor(self.order if order is None else order),
            rule,
        )

    def test_gradients_match_a_future_forecast_numerically(self):
        rule = torch.tensor(self.rule, requires_grad=True)
        (grad,) = torch.autograd.grad(self.cost(rule), rule)
        for i, j in [(0, 0), (2, 1), (3, 2), (1, 3)]:
            d = np.zeros((4, 4))
            d[i, j] = 1.0e-5
            left = fit.trajectory(self.x, self.y, self.order, self.rule - d, 1)[0]
            right = fit.trajectory(self.x, self.y, self.order, self.rule + d, 1)[0]
            self.assertAlmostEqual(
                float(grad[i, j]),
                (right - left) / (2e-5 * np.count_nonzero(self.order >= 0)),
                places=7,
            )

    def test_last_update_cannot_improve_same_prediction(self):
        single = self.order[:, :1]
        self.assertEqual(
            float(self.cost(torch.tensor(self.rule), single)),
            float(self.cost(torch.zeros((4, 4), dtype=torch.double), single)),
        )
        v = self.cost(torch.tensor(self.rule))
        self.assertAlmostEqual(
            float(v),
            fit.trajectory(self.x, self.y, self.order, self.rule, 1)[0]
            / np.count_nonzero(self.order >= 0),
            places=11,
        )

    def test_independent_rows_and_no_feedback(self):
        b = np.zeros((2, 4))
        result = fit.advance(b, policy.softmax(self.x[:2]), np.array([-1, 3]), self.rule)
        np.testing.assert_array_equal(result[0], b[0])
        expected = self.rule[3] - policy.softmax(self.x[1]) @ self.rule
        np.testing.assert_allclose(expected, result[1])
        np.testing.assert_array_equal(b, np.zeros_like(b))

    def test_fixed_replay(self):
        g = online.Session(3, np.eye(4) * 0.5)
        k = policy.Guard(3, 4, rate=0.5)
        for i in range(15):
            x = self.x[i % 6 : i % 6 + 3]

            def offer(mask):
                return x[mask] * 1.5

            np.testing.assert_allclose(g.predict(x, offer), k.predict(x, offer))
            y = [1, 3, -1]
            g.observe(y)
            k.observe(y)
            np.testing.assert_allclose(g.bias, k.bias)
            np.testing.assert_array_equal(g.alive, k.alive)
        for m in (np.ones((3, 4)), [[float("inf")]]):
            with self.assertRaises(ValueError):
                online.Session(1, m)

    def test_readers_do_not_change_their_neighbors(self):
        rng = np.random.default_rng(412)
        n = 67 * 6
        data = SimpleNamespace(
            common=rng.normal(size=(n, 4)),
            labels=rng.integers(4, size=n),
            offsets=rng.normal(size=(67, 4)),
            tools=rng.normal(size=(67, 4, 4)),
            readers=np.repeat(np.arange(67), 6),
        )
        order = next(engine.orders(data.readers, 203))
        mats = {k: self.rule for k in online.TYPES}
        r = online.measure(order, data, mats, 1)
        a, b = r["fresh_fixed"]
        self.assertAlmostEqual(66 * a[0], b[0], places=8)
        self.assertEqual(66 * a[1], b[1])
        self.assertEqual(a[2], 0)
        with patch.object(outcome, "DRAWS", 80):
            v = outcome.summary([r, r])
        for item in v["effects"].values():
            self.assertEqual(item, [[0.0, 0.0, 0.0]] * 3)

    def test_styles_use_equal_initial_rates(self):
        for style, theta in (
            ("scalar", [0.5]),
            ("diagonal", [0.5] * 4),
            ("dense", np.eye(4) * 0.5),
        ):
            np.testing.assert_allclose(
                fit.matrix(torch.tensor(theta), style, 4).numpy(), np.eye(4) * 0.5
            )
