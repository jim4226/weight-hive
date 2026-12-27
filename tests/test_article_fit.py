"""Synthetic, CPU-only checks for the development article decisions."""

import copy
import json
import unittest
from unittest.mock import patch

import numpy as np

from articles import fit as learner


def example():
    rng = np.random.default_rng(723)
    # Unequal lengths, sparse IDs, shuffled rows. Raw ID modulo 4 would put all
    # streams in one fold. One constant column also exercises the scale fallback.
    groups = np.repeat(np.arange(8) * 4 + 7, [7, 16, 9, 5, 10, 13, 6, 18])
    rng.shuffle(groups)
    x = rng.normal(size=(len(groups), 6))
    x[:, 0] += groups / 3
    x[:, -1] = 0.1
    short = 4 + rng.random(len(x))
    call = short - x[:, 1] * 0.5
    write = short - x[:, 2] * 0.5
    cache = (x[:, 3] > 0.5) * rng.uniform(0.1, 0.9, len(x))
    return x, short, call, write, cache, groups


def standardize(x, training):
    z = (x[:, :-1] - training[:, :-1].mean(0)) / training[:, :-1].std(0)
    return np.column_stack((z, np.zeros(len(x)), np.ones(len(x))))


def augmented_fit(z, gains, penalty):
    reg = np.eye(z.shape[1] - 1, z.shape[1]) * np.sqrt(penalty)
    target = np.vstack((gains, np.zeros((len(reg), 2))))
    return np.linalg.lstsq(np.vstack((z, reg)), target, rcond=None)[0]


class ArticleFitTests(unittest.TestCase):
    def test_full_development_size_and_branch_independence(self):
        rng = np.random.default_rng(7096)
        n = 16 * 4 * 2 * 96
        x = rng.normal(size=(n, 14))
        short = np.logaddexp(0, x[:, 1] + 3 + rng.normal(size=n))
        call = np.maximum(short - 0.13 * x[:, 0] + rng.normal(size=n) * 0.3, 0)
        write = np.maximum(short - 0.15 * x[:, 1] + rng.normal(size=n) * 0.3, 0)
        cache = (rng.random(n) < 1 / (1 + np.exp(2 - x[:, 3]))) * rng.random(n)
        groups = np.repeat(np.arange(16), n // 16)
        model = learner.fit(x, short, call, write, cache, groups)
        self.assertEqual(model["diagnostics"]["fold_rows"], [3072] * 4)
        self.assertEqual(model["diagnostics"]["groups"], 16)
        self.assertEqual(sum(model["diagnostics"]["action_counts"]), n)
        trial = rng.normal(size=(384, 14))
        action, mass = learner.predict(model, trial)
        self.assertEqual(action.shape, (384,))
        self.assertEqual(mass.shape, action.shape)
        self.assertTrue(np.all((mass > 0) & (mass < 1)))
        # Removing every gain must affect only the action learner.
        flat = learner.fit(x, short, short, short, cache, groups)
        self.assertEqual(flat["gate"], model["gate"])
        self.assertEqual(flat["diagnostics"]["action_counts"], [n, 0, 0])

    def test_json_refit_and_new_rows(self):
        args = example()
        frozen = [a.copy() for a in args]
        model = json.loads(json.dumps(learner.fit(*args), allow_nan=False))
        self.assertEqual(model, learner.fit(*args))
        x, short, call, write, cache, _ = args
        for before, after in zip(frozen, args, strict=True):
            np.testing.assert_array_equal(before, after)
        self.assertEqual(model["scale"][-1], 1.0)
        z = standardize(x, x)
        action = model["action"]
        weights = np.vstack((action["coefficients"], action["intercept"]))
        gains = np.column_stack((short - call, short - write))
        expected = augmented_fit(z, gains, action["penalty"])
        np.testing.assert_allclose(weights, expected, atol=1e-12)

        actions, mass = learner.predict(model, x)
        self.assertEqual(actions.dtype.kind, "i")
        self.assertEqual(mass.dtype, np.float64)
        np.testing.assert_array_equal(
            actions, np.column_stack((np.zeros(len(x)), z @ expected)).argmax(1)
        )
        diag = model["diagnostics"]
        self.assertEqual(diag["action_counts"], np.bincount(actions, minlength=3).tolist())
        prob = (1 - mass) * np.exp(-short) + mass * cache
        self.assertAlmostEqual(diag["mixture_nll"], -np.log(prob).mean())
        # Differentiate the raw training mixture. Only validation and prediction clip logits.
        gate = model["gate"]
        w = np.append(gate["coefficients"], gate["intercept"])
        penalty = np.full(len(w), gate["penalty"])
        penalty[-1] = 0.01
        t = z @ w
        np.testing.assert_allclose(mass, 1 / (1 + np.exp(-np.clip(t, -15, 15))))
        raw = 1 / (1 + np.exp(-t))
        likelihood = (1 - raw) * np.exp(-short) + raw * cache
        grad = z.T @ (raw * (1 - raw) * (np.exp(-short) - cache) / likelihood) + penalty * w
        self.assertLess(np.max(abs(grad)), 1e-4)
        self.assertAlmostEqual(diag["gate_gradient_max"], np.max(abs(grad)), places=8)
        probe = np.resize(x, (384, x.shape[1]))
        for got, before in zip(learner.predict(model, probe), (actions, mass), strict=True):
            np.testing.assert_allclose(got, np.resize(before, 384))

    def test_whole_stream_cv_and_independent_token_weighted_choices(self):
        x, short, call, write, cache, groups = example()
        records = []
        gate = learner._gate

        def record(z, loss, log_cache, penalty):
            result = gate(z, loss, log_cache, penalty)
            records.append((z, loss, log_cache, penalty, result.x))
            return result

        with patch.object(learner, "_gate", record):
            model = learner.fit(x, short, call, write, cache, groups)
        penalties = [1000.0, 100.0, 10.0, 1.0, 0.1]
        self.assertEqual(len(records), 4 * len(penalties) + 1)
        self.assertEqual([r["penalty"] for r in model["cv"]], penalties)
        self.assertEqual(model["diagnostics"]["fold_rows"], [17, 29, 15, 23])
        loss = np.column_stack((short, call, write))
        gains = short[:, None] - loss[:, 1:]
        scores = np.zeros((len(penalties), 2))
        for f in range(4):
            val = np.isin(groups, np.unique(groups)[f::4])
            z = standardize(x[~val], x[~val])
            test = standardize(x[val], x[~val])
            for i, p in enumerate(penalties):
                observed, base, logs, strength, theta = records[f * len(penalties) + i]
                np.testing.assert_allclose(observed, z, atol=1e-12)
                np.testing.assert_array_equal(base, short[~val])
                np.testing.assert_allclose(np.exp(logs), cache[~val])
                self.assertEqual(strength, p)
                weights = augmented_fit(z, gains[~val], p)
                choices = np.column_stack((np.zeros(len(test)), test @ weights)).argmax(1)
                scores[i, 0] += loss[val][np.arange(len(test)), choices].sum()
                mass = 1 / (1 + np.exp(-np.clip(test @ theta, -15, 15)))
                scores[i, 1] -= np.log((1 - mass) * np.exp(-short[val]) + mass * cache[val]).sum()
        for i, (key, field) in enumerate((("action", "action_nll"), ("gate", "mixture_nll"))):
            np.testing.assert_allclose([r[field] for r in model["cv"]], scores[:, i] / len(x))
            self.assertEqual(model[key]["penalty"], penalties[scores[:, i].argmin()])

    def test_no_target_in_memory_or_perfect_memory(self):
        n = 64
        x = np.full((n, 3), 0.7)
        short = np.full(n, 1000.0)  # exp(-short) underflows in an ordinary probability computation.
        groups = np.repeat(np.arange(16), 4)
        for p in (0.0, 1.0):
            model = learner.fit(x, short, short, short, np.full(n, p), groups)
            actions, mass = learner.predict(model, x)
            np.testing.assert_array_equal(actions, np.zeros(n))
            self.assertEqual(model["action"]["penalty"], 1000.0)
            self.assertTrue(np.all((mass > 0) & (mass < 1)))
            self.assertLess(abs(mass[0] - p), 0.01)
            self.assertAlmostEqual(
                n * (mass[0] - p) + 0.01 * model["gate"]["intercept"], 0, places=5
            )
            loss = -np.log(mass[0]) if p else 1000 - np.log1p(-mass[0])
            self.assertAlmostEqual(model["diagnostics"]["mixture_nll"], loss)
            json.dumps(model, allow_nan=False)

    def test_tie_order_and_saturated_predictions(self):
        state = dict(
            center=[0],
            scale=[1],
            action=dict(coefficients=[[1, 1]], intercept=[0, 0]),
            gate=dict(coefficients=[10000], intercept=0),
        )
        action, mass = learner.predict(state, [[0], [1], [-1]])
        np.testing.assert_array_equal(action, [0, 1, 0])
        self.assertEqual(mass[0], 0.5)
        self.assertTrue(np.all((mass.astype("f") > 0) & (mass.astype("f") < 1)))
        state["action"]["intercept"] = [-1, 2]
        self.assertEqual(learner.predict(state, [[0]])[0].item(), 2)

    def test_invalid_training_data(self):
        sample = example()
        n = len(sample[0])
        for i, bad in (
            (0, None),
            (0, []),
            (0, np.ones(n)),
            (0, np.ones((n, 0))),
            (0, np.full((n, 2), np.nan)),
            (1, np.full(n, -1)),
            (2, np.full(n, np.inf)),
            (3, np.zeros((n, 1))),
            (4, np.full(n, 1.01)),
            (4, np.full(n, -0.01)),
            (4, np.zeros(n - 1)),
            (5, np.arange(n)),
            (5, np.ones(n, int)),
            (5, sample[-1].astype(float)),
            (5, sample[-1][:-1]),
        ):
            args = list(sample)
            args[i] = bad
            with self.subTest(index=i), self.assertRaises(ValueError):
                learner.fit(*args)

    def test_invalid_state_and_optimizer_failure(self):
        x = example()[0]
        model = learner.fit(*example())
        for bad in (None, x[0], x[:, :-1], np.full_like(x, np.inf)):
            with self.assertRaises(ValueError):
                learner.predict(model, bad)
        for field, value in (("scale", [0] * 6), ("center", [0]), ("gate", None)):
            with self.assertRaises(ValueError):
                learner.predict(dict(model, **{field: value}), x)
        for arm in ("gate", "action"):
            bad = copy.deepcopy(model)
            bad[arm]["coefficients"][0] = np.nan if arm == "gate" else [np.inf, 0]
            with self.assertRaises(ValueError):
                learner.predict(bad, x)
        with patch.object(learner, "minimize") as optimizer:
            optimizer.return_value.success = False
            with self.assertRaises(ArithmeticError):
                learner.fit(*example())


if __name__ == "__main__":
    unittest.main()
