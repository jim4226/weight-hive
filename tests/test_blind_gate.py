"""Synthetic pair-level checks for the prefix-only edit selector."""

from copy import deepcopy
import json
import unittest

import numpy as np

from blind import gate


def development():
    rng = np.random.default_rng(612)
    groups = np.repeat(4 * np.arange(32) + 5, 4)
    rng.shuffle(groups)
    x = rng.normal(size=(128, 6))
    x[:, 0] += groups / 20
    x[:, 2] = 0.1
    gain = 0.4 * x[:, 1] + x[:, -1] + rng.normal(size=128)
    return x, gain, groups


def reference(train, y, x, penalty):
    # Independent augmented least squares. Drop the known constant column.
    train, x = (np.delete(a, 2, axis=1) for a in (train, x))
    center, scale = train.mean(axis=0), train.std(axis=0)
    a = np.column_stack(((train - center) / scale, np.ones(len(train))))
    reg = np.sqrt(penalty) * np.eye(train.shape[1], a.shape[1])
    w = np.linalg.lstsq(np.vstack((a, reg)), np.r_[y, np.zeros(len(reg))], rcond=None)[0]
    return (x - center) / scale @ w[:-1] + w[-1] > 0


class BlindGateTests(unittest.TestCase):
    def test_repeatable_json_and_independent_requests(self):
        args = development()
        original = [a.copy() for a in args]
        model = json.loads(json.dumps(gate.fit(*args), allow_nan=False))
        self.assertEqual(model, gate.fit(*args))
        self.assertEqual(model["diagnostics"]["fold_rows"], [32] * 4)
        self.assertEqual(model["full"]["scale"][2], 1.0)
        x = args[0]
        decisions = gate.predict(model, x)
        self.assertEqual(
            set(decisions),
            {"leave", "write", "lexical", "activation", "probe", "ridge", "full", "chosen"},
        )
        self.assertFalse(decisions["leave"].any())
        self.assertTrue(decisions["write"].all())
        np.testing.assert_array_equal(decisions["chosen"], decisions[model["chosen"]])
        for k, mask in decisions.items():
            self.assertEqual(mask.dtype, np.bool_)
            self.assertEqual(mask.shape, (128,))
            np.testing.assert_array_equal(mask[17:18], gate.predict(model, x[17:18])[k])
            np.testing.assert_array_equal(mask[::-1], gate.predict(model, x[::-1])[k])
        decisions["chosen"][:] = ~decisions["chosen"]
        fresh = gate.predict(model, x)
        np.testing.assert_array_equal(fresh["chosen"], decisions[model["chosen"]])
        for before, after in zip(original, args, strict=True):
            np.testing.assert_array_equal(before, after)

    def test_fold_local_thresholds_scales_and_refits(self):
        x, gain, groups = development()
        model = gate.fit(x, gain, groups)
        pairs = np.unique(groups)
        splits = [np.isin(groups, pairs[i::4]) for i in range(4)]
        for name, width in (("ridge", 5), ("full", 6)):
            data = x[:, :width]
            rows = model["grid"][name]
            self.assertEqual([r["penalty"] for r in rows], [1, 10, 100, 1000])
            for row in rows:
                choices = np.zeros(len(x), dtype=bool)
                for test in splits:
                    choices[test] = reference(data[~test], gain[~test], data[test], row["penalty"])
                self.assertEqual(row["calls"], int(choices.sum()))
                self.assertAlmostEqual(row["gain"], gain[choices].sum() / len(x))
            best = max(rows, key=lambda r: (r["gain"], -r["calls"], r["penalty"]))
            self.assertEqual(model["penalties"][name], best["penalty"])
            expected = reference(data, gain, data, best["penalty"])
            np.testing.assert_array_equal(gate.predict(model, x)[name], expected)
        for name, col in (("lexical", 0), ("activation", 1), ("probe", 5)):
            choices = np.zeros(len(x), dtype=bool)
            for test in splits:
                scores, y = x[~test, col], gain[~test]
                cutoffs = [-np.inf, *sorted(set(scores))[1:], np.inf]
                threshold = max(cutoffs, key=lambda t: (y[scores >= t].sum(), -(scores >= t).sum()))
                choices[test] = x[test, col] >= threshold
            self.assertEqual(model["cv"][name]["calls"], int(choices.sum()))
            self.assertAlmostEqual(model["cv"][name]["gain"], gain[choices].sum() / len(x))

    def test_probe_can_help_only_the_eligible_rules(self):
        groups = np.repeat(np.arange(8), 4)
        x = np.zeros((len(groups), 6))
        x[:, 5] = np.tile([-2.0, -1.0, 1.0, 2.0], 8)
        gain = np.sign(x[:, 5])
        model = gate.fit(x, gain, groups)
        self.assertEqual(model["chosen"], "probe")
        self.assertEqual(model["fixed"], "leave")
        self.assertEqual(model["thresholds"]["probe"], 1.0)
        expected = gate.predict(model, x)
        self.assertFalse(expected["ridge"].any())
        flipped = gate.predict(model, -x)
        for key in ("probe", "full", "chosen"):
            np.testing.assert_array_equal(expected[key], gain > 0)
            np.testing.assert_array_equal(flipped[key], gain < 0)
        for key in ("ridge", "activation", "lexical"):
            np.testing.assert_array_equal(expected[key], flipped[key])

    def test_constant_signals_endpoints_and_conservative_ties(self):
        groups = np.repeat(np.arange(4), 4)
        x = np.full((16, 6), 0.3)
        for value in (-1, 0, 1):
            model = gate.fit(x, np.full(16, value), groups)
            self.assertEqual(model["chosen"], "lexical")
            self.assertEqual(model["fixed"], "write" if value > 0 else "leave")
            self.assertEqual(set(model["penalties"].values()), {1000.0})
            self.assertEqual(
                set(model["thresholds"].values()), {"always" if value > 0 else "never"}
            )
            masks = gate.predict(model, x)
            for key in ("chosen", "ridge", "full"):
                np.testing.assert_array_equal(masks[key], np.full(16, value > 0))
        x[:, 0] = np.tile([0, 1, 1, 2], 4)
        model = gate.fit(x, np.tile([-2, 2, -2, 1], 4), groups)
        self.assertEqual(model["thresholds"]["lexical"], 2.0)
        self.assertEqual(model["cv"]["lexical"], dict(gain=0.25, calls=4))

    def test_invalid_requests_groups_and_state(self):
        x, gain, groups = development()
        for i, bad in (
            (0, []),
            (0, x[:, :-1]),
            (0, x[0]),
            (0, np.full_like(x, np.nan)),
            (1, gain[:-1]),
            (1, gain[:, None]),
            (1, np.full(128, np.inf)),
            (2, groups.astype(float)),
            (2, groups[:-1]),
            (2, np.arange(128)),
            (2, np.zeros(128, int)),
        ):
            args = [x, gain, groups]
            args[i] = bad
            with self.subTest(i=i), self.assertRaises(ValueError):
                gate.fit(*args)
        model = gate.fit(x, gain, groups)
        for invalid in (x[:, :-1], x[0], np.full_like(x, np.inf)):
            with self.assertRaises(ValueError):
                gate.predict(model, invalid)
        for key, field, value in (
            ("ridge", "scale", [0] * 5),
            ("full", "weights", [1] * 5),
            ("full", "intercept", np.nan),
            ("thresholds", "probe", "other"),
        ):
            bad = deepcopy(model)
            bad[key][field] = value
            with self.assertRaises(ValueError):
                gate.predict(bad, x)
        with self.assertRaises(ValueError):
            gate.predict(dict(model, chosen="write"), x)


if __name__ == "__main__":
    unittest.main()
