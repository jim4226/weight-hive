"""Small deterministic checks of scope, targets, weight transport and split safety."""

import unittest
from dataclasses import replace

import numpy as np

from scope.data import eligible, split
from scope.edits import (
    Batch,
    Coordinates,
    Head,
    Program,
    corrections,
    evaluate_deltas,
    ridge,
)
from scope.selection import (
    SHARED,
    SKIP,
    SPECIALIST,
    Decision,
    Offers,
    choose,
    dispatch,
    factors,
    select,
    targets,
)


class Splits(unittest.TestCase):
    def setUp(self):
        self.data = [
            {
                j: ("train" if j < 8 else "dev", str(j % 2), f"language{g} sample{j}")
                for j in range(12)
            }
            for g in range(2)
        ]

    def test_duplicates_exclude_entire_families(self):
        self.data[1][8] = ("dev", "0", "LANGUAGE0... sample6!")
        self.data[0][9] = ("dev", "1", "  ! ")
        self.assertEqual(eligible(self.data, {"language1 sample11"}), [0, 1, 2, 3, 4, 5, 7, 10])

    def test_bad_alignment_fails(self):
        self.data[0][2] = ("dev", "0", "changed")
        with self.assertRaises(ValueError):
            eligible(self.data, set())

    def test_all_or_none_translation_splits(self):
        names, parts = split(self.data, set(), {"base": 4, "write": 4})
        self.assertEqual(names, ["0", "1"])
        used = [i.source for k in ["base", "write"] for i in parts[k]]
        self.assertEqual(len(set(used)), len(used))
        self.assertTrue(set(used).isdisjoint(r.source for r in parts["hold"]))
        self.assertEqual(len(parts["hold"]), 8)
        self.assertEqual({r.label for r in parts["base"]}, {0, 1})


class EditTests(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(8212)
        self.r = self.rng.normal(size=(100, 14))
        self.z = self.rng.normal(2.0, size=(100, 31))
        self.coord = Coordinates.fit(self.r[:40], self.z[:40], 20)
        self.x, self.p = self.coord.encode(self.r, self.z)
        self.group = np.arange(100) % 4
        self.y = np.eye(6)[self.rng.integers(0, 6, 100)]
        self.head = Head.train(self.x[:40], self.y[:40], 1.0)
        self.b = Batch(self.x[40:], self.p[40:], self.group[40:], self.y[40:])

    def test_joint_exact_decomposition(self):
        b = self.b
        ref = ridge(b.z, b.y - self.head(b.x), 1.0)
        bank = corrections(self.head, b, 4, 1.0, joint=True)
        np.testing.assert_allclose(bank.sum(0), ref, atol=1e-12)
        other = corrections(self.head, b, 4, 1.0, joint=False)
        for g in range(4):
            change = replace(b, y=b.y.copy())
            change.y[b.group != g] = 0
            isolated = corrections(self.head, change, 4, 1.0)
            np.testing.assert_allclose(other[g], isolated[g])

    def test_equivalent_real_matrix(self):
        # Simulate raw down projection plus residual path. Compare relative scores.
        correction = self.rng.normal(size=(20, 6))
        raw = self.coord.raw_delta(self.head.w, correction)
        shifted = self.r + self.z[:, self.coord.slots] @ raw.T
        expected = self.head(self.x) + self.p @ correction
        actual = self.head(self.coord.encode(shifted, self.z)[0])
        np.testing.assert_allclose(actual - actual[:, :1], expected - expected[:, :1], atol=1e-10)

    def test_program_equals_separate_scores_before_call(self):
        bank = corrections(self.head, self.b, 4, 1.0)
        base = self.head(self.x)
        scores = Offers(base, *evaluate_deltas(self.p, self.group, bank))
        for limit in ("off", "full", 0.05):
            rule = Decision(*factors(np.arange(6) % 3, (0.5, 1.0)), limit)
            expected, calls = rule.apply(scores)
            program = Decision.parse(rule.record()).compile(bank)
            actual, asked = program.run(base, self.p, self.group, rule.threshold())
            np.testing.assert_allclose(expected, actual, atol=1e-12)
            np.testing.assert_array_equal(asked, calls)

    def test_high_margin_skips_even_destructive_tool(self):
        bank = np.zeros((4, 1, 2))
        bank[0, 0, 0] = -10
        p = Program(np.zeros((1, 2)), bank)
        s, call = p.run(
            np.array([[2.0, 0], [0.2, 0], [0.2, 0]]), np.ones((3, 1)), np.array([0, 0, 1]), 0.25
        )
        np.testing.assert_array_equal(call, [False, True, False])
        np.testing.assert_array_equal(s.argmax(1), [0, 1, 0])

    def test_bad_inputs(self):
        with self.assertRaises(ValueError):
            corrections(self.head, replace(self.b, group=self.b.group - 1), 4, 0.5)
        with self.assertRaises(ValueError):
            ridge(self.x, self.y, 0)
        with self.assertRaises(ValueError):
            ridge(self.x * np.nan, self.y, 1)
        with self.assertRaises(ValueError):
            self.coord.raw_delta(self.head.w * 0, self.p.T @ self.y)


class RoutingTests(unittest.TestCase):
    def test_scope_uses_evidence(self):
        y = np.eye(3)
        g = Offers(np.diag([1.0, 0.0, 0.0]), np.diag([-1.0, 1.0, 0.0]), np.diag([2.0, 0.0, 1.0]))
        picks = choose(g, y, (1, 1), "squared", 0.0)
        np.testing.assert_array_equal(picks, [SKIP, SHARED, SPECIALIST])
        rules, candidates, selected, _ = select(g, g, y, y, (1.0, 1.0))
        self.assertEqual(selected["correct"], 3)
        pred, _ = rules["learned"].apply(g)
        np.testing.assert_array_equal(pred.argmax(1), y.argmax(1))
        self.assertEqual(len(candidates), 32)

    def test_mixed_rule_permutation(self):
        y = np.eye(60)
        m = targets(y)
        np.testing.assert_array_equal(np.sort(m, axis=1), np.tile(np.arange(60), (4, 1)))
        count = np.array([len(set(m[:, i])) for i in range(60)])
        self.assertEqual((count == 4).sum(), 20)
        self.assertEqual(((m[0] != np.arange(60)) & (count == 1)).sum(), 12)
        for k in range(4):
            answer = dispatch(y, np.full(len(y), k), m)
            np.testing.assert_array_equal(answer.argmax(1), m[k])


if __name__ == "__main__":
    unittest.main()
