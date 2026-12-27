"""Synthetic checks for direct numeric self-edits. No Qwen weights needed."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from direct import core, run, score, context, call
from hive.fastweights import Features


def features(rng, n):
    return Features(rng.normal(size=(n, 13)), rng.normal(size=(n, 7)))


def true_margin(f, b, c):
    h = f.residual + f.z @ b.matrix(c).T
    return (h @ b.d) / np.sqrt((h * h).mean(axis=-1) + b.eps)


class Tests(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(92)
        self.keys = features(self.rng, 8)
        self.basis = core.Basis.build(self.rng.normal(size=7), self.keys, 0.0001)
        self.gate = self.basis.table(features(self.rng, 24))
        self.labels = self.rng.integers(2, size=24)

    def test_formula_matches_actual_matrix_for_arbitrary_queries(self):
        f = features(self.rng, 19)
        batch = self.rng.integers(-2, 3, size=(5, 8))
        target = self.basis.table(f).margin(batch)
        for c, expected in zip(batch, target):
            np.testing.assert_allclose(true_margin(f, self.basis, c), expected, atol=5e-6, rtol=5e-6)
        self.assertEqual(np.linalg.matrix_rank(self.basis.matrix(batch[0])), 1)

    def test_signs(self):
        table = self.basis.table(self.keys)
        np.testing.assert_allclose(table.effects.diagonal() / np.sqrt(table.rms2), 4, atol=0.025)
        observed = table.margin(np.eye(8)).diagonal()
        self.assertTrue(np.all(observed > table.margin(np.zeros(8))))

    def test_refuse_bad_proposals_and_invalid_inputs(self):
        for value in (2.1, 4, np.inf, np.nan):
            with self.assertRaises(ValueError):
                self.basis.matrix(np.full(8, value))
            with self.assertRaises(ValueError):
                core.select(self.gate, self.labels, np.zeros(8), np.full((8, 8), value))
        with self.assertRaises(ValueError):
            core.Basis.build(np.zeros(7), self.keys, 0.0001)

    def test_demo_prompt_and_reset(self):
        keys = [(i, f"key{i}", i % 2) for i in range(8)]
        target = "Message: arbitrary label"
        names = ("first_intent", "second_intent")
        base = run.user_prompt(target, names)
        prompt = context.example_prompt(target, names, keys)
        self.assertTrue(prompt.endswith("Message: " + target + "\nAnswer:"))
        self.assertEqual(prompt.count("Answer: "), 8)
        self.assertNotIn("key", base)
        with self.assertRaises(ValueError):
            context.example_prompt(target, names, keys[:4])
        with self.assertRaises(ValueError):
            call.read_tool(Path("never-accessed"), -1)
        with self.assertRaises(ValueError):
            call.call(None, None, 0, names, "")

    def test_identity_on_tie(self):
        c = np.zeros(8, dtype=int)
        new, idx, _ = core.select(self.gate, self.labels, c, np.zeros((8, 8)))
        self.assertEqual(idx, 0)
        np.testing.assert_array_equal(new, c)
        goal = self.gate.margin(np.ones(8)) > 0
        self.assertLess(self.gate.hits(c, goal), 24)
        self.assertEqual(core.select(self.gate, goal, c, np.ones((8, 8)))[1], 1)

    def test_random_search_matches_literal_slow_loop(self):
        slow = np.zeros((100, 8), int)
        for i in range(100):
            generator = np.random.default_rng([5005, i])
            for _ in range(2):
                proposal = generator.integers(-1, 2, size=(8, 8))
                slow[i] = core.select(self.gate, self.labels, slow[i], proposal)[0]
        actual = core.shuffled_search(self.gate, self.labels, 5)
        np.testing.assert_array_equal(actual, slow)

    def test_balanced_pairs_dont_overlap(self):
        classes = {str(i): [(i * 100 + j, str(j)) for j in range(35)] for i in range(77)}
        pairs = core.pairs(classes)
        self.assertEqual(len({k for p in pairs for k in p}), 76)
        for j, names in enumerate(pairs):
            rows = core.train_examples(classes, names, j)
            self.assertEqual(int(core.labels(rows[:8]).sum()), 4)
            self.assertEqual(int(core.labels(rows[8:]).sum()), 12)
            self.assertEqual(len({r[0] for r in rows}), 32)
            self.assertEqual(rows, core.train_examples(classes, names, j))

    def test_paired_rule_uses_pairs(self):
        self.assertTrue(core.paired(np.ones(38), np.zeros(38))["passes"])
        self.assertFalse(core.paired(np.ones(38), np.ones(38))["passes"])
        with self.assertRaises(ValueError):
            core.paired(np.ones(37), np.zeros(37))

    def test_exact_zero_lower_bound_cannot_pass_by_roundoff(self):
        a = np.array([32] * 20 + [13] * 18) / 80
        b = np.full(38, 20 / 80)
        result = core.paired(a, b)
        self.assertLess(abs(result["interval"][0]), 1e-12)
        self.assertFalse(result["passes"])
        from tools.audit_direct import contrast

        self.assertFalse(contrast(a, b, result))

    def test_sampling_is_reproducible_and_greedy_is_first(self):
        logits = np.zeros((8, 3))
        logits[:, 2] = 1.2
        draws = run.draw(logits, np.random.default_rng(11))
        self.assertEqual(draws[0], 2)
        self.assertEqual(draws, run.draw(logits, np.random.default_rng(11)))
        with self.assertRaises(ValueError):
            run.draw(np.full((8, 3), np.inf), self.rng)

    def test_end_to_end_synthetic_with_tampering(self):
        x = features(self.rng, 32)
        d = self.basis.d
        y = np.array([i % 2 for i in range(32)])
        called = []

        class Fake:
            def features(self, questions, names):
                return x

            def proposals(self, basis, c, keys, gold, generator, frozen=False):
                called.append((len(gold), len(keys.rms2)))
                return generator.integers(-1, 2, size=(8, 8))

            def restored(self):
                return True

        machine = Fake()
        machine.d = d
        machine.eps = 0.0001
        probe = features(self.rng, 80)
        rows = [(i, "example", int(v)) for i, v in enumerate(y)]
        with TemporaryDirectory() as folder:
            path = Path(folder) / "snapshot.npz"
            run.fit_one(machine, 7, ["A", "B"], rows, path)
            with np.load(path, allow_pickle=False) as src:
                data = dict(src)
        self.assertEqual(called, [(8, 8)] * 3)
        np.testing.assert_array_equal(data["proposals"][1], data["control"])
        np.testing.assert_array_equal(data["alternate"], data["accepted"])
        b = core.Basis.build(d, x.select(slice(8)), 0.0001)
        ids = [0, 40]
        tests = dict(
            z=probe.z,
            residual=probe.residual,
            actual=true_margin(probe, b, data["accepted"])[ids],
            indices=ids,
            restored=True,
        )
        predictions, random, logs, err = score.solve(data, tests, y, 7)
        self.assertLess(err, 1e-5)
        self.assertEqual(len(logs), 2)
        self.assertEqual(random.shape, (100, 80))
        self.assertEqual(len(predictions["writer"]), 80)
        with self.assertRaises(ValueError):
            score.solve(data, {**tests, "restored": False}, y, 7)
        with self.assertRaises(ValueError):
            score.solve(data, {**tests, "actual": tests["actual"] + 1.5}, y, 7)
        data["gate_hits"][1][1] += 1
        with self.assertRaises(ValueError):
            score.solve(data, tests, y, 7)


if __name__ == "__main__":
    unittest.main()
