"""Synthetic checks for mask semantics, replay and aggregation."""

from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from .study import BLOCK, CASES, MASKS, N, SEEDS, Heads, adapt, inputs, measure, np, table, uniforms
from hive.head_eval import update


class TestStress(unittest.TestCase):
    def setUp(self):
        self.names = tuple(str(j) for j in range(20))
        self.initial = np.eye(20, dtype=np.float32)
        # Exactly one correct active, one incorrect active and two protected guesses.
        self.issued = np.tile([0, 1, 16, 17], N // 4)
        self.train = self.initial[self.issued]
        self.targets = np.zeros(N, dtype=int)
        self.u = uniforms("clinc", 1, 11)[0]

    def run_case(self, coverage, flip):
        return adapt(
            self.names, self.initial, self.train, self.targets, ("feedback", coverage, flip), self.u
        )

    def test_no_feedback_changes_nothing_and_every_flip_accepts_only_errors(self):
        empty, counts = self.run_case(0.0, 1.0)
        np.testing.assert_array_equal(counts, [0, 0, 0, 0])
        np.testing.assert_array_equal(empty.predict(self.train), self.issued)
        bank, counts = self.run_case(1.0, 1.0)
        np.testing.assert_array_equal(counts, [N, N // 4, N // 4, N // 4])
        np.testing.assert_array_equal(next(iter(bank.tools.values())).counts, [0, N // 4, 0, 0])

    def test_nested_masks_match_issue_positions(self):
        for coverage, flip in ((0.125, 0.1), (0.5, 0.25), (1.0, 0.5)):
            _, counts = self.run_case(coverage, flip)
            seen, flipped = self.u[:, 0] < coverage, self.u[:, 1] < flip
            right = seen & (self.issued == 0) & ~flipped
            wrong = seen & (self.issued == 1)
            bad = wrong & flipped
            np.testing.assert_array_equal(
                counts, [seen.sum(), right.sum() + bad.sum(), wrong.sum(), bad.sum()]
            )
        self.assertFalse(np.array_equal(self.u, uniforms("massive", 1, 11)[0]))
        self.assertFalse(np.array_equal(self.u, uniforms("clinc", 1, 11)[1]))

    def test_deterministic_arms_match_the_parent_update_exactly(self):
        rng = np.random.default_rng(5)
        x = rng.normal(size=(N, 20)).astype("f")
        x /= np.linalg.norm(x, axis=1, keepdims=True)
        targets = rng.integers(16, size=N)
        for method, case in zip(
            ("frozen", "trust", "confirmed"), (CASES[0], CASES[1], ("feedback", 1.0, 0.0))
        ):
            original = Heads(SimpleNamespace(prototypes=self.initial), labels=self.names, guard=True)
            for start in range(0, N, BLOCK):
                b = slice(start, start + BLOCK)
                update(original, x[b], targets[b], method)
            tested, _ = adapt(self.names, self.initial, x, targets, case, self.u)
            for a, b in zip(original.tools.values(), tested.tools.values()):
                np.testing.assert_array_equal(a.sums, b.sums)
                np.testing.assert_array_equal(a.counts, b.counts)

    def test_massive_cache_recovers_unsorted_draws(self):
        idx = np.random.default_rng(6).choice(500, N, replace=False)
        used = np.sort(idx)
        items = [SimpleNamespace(target=i % 16) for i in range(500)]
        task = SimpleNamespace(
            labels=self.names,
            train=items,
            used=used,
            test=items[:30],
            draws={seed: idx for seed in SEEDS},
        )
        values = dict(initial=self.initial, train=used[:, None], test=self.initial)
        with (
            patch("stress.study.tasks", return_value=[task]),
            patch("stress.study.read", return_value=(values, {})),
        ):
            _, _, train, y, ids, _, _ = next(inputs("massive", Path(), Path()))
        np.testing.assert_array_equal(train[ids[11], 0], idx)
        np.testing.assert_array_equal(y[ids[11]], idx % 16)

    def test_unequal_class_sizes_and_missing_labels(self):
        totals = np.zeros((2, 20), dtype=int)
        totals[:, :2] = [[9, 1], [0, 2]]
        totals[:, 19] = 1
        hit = np.zeros((2, 2, 20), dtype=int)
        hit[0, 0, 0] = 9
        hit[0, 0, 19] = 1
        hit[:, 1] = totals
        macro, micro, protected = measure(hit, totals)
        np.testing.assert_allclose(macro, [1 / 3, 1])
        np.testing.assert_allclose(micro, [0.75, 1])
        np.testing.assert_allclose(protected, [0.5, 1])

    def test_menu_wins_and_equal_mask_weights(self):
        for menus, passes in ((3, 0), (5, 1)):
            shape = menus, len(CASES), len(MASKS)
            hits = np.full((*shape, 20), 50)
            hits[1:, 2, :, :16] = 53
            events = np.zeros((*shape, 4), dtype=int)
            events[:, 2, :, 0] = len(SEEDS) * N
            rows = table(hits, np.full((menus, 20), 100), events)
            row = rows[-len(CASES) + 2]
            self.assertEqual((row["lead"], row["two_points"]), (1, passes))
            self.assertEqual(row["observed_pct"], 100)


if __name__ == "__main__":
    unittest.main()
