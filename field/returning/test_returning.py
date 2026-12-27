"""Synthetic, offline checks for the paired study. No archive required."""
from collections import Counter
from io import BytesIO
from pathlib import Path
import unittest
from unittest.mock import patch

from .study import (EYE, METHODS, bank_choice, base, credits, episode, history_rows,
                    local_archive, np, pairs, retrieval, store, update)
from .__main__ import summarize, table


class TestReturning(unittest.TestCase):
    def test_missing_and_changed_archive_are_rejected(self):
        with self.assertRaises(FileNotFoundError):
            with local_archive(Path(__file__).parent / "missing"):
                self.fail()
        with patch.object(Path, "open", return_value=BytesIO(b"unverified")):
            with self.assertRaisesRegex(ValueError, "does not match"):
                with local_archive("."):
                    self.fail()

    def test_both_calibration_bouts_are_excluded_across_files(self):
        def recording(offset, labels):
            return np.arange(offset, offset + len(labels))[:, None], np.array(labels)

        early = recording(0, np.repeat(np.arange(1, 7), 3))
        middle = recording(100, [5, 5, 5, 5, 4, 4, 4, 5, 5, 6, 4, 6])
        late = recording(200, [1, 2, 3])
        old, current, query = episode([early, middle, late])
        self.assertEqual(len(old[0]), 12)
        np.testing.assert_array_equal(current[0].ravel(), [100, 101, 104, 105])
        np.testing.assert_array_equal(current[1], [5, 5, 4, 4])
        np.testing.assert_array_equal(query[0].ravel(), [107, 108, 109, 110, 111, 200, 201, 202])
        with self.assertRaises(ValueError):
            episode([early, recording(100, [5, 5, 4, 5, 6, 4, 6]), late])

    def test_pairs_exhaust_histories_and_replace_only_one_slot(self):
        for n, expected in ((7, 6), (9, 168)):
            seen, missing = Counter(), Counter()
            for a, b in pairs(n, 2, np.random.default_rng(928)):
                self.assertEqual(len(set(a)), 6)
                self.assertEqual(len(set(b)), 6)
                self.assertEqual(a[a != b].tolist(), [2])
                self.assertNotIn(2, b)
                seen[tuple(sorted(a))] += 1
                missing[tuple(sorted(b))] += 1
            self.assertEqual(sum(seen.values()), expected)
            self.assertEqual(set(seen.values()), {n - 6})
            self.assertEqual(set(missing.values()), {6})

    def test_penalized_update_matches_augmented_least_squares(self):
        rng = np.random.default_rng(12)
        w = rng.normal(size=(25, 6)).astype("f")
        z = rng.normal(size=(6, 12, 25))
        y = EYE.repeat(2, axis=0)
        result = update(w, z, y, 0.1)
        self.assertEqual(result.nbytes, 3600)
        a = np.sqrt(12 * 0.1)
        for i in range(6):
            direct, *_ = np.linalg.lstsq(np.vstack((z[i], a * np.eye(25))),
                                         np.vstack((y, a * w.astype(float))), rcond=None)
            np.testing.assert_allclose(result[i], direct, atol=1e-6)

    def test_route_follows_calibration_error_under_reordering_and_ties(self):
        w = np.zeros((25, 6), dtype="f")
        rows = np.eye(25, dtype="f")[:6]
        old = np.stack([np.roll(rows, j, axis=0) for j in range(6)]).repeat(2, axis=1)
        history = old.reshape(6, 6, 2, 25)
        cur = rows[[4, 4, 3, 3]], EYE[[4, 4, 3, 3]]
        expected = update(w, old[0], EYE.repeat(2, axis=0), 0.1)
        grid = {"bank": [(0.1, 1.)], "pooled": [(0.1, 1.)]}
        for permuted in (history, history[::-1]):
            cached = store(w, permuted, grid)
            bank = cached["bank"][0.1]
            self.assertEqual(bank.nbytes, cached["centers"].nbytes)
            self.assertEqual(cached["examples"].nbytes, bank.nbytes * 2)
            self.assertEqual(cached["pooled"][0.1].nbytes, 600)
            np.testing.assert_array_equal(bank_choice(w, bank, cur), expected)
        tie = np.zeros_like(cur[0]), cur[1]
        np.testing.assert_array_equal(bank_choice(w, bank, tie), w)

    def test_retrieval_matches_direct_distances_row_by_row(self):
        rng = np.random.default_rng(4)
        old = rng.normal(size=(6, 6, 2, 25)).astype("f")
        fresh = rng.normal(size=(25, 6)).astype("f")
        query = rng.normal(size=(5, 25))
        for centers in (False, True):
            archive = (old.mean(2) if centers else old).reshape(-1, 25)
            self.assertEqual(archive.nbytes, 3600 if centers else 7200)
            labels = np.tile(np.arange(6).repeat(1 if centers else 2), 6)
            _, scores = next(retrieval(archive, fresh, query, [(3, 0.5)]))
            for row, pred in zip(query, scores):
                nearest = np.argsort(np.linalg.norm(archive - row, axis=1))[:3]
                errors = EYE[labels[nearest]] - archive[nearest].astype(float) @ fresh
                np.testing.assert_allclose(pred, row @ fresh + 0.5 * errors.mean(0))

    def test_identical_old_visits_have_zero_history_effect(self):
        rng = np.random.default_rng(9)
        w = rng.normal(size=(25, 6)).astype("f")
        parent = base.Shared(np.zeros(24), np.ones(24), w)
        old = rng.normal(size=(12, 24)), np.arange(1, 7).repeat(2)
        cur = rng.normal(size=(4, 24)), np.array([5, 5, 4, 4])
        y = np.arange(1, 7).repeat([8, 5, 4, 1, 3, 2])
        q = rng.normal(size=(len(y), 24)), y
        grid = {"bank": [(1., 1.)], "pooled": [(1., 1.)],
                "centers": [(3, 0.5)], "examples": [(3, 0.5)]}
        row = next(history_rows(parent, [(old, cur, q)] * 7, 1., grid, rng))
        self.assertTrue(all(a == b for a, b in row.values()))
        expected = base.recalls(y, parent(q[0])).mean()
        self.assertAlmostEqual(row["frozen", ()][0], expected)
        self.assertEqual(len(set(credits(y)[y == i].sum() for i in range(1, 7))), 1)

    def test_strongest_reference_and_absent_cost_are_required(self):
        scores = {m: np.full((9, 2), 0.7) for m in METHODS}
        scores["centers"][:] = 0.8
        scores["bank"][:, 0] = 0.85
        self.assertEqual(summarize({}, scores)["passed"], 1)
        scores["examples"][:] = 0.84
        result = summarize({}, scores)
        self.assertEqual(result["passed"], 0)
        self.assertEqual(result["strongest_reference"]["examples"], 1)
        scores["examples"][:] = 0.7
        scores["bank"][:, 1] = 0.68
        self.assertEqual(summarize({}, scores)["checks"]["absence_limit"], 0)
        self.assertEqual(len(table(scores).splitlines()), 10)


if __name__ == "__main__":
    unittest.main()
