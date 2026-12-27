"""Small synthetic checks for history, controls and whole-comment resampling."""

import contextlib
import io
import unittest

import numpy as np

from perspective import model, outcomes, refit_fit, refit_metrics as metrics, refit_models as models
from perspective.data import Item


def judgments(n):
    items = [
        Item("", str(i), ((0, i % 3), (1, (i + 1) % 3), (2, (i + i % 2) % 3)))
        for i in range(n)
    ]
    return model.ratings(items, 3, 3)


class RefitTest(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(2407)

    def test_all_votes_on_a_comment_stay_out_of_its_fold(self):
        x = self.rng.normal(size=(34, 4))
        votes = self.rng.integers(1, 4, (34, 3))
        with contextlib.redirect_stdout(io.StringIO()):
            before = refit_fit.crossfit(x, votes, 1)
            votes[3] = [100, 0, 0]
            after = refit_fit.crossfit(x, votes, 1)
        np.testing.assert_array_equal(before[::3], after[::3])
        self.assertGreater(np.linalg.norm(before - after), 1e-3)

    def test_winner_lookup_uses_exactly_one_row_including_ties(self):
        a = np.array([[1, 1, 0], [0, 4, 1], [1, 0, 2]], dtype=float)
        readers = np.array([1, 0, 1])
        bank = self.rng.normal(size=(2, 3, 3))
        expected = a + np.stack((bank[1, 0], bank[0, 1], bank[1, 2]))
        np.testing.assert_array_equal(models.lookup(a, readers, bank), expected)

    def test_hard_bank_matches_separate_offset_fits_by_winning_label(self):
        history = judgments(36)
        a = self.rng.normal(size=(len(history), 3))
        a[:, 2] -= 100
        matrix = models.hard_fit(a, history, 2.0, 3)
        for reader in range(3):
            for leader in range(3):
                use = (history.reader == reader) & (a.argmax(1) == leader)
                if not use.any():
                    np.testing.assert_array_equal(matrix[reader, leader], np.zeros(3))
                    continue
                y = np.eye(3)[history.y[use]]
                offset = model.logistic(np.ones((len(y), 1)), y, 2.0, a[use])
                np.testing.assert_allclose(matrix[reader, leader], offset[0], atol=2e-6)

    def test_end_to_end_same_offsets_and_independent_permissions(self):
        data = judgments(40)
        target = judgments(17)
        oof = self.rng.normal(size=data.votes.shape)
        fitted = self.rng.normal(size=data.votes.shape)
        valid = self.rng.normal(size=target.votes.shape)
        bias = self.rng.normal(size=(3, 3))
        t = valid[target.row]
        with contextlib.redirect_stdout(io.StringIO()):
            state, report = models.learn(oof, fitted, data, valid, target, bias)
        scores = models.predict(t, target.reader, state, bias, t)
        np.testing.assert_array_equal(scores["table"], t + state["bias"][target.reader])
        np.testing.assert_array_equal(scores["original"], t + bias[target.reader])
        for name, active, all_, base in (
            ("soft", "enabled", "all", "table"),
            ("hard", "hard", "hard_all", "table"),
            ("direct", "direct", "direct_all", "original"),
        ):
            count = 0
            for g in range(3):
                use = target.reader == g
                permit = model.authorize(
                    model.report(scores[base][use], target.y[use]),
                    model.report(scores[all_][use], target.y[use]),
                    int(use.sum()),
                )
                count += permit
                np.testing.assert_array_equal(
                    scores[active][use], scores[all_ if permit else base][use]
                )
            self.assertEqual(count, report[name]["enabled"])
        out = metrics.summarize(scores, target, draws=100)
        self.assertEqual(out["assignment"]["methods"]["blind"]["accuracy"], 0.5)
        self.assertEqual(out["assignment"]["pairs"], 34)
        for a, b in metrics.CONTRASTS:
            rec = out["comparisons"][a + "_minus_" + b]
            self.assertAlmostEqual(
                rec["loss"]["change"], out["methods"][a]["loss"] - out["methods"][b]["loss"]
            )
            self.assertEqual(
                rec["fixed"] - rec["broken"],
                out["methods"][a]["correct"] - out["methods"][b]["correct"],
            )

    def test_disagreement_breaks_ties_and_cancels_shared_logits(self):
        i, j = np.array([0]), np.array([1])
        for x, expected in [(2, 2), (-2, 0), (1e-11, 1)]:
            scores = np.array([[x, 0], [0, 0]]) + np.array([2.5, -1.5])
            self.assertEqual(metrics.credit(scores, np.array([0, 1]), i, j)[0], expected)
        data = judgments(1)
        i, j = metrics.discordant(data, [3])
        self.assertEqual(list(zip(i, j)), [(0, 1), (1, 2)])

    def test_calibration_and_brier(self):
        scores = np.log([[0.6, 0.4], [0.2, 0.8]])
        values = metrics.calibration(scores, np.array([0, 0]))
        self.assertAlmostEqual(values["brier"], 0.8)
        self.assertAlmostEqual(values["ece"], 0.6)
        self.assertEqual(sum(b[0] for b in values["bins"]), 2)

    def test_interval_uses_one_draw_for_both_denominators(self):
        totals = np.array([[1, -0.2, 0.5], [2, 3.7, -2], [-1, 0.8, 0]])
        counts = np.array([[2, 2, 1], [4, 4, 5], [3, 3, 2]])
        ids = np.random.default_rng(outcomes.SEED).integers(3, size=(197, 3))
        expected = totals[ids].sum(1) / counts[ids].sum(1)
        np.testing.assert_allclose(
            metrics.intervals(totals, counts, 197),
            np.quantile(expected, [0.025, 0.975], axis=0),
        )
