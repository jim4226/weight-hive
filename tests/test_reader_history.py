"""Check capped reader fitting and paired uncertainty using synthetic data only."""

import io
import json
import unittest
from contextlib import redirect_stdout
from dataclasses import replace
from unittest.mock import patch

import numpy as np

from perspective import history, model, outcomes
from perspective.data import Item


def fixture(count, seed):
    rng = np.random.default_rng(seed)
    logits = rng.normal(size=(count, 4))
    comments = []
    for i in range(count):
        votes = tuple(
            (reader, int(rng.integers(4)))
            for reader, stride in enumerate((1, 1, 4, 17, 127))
            if i % stride == 0
        )
        comments.append(Item("synthetic", str(i), votes))
    return logits, model.ratings(comments, 5, 4)


class ReaderHistoryTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.x, cls.feedback = fixture(23, 38)
        cls.v, cls.validation = fixture(18, 49)
        z, cls.target = fixture(21, 52)
        with (
            patch.multiple(model, BIAS_GRID=(2.0,), TOOL_GRID=(0.5,)),
            redirect_stdout(io.StringIO()),
        ):
            cls.main, cls.chosen = model.personalize(
                cls.x, cls.feedback, cls.v, cls.validation, 5, "synthetic"
            )
        cls.state, cls.summary = history.learn(
            cls.x, cls.feedback, cls.v, cls.validation, 5, cls.chosen
        )
        blind = z[cls.target.row]
        cls.scores = {"blind": blind, **model.all_scores(blind, cls.target.reader, cls.main)}

    def test_caps_follow_comment_order_with_unequal_reader_totals(self):
        _, data = fixture(270, 574)
        perm = np.random.default_rng(7).permutation(len(data))
        shuffled = replace(data, row=data.row[perm], reader=data.reader[perm], y=data.y[perm])
        rank, sizes = history._order(shuffled, 5)
        np.testing.assert_array_equal(sizes, [270, 270, 68, 16, 3])
        for cap in history.CAPS:
            subset = history._prefix(shuffled, rank, cap)
            self.assertEqual(subset.votes.sum(), len(subset))
            for i in range(5):
                actual = np.sort(subset.row[subset.reader == i])
                expected = data.row[data.reader == i][:cap]
                np.testing.assert_array_equal(actual, expected)

    def test_uncapped_rows_recover_main_selection_and_state(self):
        self.assertEqual(set(self.state), {"bias", "bank", "enabled"})
        self.assertEqual(self.summary["bias_penalty"], 2.0)
        self.assertEqual(self.summary["matrix_penalty"], 0.5)
        prefixes = self.summary["prefixes"]
        self.assertEqual(prefixes["4"]["feedback_rows"], 15)
        for idx in (2, 3):
            for key in self.state:
                np.testing.assert_array_equal(self.main[key], self.state[key][idx])
            self.assertEqual(prefixes[str(history.CAPS[idx])], prefixes["full"])
        json.dumps(self.summary, allow_nan=False)

    def test_later_feedback_labels_cannot_change_the_first_cap(self):
        data = self.feedback
        y = data.y.copy()
        for i in range(5):
            idx = np.flatnonzero(data.reader == i)[4:]
            y[idx] = (y[idx] + 1) % 4
        counts = np.zeros_like(data.votes)
        np.add.at(counts, (data.row, y), 1)
        changed = replace(data, y=y, votes=counts)
        state, result = history.learn(self.x, changed, self.v, self.validation, 5, self.chosen)
        for key in self.state:
            np.testing.assert_array_equal(state[key][0], self.state[key][0])
        self.assertEqual(result["prefixes"]["4"], self.summary["prefixes"]["4"])
        self.assertFalse(np.array_equal(state["bias"][1], self.state["bias"][1]))

    def test_frozen_scoring_matches_direct_comment_resampling(self):
        with (
            patch.object(model, "personal", side_effect=AssertionError("Unexpected refit")),
            patch.object(model, "authorize", side_effect=AssertionError("Unexpected selection")),
        ):
            result = history.score(self.scores, self.target, self.state)
        json.dumps(result, allow_nan=False)
        self.assertEqual((result["draws"], result["seed"]), (10_000, outcomes.SEED))
        full = result["prefixes"]["full"]
        self.assertEqual(full, result["prefixes"]["64"])
        self.assertEqual(full, result["prefixes"]["256"])
        ratings = self.target
        correct = {k: v.argmax(1) == ratings.y for k, v in self.scores.items()}
        sizes = np.bincount(ratings.row)
        ids = np.random.default_rng(outcomes.SEED).integers(len(sizes), size=(10_000, len(sizes)))
        for a, b in history.PAIRS:
            pair = full["comparisons"][a + "_minus_" + b]
            delta = correct[a].astype(int) - correct[b]
            net = np.array([delta[ratings.row == i].sum() for i in range(len(sizes))])
            draws = net[ids].sum(1) / sizes[ids].sum(1)
            self.assertEqual(pair["fixed"], int((delta == 1).sum()))
            self.assertEqual(pair["broken"], int((delta == -1).sum()))
            self.assertEqual(pair["change"], float(delta.mean()))
            self.assertEqual(
                [pair["low"], pair["high"]], np.quantile(draws, [0.025, 0.975]).tolist()
            )
            self.assertEqual(sum(s * freq for s, _, freq in pair["groups"]), len(ratings))
            self.assertEqual(sum(d * freq for _, d, freq in pair["groups"]), delta.sum())
            self.assertEqual(
                full["methods"][a]["percentage"], 100 * correct[a].sum() / len(ratings)
            )

    def test_invalid_or_missing_assignments_and_bad_frozen_arrays(self):
        with self.assertRaises(ValueError):
            history._order(self.feedback, 6)
        reader = self.feedback.reader.copy()
        reader[1] = reader[0]
        with self.assertRaises(ValueError):
            history._order(replace(self.feedback, reader=reader), 5)
        with self.assertRaises(ValueError):
            history.learn(self.x[:-1], self.feedback, self.v, self.validation, 5, self.chosen)
        invalid = {**self.state, "enabled": self.state["enabled"].astype(int)}
        with self.assertRaises(ValueError):
            history.score(self.scores, self.target, invalid)


if __name__ == "__main__":
    unittest.main()
