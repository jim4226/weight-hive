import unittest

import numpy as np

from hive.compare import (ACTIVE, METHODS, Replay, choose_labels, fit, paired_summary,
                          predict, word_nearest)
from hive.evaluate import support_indices
from hive.fastweights import Decoder, Delta, Features, call, dispatch, merged_check, spawn, vote
from hive.intent_data import ROTATIONS, TOOLS, menu, normalized


class Weights(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(13)

        def arr(n, d):
            return self.rng.standard_normal((n, d)).astype(np.float32)

        self.model = Decoder(arr(20, 32), 1e-6)
        self.data = Features(arr(80, 56), arr(80, 32))
        self.y = np.tile(np.arange(16), 5)
        self.raw = self.model.logits(self.data.residual)
        self.replay = Replay(self.data, np.stack([self.raw]*3), ["test"]*80)

    def test_dense_matrix_clone_and_factorized_call_match(self):
        w = self.rng.standard_normal((32, 56))
        old = w.copy()
        delta = self.model.write(self.data, self.y, 0, 16)
        check = merged_check(self.model, self.data, w, delta)
        self.assertLess(check["max_logit_difference"], 1e-4)
        self.assertEqual(check["choice_disagreements"], 0)
        np.testing.assert_array_equal(old, w)

    def test_unchanged_hidden_state_off_route(self):
        untouched = self.data.residual.copy()
        bank = fit(self.model, self.data, self.y)
        self.assertEqual(len(bank.tools), 4)
        self.assertEqual(sum(t.size for t in bank.tools.values()), bank.shared.size)
        out = call(bank.tools, "missing", self.data)
        np.testing.assert_array_equal(untouched, out)
        out[0] = 0
        np.testing.assert_array_equal(untouched, self.data.residual)
        control_only = np.full(len(self.y), len(TOOLS))
        np.testing.assert_allclose(dispatch(self.model, bank.tools, TOOLS, self.data, control_only), self.raw)
        np.testing.assert_allclose(dispatch(self.model, {}, TOOLS, self.data, self.y//4), self.raw)

    def test_only_requested_tool_changes_its_coordinates(self):
        edits = spawn(self.model, self.data, self.y, TOOLS)
        self.assertEqual(len(edits), 4)
        for i, edit in enumerate(edits.values()):
            change = edit(self.data.z) @ self.model.basis.T
            other = np.arange(20)//4 != i
            self.assertLess(np.abs(change[:, other]).max(), 1e-4)
            self.assertGreater(np.abs(change[:, ~other]).max(), 1.0)
        self.assertEqual(spawn(self.model, self.data, np.zeros_like(self.y), TOOLS), {})
        self.assertEqual(spawn(self.model, self.data.select(slice(7)), np.arange(7)%4, TOOLS), {})

    def test_zero_update(self):
        edit = Delta(np.ones((32, 4)), np.zeros((4, 56)))
        np.testing.assert_array_equal(call({"a":edit}, "a", self.data), self.data.residual)

    def test_truncation_is_the_dense_svd_solution(self):
        full = self.model.write(self.data, self.y, 0, ACTIVE)
        small = full.truncate(4)
        values = np.linalg.svd(full.left @ full.right, compute_uv=False)
        error = np.linalg.norm(full.left @ full.right - small.left @ small.right)
        self.assertAlmostEqual(error, np.linalg.norm(values[4:]), places=5)
        with self.assertRaises(ValueError):
            full.truncate(0)

    def test_bad_fit_rejected(self):
        for y in (self.y.astype(float), self.y[:-1], self.y+1, self.y-1):
            with self.assertRaises(ValueError):
                self.model.write(self.data, y, 0, ACTIVE)
        with self.assertRaises(ValueError):
            self.model.write(self.data, self.y, 0, ACTIVE, penalty=0)
        zero = Features(self.data.z * 0, self.data.residual)
        with self.assertRaises(ValueError):
            self.model.write(zero, self.y, 0, ACTIVE)

    def test_vote_unrotates_and_handles_large_logits(self):
        scores = np.eye(20)*1000
        views = []
        for offset in ROTATIONS:
            choices = menu(offset)
            views.append(scores[:, choices][:, np.argsort(choices)])
        np.testing.assert_array_equal(vote(np.stack(views)), np.arange(20))

    def test_self_arm_cannot_be_given_answers(self):
        with self.assertRaises(ValueError):
            choose_labels(self.replay, "self", self.y)
        with self.assertRaises(ValueError):
            choose_labels(self.replay, "confirmed")
        data, labels, ids = choose_labels(self.replay, "self")
        self.assertEqual(len(data.texts), len(ids))
        np.testing.assert_array_equal(labels, self.raw.argmax(1)[ids])

    def test_negative_bit_cannot_supply_a_correction(self):
        y = vote(self.replay.views)
        first = (y + 1) % 20
        second = (y + 2) % 20
        first[1::2] = second[1::2] = y[1::2]
        _, one, ids = choose_labels(self.replay, "confirmed", first)
        _, two, ids2 = choose_labels(self.replay, "confirmed", second)
        np.testing.assert_array_equal(ids, ids2)
        np.testing.assert_array_equal(one, two)
        self.assertTrue(np.all(ids%2 == 1))

    def test_model_decides_route_without_answers(self):
        bank = fit(self.model, self.data, self.y)
        out = predict(self.model, bank, self.replay)
        self.assertNotIn("oracle", out)
        self.assertTrue(np.all(out["base"] == self.raw.argmax(1)))
        mask = out["base"]>=ACTIVE
        self.assertTrue(mask.any())
        np.testing.assert_array_equal(out["base"][mask], out["hive"][mask])

    def test_prefix_and_text_rules(self):
        self.assertEqual(normalized("Play this! "), normalized(" PLAY this."))
        a = support_indices(11, 1600, 96)
        b = support_indices(11, 1600, 384)
        np.testing.assert_array_equal(b[:96], a)
        self.assertEqual(len(set(b)), len(b))
        self.assertEqual(word_nearest(["today", "visit London", "visit Paris"],
                                     ["london", "unseen"], np.array([0,1,1])).tolist(), [1,1])

    def test_diagnostics_are_excluded_from_win_rule(self):
        truth = np.repeat(np.arange(20), 3)
        scores = {k:np.zeros((5, len(truth)), dtype=bool) for k in METHODS}
        scores["hive"][:, :30] = True
        scores["oracle"][:] = True
        scores["centroid"][:, :29] = True
        summary = paired_summary(scores, truth)
        self.assertEqual(summary["best"], "centroid")
        self.assertTrue(summary["win"])
        scores["base"][:, -1] = True
        self.assertFalse(paired_summary(scores, truth)["win"])
        scores["base"][:, -1] = False
        scores["hive"][3:, 29] = False
        self.assertFalse(paired_summary(scores, truth)["win"])


if __name__ == "__main__":
    unittest.main()
