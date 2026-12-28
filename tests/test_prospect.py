"""No pretrained model, downloads or real answer keys needed."""

import unittest

import numpy as np

from prospect import decide, edit, plan, stream, tasks


class EditTests(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(8989)
        self.z = self.rng.normal(size=(2, 48, 7))
        self.r = self.rng.normal(size=(2, 48, 6))
        self.d = self.rng.normal(size=6)
        self.v = edit.convert(dict(z=self.z, r=self.r, d=self.d, eps=1e-6))

    def test_linear_replay_and_voting_scale(self):
        a = edit.axis(self.d)
        w = self.rng.normal(size=(6, 7))
        u = self.rng.normal(size=7)
        r0 = self.r - self.z @ w.T
        h = r0 + self.z @ (w + np.outer(a, u)).T
        norm = h / np.sqrt(np.mean(h * h, -1, keepdims=True) + 1e-6)
        for j in (0, 1):
            np.testing.assert_array_equal(
                self.v.response(u, j), ((norm[j] @ self.d > 0).astype(int) ^ j)
            )
        readout = self.rng.normal(size=(3, 6))
        actual = edit.digit_logits(self.z, self.r, a, u, readout, 1e-6)
        np.testing.assert_allclose(actual, norm @ readout.T, atol=1e-12)

    def test_bounded_update_relative_to_parent(self):
        u = np.full(7, 0.01)
        y = np.arange(48) % 2
        v = edit.propose(self.v, y, u, 1, 0.04)
        self.assertAlmostEqual(np.linalg.norm(v), 0.04)
        np.testing.assert_array_equal(u, np.full(7, 0.01))
        np.testing.assert_allclose(
            edit.propose(self.v, y, u, 1, 100),
            np.linalg.solve(
                self.v.x[1].T @ self.v.x[1] + np.eye(7) * np.sum(self.v.x[1] ** 2) / 4800,
                self.v.x[1].T @ (4.0 * (1 - y) - 2 - self.v.score[1])
                + u * np.sum(self.v.x[1] ** 2) / 4800,
            ),
        )
        with self.assertRaises(ValueError):
            edit.propose(self.v, y[:16], u, 1, 0.04)

    def test_fork_stays_frozen_and_first_action_is_shared_when_replaying(self):
        class Votes:
            def __init__(s):
                s.decisions = iter([1, 2, 1])
                s.seen = []

            def choose(s, u, counts):
                s.seen.append(u.copy())
                return next(s.decisions)

        voter = Votes()
        seq = (3, 7, 8)
        y = {i: self.rng.integers(2, size=48) for i in seq}
        x = {i: self.v for i in seq}
        moves = [plan.replay(0, 1, seq, t) for t in range(3)]
        h = stream.play("model", x, y, seq, moves, 0, 1, voter, 0, 1)
        self.assertIs(h.clones[7], h.records[1].candidate)
        self.assertIs(h.final, h.records[2].candidate)
        self.assertIs(h.after(2), h.after(1))
        self.assertFalse(np.allclose(h.final, h.clones[7]))
        np.testing.assert_allclose(voter.seen[2], h.records[0].candidate)
        # Replaying only a frozen clone gives equal past scores under either parent.
        checks = stream.check(
            3, 16, x, y, h.after(0), h.final, h.clones, [(7, j) for j in range(16)], 0
        )
        self.assertEqual(checks.past_parent, checks.past_edit)

    def test_self_grade_has_no_key(self):
        class Votes:
            def choose(self, u, p):
                return 2

        args = ((5,), [()], 0, 0.1, Votes(), 0, 0)
        stream.play("blind", {5: self.v}, None, *args)
        with self.assertRaises(ValueError):
            stream.play("blind", {5: self.v}, {5: np.ones(48)}, *args)
        # Changing probe and audit labels cannot affect the consistency grader.
        x = {5: self.v}

        def play(y):
            return stream.play("agreement", x, {5: y}, *args).records[0].row()

        y = np.arange(48) % 2
        self.assertEqual(play(y), play(np.r_[y[:16], 1 - y[16:]]))
        with self.assertRaises(ValueError):
            stream.play("model", x, {5: np.ones(96)}, *args)


class Checks(unittest.TestCase):
    def test_counterbalancing_and_veto(self):
        control = np.arange(18).reshape(6, 3)
        values = np.array([1, -1, 4])[np.array(decide.ORDERS)]
        self.assertEqual(decide.vote(values + control, control), 2)
        self.assertEqual(decide.vote(control, control), 0)
        result = stream.Report(9, 12, 11, 10)
        self.assertEqual(result.scores(), (20, 22, 23))
        self.assertEqual([result.accept(i) for i in range(3)], [0, 0, 2])
        self.assertEqual(stream.Report(3, 3, 1, 4).accept(1), 0)
        self.assertEqual(stream.Report(3, 4, 3, 3).accept(1), 1)
        with self.assertRaises(ValueError):
            tasks.load("exam")

    def test_isolated_panels(self):
        panels = []
        for f, s, j, panel, seq in plan.runs():
            if s == j == 0:
                panels.extend(panel)
            self.assertEqual(len(panel), 11)
            self.assertEqual(len(seq), 44)
            self.assertEqual(set(seq) | set(panel), set(plan.STUDY))
            if s == j == 0:
                for t in range(44):
                    picks = plan.replay(f, s, seq, t)
                    self.assertEqual(len(set(picks)), 16 if t else 0)
                    self.assertTrue(all(i in seq[:t] and 0 <= k < 16 for i, k in picks))
        self.assertEqual(sorted(panels), list(plan.STUDY))
