"""Full fake-stream rehearsal, including a numerical derivative check for the policy."""

from types import SimpleNamespace
import unittest

import numpy as np

from prospect import decide, edit, plan, predict, seal, teacher


class ToyVoter(decide.Voter):
    def __init__(self):
        rng = np.random.default_rng(133)
        self.machine = SimpleNamespace(d=rng.normal(size=12), weight=np.zeros((12, 14)), eps=1e-6)
        self.axis = edit.axis(self.machine.d)
        self.readout = rng.normal(size=(3, 12))
        self.features = self.samples

    def samples(self, counts):
        rng = np.random.default_rng(list(map(int, counts)))
        return rng.normal(size=(6, 14)), rng.normal(size=(6, 12))


class TestStudy(unittest.TestCase):
    def test_vote_derivative_and_null_space(self):
        voter = ToyVoter()
        s = teacher.Student(voter, 0.1)
        rng = np.random.default_rng(32)
        u = rng.normal(size=14)
        s.state = rng.normal(size=(3, 14))
        start = s.state.copy()
        counts = (18, 21, 17)
        s.choose(u, counts)
        slope = s.slope.copy()
        delta = rng.normal(size=s.state.shape)
        e = 1e-5
        s.state = start + e * delta
        s.choose(u, counts)
        high = s.current.copy()
        s.state = start - e * delta
        s.choose(u, counts)
        np.testing.assert_allclose((high - s.current) / (2 * e), slope @ delta.ravel(), atol=1e-8)
        s.learn([4, 2, 3])
        patch = s.bank @ s.state
        np.testing.assert_allclose(voter.machine.d @ patch, np.zeros(14), atol=1e-10)
        self.assertLessEqual(float(np.linalg.norm(patch)), 0.1 + 1e-10)

    def test_no_final_input_or_held_out_practice_can_change_trajectory(self):
        rng = np.random.default_rng(4)
        x = {
            i: edit.Views(rng.normal(size=(2, 48, 14)), rng.normal(size=(2, 48)))
            for i in plan.STUDY
        }
        q = {
            i: edit.Views(rng.normal(size=(2, 48, 14)), rng.normal(size=(2, 48)))
            for i in plan.STUDY
        }
        y = {i: rng.integers(2, size=48) for i in plan.STUDY}
        panel, seq = plan.schedule(0, 0)
        voter = ToyVoter()

        def run():
            return predict.episode(0, 0, 0, panel, seq, x, y, q, 2.0, 0.1, voter, True)

        a = run()
        controls = predict.static(x, y, q, np.zeros((55, 2, 48), dtype="uint8"), 2.0)
        seal.verify(a, controls[0, 0], panel, seq)
        for h in panel:
            y[h][:] = 1 - y[h]
            x[h].score[:] += 1000
        for view in q.values():
            view.score[:] -= 1000
        b = run()
        self.assertFalse(np.array_equal(a["panel"], b["panel"]))
        for k in (
            "decisions",
            "limits",
            "shadow",
            "checked_weights",
            "student_weights",
            "policy_weights",
        ):
            np.testing.assert_array_equal(a[k], b[k])
        b["decisions"][0, 2, 1] = 3
        with self.assertRaises(ValueError):
            seal.verify_moves(b)

    def test_unchanged_on_all_equal_offers(self):
        voter = ToyVoter()
        s = teacher.Student(voter, 0.1)
        self.assertEqual(s.choose(np.ones(14), (9, 9, 9)), 0)
        s.learn([1, 8, 4])
        self.assertEqual(float(np.linalg.norm(s.state)), 0.0)
