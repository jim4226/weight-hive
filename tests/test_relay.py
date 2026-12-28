"""No model checkpoint required. Check calls, causal feedback, and the copying boundary."""

import unittest

import numpy as np

from handoff.policy import Guard, softmax
from relay.controller import Relay


class RelayTest(unittest.TestCase):
    def test_constant_bias_is_recovered_from_one_prediction(self):
        rng = np.random.default_rng(487)
        shifts = rng.normal(size=(4, 7))
        live = Guard(4, 7, rate=0.5)
        copy = Relay(4, 7)
        requests = []
        for _ in range(32):
            z = rng.normal(size=shifts.shape)

            def fetch(rows):
                requests.append(rows.tolist())
                return np.log(softmax(z[rows] + shifts[rows]))  # row shifts must cancel

            got = copy.predict(z, fetch)
            expected = live.predict(z, lambda j: z[j] + shifts[j])
            np.testing.assert_allclose(got, expected, atol=1e-12)
            y = rng.integers(-1, 7, size=4)
            copy.observe(y)
            live.observe(y)
        self.assertEqual(requests, [[0, 1, 2, 3]])
        np.testing.assert_array_equal(copy.calls, 1)

    def test_correction_is_different_from_a_saved_answer(self):
        z = np.log([[0.9, 0.1]])
        a, b = Relay(1, 2), Relay(1, 2, mode="repeat")
        for controller in [a, b]:
            controller.predict(z, lambda _: z)
            controller.observe([-1])
        np.testing.assert_allclose(a.predict(z[:, ::-1], self.fail), [[0.1, 0.9]])
        np.testing.assert_allclose(b.predict(z[:, ::-1], self.fail), [[0.5, 0.5]])

    def test_misleading_first_example_can_hurt(self):
        # Here the specialist's correction reverses halfway through the session.
        copy, live = Relay(1, 2), Relay(1, 2, cap=None)
        z = np.zeros((1, 2))
        for c in (copy, live):
            c.predict(z, lambda _: np.array([[2, -2]]))
            c.observe([-1])

        def flipped(_):
            return np.array([[-2, 2]])

        self.assertLess(copy.predict(z, self.fail)[0, 1], live.predict(z, flipped)[0, 1])

    def test_second_call_when_reusing_would_change_the_answer(self):
        c = Relay(2, 2, mode="disagree", cap=2)
        z = np.array([[0, 1], [0, 1]])
        first = z + np.array([[4, -4], [0, 0]])
        c.predict(z, lambda r: first[r])
        c.observe([-1, -1])
        got = []

        def fetch(r):
            got.append(r.tolist())
            return first[r]

        c.predict(z, fetch)
        self.assertEqual(got, [[0]])
        c.observe([-1, -1])
        c.predict(z, self.fail)
        self.assertEqual(c.calls.tolist(), [2, 1])

    def test_unlimited_calls_follow_the_previous_guard(self):
        z = np.log([[0.2, 0.8], [0.7, 0.3]])
        expert = np.log([[0.9, 0.1], [0.84, 0.16]])
        old, new = Guard(2, 2, rate=0.5), Relay(2, 2, cap=None)
        batches = []
        for answer in ([1, 0], [1, 0], [1, 1], [-1, -1]):

            def specialist(rows):
                batches.append(rows.tolist())
                return expert[rows]

            decision = new.predict(z, specialist)
            ref = old.predict(z, lambda rows: expert[rows])
            np.testing.assert_allclose(decision, ref, atol=1e-13)
            old.observe(answer)
            new.observe(answer)
        self.assertEqual(batches, [[0, 1], [0, 1], [1], [1]])

    def test_end_padding_and_no_feedback(self):
        c = Relay(2, 3, cap=4)
        z = np.zeros((2, 3))
        c.predict(z, lambda r: np.ones((len(r), 3)), active=[True, False])
        np.testing.assert_array_equal(c.called, [True, False])
        with self.assertRaises(ValueError):
            c.observe([1, 2])
        c.observe([-1, -1])
        np.testing.assert_array_equal(c.bias, 0)
        with self.assertRaises(ValueError):
            c.predict(z, self.fail, active=[True, True])
        c.predict(z, self.fail, active=[False, False])
        self.assertEqual(c.calls.tolist(), [1, 0])

    def test_explicit_call_failure_does_not_spend_budget(self):
        c = Relay(1, 3)
        z = np.zeros((1, 3))
        with self.assertRaises(ValueError):
            c.predict(z, lambda r: [[0, np.nan, 0]])
        self.assertEqual(c.calls[0], 0)
        c.predict(z, lambda r: z[r])
        with self.assertRaises(RuntimeError):
            c.predict(z, self.fail)
        c.observe([0])
        with self.assertRaises(RuntimeError):
            c.observe([0])
        self.assertEqual(c.calls[0], 1)

    def test_mean_centered_correction_after_two_calls(self):
        c = Relay(1, 3, cap=2, threshold=0)
        for scores in ([[5, 1, 3]], [[1, 2, 3]]):
            c.predict(np.zeros((1, 3)), lambda r: scores)
            c.observe([-1])
        z = np.array([[3, 5, 0]])
        expected = 0.5 * softmax(z) + 0.5 * softmax(z + np.array([[0.5, -1, 0.5]]))
        np.testing.assert_allclose(c.predict(z, self.fail), expected)

    def test_learner_alone_and_dropping_the_profile(self):
        z = np.zeros((1, 2))
        c = Relay(1, 2, cap=0, mode="drop")
        c.predict(z, self.fail)
        c.observe([1])
        self.assertGreater(c.predict(z, self.fail)[0, 1], 0.5)
        self.assertEqual(c.calls[0], 0)

    def test_session_state_checks(self):
        for args in ({"cap": 0}, {"cap": True}, {"mode": "future"}, {"rule": np.ones((2, 3))}):
            with self.assertRaises(ValueError):
                Relay(1, 2, **args)


class PathTests(unittest.TestCase):
    def setUp(self):
        from handoff.examples import Examples

        gen = np.random.default_rng(450)
        self.table = Examples(
            gen.normal(size=(6, 5)),
            np.array([0, 0, 0, 0, 1, 1]),
            np.arange(6) % 5,
            gen.normal(size=(3, 5)),
            gen.normal(size=(3, 5, 5)),
        )
        self.order = np.array([[0, 1, 2, 3], [4, 5, -1, -1]])
        self.rule = gen.normal(size=(5, 5))

    def test_sparse_paths_match_exhaustive_reference(self):
        from metastep import online
        from relay.study import score_group

        for period in (1, 4, 0):
            a = score_group(self.order, self.table, self.rule, period)
            b = online.measure(
                self.order, self.table, {k: self.rule for k in online.TYPES}, period or 100
            )
            for k, w in (("live", "guard_dense"), ("local", "fresh_dense")):
                np.testing.assert_allclose(a[k], b[w], atol=1e-10)
            for key in ("once", "simple", "drop", "repeat"):
                self.assertEqual([r[2] for r in a[key]], [2, 4])
            if period == 0:
                self.assertEqual([r[2] for r in a["live"]], [6, 12])
                unassisted = (self.table.common.argmax(1) == self.table.labels).sum()
                self.assertEqual(a["local"][0][1], unassisted)

    def test_first_request_forecasts_are_identical(self):
        from relay.study import score_group

        q = score_group(self.order[:, :1], self.table, self.rule, 1)
        for k in ("drop", "repeat", "simple", "once", "four", "disagree"):
            np.testing.assert_allclose(q[k], q["live"], atol=1e-12)
