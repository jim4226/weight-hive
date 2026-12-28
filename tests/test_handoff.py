"""Standalone tests with invented scores. No archived judgments are needed."""

import unittest
from unittest.mock import patch
from types import SimpleNamespace

import numpy as np

from handoff import engine, outcome
from handoff.policy import Guard, softmax


class GateTests(unittest.TestCase):
    def setUp(self):
        self.base = np.log([[0.2, 0.8], [0.7, 0.3]])
        self.called = np.log([[0.9, 0.1], [0.01, 0.99]])

    def test_first_prediction_and_temporary_head(self):
        g = Guard(2, 2, rate=0.5)
        start = g.predict(self.base, lambda ids: self.called[ids])
        np.testing.assert_allclose(start, [[0.55, 0.45], [0.355, 0.645]])
        g.observe([1, -1])
        np.testing.assert_allclose(g.bias, [[-0.1, 0.1], [0.0, 0.0]])
        next_p = g.predict(self.base, lambda ids: self.called[ids])
        np.testing.assert_allclose(next_p[1], start[1])
        self.assertLess(next_p[0, 0], start[0, 0])

    def test_disabled_callback_never_sees_a_rejected_row_again(self):
        g = Guard(2, 2, rate=0.0)
        calls = []

        def serve(ix):
            calls.append(ix.tolist())
            return self.called[ix]

        for _ in range(3):
            g.predict(self.base, serve)
            g.observe([1, 1])
        self.assertEqual(calls, [[0, 1], [0, 1], [1]])
        for _ in range(200):
            p = g.predict(self.base, serve)
            np.testing.assert_allclose(p[0], [0.2, 0.8])
            g.observe([0, 1])
            self.assertEqual(calls[-1], [1])

    def test_all_stopped_and_no_labels(self):
        g = Guard(2, 2, rate=0.25)
        for _ in range(4):
            g.predict(self.base, lambda ix: self.called[ix])
            g.observe([1, 0])
        before = g.bias.copy()
        p = g.predict(self.base, lambda _: self.fail("Called after cutoff"))
        g.observe([-1, -1])
        np.testing.assert_array_equal(g.bias, before)
        np.testing.assert_allclose(p.sum(-1), 1.0)

    def test_evidence_only_influences_future_trials(self):
        a, b = Guard(2, 2, rate=0.5), Guard(2, 2, rate=0.5)
        p = a.predict(self.base, lambda i: self.called[i])
        q = b.predict(self.base, lambda i: self.called[i])
        a.observe([0, 0])
        b.observe([1, 1])
        np.testing.assert_array_equal(p, q)
        self.assertFalse(
            np.allclose(
                a.predict(self.base, lambda i: self.called[i]),
                b.predict(self.base, lambda i: self.called[i]),
            )
        )

    def test_checked_protocol_boundaries(self):
        g = Guard(2, 2, rate=0.2)
        with self.assertRaises(RuntimeError):
            g.observe([1, 0])
        with self.assertRaises(ValueError):
            g.predict(self.base, lambda _: self.called[:1])
        g.predict(self.base, lambda z: self.called[z])
        with self.assertRaises(RuntimeError):
            g.predict(self.base, lambda z: self.called[z])
        for y in ([True, False], [1, 3], [-2, 0], [0], [0.2, 0.3]):
            with self.assertRaises(ValueError):
                g.observe(y)
        g.observe([0, 0])

    def test_joint_trajectory_probability(self):
        g = Guard(2, 2, rate=0.5, threshold=0.0)
        product = np.ones(2)
        for i in range(15):
            p = g.predict(self.base, lambda z: self.called[z])
            y = np.array([i % 2, (i + 1) % 2])
            product *= p[np.arange(2), y]
            g.observe(y)
        np.testing.assert_allclose(product, np.exp(g.logmass).sum(1) / 4, atol=1e-14)


class ReplayTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(5)
        readers = np.repeat(np.arange(67), np.arange(67) % 5 + 34)
        self.e = SimpleNamespace(
            readers=readers,
            labels=rng.integers(3, size=len(readers)),
            common=rng.normal(size=(len(readers), 3)),
            offsets=rng.normal(size=(67, 3)),
            tools=rng.normal(size=(67, 3, 3)),
        )
        self.orders = list(engine.orders(readers, 102))

    def test_session_partition_and_correct_key(self):
        seen = []
        for x in self.orders:
            for row in x:
                ids = row[row >= 0]
                seen.extend(ids)
                self.assertEqual(len(np.unique(self.e.readers[ids])), 1)
        self.assertListEqual(sorted(seen), list(range(len(self.e.readers))))
        self.assertEqual(len(self.orders), 22)

    def test_stored_logits_and_wrong_read_denominator(self):
        z = self.e.common[:5]
        supply = engine.offers(z, self.e).reshape(5, 67, 3)
        for owner in (0, 5, 44, 66):
            expected = z + self.e.offsets[owner]
            expected = expected + softmax(expected) @ self.e.tools[owner]
            np.testing.assert_allclose(expected, supply[:, owner])
        for _, _, _, mask, _ in engine.feed(self.e, self.orders[0]):
            self.assertEqual(mask[0].sum() * 66, mask[1].sum())
            self.assertFalse((mask[0] & mask[1]).any())

    def test_dense_and_sparse(self):
        sample = self.orders[0]
        scores = {}
        for arm, period in engine.FEEDBACK.items():
            g = engine.score_one(sample, self.e, {"rate": 0.5, "fraction": 0.4}, period)
            scores[arm] = [g]
            self.assertEqual(g["judgments"], int((sample >= 0).sum()))
            for key in ("right", "wrong"):
                stage = g["stages"]["first4"][key]
                if arm == "quarter":
                    np.testing.assert_allclose(stage["uniform"], stage["guard"])
        with patch.object(outcome, "DRAWS", 100):
            report = outcome.report(scores)
        for m in ("shared", "call", "static"):
            a, b = (report[k]["all"]["half"][m] for k in engine.FEEDBACK)
            self.assertEqual(a, b)
        for ratio in (-0.1, 1.1):
            with self.assertRaises(ValueError):
                outcome.combine((1, 0), (66, 0), ratio)
        with self.assertRaises(ValueError):
            outcome.combine((1, 0), (1, 0))

    def test_validation_weight_and_gradient(self):
        with patch.object(engine, "orders", return_value=self.orders[:1]):
            small = self.e
            small.labels = small.labels.copy()
            with self.assertRaisesRegex(RuntimeError, "Validation count"):
                engine.tune(small)
        # Every temporary head starts as the exact shared classifier.
        stock = engine.policies(2, 3, 0.25)
        x = self.e.common[:2]
        profile = self.e.common[2:4]
        y = engine.forecast(stock, x, profile, 0.3)
        np.testing.assert_array_equal(y["fresh"][0], y["shared"][0])
