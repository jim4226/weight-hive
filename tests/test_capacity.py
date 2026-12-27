"""No external data or models needed."""

import unittest

import numpy as np

from capacity.study import Ring, evaluate, score
from hive.compare import unit


class FixedState(unittest.TestCase):
    def setUp(self):
        self.p = np.eye(20, dtype=np.float32)
        self.q = Ring(self.p, 4, pack=True)
        self.r = Ring(self.p, 4, pack=False)

    def test_exact_budget(self):
        for r in (Ring(self.p, 1, pack=False), self.q):
            self.assertEqual(r.nbytes, 16 * (20 * 4 + 4))
        larger = np.zeros((20, 896), dtype=np.float32)
        self.assertEqual(Ring(larger, 4, pack=True).nbytes, 57408)
        self.assertEqual(Ring(larger, 4, pack=False).nbytes, 229440)

    def test_arbitrary_norm_becomes_direction(self):
        x = self.p[:1] * 3 - self.p[8:9] * 4
        self.q.learn(x, np.array([12]))
        v = self.q.slots[12, 0].astype(np.float32)
        self.assertEqual(self.q.slots.dtype, np.int8)
        self.assertTrue(np.allclose(unit(x), unit(v[None, :]), atol=0.003))
        self.assertEqual(int(self.q.predict(unit(x))[0]), 12)

    def test_wrap(self):
        for r in (self.q, self.r):
            r.learn(self.p[:7], np.ones(7, dtype=int))
            self.assertEqual(int(r.count[1]), 7)
            self.assertEqual(list(r.slots[1].argmax(1)), [4, 5, 6, 3])
            self.assertEqual(int(r.count[0]), 0)

    def test_guard_keeps_initial_mistake(self):
        v = unit(3 * self.p[16:17] + 2 * self.p[:1])
        self.q.learn(v, np.array([2]))
        self.assertEqual(int(self.q.predict(v)[0]), 16)

    def test_unchanged_after_invalid_block(self):
        for x, labels in (
            (self.p[:2], np.array([0, 16])),
            (self.p[:2], np.array([0, -1])),
            (self.p[:2], np.array([0])),
            (self.p[:2] * np.array([[1], [0]], dtype=np.float32), np.array([1, 2])),
        ):
            with self.assertRaises(ValueError):
                self.q.learn(x, labels)
            self.assertEqual(int(self.q.count.sum()), 0)
        self.q.count[4] = np.iinfo(np.uint32).max
        with self.assertRaises(OverflowError):
            self.q.learn(self.p[:2], np.array([1, 4]))
        self.assertEqual(int(self.q.count[1]), 0)

    def test_empty_shared_history(self):
        choices, mem = evaluate(
            tuple(map(str, range(20))),
            self.p,
            np.repeat(self.p[:1], 384, 0),
            np.ones(384, dtype=int),
            self.p,
        )
        for pred in choices.values():
            np.testing.assert_array_equal(pred, np.arange(20))
        self.assertEqual(mem["all"], 0)

    def test_active_labels_and_requests_have_distinct_denominators(self):
        def row(k, g):
            return dict(menu=1, target=k, head=k, packed=g, exact=k, frozen=g, latest=g, all=g)

        result = score([row(1, 1), row(1, 1), row(2, 3), row(17, 17)])
        self.assertEqual(result["scores"]["packed"]["macro"], 0.5)
        self.assertAlmostEqual(result["scores"]["packed"]["micro"], 2 / 3)
        self.assertEqual(result["scores"]["packed"]["lost"], 1)
        self.assertEqual(result["changed"], 1)
