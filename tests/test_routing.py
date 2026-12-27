"""CPU-only tests of the paired call experiment. No downloaded assets required."""

import unittest
import numpy as np

from routing.collect import neutral
from routing.policy import Centered, Router, Support, normalize
from routing.score import METHODS, summarize
from routing.split import manifest
from direct.core import JOBS, DRAWS
from direct.diagnose import inspect_margins


class Table:
    def __init__(self, x):
        self.x = np.asarray(x)

    def __getitem__(self, i):
        return Table(self.x[i])

    def margin(self, c):
        return np.sqrt(1 + np.sum(np.asarray(c) ** 2, axis=-1, keepdims=True)) * self.x


class Fake:
    def __init__(self):
        self.margins = []
        self.resets = 0

    def proposals(self, basis, c, keys, gold, generator):
        self.margins.append(keys.margin(c))
        return generator.integers(-1, 2, size=(8, 8))

    def restored(self):
        self.resets += 1


class Routing(unittest.TestCase):
    def test_anchor_independent(self):
        y = np.arange(76).repeat(16)
        v = np.eye(76)[y]
        r = Router.fit(v, y)
        np.testing.assert_equal(r.predict(v), y)
        np.testing.assert_equal(r.nearest(v), y)
        np.testing.assert_equal(r.predict(v[:1]), r.predict(v)[:1])
        with self.assertRaises(ValueError):
            Router.fit(v[:-1], y[:-1])
        self.assertEqual(neutral("hello").count("hello"), 1)
        self.assertEqual(normalize(v[:1], np.ones(76), 1e-6).shape, (1, 76))

    def test_after_norm(self):
        t = Centered(Table([-2.0, 3.0, 2.0]), -1.7)
        c = np.ones(8)
        np.testing.assert_allclose(t[:2].margin(c), [-4.3, 10.7])
        self.assertEqual(t.hits(c, [0, 1, 0]), 2)

    def test_paired_prompt(self):
        gen = np.random.default_rng(2331)
        f = dict(
            z=gen.normal(size=(32, 11)),
            residual=gen.normal(size=(32, 14)),
            accepted=np.zeros(8, dtype=int),
            d=gen.normal(size=14),
            eps=1e-5,
        )
        refs = [(i, "synthetic", i % 2) for i in range(32)]
        s = Support.make(f, refs)
        a, b = Fake(), Fake()
        steps, cs = s.write(a, 2, False)
        blind, bs = s.write(b, 2, True)
        self.assertEqual(a.resets, 2)
        self.assertEqual(b.resets, 2)
        self.assertAlmostEqual(a.margins[0].mean(), 0.0)
        self.assertAlmostEqual(b.margins[0].mean(), s.adjusted.mu)
        np.testing.assert_equal(cs, bs)
        np.testing.assert_equal(s.replay(steps)[0], cs)
        self.assertTrue(np.all(np.diff(s.replay(blind)[1]) >= 0))
        with self.assertRaises(ValueError):
            s.replay(steps[:1])

    def test_score_all_calls_including_misroutes(self):
        rows = []
        for k in range(JOBS * 2):
            for i in range(16):
                wrong = i < 4
                assigned = (k + (2 if wrong else 0)) % (2 * JOBS)
                r = {"target": k, "caller": assigned, "memory": k}
                for p in METHODS:
                    for mode, y in [("given", k), ("routed", assigned)]:
                        r[mode + "_" + p] = y if p != "random" else DRAWS * (y % 2)
                rows.append(r)
        gates = [dict(live_error=0.0, accepted=0, blind_accepted=0, extra=8)] * JOBS
        d = summarize(rows, gates)
        self.assertEqual(d["accuracy"]["given_writer"], 1.0)
        self.assertEqual(d["accuracy"]["routed_writer"], 0.75)
        self.assertEqual(d["within_route"]["writer"], 1.0)
        self.assertFalse(d["deployment"])
        rows[0]["routed_writer"] = 0
        with self.assertRaises(ValueError):
            summarize(rows, gates)

    def test_diagnosis(self):
        d = inspect_margins(np.array([-3.0, -2.0, -1.0, -1.0]), np.array([0, 0, 1, 1]))
        self.assertEqual((d["positive"], d["auc"]), (0, 1))
        with self.assertRaises(ValueError):
            manifest([(0, "q", 0)] * (2 * JOBS * 16))
