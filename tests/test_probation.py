"""CPU-only mechanism tests. No task contents, answer keys or model downloads."""

from functools import lru_cache
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from probation import grade, learn, predict, stats
from prospect import plan, stream
from prospect.decide import Voter
from prospect.edit import Views, axis
from prospect.stream import FORK, KEEP, SHARE, Report


class Always:
    def choose(self, u, counts):
        return SHARE


class Toy(Voter):
    def __init__(self):
        r = np.random.default_rng(99)
        d = r.normal(size=12)
        self.machine = SimpleNamespace(d=d, weight=np.zeros((12, 12)), eps=1e-6)
        self.axis = axis(d)
        self.readout = r.normal(size=(3, 12))

    @lru_cache(maxsize=320)
    def features(self, counts):
        g = np.random.default_rng([9127, *counts])
        return g.normal(size=(6, 12)), g.normal(size=(6, 12))


def fixed(signs, mode):
    order = tuple(range(len(signs)))
    a = np.array([1, -1] * 24)
    x = {
        k: Views(np.tile(a[None, :, None], (2, 1, 1)), np.zeros((2, 48))) for k in order
    }
    y = {k: (a * s > 0).astype("uint8") for k, s in enumerate(signs)}
    return learn.learn(mode, x, y, order, [()] * len(order), 0, 20.0, 10.0, Always())


class Admission(unittest.TestCase):
    def test_late_timing(self):
        yes = fixed([1, 1], "probation")
        no = fixed([1, -1], "probation")
        self.assertEqual(yes.paths[0, 10], SHARE)
        self.assertEqual(no.paths[0, 10], FORK)
        self.assertNotIn(0, yes.clones)
        self.assertIn(0, no.clones)
        self.assertEqual(no.paths[1, 10], FORK)
        self.assertTrue((yes.parents[1] == no.parents[1]).all())
        self.assertEqual(float(yes.parents[1][0]), 0)
        self.assertGreater(float(yes.parents[2][0]), 1)
        self.assertEqual(float(no.parents[2][0]), 0)
        wait = fixed([1, -1], "wait")
        self.assertGreater(float(wait.parents[2][0]), 1)
        self.assertEqual(wait.paths[0, 10], SHARE)

    def test_fallback_and_future_reward(self):
        a = Report(5, 8, 10, 9)
        self.assertEqual(learn.audit_action("rescue", SHARE, a), FORK)
        self.assertEqual(learn.audit_action("checked", SHARE, a), KEEP)
        self.assertEqual(learn.audit_action("private", KEEP, a), KEEP)
        self.assertEqual(
            learn.audit_action("probation", SHARE, Report(3, 3, 7, 9)), KEEP
        )
        self.assertFalse(learn.promote("probation", 9, 9))
        self.assertTrue(learn.promote("wait", 10, 0))
        self.assertEqual(learn.lesson("student", a, 6, 8), (15, 17, 18))
        self.assertEqual(learn.lesson("future", a, 6, 8), (21, 25, 24))
        self.assertEqual(
            learn.serving_set({1: (6, 2), 9: (6, 1), 2: (7, 3)}, 2), {2, 9}
        )

    def test_reject_extra_rows_and_forward_replay(self):
        v = Views(np.ones((2, 48, 2)), np.zeros((2, 48)))
        d = {5: v, 6: v}
        y = {5: np.zeros(48), 6: np.zeros(48)}
        with self.assertRaises(ValueError):
            learn.learn("wait", d, y, (5, 6), [[(6, 0)], []], 0, 1.0, 2.0, Always())
        with self.assertRaises(ValueError):
            learn.learn(
                "wait",
                d,
                {**y, 7: np.ones(48)},
                (5, 6),
                [[], []],
                0,
                1.0,
                2.0,
                Always(),
            )
        with self.assertRaises(ValueError):
            learn.learn(
                "wait",
                d,
                {**y, 6: np.ones(64)},
                (5, 6),
                [[], []],
                0,
                1.0,
                2.0,
                Always(),
            )

    def test_reject_stale_features(self):
        a = {
            "d": np.ones(4),
            "eps": 1e-6,
            "z": np.ones((2, 18, 6)),
            "r": np.ones((2, 18, 4)),
        }
        predict.validate_features(a, 18, a["d"], a["eps"])
        with self.assertRaises(ValueError):
            predict.validate_features(a, 18, np.zeros(4), a["eps"])
        a["z"][0, 0, 4] = np.nan
        with self.assertRaises(ValueError):
            predict.validate_features(a, 18, a["d"], a["eps"])

    def test_trajectory_and_accounting(self):
        rng = np.random.default_rng(1927)
        widths = {k: 32 if k != 7 else 18 for k in plan.STUDY}
        x = {}
        y = {}
        q = {}
        truth = {}
        for k, n in widths.items():

            def example(n):
                a = rng.normal(size=(2, n, 12))
                b = (a[0, :, 0] + a[0, :, 1] > 0).astype("uint8")
                return Views(a, rng.normal(size=(2, n))), b

            x[k], y[k] = example(48)
            q[k], b = example(n)
            truth[k] = b.tolist()
        voter = Toy()
        predictions = []
        for spec in list(plan.runs())[:2]:
            fold, seed, j, panel, order = spec
            old = stream.play(
                "checked",
                {k: x[k] for k in order},
                {k: y[k] for k in order},
                order,
                predict.predict.sample(fold, seed),
                j,
                5.0,
                voter,
                fold,
                seed,
            )
            reference = np.asarray([r.row() for r in old.records])
            h = predict.episode(spec, x, y, q, 5.0, 0.5, voter, reference)
            grade.validate(h, spec, widths)
            self.assertTrue(np.array_equal(h["paths"][0, :, :10], reference))
            self.assertTrue(
                np.array_equal(
                    h["probes"][0, -1, 0], predict.display(q, panel[0], old.final, j)
                )
            )
            k = learn.NAMES.index("probation")
            self.assertGreater(np.sum(h["paths"][k, :, 1] == SHARE), 0)
            incomplete = {**h, "paths": h["paths"].copy()}
            incomplete["paths"][k, -1, 11] = 9
            with self.assertRaises(ValueError):
                grade.validate(incomplete, spec, widths)
            predictions.append(h)
        a = predictions[0]
        mutated = {**a, "end": a["end"].copy()}
        mutated["end"][0, 0, 0] = 2
        with self.assertRaises(ValueError):
            grade.validate(mutated, (fold, seed, 0, panel, order), widths)
        seq = [(fold, seed, 0, panel, order), (fold, seed, 1, panel, order)]
        source = {"hashes": [predict.seal.digest(v) for v in predictions]}
        with (
            patch.object(plan, "runs", return_value=seq),
            patch.object(predict, "unpack", side_effect=predictions),
        ):
            raw = grade.score("toy", truth, source)
        self.assertEqual(len(raw["probation_shadow"]), 2)
        self.assertEqual(raw["movements"]["fork"]["saved"], 88)
        self.assertEqual(raw["movements"]["fork"]["served"], 32)
        self.assertEqual(raw["counts"]["fork"]["panel"], raw["counts"]["base"]["panel"])
        self.assertEqual(learn.NAMES, stats.POLICIES)


if __name__ == "__main__":
    unittest.main()
