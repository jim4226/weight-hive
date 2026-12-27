"""End-to-end checks on deterministic random weights, with no corpus or GPU."""

import json
import unittest
from unittest.mock import patch

import numpy as np
import torch
from articles import features
from shelf import engine, score, study
from tools import audit_shelf_rows

if __package__:
    from .test_shelf_live import Engine, VALID
else:
    from test_shelf_live import Engine, VALID


def sample():
    return np.random.default_rng(447).choice(VALID, (6, 4, 128))


class ShelfTests(unittest.TestCase):
    def test_same_strict_prefix_and_live_routes(self):
        data = sample()
        m = Engine()
        with patch.object(audit_shelf_rows, "DELTA_BYTES", 4 * 192 * (5 + 6) * 8):
            with patch.object(score, "DRAWS", 100):
                row = engine.experiment(m, features.Vocabulary(m), data, 61, study.RULES, True)
                audit_shelf_rows.check(
                    row, study.RULES["weights"]["thresholds"]["activation"], 61, True
                )
                report = score.report([row])
        self.assertTrue(m.restored())
        self.assertEqual(report["targets"], 1152)
        self.assertEqual(report["methods"]["shared"]["all"]["calls"], 0)
        self.assertEqual(report["methods"]["identity"]["all"]["calls"], 8)
        self.assertEqual(report["methods"]["identity"]["returning"]["calls"], 8)
        self.assertEqual(report["methods"]["lexical"]["all"]["calls"], 12)
        for name, result in report["methods"].items():
            base = report["methods"]["leave"]["all"]["correct"]
            self.assertAlmostEqual(
                result["all"]["correct"] - base,
                result["all"]["repaired"] - result["all"]["spoiled"],
                msg=name,
            )
        json.dumps([report, row], allow_nan=False)
        self.assertEqual(sum(report["decisions"]["online"]["masks"].values()), 12)

    def test_suffix_cannot_change_prefix_or_static_routes(self):
        first = sample()
        other = first.copy()
        other[4:, :2] = VALID[-1]
        other[:, 2:, 32:] = VALID[1]
        seed = 441

        def run(tokens):
            m = Engine(dtype=torch.float32)
            return engine.experiment(m, features.Vocabulary(m), tokens, seed, study.RULES)

        a, b = run(first), run(other)
        self.assertNotEqual(a["weights"], b["weights"])
        for k in ("validation", "owner", "routed", "nearest", "lexical", "temporary", "preview"):
            self.assertEqual(a[k], b[k], k)
        for k in ("simple", "chosen"):
            self.assertEqual(a["decisions"][k], b["decisions"][k])
        for k in a["decisions"]:
            self.assertEqual(a["decisions"][k][0], b["decisions"][k][0])

    def test_split_has_no_view_to_the_future(self):
        data = sample()
        support, query, owner = engine.split(data, np.random.default_rng(12))
        self.assertFalse(np.shares_memory(support, data))
        self.assertFalse(np.shares_memory(query, data))
        self.assertEqual(sorted(owner.tolist()), [0] * 4 + [1, 1, 2, 2, 4, 4, 8, 8])
        with self.assertRaises(ValueError):
            engine.inspect_prefix(Engine(), query, [None] * 4)
        with self.assertRaises(ValueError):
            engine.learn(Engine(), None, data[:4])

    def test_blend_is_actual_union_and_does_not_use_the_write_twice(self):
        m = Engine()
        vocab = features.Vocabulary(m)
        support = sample()[:4, :2]
        update, _ = engine.learn(m, vocab, support)
        with torch.inference_mode():
            r, z = features.extract(m.core, torch.as_tensor(support[:, 1]))
            test = list(engine._subsets(r, z, update))
            dense = update.dense(engine.STEP)
            for mask, out in enumerate(test):
                ref = r.clone()
                for i in range(4):
                    if mask & (1 << i):
                        ref += z @ dense[i].T
                torch.testing.assert_close(out, ref, atol=1e-11, rtol=1e-11)
        self.assertTrue(m.restored())
