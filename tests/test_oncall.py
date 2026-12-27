"""Exercise prefix allocation, edit replay, live gating, and exact search averaging."""

import numpy as np
import tempfile
from pathlib import Path
import unittest

from hive.fastweights import Features
from oncall.policy import Bank, allocate, evidence, prefer, routes
from oncall.collect import record_tool
from oncall.play import Session
from oncall.compact import Packed
from direct.core import Basis
from oncall.score import score_slot, summarize
from routing.policy import Router


def table():
    return [[(100 * j + i, str(100 * j + i), i % 2) for i in range(32)] for j in range(38)]


class Fake:
    d = np.ones(10)
    eps = 1e-5
    calls = 0

    def features(self, questions, names):
        r = np.asarray([np.random.default_rng(int(q)).standard_normal(24) for q in questions])
        return Features(r[:, :14], r[:, 14:])

    def proposals(self, basis, c, keys, gold, generator):
        return generator.integers(-1, 2, (8, 8))

    def live(self, names, questions, basis, c):
        self.calls += 1
        x = self.features(questions, names)
        r = x.residual + x.z @ basis.matrix(c).T
        return (r @ self.d) / np.sqrt(np.mean(r**2, axis=1) + self.eps)

    def restored(self):
        return True


class OncallTest(unittest.TestCase):
    def test_allocation_depends_only_on_past_and_respects_cap(self):
        prefix = [(0, 1, 2), (5, 6, 0), (1, 0, 1), (0, 1, 0)]
        order = prefix + [(j + 2, j + 3, 5) for j in range(17) for _ in range(4)] + [(1, 0, 0)]
        tools, slots = allocate(order)
        np.testing.assert_equal(slots[: len(prefix)], allocate(prefix)[1])
        self.assertEqual(slots[:4].tolist(), [-1] * 4)
        self.assertEqual(slots[-1], 0)
        self.assertEqual(len(tools), 16)
        self.assertEqual((tools[0].born, tools[0].uses), (4, [len(order) - 1]))
        self.assertEqual(slots[-2], -1)
        with self.assertRaises(ValueError):
            Bank().step(7, 7)
        with self.assertRaises(ValueError):
            Bank().step(-1, 7)

    def test_live_compression_preserves_every_weight(self):
        m = Fake()
        basis = Basis.build(m.d, m.features(range(8), None), m.eps)
        c = np.array([-1, 0, 1, -2, 2, 2, -1, 0])
        a = Packed.pack(basis, c)
        b = Packed.pack(basis, -c, a.axis)
        self.assertIs(a.axis, b.axis)
        self.assertEqual(a.private_bytes, 8 * 14 + 16)
        self.assertEqual(a.matrix(c).tobytes(), basis.matrix(c).tobytes())
        with self.assertRaises(ValueError):
            a.matrix(-c)
        with self.assertRaises(ValueError):
            a.row[0] = 5.0
        with self.assertRaises(ValueError):
            Packed.pack(basis, c * 2)
        with self.assertRaises(ValueError):
            Packed.pack(basis, c, -a.axis)

    def test_evidence_is_label_local(self):
        x = evidence(table(), (5, 10), 2)
        self.assertEqual(sum(i[2] for i in x[:8]), 4)
        self.assertEqual(sum(i[2] for i in x[8:]), 12)
        self.assertEqual({v[0] for v in x}, set(range(201, 232, 2)) | set(range(500, 532, 2)))
        self.assertEqual(x, evidence(table(), (5, 10), 2))
        with self.assertRaises(ValueError):
            evidence(table(), (9, 8), 2)

    def test_rank_and_retrieval_are_independent_of_batch(self):
        y = np.repeat(np.arange(76), 16)
        v = np.eye(76)[y]
        chooser = Router.fit(v, y)
        x = v[[1, 24, 136]]
        out = routes(chooser, x)
        np.testing.assert_equal(out[:, 0], chooser.predict(x))
        np.testing.assert_equal(out[:, 2], chooser.nearest(x))
        np.testing.assert_equal(out[1:2], routes(chooser, x[1:2]))
        # Centered zero vector ties every centroid.
        np.testing.assert_equal(routes(chooser, chooser.center)[0, :2], [0, 1])

    def test_extra_pass_requires_two_votes(self):
        self.assertEqual(prefer(8, 2, 2, 2), 2)
        self.assertEqual(prefer(8, 2, 4, 2), 8)
        self.assertEqual(prefer(8, 2, 2, 8), 8)
        with self.assertRaises(ValueError):
            prefer(8, 2, 2, 4)
        model = Fake()
        s = Session(model, None, list(range(76)), table())
        for i in range(3):
            r = s.decide(str(i + 40), 1, 3, 3)
            self.assertFalse(r["called"])
        self.assertEqual(r["created"], 0)
        self.assertFalse(s.decide("50", 3, 1, 3)["called"])
        self.assertTrue(s.decide("51", 3, 1, 1)["called"])
        self.assertEqual(model.calls, 1)
        self.assertEqual(s.bank.tools[0].uses, [])

    def test_first_visit_and_replay_have_identical_answers(self):
        seq = [(1, 3, 3)] * 3 + [(3, 1, 1), (1, 3, 3)]
        tools, slots = allocate(seq)
        labels = list(range(76))
        names = (1, 3)
        rows = [dict(slot=int(j), caller=a, runner=b, memory=v) for (a, b, v), j in zip(seq, slots)]
        s = Session(Fake(), None, labels, table())
        responses = [s.decide(str(i + 50), a, b, v) for i, (a, b, v) in enumerate(seq)]
        for n in (3, 5):
            with self.subTest(length=n), tempfile.TemporaryDirectory() as d:
                file = Path(d) / "tool.npz"
                entry = allocate(seq[:n])[0][0]
                record_tool(
                    Fake(),
                    names,
                    evidence(table(), names, 0),
                    0,
                    [str(50 + i) for i in entry.uses],
                    file,
                )
                with np.load(file, allow_pickle=False) as state:
                    check = score_slot(table(), entry, 0, rows, state)
                    damaged = dict(state)
                self.assertEqual(check["uses"], n - 3)
                damaged["restored"] = False
                with self.assertRaisesRegex(ValueError, "restoration"):
                    score_slot(table(), entry, 0, rows, damaged)
        self.assertEqual([i["answer"] for i in responses[3:]], [i["writer"] for i in rows[3:]])

    def test_switch_cost_and_random_denominator(self):
        def one(target, vote, slot=0):
            return dict(
                target=target,
                caller=1,
                runner=2,
                memory=vote,
                slot=slot,
                center=1 if slot >= 0 else -1,
                writer=2 if slot >= 0 else -1,
                random=25 if slot >= 0 else -1,
            )

        rows = [one(1, 1, -1), one(1, 1), one(2, 2), one(3, 2)]
        r = summarize(rows, [dict(uses=3)])
        self.assertEqual((r["eligible"], r["allowed"], r["repairable"]), (3, 2, 1))
        self.assertEqual(r["methods"]["random"]["accuracy"], 0.5)
        self.assertEqual(r["methods"]["random_checked"]["accuracy"], 0.5625)
        self.assertEqual(r["methods"]["writer_checked"]["fixed"], 1)
        self.assertEqual(r["methods"]["writer_checked"]["calls"], 2)
        self.assertFalse(r["passed"])  # nearest switch ties
        rows[2]["random"] = 101
        with self.assertRaises(ValueError):
            summarize(rows, [])
