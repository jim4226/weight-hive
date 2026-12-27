"""Contrast positive-only memory to independent and fixed-log retrieval."""

import unittest
import numpy as np
from replication.data import plan
from replication.record import provenance, verify_source
from replication.study import MEMORY, METHODS, Memory, evaluate, summarize


class ReplicationTest(unittest.TestCase):
    def test_recording_provenance(self):
        manifest = {"encoding_sources": provenance(), "generator": {"seed": 407, "count": 120}}
        verify_source(manifest)
        for changed in ({"seed": 409, "count": 120}, {"seed": 407, "count": 119}, {}):
            with self.assertRaisesRegex(ValueError, "generation"):
                verify_source(dict(manifest, generator=changed))
        manifest["encoding_sources"]["hive/extract.py"] = "different-prompt"
        with self.assertRaisesRegex(ValueError, "prompt"):
            verify_source(manifest)
        with self.assertRaisesRegex(ValueError, "prompt"):
            verify_source({})

    def test_data_roles(self):
        names = [f"x{i}" for i in range(20)]
        rows = [
            {"intent": s, "partition": split, "utt": str(i)}
            for s in names
            for split in ("train", "test", "dev")
            for i in range(25)
        ]
        task = plan(names, rows)
        self.assertEqual((len(task.train), len(task.test)), (400, 500))
        self.assertTrue(all(0 <= i.target < 16 for i in task.train))
        self.assertEqual(set(task.used), set(np.concatenate(list(task.draws.values()))))
        for ids in task.draws.values():
            self.assertEqual(len(set(ids)), 384)

    def test_never_lock_unrepresented_classes(self):
        a = np.eye(20, dtype=np.float32)
        m = Memory(a)
        m.record(a[:2], np.array([0, 0]), np.array([True, False]))
        self.assertEqual(m.labels.tolist(), [0])
        for key in MEMORY:
            np.testing.assert_equal(m.predict(a, key), np.arange(20))
        m.record(a[16:], np.arange(16, 20), np.ones(4, dtype=bool))
        self.assertEqual(m.nbytes, 4 * 21)
        with self.assertRaises(ValueError):
            m.record(a[:1], np.array([0]), np.array([1]))

    def test_three_rules_and_guard(self):
        a = np.eye(20, dtype=np.float32)
        m = Memory(a)
        # A very close candidate can defeat an anchor. A blended score is lower.
        q = a[[1, 16]] * 0.8 + a[[2, 2]] * 0.6
        m.record(q, np.array([3, 3]), np.array([True, True]))
        np.testing.assert_equal(m.predict(q, "open"), [3, 16])
        np.testing.assert_equal(m.predict(q, "blend"), [1, 16])
        # One strong example and multiple weak ones have different effects.
        q = a[[1]] * 0.6 + a[[2]] * 0.8
        p = Memory(a)
        p.record(np.vstack((q, a[[1, 1, 1]])), np.ones(4, dtype=int), np.ones(4, dtype=bool))
        np.testing.assert_equal(p.predict(q, "blend"), [1])
        np.testing.assert_equal(p.predict(q, "top3"), [2])

    def test_matched_history_and_no_test_labels(self):
        a = np.eye(20, dtype=np.float32)
        y = np.arange(384) % 16
        pred, log, issued = evaluate(a, a[y], y, a, [str(i) for i in range(20)])
        self.assertEqual(set(pred), set(METHODS))
        for v in pred.values():
            np.testing.assert_equal(v, np.arange(20))
        for v in issued.values():
            np.testing.assert_equal(v, y)
        for row in log:
            self.assertEqual(row["retained"], 384 if row["method"] != "frozen" else 0)
            self.assertEqual(row["train_hits"], 384)
            self.assertEqual(row["emitted_classes"], 16)

    def test_classes_weighted_equally(self):
        rows = []
        for j in (1, 2, 3):
            for _ in range(5):
                for target in [1, 1, 1, 2, 16]:
                    guess = {p: 1 for p in METHODS}
                    guess["confirmed"] = target
                    rows.append(dict(menu=j, target=target, seen=0, generated=0, **guess))
        s = summarize(rows)
        self.assertEqual(s["scores"]["blend"]["macro"], 0.5)
        self.assertEqual(s["scores"]["blend"]["active"], 0.75)
        self.assertTrue(s["feedback"] and s["retrieval"])
        self.assertEqual((s["unique_active"], s["unique_control"]), (12, 3))


if __name__ == "__main__":
    unittest.main()
