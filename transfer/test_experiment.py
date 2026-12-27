import json
from pathlib import Path
import unittest
from unittest.mock import patch

from transfer import experiment as t
import numpy as np
import torch


class Transfer(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(451)
        self.source = t.ex.Parent()
        self.rng = np.random.default_rng(470)
        self.anchors, self.c = t.device(self.rng)

    def test_delayed_feedback_and_hidden_regime(self):
        x = np.array([-0.9, 0.9])
        self.assertFalse(np.intersect1d(x, np.r_[t.ex.ANCHORS, t.ex.QUERY]).size)
        nominal = t.operating(self.c, x, 0)
        np.testing.assert_allclose(t.operating(self.c, x, 1) - nominal,
                                   nominal - t.operating(self.c, x, -1))
        log = []

        class Spy(t.Writer):
            def emit(self, anchors):
                log.append(("emit", self.method))
                return super().emit(anchors)

            def learn(self, anchors, x, error):
                log.append(("update", x, error))

        writers = {k: Spy(self.source, k) for k in t.METHODS}
        t.event(writers, self.rng, -1, False)
        self.assertEqual(log[:4], [("emit", k) for k in t.METHODS])
        self.assertEqual(len(log), 8)
        self.assertEqual(len(set(log[4:])), 1)

    def test_equal_start_and_true_writer_update(self):
        original = self.source.writer[-1].weight.detach().clone()
        writers = {k: t.Writer(self.source, k) for k in t.METHODS}
        payloads = [w.emit(self.anchors) for w in writers.values()]
        self.assertEqual(len(set(payloads)), 1)
        self.assertEqual(len(payloads[0]), 104)
        before = t.child.predict(payloads[0], [0.9])[0]
        for k, w in writers.items():
            w.learn(self.anchors, 0.9, 0.4)
            after = t.child.predict(w.emit(self.anchors), [0.9])[0]
            if k == "reset":
                self.assertEqual(before, after)
            else:
                self.assertGreater(after, before)
                self.assertLess(after - before, 0.100001)
        w = writers["persistent"]
        self.assertIs(w.weight, w.net.writer[-1].weight)
        self.assertFalse(torch.equal(original, w.weight))
        self.assertTrue(torch.equal(original, self.source.writer[-1].weight))
        reset = t.reset_test(w, self.source, self.rng)
        self.assertGreater(reset["different_before"], 0)
        self.assertEqual(reset["different_after"], 0)

    def test_probe_does_not_update_any_writer(self):
        writers = {k: t.Writer(self.source, k) for k in t.METHODS}
        nominal = t.Writer(self.source, "persistent")
        observed = [*writers.values(), nominal]
        weights = [w.weight.clone() for w in observed]
        with patch.object(t.Writer, "learn", side_effect=AssertionError("test feedback")):
            scores, null = t.probe({"one": writers}, nominal, self.rng, count=3)
        self.assertAlmostEqual(scores["one"]["persistent"]["nominal"], null)
        self.assertTrue(all(torch.equal(a, b.weight) for a, b in zip(weights, observed)))

    def test_published_pairing_and_reset(self):
        data = json.loads(Path(__file__).with_name("results.json").read_text(encoding="utf-8"))
        self.assertEqual(t.summarize(data["runs"])["paired"], data["paired"])
        for result in data["runs"]:
            self.assertEqual(result["reset"]["different_after"], 0)
            stages = result["rmse"]
            for stage in t.SNAPSHOTS.values():
                self.assertEqual(stages[stage]["reset"], stages["one"]["reset"])
        with self.assertRaises(ValueError):
            t.summarize(data["runs"][:-1])


if __name__ == "__main__":
    unittest.main()
