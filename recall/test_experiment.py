import json
from pathlib import Path
import unittest
from unittest.mock import patch

from recall import experiment as ex
import numpy as np
import torch


class CausalRecall(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(607)
        self.parent = ex.t.ex.Parent()
        self.anchors = self.parent.anchors + 0.2

    def test_random_schedule_and_matched_stable_counterfactual(self):
        signs, stable, starts = ex.schedule(np.random.default_rng(307))
        changes = np.flatnonzero(np.diff(signs)) + 1
        np.testing.assert_array_equal(starts, changes[1:])
        lengths = np.diff(np.r_[0, changes, len(signs)])
        self.assertTrue(np.all((80 <= lengths[:2]) & (lengths[:2] <= 128)))
        self.assertTrue(np.all((8 <= lengths[2:]) & (lengths[2:] <= 24)))
        self.assertEqual(len(starts), 6)
        np.testing.assert_array_equal(signs[:starts[0]], stable[:starts[0]])
        self.assertTrue(np.all(stable[starts[0]:] == signs[starts[0]-1]))

    def test_switch_freezes_outgoing_state_for_later_births_only(self):
        p = ex.Policy(self.parent, "slope_recall")
        p.writer.weight.fill_(1.0)
        offers = p.issue(self.anchors)
        self.assertEqual(set(offers), {"current", "original"})
        x = 0.9
        initial = ex.child.predict(offers["original"], [x])[0]
        first = ex.child.predict(offers["current"], [x])[0]
        self.assertGreater(first - initial, 0.8)
        self.assertEqual(p.observe(self.anchors, offers, x, initial), "original")
        self.assertEqual(p.saved.item(), 1.0)
        second = p.issue(self.anchors)
        self.assertEqual(second["current"], offers["original"])
        self.assertEqual(second["saved"], offers["current"])
        self.assertEqual(p.observe(self.anchors, second, x, first), "saved")
        self.assertEqual(p.saved.item(), 0.0)
        self.assertEqual(p.issue(self.anchors)["current"], offers["current"])
        self.assertEqual(second["current"], offers["original"])
        self.assertEqual(p.gains, {})

    def test_only_one_update_even_on_recall(self):
        p = ex.Policy(self.parent, "recall")
        p.saved = torch.zeros_like(p.writer.weight)
        p.gains = {"saved": 0.1}
        offers = p.issue(self.anchors)
        with patch.object(p.writer, "learn", wraps=p.writer.learn) as learn:
            self.assertEqual(p.observe(self.anchors, offers, 0.9, 0.2), "saved")
            learn.assert_called_once()
        self.assertEqual(torch.count_nonzero(p.saved).item(), 0)
        self.assertFalse(torch.equal(p.writer.weight, p.initial))

    def test_score_is_fixed_before_feedback(self):
        events = []
        predict = ex.child.predict

        def record(payload, grid):
            events.append(len(grid))
            return predict(payload, grid)

        with patch.object(ex.child, "predict", side_effect=record):
            rows = ex.play(self.parent, [1], np.random.default_rng(991))
        self.assertEqual(events[:len(ex.METHODS)], [128] * len(ex.METHODS))
        self.assertEqual(set(events[len(ex.METHODS):]), {1})
        self.assertEqual(len({rows[k][0, 0] for k in ex.METHODS}), 1)

    def test_published_contrasts(self):
        data = json.loads(Path(__file__).with_name("results.json").read_text(encoding="utf-8"))
        replay = ex.summarize(data["runs"])
        self.assertEqual(data["recall_minus"], replay["recall_minus"])
        self.assertEqual(data["useful"], replay["useful"])
        for run in data["runs"]:
            for name, arm in run["methods"].items():
                self.assertLessEqual(arm["returns_recalled_early"], 24)
                self.assertLessEqual(arm["stable_recalls"], arm["stable_switches"])
                if name not in ("recall", "slope_recall"):
                    self.assertEqual(arm["returns_recalled_early"] + arm["stable_recalls"], 0)


if __name__ == "__main__":
    unittest.main()
