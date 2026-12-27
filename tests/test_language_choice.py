"""Synthetic coverage for the tool-selection controls, with no model or files."""

from types import SimpleNamespace
from pathlib import Path
import tempfile
import unittest

import numpy as np

from choice.collect import cached, classify
from choice.play import Menu, dispatch
from choice.policy import ORDERS, canonical, choose, make_prompt, calls
from choice.score import summarize


class ChoiceTests(unittest.TestCase):
    def setUp(self):
        self.pairs = [(i * 2, i * 2 + 1) for i in range(16)]
        self.names = tuple(f"label_{i}" for i in range(76))
        self.caller = np.array([[0, 1, 1], [1, 0, 1], [50, 51, 51], [2, 3, 3]])
        self.logits = np.zeros((2, len(self.caller) + 1, 17))
        self.logits[0, :, 6] = 12
        self.logits[1, :, 2] = 10
        self.logits[:, 1:3, 0] += 1
        self.logits[:, 3, 16] += 2
        self.logits[0, 4, 1] += 5
        self.logits[1, 4, 4] += 3

    def test_menu_order_rotates_the_fallback(self):
        p = [make_prompt("trial", self.names, self.pairs, i) for i in range(2)]
        self.assertIn("Q. None of these tools", p[0])
        self.assertIn("I. None of these tools", p[1])
        self.assertTrue(all(a != b for a, b in zip(*ORDERS)))
        for i, order in enumerate(ORDERS):
            x = np.array(order, dtype=np.float32)[None, :]
            np.testing.assert_array_equal(canonical(x, i), np.arange(17)[None, :])

    def test_bias_and_selective_dispatch(self):
        outputs = choose(self.logits, self.caller, self.pairs)
        self.assertEqual(outputs["raw0"].tolist(), [6] * 4)
        self.assertEqual(outputs["raw1"].tolist(), [2] * 4)
        self.assertEqual(outputs["cal0"].tolist(), [0, 0, 16, 1])
        self.assertEqual(outputs["cal1"].tolist(), [0, 0, 16, 4])
        self.assertEqual(outputs["average"].tolist(), [0, 0, 16, 1])
        self.assertEqual(outputs["agree"].tolist(), [0, 0, 16, 16])
        self.assertEqual(outputs["checked"].tolist(), [0, 16, 16, 16])
        unique = calls(outputs)
        self.assertEqual(len(unique), 16)
        self.assertEqual(unique[0].tolist(), [0, 1])
        self.assertEqual(unique[4].tolist(), [3])

    def test_tie_break_after_mapping_and_bad_scores(self):
        out = choose(np.zeros_like(self.logits), self.caller, self.pairs)
        self.assertEqual(out["agree"].tolist(), [0] * 4)
        self.logits[0, 1, 1] = np.nan
        with self.assertRaises(ValueError):
            choose(self.logits, self.caller, self.pairs)
        with self.assertRaises(ValueError):
            canonical(self.logits[0], 0)

    def test_real_outcome_is_distinct_from_selection(self):
        o = choose(self.logits, self.caller, self.pairs)
        physical = np.full((4, 17, 2), -1, dtype=int)
        for j, indices in enumerate(calls(o)):
            physical[indices, j, :] = self.pairs[j]
        y = np.array([1, 1, 50, 3])
        result = summarize(self.pairs, self.caller[:, 0], o, physical, y)
        self.assertEqual(result["covered"], 3)
        self.assertEqual(
            result["methods"]["agree"],
            dict(correct=3, calls=2, fixed=1, broken=0, contains=2, repairable=1, outside=0),
        )
        self.assertEqual(result["methods"]["raw0"]["outside"], 1)
        self.assertEqual(result["methods"]["unedited"]["broken"], 1)
        self.assertFalse(result["passed"])
        physical[0, 0, 1] = -1
        with self.assertRaises(ValueError):
            summarize(self.pairs, self.caller[:, 0], o, physical, y)

    def test_live_no_call_and_one_call(self):
        attempts = []
        child = SimpleNamespace(
            predict=lambda m, t: attempts.append(t) or 1,
            names=self.names[:2],
            basis=SimpleNamespace(coordinates=np.array([0, 1, 1])),
        )
        bank = Menu(self.names, tuple(self.pairs), (child,))
        model = SimpleNamespace(restored=lambda: True)
        picks = choose(self.logits, self.caller, self.pairs)
        for i in (0, 2, 3):
            event = dispatch(
                model,
                bank,
                str(i),
                self.caller[i : i + 1],
                {k: v[i : i + 1] for k, v in picks.items()},
            )
            self.assertTrue(event["restored"])
            self.assertEqual(event["called"] is not None, i == 0)
        self.assertEqual(attempts, ["0"])

    def test_replay_both_weights_and_check_restoration(self):
        version = SimpleNamespace(coordinates=np.array([1]))
        reader = SimpleNamespace(live=lambda names, qs, b, c: np.ones(len(qs)), restored=lambda: True)
        a = classify(reader, ["a", "b"], ["x"] * 17, (version, version, 0.5))
        np.testing.assert_array_equal(a, np.full((17, 2), 0.5))
        reader.restored = lambda: False
        with self.assertRaises(ValueError):
            classify(reader, ["a", "b"], ["x"], (version, version, 0.5))

    def test_changed_frozen_chunk_never_silently_rebuilt(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "data.npz"
            stamp = cached(path, lambda: {"x": np.array([1])}, False)
            self.assertEqual(cached(path, None, True), stamp)
            path.write_bytes(b"altered")
            with self.assertRaises(ValueError):
                cached(path, None, True)
