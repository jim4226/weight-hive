"""Fast checks on the live walkthrough, independent of tokenizer or model assets."""

from unittest import TestCase
from unittest.mock import patch

import numpy as np

from paper import example
from prospect import stream


def prompt(unit, row, flip):
    return unit, row, flip


class Walkthrough(TestCase):
    def test_replay_uses_a_frozen_clone_in_both_worlds(self):
        units = [0, 1, 2]
        labels = np.zeros((3, 48), dtype=int)
        prior = [(0, 0), (1, 1), (1, 3)]
        seen = []

        def answer(voter, state, log, prompts, batch):
            seen.extend((state, *p) for p in prompts)
            return np.full(len(prompts), state)

        with (
            patch.object(example.capture, "prompt", prompt),
            patch.object(example, "predict", answer),
        ):
            r = example.compare(
                None, 0, 1, {0: 1}, None, prior, 2, 16, units, labels, 4
            )
        self.assertEqual(r, stream.Report(16, 0, 2, 0))
        self.assertEqual([call for call in seen if call[1] == 0], [(1, 0, 16, 0)])
        self.assertTrue(all(16 <= k < 32 and j == 0 for _, _, k, j in seen))
        self.assertEqual(len(seen), 37)

    def test_exam_reverses_the_letter_only(self):
        def answer(voter, state, log, prompts, batch):
            self.assertEqual([k for _, k, _ in prompts], list(range(48, 96)))
            # The specialist answers B regardless of the letter mapping.
            return np.full(len(prompts), state)

        with (
            patch.object(example.capture, "prompt", prompt),
            patch.object(example, "predict", answer),
        ):
            outcome = example.grade(None, None, 2, np.ones(48, dtype=int), 0, 1, 4)
        self.assertEqual(outcome, {"before": 0, "after": 48, "reversed": 0, "both": 0})

    def test_pin_and_schedule(self):
        first = next(example.plan.runs())[-1]
        self.assertEqual(list(first[:3]), list(example.SAMPLES))
        for pin in example.SAMPLES.values():
            self.assertRegex(pin, r"^[a-f0-9]{64}$")
