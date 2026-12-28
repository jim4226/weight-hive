"""Synthetic CPU checks for the return-task demonstrations and resumable prediction cache."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

from prospect import capture, demos, tasks

UNIT = {
    "instruction": "Choose a color",
    "options": ["red", "blue"],
    "text": [f"q{i}" for i in range(96)],
}
PRACTICE = [1, 1, 0, 0] * 12


class TinyCore:
    config = SimpleNamespace(max_position_embeddings=2048)

    def __call__(self, input_ids, use_cache):
        assert not use_cache
        return SimpleNamespace(last_hidden_state=input_ids.float().unsqueeze(-1))


class DemoTests(unittest.TestCase):
    def test_support_order_and_displayed_letters(self):
        for flip in (0, 1):
            letters = "AB" if flip else "BA"
            examples = (
                f"Example 1\nInput: q0\nOutput: {letters[0]}\n"
                f"Example 2\nInput: q2\nOutput: {letters[1]}\n"
            )
            expected = [
                capture.prompt(UNIT, i, flip).replace("Input: ", examples + "Input: ")
                for i in range(48, 96)
            ]
            self.assertEqual(demos.prompts(UNIT, PRACTICE, flip), expected)
            self.assertEqual(demos.prompts(UNIT, PRACTICE[:16], flip), expected)
        with self.assertRaises(ValueError):
            demos.prompts(UNIT, [0] * 16 + [1] * 32, 0)

    def test_sorted_batches_and_canonical_labels(self):
        def value(text):
            return int(text.rsplit("Input: q", 1)[1].splitlines()[0]) % 3 - 1

        def encode(text):
            return {"input_ids": torch.tensor([[-value(t), value(t)] for t in text])}

        m = SimpleNamespace(
            core=TinyCore(),
            tokenizer=lambda text, **kw: {"input_ids": [[0] * (2 - value(t)) for t in text]},
            encode=encode,
            outputs=torch.tensor([[-1.0], [1.0]]),
        )
        out = demos.predict(m, UNIT, PRACTICE, batch=7)
        self.assertEqual(out.dtype, np.uint8)
        np.testing.assert_array_equal(out[0], [0, 0, 1] * 16)
        np.testing.assert_array_equal(out[1], [1, 1, 0] * 16)

    def test_resume_keeps_only_completed_tasks(self):
        done = []

        def predict(m, unit, practice, batch):
            self.assertEqual(practice, PRACTICE[:16])
            if unit == 7 and len(done) == 2:
                done.append("interrupted")
                raise RuntimeError("interrupted")
            done.append(unit)
            return np.full((2, 48), unit % 2, dtype=np.uint8)

        m = SimpleNamespace(torch=torch, restored=lambda: True)
        data = {"inputs": list(range(60)), "practice": [PRACTICE] * 60}
        with (
            TemporaryDirectory() as tmp,
            patch.object(demos, "FOLDER", Path(tmp)),
            patch.object(tasks, "load", side_effect=data.__getitem__),
            patch.object(capture, "start", return_value=m),
            patch.object(demos, "predict", side_effect=predict),
            patch("builtins.print"),
        ):
            with self.assertRaisesRegex(RuntimeError, "interrupted"):
                demos.run("qwen", None, "cpu", 12)
            dest = Path(tmp) / "qwen.npy"
            self.assertFalse(dest.exists())
            demos.run("qwen", None, "cpu", 12)
            self.assertEqual(done, [5, 6, "interrupted", *range(7, 60)])
            self.assertEqual(list(Path(tmp).iterdir()), [dest])
            np.testing.assert_array_equal(demos.read(dest)[:, 0, 0], np.arange(5, 60) % 2)
