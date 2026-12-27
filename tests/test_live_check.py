"""No model, dataset or accelerator needed for these checks."""
import importlib.util
import unittest

import numpy as np

from hive.compare import Replay
from hive.fastweights import Decoder, Delta, Features
from hive.intent_data import TOOLS
from hive.live_check import BATCH, check_block, merged, rerank, routed_rows


class LiveChecks(unittest.TestCase):
    def test_batches_only_use_frozen_predictions(self):
        logits = np.tile(np.eye(20), (4, 1))
        samples = routed_rows(logits)
        self.assertEqual(set(samples), set(TOOLS))
        self.assertEqual(len(np.unique(np.concatenate(list(samples.values())))), BATCH * len(TOOLS))
        for group, name in enumerate(TOOLS):
            ids = samples[name]
            np.testing.assert_array_equal(ids, routed_rows(logits)[name])
            self.assertTrue(np.all(logits[ids].argmax(1) // 4 == group))
        with self.assertRaises(ValueError):
            routed_rows(np.ones_like(logits))

    def test_score_adjustment_has_same_ranking_but_different_scale(self):
        rng = np.random.default_rng(73)
        decoder = Decoder(rng.normal(size=(20, 32)), 1e-6)
        data = Features(rng.normal(size=(16, 24)), rng.normal(size=(16, 32)))
        logits = decoder.logits(data.residual)
        for group in range(len(TOOLS)):
            first = group * 4
            edit = decoder.write(data, first + np.arange(16) % 4, first, 4)
            # The equivalent classifier needs only the right factor.
            invalid_left = np.full_like(edit.left, np.nan)
            scores = rerank(logits, data, decoder, Delta(invalid_left, edit.right), group)
            edited = data.residual + edit(data.z)
            compact = decoder.logits(edited)
            np.testing.assert_array_equal(scores.argmax(1), compact.argmax(1))
            self.assertFalse(np.allclose(scores, compact))
            np.testing.assert_allclose(scores * decoder.rms(data.residual),
                                       compact * decoder.rms(edited), atol=1e-5)


@unittest.skipUnless(importlib.util.find_spec("torch"), "Torch only needed for live parameters")
class MergeChecks(unittest.TestCase):
    def test_restore_after_error_and_reject_broadcasting(self):
        import torch
        w = torch.nn.Parameter(torch.tensor([[1.0, 2.0], [-3.0, 0.5]]))
        original = w.detach().clone()
        with self.assertRaisesRegex(RuntimeError, "forward failed"):
            with merged(w, torch.full_like(w, 1e10)):
                self.assertFalse(torch.equal(w, original))
                raise RuntimeError("forward failed")
        self.assertTrue(torch.equal(w, original))
        self.assertTrue(w.requires_grad)
        with self.assertRaises(ValueError):
            with merged(w, torch.ones(2)):
                self.fail("Shape mismatch must fail before applying the edit")

    def test_layer_placement_control_catches_the_same_layer_twice(self):
        import torch
        decoder = Decoder(np.eye(20, dtype=np.float32), 1e-6)
        last = torch.zeros(20, 20)
        previous = torch.zeros_like(last)
        z = np.eye(20, dtype=np.float32)[:4]
        data = Features(z, np.roll(z, 8, axis=1))
        replay = Replay(data, decoder.logits(data.residual)[None], [""] * 4)
        tools = {TOOLS[0]: Delta(z.T, z * 2)}

        def forward():
            return decoder.logits(data.residual + z @ (last + 0.5 * previous).numpy().T)

        errors, _, _, changes = check_block(forward, last, previous, decoder, replay, tools, TOOLS[0])
        self.assertEqual(max(errors.values()), 0)
        self.assertEqual(changes, 4)
        with self.assertRaisesRegex(ValueError, "wrong layer"):
            check_block(forward, last, last, decoder, replay, tools, TOOLS[0])
        self.assertEqual(torch.count_nonzero(last).item(), 0)
        self.assertEqual(torch.count_nonzero(previous).item(), 0)


if __name__ == "__main__":
    unittest.main()
