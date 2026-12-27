"""Independent synthetic checks for the four-history text comparison."""

from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch

from shelf import text


def one_hot(ids):
    return torch.nn.functional.one_hot(ids, num_classes=7).double()


class Core(torch.nn.Module):
    """The first token and the immediate context both affect each prediction."""

    def __init__(self):
        super().__init__()
        self.norm = torch.nn.Identity()
        self.calls = []

    def forward(self, input_ids, use_cache):
        if use_cache or not torch.is_inference_mode_enabled():
            raise AssertionError("Expected independent inference")
        self.calls.append(input_ids.numpy().copy())
        x = one_hot(input_ids)
        return self.norm(x + 2 * x[:, :1])


class TextTests(unittest.TestCase):
    def setUp(self):
        self.support = np.broadcast_to(
            np.arange(4, dtype=np.int64)[:, None, None], (4, 2, 128)
        ).copy()
        self.queries = np.random.default_rng(91).integers(0, 7, size=(12, 128), dtype=np.int64)
        self.queries[:, 0] = 4
        self.queries[:, 1:32] = np.arange(12)[:, None] % 6
        self.routes = np.array([0, 2, 1, 4, 8, 0] * 2)
        self.lexical = np.array([4, 1, 2, 8] * 3)
        self.rule = {"chosen": "probe", "thresholds": {"probe": 0.1}}
        self.vocab = SimpleNamespace(
            indices=lambda ids: ids, eps=1e-6, table=torch.eye(7, dtype=torch.double)
        )
        self.pauses = []
        self.engine = SimpleNamespace(
            core=Core(),
            dev=torch.device("cpu"),
            pace=lambda: self.pauses.append(len(self.engine.core.calls)),
        )

    def run_case(self, **changes):
        args = dict(
            support=self.support,
            queries=self.queries,
            routes=self.routes,
            lexical=self.lexical,
            text_rule=self.rule,
        )
        return text.alternatives(self.engine, self.vocab, **{**args, **changes})

    def reference(self):
        # Calculate all 127 transition losses independently, without hooks or
        # replaying the histories. The toy model depends only on the first ID.
        ids = torch.from_numpy(self.queries)
        plain = one_hot(ids[:, :-1])
        y = ids[:, 1:]
        losses, hits = [], []
        for column in range(5):
            first = ids[:, :1] if not column else torch.full_like(ids[:, :1], column - 1)
            h = plain + 2 * one_hot(first)
            logits = h / (h.square().mean(-1, keepdim=True) + self.vocab.eps).sqrt()
            probs = torch.log_softmax(logits, -1)
            losses.append(-probs.gather(-1, y[..., None]).squeeze(-1).numpy())
            hits.append((probs.argmax(-1) == y).numpy())
        loss, hit = np.stack(losses, axis=1), np.stack(hits, axis=1)
        gain = (loss[:, :1, :31] - loss[:, 1:, :31]).mean(-1)
        bits = np.where(gain.max(1) >= 0.1, 1 << gain.argmax(1), 0)
        correct = hit[:, :, 31:]
        metrics = np.stack(
            [
                loss[:, :, 31:].sum(2),
                correct.sum(2),
                (correct & ~correct[:, :1]).sum(2),
                (~correct & correct[:, :1]).sum(2),
            ],
            axis=2,
        )
        return bits, metrics

    def test_all_five_predictions_against_direct_probabilities(self):
        preview, expected = self.reference()
        sizes = []
        original = torch.log_softmax

        def measure(logits, *args, **kwargs):
            sizes.append(logits.numel() // logits.shape[-1])
            return original(logits, *args, **kwargs)

        with patch.object(torch, "log_softmax", measure):
            output = self.run_case()
        self.assertEqual(set(output), {"preview", "metrics"})
        self.assertEqual(output["metrics"].shape, (12, 5, 4))
        self.assertEqual(output["metrics"].dtype, np.float64)
        self.assertEqual(output["preview"].dtype, np.int64)
        self.assertEqual(set(output["preview"]), {0, 1, 2, 4, 8})
        np.testing.assert_array_equal(output["preview"], preview)
        np.testing.assert_allclose(output["metrics"], expected, atol=1e-11, rtol=0)
        self.assertLessEqual(max(sizes), 192)
        self.assertEqual(self.pauses, [5, 10, 15, 20, 25, 30])
        self.assertFalse(self.engine.core.norm._forward_pre_hooks)

    def test_visible_phase_is_complete_and_detached_before_any_suffix(self):
        original = text._preview
        choices = []

        def preview(engine, vocab, histories, prefixes, threshold):
            self.assertFalse(np.shares_memory(prefixes, self.queries))
            np.testing.assert_array_equal(prefixes, self.queries[:, :32])
            bits = original(engine, vocab, histories, prefixes, threshold)
            self.assertEqual(len(engine.core.calls), 15)
            self.assertFalse(bits.flags.writeable)
            choices.append(bits)
            return bits

        with patch.object(text, "_preview", preview):
            result = self.run_case()
        self.assertIs(result["preview"], choices[0])
        for step, packed in enumerate(self.engine.core.calls):
            width = 32 if step < 15 else 128
            lo = (step % 15 // 5) * 4
            column = step % 5
            self.assertEqual(packed.shape, (4, width + (256 if column else 0)))
            np.testing.assert_array_equal(packed[:, -width:], self.queries[lo : lo + 4, :width])
            if column:
                expected = np.broadcast_to(self.support[column - 1].ravel(), (4, 256))
                np.testing.assert_array_equal(packed[:, :256], expected)
        other = self.queries.copy()
        other[:, 32:] = 0
        changed = self.run_case(queries=other)
        np.testing.assert_array_equal(result["preview"], changed["preview"])
        self.assertFalse(np.array_equal(result["metrics"], changed["metrics"]))

    def test_preview_cutoff_ties_and_nonfinite_values(self):
        gains = np.array(
            [
                [0.1, 0.1, 0.0, 0.0],
                [0.0, 0.09, -1, 0.0],
                [0.0, 0.2, 0.2, 0.4],
                [0.5, 0.5, 0.6, 0.6],
            ]
        )
        with patch.object(text.single, "prefix_advantage", side_effect=list(gains.T) * 3):
            np.testing.assert_array_equal(self.run_case()["preview"], [1, 0, 8, 4] * 3)
        with (
            patch.object(text.single, "prefix_advantage", return_value=np.full(4, np.nan)),
            patch.object(text, "_metrics", side_effect=AssertionError("Scored invalid preview")),
            self.assertRaises(ArithmeticError),
        ):
            self.run_case()

    def test_other_requests_and_supplied_masks_cannot_change_any_one_prediction(self):
        expected = self.run_case()
        queries = self.queries.copy()
        queries[6] = 3
        changed = self.run_case(
            queries=queries, routes=np.zeros(12, dtype=int), lexical=np.ones(12, dtype=int)
        )
        keep = np.arange(12) != 6
        for key in ("metrics", "preview"):
            np.testing.assert_array_equal(changed[key][keep], expected[key][keep])

    def test_invalid_inputs_fail_before_forward(self):
        for bad in (
            dict(support=self.support[:3]),
            dict(support=-self.support),
            dict(queries=self.queries[:, :127]),
            dict(queries=self.queries.astype(float)),
            dict(routes=self.routes[:-1]),
            dict(routes=[3] * 12),
            dict(lexical=[0] * 12),
            dict(lexical=[16] * 12),
            dict(lexical=[True] * 12),
            dict(text_rule={**self.rule, "chosen": "activation"}),
            dict(text_rule={"chosen": "probe"}),
            dict(text_rule={"chosen": "probe", "thresholds": {"probe": np.nan}}),
        ):
            with self.subTest(key=next(iter(bad))), self.assertRaises(ValueError):
                self.run_case(**bad)
        self.assertFalse(self.engine.core.calls)


if __name__ == "__main__":
    unittest.main()
