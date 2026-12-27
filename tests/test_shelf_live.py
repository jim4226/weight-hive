"""Tiny random CPU model with padded vocabulary and observable parameter writes."""

import json
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch

from articles import adapt, features
from shelf import live


VALID = np.arange(1, 25, 2, dtype=np.int64)
STEP = 0.003


class Projection(torch.nn.Module):
    def __init__(self, weight):
        super().__init__()
        self.weight = torch.nn.Parameter(weight, requires_grad=False)

    def forward(self, x):
        return x @ self.weight.T


class Norm(torch.nn.Module):
    def __init__(self, dtype):
        super().__init__()
        self.weight = torch.linspace(0.6, 1.4, 5, dtype=dtype)

    def forward(self, r):
        return self.weight * r / (r.square().mean(-1, keepdim=True) + 1e-6).sqrt()


class Core(torch.nn.Module):
    def __init__(self, sample, dtype):
        super().__init__()
        self.down = Projection(sample(5, 6))
        self.layers = [SimpleNamespace(mlp=SimpleNamespace(down_proj=self.down))]
        self.norm = Norm(dtype)
        self.inputs = sample(25, 6)
        self.skip = sample(25, 5)
        self.trace = []
        self.fail_at = None

    def forward(self, input_ids, use_cache):
        if use_cache or not torch.is_inference_mode_enabled():
            raise AssertionError("Expected independent inference")
        self.trace.append((input_ids.clone(), self.down.weight.clone()))
        if self.fail_at == len(self.trace):
            raise RuntimeError("Forced replay failure")
        r = self.skip[input_ids] + self.down(self.inputs[input_ids])
        return SimpleNamespace(last_hidden_state=self.norm(r))


class Engine:
    def __init__(self, dtype=torch.double):
        rng = torch.Generator().manual_seed(326)

        def sample(*shape):
            return torch.randn(shape, dtype=dtype, generator=rng)

        self.core = Core(sample, dtype)
        self.weight = self.core.down.weight
        self.original = self.weight.detach().clone()
        self.tokenizer = SimpleNamespace(get_vocab=lambda: {str(i): int(i) for i in VALID})
        self.dev, self.eps, self.pauses = "cpu", 1e-6, 0
        table = sample(25, 5)
        table[0, 0], table[2, 0] = 1e5, -1e5
        self.model = SimpleNamespace(lm_head=Projection(table))
        self.head_calls = []
        self.model.lm_head.register_forward_pre_hook(
            lambda module, args: self.head_calls.append(tuple(args[0].shape))
        )
        self.update = adapt.Updates(4 * sample(4, 11, 6), 4 * sample(4, 11, 5))

    def restored(self):
        return torch.equal(self.weight, self.original)

    def pace(self):
        self.pauses += 1


class ShelfLiveTests(unittest.TestCase):
    def setUp(self):
        self.engine = Engine()
        self.queries = np.random.default_rng(351).choice(VALID, (12, 128))
        self.queries[:, 0] = VALID
        self.routes = np.array([1, 0, 2, 4, 8, 8, 0, 1, 2, 4, 1, 0], dtype=np.int64)

    def run_check(self, **changes):
        engine = self.engine
        args = dict(
            engine=engine,
            vocab=features.Vocabulary(engine),
            update=engine.update,
            queries=self.queries,
            mask=5,
            routing=self.routes,
            step=STEP,
        )
        return live.check(**{**args, **changes})

    def test_every_physical_row_has_the_right_projection_and_readout(self):
        report = self.run_check()
        json.dumps(report, allow_nan=False)
        self.assertEqual(set(report), {"chosen", "write", "tools"})
        engine = self.engine
        self.assertTrue(engine.restored())
        self.assertGreater(engine.pauses, 3)
        self.assertEqual(engine.head_calls, [(96, 5)] * 36)
        self.assertEqual(report["tools"]["effective_tools"], 4)
        self.assertLess(report["tools"]["max_abs_effect_error"], 1e-11)
        trace = iter(engine.core.trace)
        for _ in range(3):
            ids, weight = next(trace)
            self.assertEqual(tuple(ids.shape), (4, 128))
            self.assertTrue(torch.equal(weight, engine.original))

        dense = engine.update.dense(STEP)
        vocab = features.Vocabulary(engine)
        for name, mask, calls in (("chosen", 5, 4), ("write", 15, 0), ("tools", 0, 9)):
            result = report[name]
            self.assertEqual(result["mask"], mask)
            self.assertEqual(result["targets"], 1152)
            self.assertEqual(result["calls"], calls)
            self.assertIs(result["restored"], True)
            self.assertEqual(result["winner_disagreements"], 0)
            self.assertLess(result["max_abs_loss"], 1e-11)
            seen = set()
            correct, nll = 0, 0.0
            while len(seen) < 12:
                batch, weight = next(trace)
                self.assertLessEqual(len(batch), 4)
                for ids in batch:
                    row = (int(ids[0]) - 1) // 2
                    self.assertNotIn(row, seen)
                    seen.add(row)
                    np.testing.assert_array_equal(ids.numpy(), self.queries[row])
                    subset = mask | int(self.routes[row])
                    expected = engine.original.clone()
                    for j in range(4):
                        if (1 << j) & subset:
                            expected += dense[j]
                    torch.testing.assert_close(weight, expected, atol=1e-14, rtol=0)
                    x = ids[31:127]
                    r = engine.core.skip[x] + engine.core.inputs[x] @ expected.T
                    h = engine.core.norm(r)
                    logits = h @ engine.model.lm_head.weight[vocab.ids].T
                    logp = logits.log_softmax(-1)
                    y = vocab.indices(ids[32:])
                    correct += int((logp.argmax(1) == y).sum())
                    nll -= float(logp[torch.arange(96), y].sum())
            self.assertEqual(result["correct"], correct)
            self.assertAlmostEqual(result["nll_sum"], nll, places=9)
        self.assertIsNone(next(trace, None))

    def test_disabled_choice_and_duplicate_controls_in_float32(self):
        for mask in (-1, 0, 15):
            self.engine = Engine(torch.float32)
            result = self.run_check(mask=mask)
            self.assertEqual(result["chosen"]["calls"], 9 if mask == 0 else 0)
            self.assertEqual(len(self.engine.head_calls), 36 if mask == -1 else 24)
            if mask == -1:
                for _, weight in self.engine.core.trace[3:6]:
                    self.assertTrue(torch.equal(weight, self.engine.original))
            for mode in result.values():
                self.assertLess(mode["max_abs_loss"], 1e-4)
                self.assertEqual(mode["winner_disagreements"], 0)
            self.assertTrue(self.engine.restored())

    def test_inactive_route_still_checks_every_tool_and_detects_bad_dense_delta(self):
        routes = np.zeros(12, dtype=np.int64)
        result = self.run_check(mask=-1, routing=routes)
        self.assertEqual(result["tools"]["calls"], 0)
        self.assertEqual(result["tools"]["effective_tools"], 4)
        self.assertLess(result["tools"]["max_abs_effect_error"], 1e-11)
        dense = self.engine.update.dense(STEP)
        dense[3].zero_()
        with patch.object(self.engine.update, "dense", return_value=dense):
            failed = self.run_check(mask=-1, routing=routes)
        self.assertEqual(failed["tools"]["effective_tools"], 3)
        self.assertGreater(failed["tools"]["max_abs_effect_error"], 0.01)
        self.assertLess(failed["tools"]["max_abs_loss"], 1e-11)
        self.assertGreater(failed["write"]["max_abs_loss"], 0.01)
        self.assertTrue(self.engine.restored())

    def test_real_head_difference_is_reported(self):
        def disturb(module, args, result):
            if len(self.engine.head_calls) == 1:
                best = int(result[0, VALID].argmax())
                result[0, VALID[(best + 1) % len(VALID)]] = 1000

        handle = self.engine.model.lm_head.register_forward_hook(disturb)
        try:
            result = self.run_check()
        finally:
            handle.remove()
        self.assertEqual(result["chosen"]["winner_disagreements"], 1)
        self.assertGreater(result["chosen"]["max_abs_loss"], 0.01)
        self.assertEqual(result["write"]["winner_disagreements"], 0)
        self.assertTrue(self.engine.restored())

    def test_exact_restoration_on_failure_in_original_shared_local_and_nested_paths(self):
        for mask, fail in ((5, 1), (15, 4), (0, 4), (5, 4)):
            self.engine = Engine()
            self.engine.core.fail_at = fail
            with self.subTest(mask=mask, fail=fail), self.assertRaisesRegex(RuntimeError, "Forced"):
                self.run_check(mask=mask, routing=[2] * 12)
            self.assertTrue(self.engine.restored())
            self.assertFalse(self.engine.core.norm._forward_pre_hooks)
            self.assertFalse(self.engine.core.down._forward_pre_hooks)
            if fail == 4:
                self.assertFalse(torch.equal(self.engine.original, self.engine.core.trace[-1][1]))

    def test_reject_invalid_requests_routes_and_deltas(self):
        for bad in (
            dict(mask=-2),
            dict(mask=16),
            dict(mask=True),
            dict(queries=self.queries[:-1]),
            dict(queries=self.queries.astype(float)),
            dict(queries=-self.queries),
            dict(routing=self.routes[:-1]),
            dict(routing=[3] * 12),
            dict(step=0),
            dict(step=np.nan),
        ):
            with self.subTest(key=next(iter(bad))), self.assertRaises(ValueError):
                self.run_check(**bad)
        self.engine.update.key[1, 0, 1] = np.nan
        with self.assertRaises(ValueError):
            self.run_check()
        self.assertFalse(self.engine.core.trace)
        self.assertTrue(self.engine.restored())


if __name__ == "__main__":
    unittest.main()
