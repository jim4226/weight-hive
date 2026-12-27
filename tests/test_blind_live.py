"""Batch-one CPU tests using synthetic streams and a tiny causal projection."""

import json
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch

from articles import adapt, features
from blind import engine as path, gate, live


class Projection(torch.nn.Module):
    def __init__(self, matrix):
        super().__init__()
        self.weight = torch.nn.Parameter(matrix, requires_grad=False)

    def forward(self, x):
        return x @ self.weight.T


class Core(torch.nn.Module):
    """Its additive attention state makes a restarted prompt detectably different."""

    def __init__(self, rng, fail):
        super().__init__()
        self.emb = torch.randint(-4, 5, (16, 7), generator=rng).double()
        self.skip = torch.randn((16, 5), generator=rng, dtype=torch.double)
        self.projection = Projection(torch.randn((5, 7), generator=rng, dtype=torch.double))
        self.layers = [SimpleNamespace(mlp=SimpleNamespace(down_proj=self.projection))]
        self.original = self.projection.weight.detach().clone()
        self.norm = torch.nn.Identity()
        self.norm.weight = torch.linspace(0.5, 1.5, 5, dtype=torch.double)
        self.fail, self.calls = fail, []

    def forward(self, input_ids, use_cache=False, past_key_values=None):
        edited = not torch.equal(self.projection.weight, self.original)
        self.calls.append((input_ids.shape, past_key_values is not None, edited))
        if self.fail and edited:
            raise RuntimeError("Synthetic merged failure")
        token = self.emb[input_ids]
        running = token.cumsum(1)
        if past_key_values is not None:
            running = running + past_key_values
        h = self.norm(self.skip[input_ids] + self.projection(token + running / 64))
        return SimpleNamespace(
            last_hidden_state=h, past_key_values=running[:, -1:].clone() if use_cache else None
        )


class Engine:
    def __init__(self, fail=False):
        rng = torch.Generator().manual_seed(291)
        self.core = Core(rng, fail)
        self.original, self.weight = self.core.original, self.core.projection.weight
        self.tokenizer = SimpleNamespace(get_vocab=lambda: {str(i): i for i in range(1, 14)})
        self.model = SimpleNamespace(
            lm_head=Projection(torch.randn((16, 5), generator=rng, dtype=torch.double))
        )
        self.dev, self.eps, self.pauses = torch.device("cpu"), 1e-6, 0

    def pace(self):
        self.pauses += 1

    def restored(self):
        if not torch.equal(self.original, self.weight):
            raise RuntimeError("Projection still changed")
        return True


def policy(name):
    result = dict(chosen=name, thresholds=dict(lexical=0.5, activation=0.5, probe=0.0))
    for key, width in gate.RIDGES.items():
        result[key] = dict(
            center=[0.0] * width,
            scale=[1.0] * width,
            weights=[1.0] + [0.0] * (width - 1),
            intercept=-0.5,
        )
    return result


class LiveTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(717)
        self.pairs = rng.integers(1, 6, size=(4, 2, 4, 128))
        self.pairs[:, 1] += 7
        self.engine = Engine()
        self.vocab = features.Vocabulary(self.engine)
        self.model = dict(weights=policy("lexical"), text=policy("full"))

    def test_complete_measurement_and_reversible_merge(self):
        report = live.benchmark(self.engine, self.vocab, self.pairs, self.model, rounds=2)
        json.dumps(report, allow_nan=False)
        self.assertEqual((report["pairs"], report["requests"], report["targets"]), (4, 16, 1536))
        self.assertTrue(self.engine.restored())
        self.assertEqual(self.engine.pauses, 4 * (1 + 6 + 1))
        edited = [n for n, cached, changed in self.engine.core.calls if changed]
        self.assertEqual(edited, [(1, 127)] * (4 * (1 + 2 * 4)))
        self.assertEqual(len(report["setup"]), 4)
        for item in report["setup"]:
            self.assertIs(item["restored"], True)
            self.assertGreater(item["changed_weights"], 0)
            self.assertEqual(item["bytes"]["text"], 256 * 8)
            self.assertEqual(item["bytes"]["delta"], 192 * (7 + 5) * 8)
            for stage in ("enroll_ns", "install_ns", "restore_ns", "store_text_ns"):
                self.assertGreater(item[stage], 0)
        calls = dict(leave=0, write=0, factorized=16, blind=8, text=16, blind_text=8)
        self.assertEqual(set(report["methods"]), set(calls))
        for name, row in report["methods"].items():
            self.assertEqual(row["calls"], calls[name])
            self.assertEqual(row["probes"], 16 if name == "blind_text" else 0)
            self.assertIsNone(row["peak_extra_bytes"])
            self.assertEqual(len(row["round_ns"]), 2)
            self.assertGreater(min(row["round_ns"]), 0)
            self.assertGreater(row["p50_ns"], 0)
            self.assertGreater(row["nll_sum"], 0)
            self.assertTrue(0 <= row["correct"] <= report["targets"])
        for row in report["checks"].values():
            self.assertEqual(row.get("decision_disagreements", 0), 0)
            self.assertEqual(row["winner_disagreements"], 0)
            self.assertLess(row["max_abs_loss"], 1e-11)
        self.assertFalse(self.engine.core.norm._forward_pre_hooks)
        self.assertFalse(self.engine.core.projection._forward_pre_hooks)

    def test_duration_accounting_excludes_warmups_and_setup(self):
        # Each pair has four setup intervals, one warmup per method and
        # four rounds of four measured requests per method.
        groups = np.repeat(np.arange(4), 4)
        x = np.zeros((len(groups), 6))
        x[:, 0] = np.tile([0.0, 1.0, 0.0, 1.0], 4)
        fitted = gate.fit(x, 2 * x[:, 0] - 1, groups)
        model = dict(weights=fitted, text=fitted)
        with patch.object(live, "perf_counter_ns", side_effect=range(0, 100000, 31)) as clock:
            with patch.object(live, "_request", wraps=live._request) as observed:
                report = live.benchmark(self.engine, self.vocab, self.pairs, model, rounds=4)
        self.assertEqual(observed.call_count, 4 * 6 * (1 + 4 * 4))
        self.assertEqual(clock.call_count, 2 * 4 * (4 + 6 * 4 * 4))
        self.assertEqual(self.engine.pauses, 4 * (1 + 6 * 2 + 1))
        for row in report["methods"].values():
            self.assertEqual(row["p50_ns"], 31.0)
            self.assertEqual(row["round_ns"], [31 * 16] * 4)
        self.assertEqual(report["methods"]["factorized"]["calls"], 16)
        for row in report["setup"]:
            for key in ("store_text_ns", "enroll_ns", "install_ns", "restore_ns"):
                self.assertEqual(row[key], 31)

    @torch.inference_mode()
    def test_every_gate_matches_the_independent_batched_reference(self):
        support, queries, _ = path.anonymize(self.pairs[0], np.random.default_rng(52))
        engine, vocab = self.engine, self.vocab
        tool = path.enroll(engine, vocab, support)
        x = path.preview(engine, vocab, tool, queries[:, :32].copy())
        ids = path.tokens(queries, engine.dev, 128)
        y = vocab.indices(ids[:, 32:])
        r, z = features.extract(engine.core, ids)
        short = r[:, 31:127]
        states = dict(
            leave=short,
            weights=short + path.STEP * tool.alter(z[:, 31:127]),
            text=path.prepend(engine, tool, ids)[:, 31:127],
        )
        forecasts = {key: adapt.measures(data, y, vocab) for key, data in states.items()}
        for mode, kind in live.ROUTED.items():
            for name in gate.CONDITIONAL:
                model = policy(name)
                decisions = gate.predict(model, x[kind])["chosen"]
                for i, use in enumerate(decisions):
                    with self.subTest(mode=mode, gate=name, request=i):
                        engine.core.calls.clear()
                        row = live._request(
                            engine, vocab, tool, {kind: model}, mode, queries[i : i + 1]
                        )
                        self.assertEqual(row["call"], use)
                        self.assertEqual(row["probe"], name in ("probe", "full"))
                        loss, top = forecasts[kind if use else "leave"]
                        np.testing.assert_array_equal(row["top"][0], top[i].numpy())
                        np.testing.assert_allclose(row["loss"][0], loss[i].numpy(), atol=1e-12)
                        requests = engine.core.calls
                        self.assertTrue(all(n[0] == 1 for n, _, _ in requests))
                        if name == "lexical":
                            self.assertEqual(len(requests), 1)
                        else:
                            self.assertEqual(requests[0][0], (1, 32))
                        replay = kind == "text" and use
                        cached = name != "lexical" and (not replay or row["probe"])
                        self.assertEqual(requests[-1][1], cached)
                        self.assertEqual(
                            requests[-1][0][1], 95 if cached else 383 if replay else 127
                        )

    @torch.inference_mode()
    def test_only_detached_prefix_reaches_the_router(self):
        support = self.pairs[0, 0, :2]
        tool = path.enroll(self.engine, self.vocab, support)
        query = self.pairs[0, 0, 2:3].copy()
        seen = []
        original = live._route

        def spy(*args):
            prefix = args[-1]
            self.assertEqual(prefix.shape, (1, 32))
            self.assertFalse(np.shares_memory(query, prefix))
            seen.append(prefix.copy())
            return original(*args)

        answers = []
        with patch.object(live, "_route", spy):
            for suffix in (1, 10):
                query[:, 32:] = suffix
                answers.append(
                    live._request(self.engine, self.vocab, tool, self.model, "blind_text", query)
                )
        np.testing.assert_array_equal(*seen)
        self.assertEqual(answers[0]["call"], answers[1]["call"])
        self.assertFalse(np.array_equal(answers[0]["loss"], answers[1]["loss"]))

    @torch.inference_mode()
    def test_constant_policy_does_not_probe(self):
        tool = path.enroll(self.engine, self.vocab, self.pairs[0, 0, :2])
        query = self.pairs[0, 0, 2:3]
        for value in ("never", "always"):
            model = policy("probe")
            model["thresholds"]["probe"] = value
            self.engine.core.calls.clear()
            with patch.object(
                path, "prefix_advantage", side_effect=AssertionError("Unexpected probe")
            ):
                result = live._request(
                    self.engine, self.vocab, tool, {"weights": model}, "blind", query
                )
            self.assertEqual(result["call"], value == "always")
            self.assertFalse(result["probe"])
            self.assertEqual(len(self.engine.core.calls), 1)

    def test_physical_failure_restores_original_weight(self):
        engine = Engine(fail=True)
        with self.assertRaisesRegex(RuntimeError, "Synthetic merged failure"):
            live.benchmark(engine, features.Vocabulary(engine), self.pairs, self.model, rounds=1)
        self.assertTrue(engine.restored())
        self.assertFalse(engine.core.norm._forward_pre_hooks)
        self.assertFalse(engine.core.projection._forward_pre_hooks)

    def test_reject_malformed_input_before_timing(self):
        for bad, rounds in (
            (self.pairs[:3], 1),
            (self.pairs, 0),
            (-self.pairs, 1),
            (self.pairs.astype(float), 1),
            (self.pairs, True),
        ):
            with self.assertRaises(ValueError):
                live.benchmark(self.engine, self.vocab, bad, self.model, rounds=rounds)
        self.assertFalse(self.engine.core.calls)


if __name__ == "__main__":
    unittest.main()
