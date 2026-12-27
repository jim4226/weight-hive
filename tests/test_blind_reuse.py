"""CPU-only checks with a tiny random Qwen2. No checkpoint or article data."""

import json
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch
from transformers import Qwen2Config, Qwen2ForCausalLM

from articles import adapt, features
from blind import engine as path, live, reuse


def tiny():
    config = Qwen2Config(vocab_size=41, hidden_size=16, intermediate_size=48,
                         num_hidden_layers=2, num_attention_heads=2, num_key_value_heads=1,
                         max_position_embeddings=512, sliding_window=None)
    config._attn_implementation = "sdpa"
    with torch.random.fork_rng(devices=[]), torch.device("cpu"):
        torch.random.default_generator.manual_seed(1832)
        model = Qwen2ForCausalLM(config).eval().requires_grad_(False)
    weight = model.model.layers[-1].mlp.down_proj.weight
    original = weight.clone()
    tokenizer = SimpleNamespace(get_vocab=lambda: {str(k): k for k in range(41)})
    return SimpleNamespace(model=model, core=model.model, dev=torch.device("cpu"),
                           eps=config.rms_norm_eps, tokenizer=tokenizer, pace=lambda: None,
                           restored=lambda: torch.equal(weight, original))


def policy(name="probe"):
    rule = dict(chosen=name, thresholds=dict(lexical=0.25, activation=0.25, probe=0.0))
    for k, d in (("ridge", 5), ("full", 6)):
        rule[k] = dict(center=[0] * d, scale=[1] * d, weights=[1] + [0] * (d - 1), intercept=-0.25)
    return {"text": rule}


class ReuseTests(unittest.TestCase):
    def setUp(self):
        self.engine = tiny()
        self.vocab = features.Vocabulary(self.engine)
        self.pairs = np.random.default_rng(77).integers(0, 41, (4, 2, 4, 128))

    def test_full_schedule_counts_and_pairwise_agreement(self):
        now, order, pauses = [0], [], []
        request = reuse._request

        def clock(_):
            now[0] += 100
            return now[0]

        def measured(engine, vocab, tool, model, history, mode, query):
            order.append(mode)
            now[0] += {"cached_text": 150, "cached_blind_text": 250}.get(mode, 200)
            return request(engine, vocab, tool, model, history, mode, query)

        def pace():
            pauses.append(len(order))
            now[0] += 10000

        self.engine.pace = pace
        original = self.pairs.copy()
        with patch.object(live, "_clock", clock), patch.object(reuse, "_request", measured):
            result = reuse.benchmark(self.engine, self.vocab, self.pairs, policy())
        json.dumps(result, allow_nan=False)
        np.testing.assert_array_equal(self.pairs, original)
        self.assertTrue(self.engine.restored())
        self.assertEqual((result["requests"], result["targets"]), (16, 1536))
        self.assertEqual(len(order), 4 * 4 * 13)
        self.assertEqual(len(pauses), 4 * (1 + 4 * (1 + 1 + 3)))
        self.assertLessEqual(max(b - a for a, b in zip(pauses, pauses[1:])), 4)
        a = reuse.MODES
        b = a[2:] + a[:2]
        self.assertEqual(tuple(order[::13]), a + a[::-1] + b + b[::-1])
        for setup in result["setup"]:
            self.assertEqual(setup["cache_bytes"], 2 * 2 * 256 * 8 * 4)
            self.assertEqual(setup["cache_ns"], 100)
            self.assertIs(setup["cache_unchanged"], True)
        for key, stats in result["methods"].items():
            ns = {"cached_text": 250, "cached_blind_text": 350}.get(key, 300)
            self.assertEqual(stats["round_ns"], [16 * ns] * 3)
            self.assertEqual(stats["p50_ns"], ns)
            self.assertEqual(stats["probes"], 16 if "blind" in key else 0)
            self.assertIsNone(stats["peak_extra_bytes"])
            self.assertGreater(stats["nll_sum"], 0)
            if "blind" in key:
                self.assertTrue(0 < stats["calls"] < 16)
            else:
                self.assertEqual(stats["calls"], 16)
        self.assertEqual(result["methods"]["cached_text"]["break_even_requests"], 2)
        self.assertIsNone(result["methods"]["cached_blind_text"]["break_even_requests"])
        self.assertEqual(result["preview_disagreements"], dict(blind_text=0, cached_blind_text=0))
        for key, record in result["checks"].items():
            self.assertEqual(record["requests"], 128 if key == "repeats" else 16)
            for field in ("decision_disagreements", "probe_disagreements", "winner_disagreements"):
                self.assertEqual(record[field], 0)
            self.assertLess(record["max_abs_loss"], 1e-5)

    @torch.inference_mode()
    def test_attention_is_private_for_dynamic_and_legacy_caches(self):
        text = torch.arange(256)[None, :] % 41
        _, _, dynamic = live._cached(self.engine.core, text, False)
        for source in (dynamic, dynamic.to_legacy_cache()):
            history = reuse.Enrollment(source)
            before = history.data.view(torch.uint8).clone()
            branch = history.branch()
            branch[0][0].zero_()
            self.assertTrue(torch.equal(history.branch()[0][0], source[0][0]))
            history.check(before)
            if source is dynamic:
                live._cached(self.engine.core, text[:, :32], False, branch)
                self.assertEqual(branch.get_seq_length(), 288)
                self.assertEqual(history.branch().get_seq_length(), 256)
                self.assertEqual(source.get_seq_length(), 256)
            history.check(before)
            history.data.view(torch.uint8).flatten()[0] ^= 1
            with self.assertRaisesRegex(RuntimeError, "attention state changed"):
                history.check(before)

    @torch.inference_mode()
    def test_probe_is_prefix_only_and_alignment_matches_full_replay(self):
        engine, vocab = self.engine, self.vocab
        support, queries, _ = path.anonymize(self.pairs[0], np.random.default_rng(live.SEED))
        tool, history, _ = reuse._prepare(engine, support, engine.dev)
        query = queries[:1].copy()
        route = reuse._route
        seen, calls = [], []

        def capture(*args):
            prefix = args[-1]
            self.assertEqual(prefix.shape, (1, 32))
            self.assertFalse(np.shares_memory(prefix, query))
            seen.append(prefix.copy())
            return route(*args)

        def trace(module, args, kwargs):
            past = kwargs.get("past_key_values")
            calls.append((kwargs["input_ids"].shape[1], past.get_seq_length() if past else 0))

        for take in (True, False):
            model = policy()
            model["text"]["thresholds"]["probe"] = -100.0 if take else 100.0
            for value in (1, 2):
                query[:, 32:] = value
                calls.clear()
                hook = engine.core.register_forward_pre_hook(trace, with_kwargs=True)
                try:
                    with patch.object(reuse, "_route", capture):
                        result = reuse._request(engine, vocab, tool, model, history,
                                                "cached_blind_text", query)
                finally:
                    hook.remove()
                self.assertEqual(calls, [(32, 0), (32, 256), (95, 288 if take else 32)])
                self.assertIs(result["call"], take)
                ids = torch.as_tensor(query)
                raw = path.prepend(engine, tool, ids) if take else features.extract(
                    engine.core, ids, keys=False)[0]
                loss, top = adapt.measures(raw[:, 31:127], vocab.indices(ids[:, 32:]), vocab)
                np.testing.assert_array_equal(result["top"], top.numpy())
                np.testing.assert_allclose(result["loss"], loss.numpy(), atol=2e-6)
        for prefix in seen:
            np.testing.assert_array_equal(prefix, query[:, :32])

    @torch.inference_mode()
    def test_no_probe_and_full_rules_match_original(self):
        support, queries, _ = path.anonymize(self.pairs[0], np.random.default_rng(17))
        tool, history, _ = reuse._prepare(self.engine, support, self.engine.dev)
        for name in ("lexical", "activation", "ridge", "full", "always", "never"):
            rule = policy(name)
            if name in ("always", "never"):
                rule = policy()
                rule["text"]["thresholds"]["probe"] = name
            a = reuse._request(self.engine, self.vocab, tool, rule, history, "cached_blind_text", queries[:1])
            b = live._request(self.engine, self.vocab, tool, rule, "blind_text", queries[:1])
            self.assertEqual(a["call"], b["call"])
            self.assertEqual(a["probe"], name == "full")
            np.testing.assert_array_equal(a["top"], b["top"])
            np.testing.assert_allclose(a["loss"], b["loss"], atol=2e-6)

    def test_invalid_inputs(self):
        for bad in (None, (), ((torch.ones(1, 1, 255, 8), torch.ones(1, 1, 255, 8)),)):
            with self.assertRaises(ValueError):
                reuse.Enrollment(bad)
        for pairs, rounds in ((self.pairs[:3], 1), (-self.pairs, 1), (self.pairs, True), (self.pairs, 0)):
            with self.assertRaises(ValueError):
                reuse.benchmark(self.engine, self.vocab, pairs, policy(), rounds=rounds)
        self.engine.restored = lambda: False
        with self.assertRaises(RuntimeError):
            reuse.benchmark(self.engine, self.vocab, self.pairs, policy())


if __name__ == "__main__":
    unittest.main()
