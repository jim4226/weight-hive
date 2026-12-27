"""Small CPU-only model for testing physical projection edits and restoration."""

import hashlib
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch

from articles import adapt, features, physical

VALID = [1, 3, 6, 8, 11, 12, 16]


class Projection(torch.nn.Module):
    def __init__(self, weight):
        super().__init__()
        self.weight = torch.nn.Parameter(weight, requires_grad=False)

    def forward(self, x):
        return x @ self.weight.T


class Norm(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = torch.linspace(0.5, 1.8, 5, dtype=torch.double)

    def forward(self, r):
        return self.weight * r / torch.sqrt((r * r).mean(dim=-1, keepdim=True) + 1e-6)


class Core(torch.nn.Module):
    def __init__(self, sample, fail_at):
        super().__init__()
        self.proj = Projection(sample(5, 9))
        self.layers = [SimpleNamespace(mlp=SimpleNamespace(down_proj=self.proj))]
        self.norm = Norm()
        self.embedding = sample(19, 9)
        self.skip = sample(19, 5)
        self.calls = []
        self.fail_at = fail_at

    def forward(self, input_ids, use_cache):
        if use_cache or torch.is_grad_enabled():
            raise RuntimeError("Expected independent inference passes")
        key = self.embedding[input_ids]
        hidden = self.norm(self.skip[input_ids] + self.proj(key))
        self.calls.append((input_ids.clone(), self.proj.weight.clone(), hidden.clone()))
        if len(self.calls) == self.fail_at:
            raise RuntimeError("Forced core failure")
        return SimpleNamespace(last_hidden_state=hidden)


class Engine:
    def __init__(self, fail_at=None, *, dtype=torch.double):
        generator = torch.Generator().manual_seed(1604)

        def sample(rows, columns):
            return torch.randn((rows, columns), dtype=torch.double, generator=generator).to(dtype)

        self.core = Core(sample, fail_at)
        self.core.norm.weight = self.core.norm.weight.to(dtype)
        self.weight = self.core.proj.weight
        self.original = self.weight.detach().clone()
        self.dev, self.eps = "cpu", 1e-6
        self.tokenizer = SimpleNamespace(get_vocab=lambda: {str(i): i for i in VALID})
        table = sample(19, 5)
        # Padding would overwhelm both argmax and loss if admitted to softmax.
        table[0, 0], table[2, 0] = 1e5, -1e5
        self.model = SimpleNamespace(lm_head=Projection(table))
        self.inputs = []

        def observe(module, args):
            self.inputs.append(args[0].clone())

        self.model.lm_head.register_forward_pre_hook(observe)

    def pace(self):
        pass

    def restored(self):
        if not torch.equal(self.weight, self.original):
            raise RuntimeError("Original projection changed")
        return True


class ArticlePhysicalTests(unittest.TestCase):
    def setUp(self):
        self.blocks = np.random.default_rng(892).choice(VALID, (4, 4, 128))

    def test_three_arms_use_actual_normalized_states_and_correct_updates(self):
        engine = Engine()
        vocab = features.Vocabulary(engine)
        captured = []

        def capture(*args):
            feat = features.capture(*args)
            captured.append(feat)
            return feat

        with patch.object(physical, "capture", capture):
            report = physical.verify(engine, vocab, self.blocks)
        json.dumps(report, allow_nan=False)
        self.assertEqual(set(report), {"unchanged", "shared", "local"})
        calls = engine.core.calls
        self.assertEqual(
            [tuple(ids.shape) for ids, _, _ in calls],
            [(16, 128), (4, 512), (4, 128)] + [(1, 128)] * 4,
        )
        tokens = torch.as_tensor(self.blocks[:, 2])
        self.assertTrue(torch.equal(calls[2][0], tokens))
        self.assertTrue(torch.equal(torch.cat([c[0] for c in calls[3:]]), tokens))
        # The unchanged arm must reuse capture's normalized short-context states.
        short = calls[0][2].reshape(4, 4, 128, 5)[:, 2]
        states = torch.cat([short, calls[2][2], *[c[2] for c in calls[3:]]])
        self.assertTrue(torch.equal(torch.stack(engine.inputs), states[:, 31:127]))
        self.assertTrue(engine.restored())

        with torch.inference_mode():
            (feat,) = captured
            updates = adapt.at(feat, features.gradients(feat, vocab), 2, "center")
            proposals = [updates.dense(0.003).sum(0), *updates.dense(0.01)]
            for actual, update in zip(calls[2:], proposals, strict=True):
                self.assertTrue(torch.equal(actual[1], engine.original + update))
        changed = [int((w != engine.original).sum()) for _, w, _ in calls[2:]]
        self.assertTrue(all(count > 0 for count in changed))
        self.assertEqual(report["unchanged"]["changed_weights"], [0])
        self.assertEqual(report["shared"]["changed_weights"], changed[:1])
        self.assertEqual(report["local"]["changed_weights"], changed[1:])
        for arm in report.values():
            self.assertEqual(arm["targets"], 4 * 96)
            self.assertEqual(arm["winner_disagreements"], 0)
            self.assertLess(arm["max_abs_loss"], 1e-11)
            self.assertIs(arm["restored"], True)

    def test_float32_mock_replay(self):
        engine = Engine(dtype=torch.float32)
        result = physical.verify(engine, features.Vocabulary(engine), self.blocks)
        self.assertTrue(engine.restored())
        for name, arm in result.items():
            self.assertEqual(arm["winner_disagreements"], 0)
            self.assertLess(arm["max_abs_loss"], 1e-4)
            if name != "unchanged":
                self.assertTrue(all(n > 0 for n in arm["changed_weights"]))

    def test_real_head_disagreement_is_measured(self):
        engine = Engine()
        vocab = features.Vocabulary(engine)

        def intervene(module, args, logits):
            if len(engine.inputs) == 1:
                winner = int(logits[0, vocab.ids].argmax())
                logits[0, VALID[(winner + 1) % len(VALID)]] = 1000

        handle = engine.model.lm_head.register_forward_hook(intervene)
        try:
            result = physical.verify(engine, vocab, self.blocks)
        finally:
            handle.remove()
        self.assertEqual(result["unchanged"]["winner_disagreements"], 1)
        self.assertGreater(result["unchanged"]["max_abs_loss"], 0)
        self.assertEqual(result["shared"]["winner_disagreements"], 0)
        self.assertEqual(result["local"]["winner_disagreements"], 0)
        self.assertTrue(engine.restored())

    def test_restore_on_capture_shared_and_local_failures(self):
        for failed_call in (1, 2, 3, 4, 7):
            engine = Engine(failed_call)
            with (
                self.subTest(call=failed_call),
                self.assertRaisesRegex(RuntimeError, "Forced core"),
            ):
                physical.verify(engine, features.Vocabulary(engine), self.blocks)
            self.assertTrue(engine.restored())
            self.assertFalse(engine.core._forward_hooks)
            self.assertFalse(engine.core.norm._forward_pre_hooks)
            self.assertFalse(engine.core.proj._forward_pre_hooks)
            if failed_call > 2:
                self.assertFalse(torch.equal(engine.core.calls[-1][1], engine.original))

    def test_shape_and_target_alignment(self):
        engine = Engine()
        vocab = features.Vocabulary(engine)
        with self.assertRaisesRegex(ValueError, "four articles"):
            physical.verify(engine, vocab, self.blocks[:3])
        self.assertFalse(engine.core.calls)

        def misaligned(*args):
            result = features.capture(*args)
            result.target[0, 2, 0] = (result.target[0, 2, 0] + 1) % len(VALID)
            return result

        with (
            patch.object(physical, "capture", misaligned),
            self.assertRaisesRegex(ValueError, "targets"),
        ):
            physical.verify(engine, vocab, self.blocks)
        self.assertTrue(engine.restored())


class CommandTests(unittest.TestCase):
    def setUp(self):
        folder = Path(self.enterContext(TemporaryDirectory()))
        self.args = SimpleNamespace(
            lock=folder / "lock.json",
            assets=folder,
            device="cpu",
            pause=0,
            out=folder / "replay" / "physical.json",
        )
        self.args.lock.write_bytes(b"synthetic decision record")

    def test_missing_permission_stops_before_model_or_selection(self):
        def refuse(path):
            raise ValueError("Wrong lock")

        study = SimpleNamespace(verify_lock=refuse)
        with (
            patch.dict(sys.modules, {"articles.study": study}),
            patch.object(physical, "Machine") as machine,
            patch.object(physical.source, "select") as select,
            self.assertRaisesRegex(ValueError, "Wrong lock"),
        ):
            physical.main(self.args)
        machine.assert_not_called()
        select.assert_not_called()
        self.assertFalse(self.args.out.exists())

    def test_first_two_groups_after_lock_with_one_engine(self):
        events = []
        study = SimpleNamespace(verify_lock=lambda path: events.append(("lock", path)))
        model = Engine()
        vocab = features.Vocabulary(model)

        def select(tokenizer):
            self.assertIs(tokenizer, model.tokenizer)
            events.append("select")
            # Synthetic article ordinals, never passed to a model.
            x = np.broadcast_to(np.arange(384)[:, None, None], (384, 4, 128))
            return None, x, 448

        def verify(engine, table, blocks):
            self.assertIs(engine, model)
            self.assertIs(table, vocab)
            events.append(blocks[:, 0, 0].tolist())
            return {"synthetic": True}

        with (
            patch.dict(sys.modules, {"articles.study": study}),
            patch.object(physical, "Machine", return_value=model) as machine,
            patch.object(physical, "Vocabulary", return_value=vocab) as vocabulary,
            patch.object(physical.source, "select", select),
            patch.object(physical, "verify", verify),
            patch("builtins.print"),
        ):
            physical.main(self.args)
            with self.assertRaises(ValueError):
                physical.main(self.args)
        machine.assert_called_once()
        vocabulary.assert_called_once_with(model)
        self.assertEqual(events, [("lock", self.args.lock), "select", [0, 1, 2, 3], [4, 5, 6, 7]])
        report = json.loads(self.args.out.read_bytes())
        self.assertEqual(report["lock"], hashlib.sha256(self.args.lock.read_bytes()).hexdigest())
        self.assertEqual(report["block"], 2)
        self.assertEqual(report["strengths"], {"local": 0.01, "shared": 0.003})
        self.assertEqual(report["groups"], [{"synthetic": True}] * 2)


if __name__ == "__main__":
    unittest.main()
