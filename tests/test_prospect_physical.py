"""Synthetic CPU replay of the complete first trajectory and rollback on failure."""

from hashlib import shake_256
from types import SimpleNamespace
import unittest

import numpy as np
import torch

from hive.online_data import FeatureReader
from prospect import capture, decide, edit, physical, plan, predict, tasks


class ToyCore(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.proj = torch.nn.Linear(14, 12, bias=False)
        self.layers = [SimpleNamespace(mlp=SimpleNamespace(down_proj=self.proj))]
        self.norm = torch.nn.RMSNorm(12, eps=1e-6)

    def forward(self, inputs, use_cache=False):
        h = self.proj(inputs[:, :, :14]) + inputs[:, :, 14:]
        return SimpleNamespace(last_hidden_state=self.norm(h))


class ToyMachine:
    def __init__(self):
        self.torch = torch
        self.dev = torch.device("cpu")
        self.eps = 1e-6
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(77)
            self.core = ToyCore().eval().requires_grad_(False)
            self.outputs = torch.randn(2, 12)
            self.digit_outputs = torch.randn(3, 12)
        self.weight = self.core.proj.weight
        self.original = self.weight.detach().clone()
        self.d = (self.outputs[1].double() - self.outputs[0].double()).numpy()

    def encode(self, prompts):
        raw = b"".join(shake_256(p.encode()).digest(26) for p in prompts)
        rows = np.frombuffer(raw, dtype=np.uint8).astype(np.float32).reshape(-1, 1, 26)
        return dict(inputs=torch.from_numpy(rows / 128 - 1))

    def restored(self):
        if not torch.equal(self.original, self.weight):
            raise RuntimeError("Toy model was not restored")
        return True


class PhysicalTests(unittest.TestCase):
    @torch.inference_mode()
    def test_unlabeled_offsets_and_disagreement_accounting(self):
        m = ToyMachine()
        unit = dict(instruction="Toy", options=["first", "second"], text=list(map(str, range(96))))
        prompts = [capture.prompt(unit, k, 0) for k in range(96)]
        with FeatureReader(m.core) as reader:
            obs = reader(m.encode(prompts))
        values = dict(z=np.stack([obs.z] * 2), r=np.stack([obs.residual] * 2), d=m.d, eps=m.eps)
        src = SimpleNamespace(read=lambda i: values)
        sample = physical.probes(src, m, [unit] * 60, 0)[plan.STUDY[0]]
        self.assertEqual(sample.prompts, tuple(prompts[k] for k in (48, 61, 74, 87)))
        record = (sample.r @ m.d > 0).astype(np.uint8)
        record[0] ^= 1
        stats = physical.Answers()
        stats.compare(decide.Voter(m), np.zeros(14), None, sample, 0, record)
        self.assertEqual(stats.disagreements, 0)
        self.assertEqual(stats.archived_disagreements, 1)
        self.assertEqual(stats.replay_disagreements, 1)

    def test_exception_restores(self):
        m = ToyMachine()
        log = dict(installs=0, restores=0, changed_installs=0, max_changed_weights=0)
        with self.assertRaisesRegex(RuntimeError, "interruption"):
            with physical.installed(decide.Voter(m), np.ones(14), None, log):
                self.assertFalse(torch.equal(m.weight, m.original))
                raise RuntimeError("interruption")
        self.assertTrue(m.restored())
        self.assertEqual(log["restores"], 1)

    @torch.inference_mode()
    def test_all_steps_and_checkpoints(self):
        m = ToyMachine()
        rng = np.random.default_rng(14)
        voter = decide.Voter(m)
        panel, order = plan.schedule(0, 0)
        x, y, q, samples = {}, {}, {}, {}
        for i in plan.STUDY:
            x[i] = edit.Views(rng.normal(size=(2, 48, 14)), rng.normal(size=(2, 48)))
            y[i] = rng.integers(2, size=48)
            prompts = [f"toy {i} row {k}" for k in range(96)]
            with FeatureReader(m.core) as reader:
                obs = reader(m.encode(prompts))
            z, r = obs.z.reshape(2, 48, -1), obs.residual.reshape(2, 48, -1)
            q[i] = edit.convert(dict(z=z, r=r, d=m.d, eps=m.eps))
            samples[i] = physical.Probe(
                tuple(prompts[k] for k in physical.ROWS),
                z[0, physical.ROWS].astype(float),
                r[0, physical.ROWS].astype(float),
            )
        norm = float(m.weight.double().norm())
        data = predict.episode(0, 0, 0, panel, order, x, y, q, 2.0, 0.01 * norm, voter, True)
        self.assertTrue(np.any(data["policy_weights"]))
        for tag in physical.TAGS:
            with self.subTest(policy=tag):
                log = physical.replay(tag, decide.Voter(m), data, samples, panel, order, 0, norm)
                tasks.serialize(log)
                self.assertTrue(m.restored())
                self.assertEqual(log["installs"], log["restores"])
                self.assertEqual(log["installs"], 44 * 3 + 5)
                self.assertGreater(log["changed_installs"], 0)
                self.assertGreater(log["clone_returns"], 0)
                votes = log["votes"]
                self.assertEqual(votes["decisions"], 44)
                self.assertEqual(votes["digit_logits"], 44 * 12 * 3)
                self.assertEqual(votes["suggestion_disagreements"], 0)
                self.assertEqual(votes["deployment_disagreements"], 0)
                self.assertEqual(votes["replay_disagreements"], 0)
                if tag == "student":
                    self.assertLess(log["max_policy_state_error"], 1e-10)
                self.assertLess(max(votes["max_observed_error"], votes["max_neutral_error"]), 1e-4)
                for k, summary in log["answers"].items():
                    self.assertEqual(summary["rows"], 55 if k == "panel" else 176)
                    self.assertEqual(summary["disagreements"], 0)
                    self.assertEqual(summary["archived_disagreements"], 0)
                    self.assertEqual(summary["replay_disagreements"], 0)
                    self.assertLess(summary["max_margin_error"], 1e-4)
        data["student_weights"][1, 0] += 1
        with self.assertRaisesRegex(ValueError, "shared edit history"):
            physical.replay("student", voter, data, samples, panel, order, 0, norm)
