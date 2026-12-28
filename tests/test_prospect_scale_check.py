"""CPU-only layout checks with a deliberately batch-sensitive synthetic backbone."""

from types import SimpleNamespace
import unittest

import numpy as np
import torch

from hive.online_data import FeatureReader
from prospect import decide, physical, plan, scale, scale_check, stream, tasks


class ToyCore(torch.nn.Module):
    def __init__(self):
        super().__init__()
        with torch.random.fork_rng(devices=[]):
            self.proj = torch.nn.Linear(5, 5, bias=False, dtype=torch.bfloat16)
        with torch.no_grad():
            self.proj.weight.copy_(torch.eye(5))
        self.layers = [SimpleNamespace(mlp=SimpleNamespace(down_proj=self.proj))]
        self.norm = torch.nn.RMSNorm(5, eps=1e-6)

    def forward(self, rows, use_cache):
        x = torch.ones((rows, 1, 5), dtype=torch.bfloat16)
        # A and B change order when the 12-row archive becomes a 4- or 11-row batch.
        x[:, :, 1] += (rows - 11.5) / 32
        return SimpleNamespace(last_hidden_state=self.norm(x + self.proj(x)))


def toy():
    core = ToyCore()
    model = SimpleNamespace(model=core, lm_head=SimpleNamespace(weight=torch.eye(5).bfloat16()))
    rows = scale.fp32_tail(model, torch.arange(5))
    original = core.proj.weight.clone()
    return SimpleNamespace(
        core=core,
        torch=torch,
        dev=torch.device("cpu"),
        eps=1e-6,
        original=original,
        weight=core.proj.weight,
        outputs=rows[:2],
        digit_outputs=rows[2:],
        d=(rows[1] - rows[0]).double().numpy(),
        encode=lambda prompts: dict(rows=len(prompts)),
        restored=lambda: torch.equal(original, core.proj.weight),
    )


class ScaleReplayTests(unittest.TestCase):
    @torch.inference_mode()
    def test_rebatching_changes_predictions_without_an_edit_error(self):
        m = toy()
        voter = decide.Voter(m)
        panel, order = plan.schedule(0, 0)
        prompts = ("synthetic",) * scale.BATCH
        with FeatureReader(m.core) as reader:
            raw = reader(m.encode(prompts))
        original = physical.Probe(
            prompts[:4], raw.z[:4].astype(float), raw.residual[:4].astype(float)
        )
        archive = {k: original for k in plan.STUDY}
        fixed, stats = scale_check.recapture(m, archive, panel, order)
        self.assertEqual(stats["batches"], 45)
        self.assertEqual(stats["changed_z_rows"], 187)
        self.assertEqual(stats["changed_r_rows"], 187)
        self.assertEqual(stats["archive_vs_fixed_unedited"]["disagreements"], 187)
        self.assertEqual(stats["same_batch_unedited"]["disagreements"], 0)
        self.assertLess(stats["same_batch_unedited"]["max_margin_error"], 1e-5)
        self.assertEqual(len(physical.panel_probe(fixed, panel).prompts), 11)

        answers = physical.Answers()
        log = dict(installs=0, restores=0, changed_installs=0, max_changed_weights=0)
        u = np.full(5, 0.01)
        with physical.installed(voter, u, None, log):
            answers.compare(voter, u, None, fixed[order[0]], 0, np.ones(4, dtype=np.uint8))
        self.assertEqual(answers.archived_disagreements, 4)
        self.assertEqual(answers.disagreements, 0)
        self.assertLess(answers.max_margin_error, 1e-5)
        self.assertTrue(m.restored())

        choices = np.zeros((len(plan.TRAJECTORIES), 44, 10), np.uint8)
        choices[:, 0, 1] = stream.FORK
        weights = np.zeros((44, 2, 5))
        weights[0, 1] = 1.0  # The clone makes the same prediction in both layouts.
        data = dict(
            decisions=choices,
            checked_weights=weights,
            student_weights=weights,
            policy_weights=np.zeros((44, 3, 5)),
        )
        for tag in physical.TAGS:
            effects = scale_check.batch_effects(tag, voter, data, archive, fixed, panel, order, 1.0)
            self.assertEqual(effects["parent"]["disagreements"], 176)
            self.assertEqual(effects["candidate"]["disagreements"], 172)
            self.assertEqual(effects["return"]["disagreements"], 172)
            self.assertEqual(effects["panel"]["disagreements"], 55)
            tasks.serialize(effects)

    def test_thresholds_are_distinct_from_discrete_mismatches(self):
        same = dict(max_margin_error=0.001, disagreements=0, archived_disagreements=1)
        v = dict(
            max_observed_error=0.001,
            max_neutral_error=0.001,
            digit_winner_disagreements=0,
            suggestion_disagreements=0,
            deployment_disagreements=0,
            replay_disagreements=0,
        )
        policies = dict(checked=dict(answers=dict(parent=same), votes=v))
        first = scale_check.assess(policies, same)
        self.assertTrue(first["margins_within_limit"])
        self.assertTrue(first["logits_within_limit"])
        self.assertTrue(first["same_batch_answers_match"])
        self.assertFalse(first["archived_answers_match"])
        v.update(max_neutral_error=0.0011, suggestion_disagreements=1)
        same.update(max_margin_error=0.0011, disagreements=1)
        last = scale_check.assess(policies, same)
        self.assertFalse(last["margins_within_limit"])
        self.assertFalse(last["logits_within_limit"])
        self.assertFalse(last["votes_match"])
        self.assertFalse(last["same_batch_answers_match"])
