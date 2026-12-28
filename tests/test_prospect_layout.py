"""Synthetic CPU checks of the archive permutation, sampling, and physical replay."""

from types import SimpleNamespace
import unittest

import numpy as np
import torch

from prospect import capture, decide, layout, physical, plan, scale, scale_check, stream, tasks


def unit(i):
    return dict(
        instruction=f"Synthetic {i}",
        options=["left", "right"],
        text=[str(j) for j in range(sum(tasks.SIZE))],
    )


def length(prompt):
    # Many ties straddle the two option orders and the batch boundaries.
    return int(prompt.split("Input: ")[1].splitlines()[0]) % 19 + 1


def tokenize(prompts, *, add_special_tokens):
    if add_special_tokens:
        raise AssertionError("Capture sorts before applying a template")
    return {"input_ids": [range(length(p)) for p in prompts]}


class Batch(dict):
    @property
    def input_ids(self):
        return self["input_ids"]


class Core(torch.nn.Module):
    """Batch size controls the sign. Row position controls the third input."""

    def __init__(self):
        super().__init__()
        with torch.random.fork_rng(devices=[]):
            self.proj = torch.nn.Linear(5, 5, bias=False, dtype=torch.bfloat16)
        with torch.no_grad():
            self.proj.weight.copy_(torch.eye(5))
        self.layers = [SimpleNamespace(mlp=SimpleNamespace(down_proj=self.proj))]
        self.norm = torch.nn.RMSNorm(5, eps=1e-6)

    def forward(self, input_ids, use_cache=False):
        n = len(input_ids)
        x = torch.ones((n, 1, 5), dtype=torch.bfloat16)
        x[:, :, 1] += (n - 11.5) / 32
        x[:, 0, 2] = torch.arange(1, n + 1) / 8
        return SimpleNamespace(last_hidden_state=self.norm(x + self.proj(x)))


def machine():
    core = Core()
    model = SimpleNamespace(model=core, lm_head=SimpleNamespace(weight=torch.eye(5).bfloat16()))
    rows = scale.fp32_tail(model, torch.arange(5))
    original = core.proj.weight.clone()
    return SimpleNamespace(
        torch=torch,
        dev=torch.device("cpu"),
        core=core,
        eps=1e-6,
        weight=core.proj.weight,
        original=original,
        outputs=rows[:2],
        digit_outputs=rows[2:],
        d=(rows[1] - rows[0]).double().numpy(),
        tokenizer=tokenize,
        encode=lambda prompts: Batch(input_ids=torch.ones(len(prompts), 1)),
        restored=lambda: torch.equal(original, core.proj.weight),
    )


def record():
    n = len(plan.TRAJECTORIES)
    choices = np.zeros((n, 44, 10), np.uint8)
    choices[:, 0, 1] = stream.SHARE
    choices[:, 1, 1] = stream.FORK
    choices[:, 3:26, 1] = stream.FORK
    weights = np.zeros((44, 2, 5))
    weights[:, :, 0] = 0.9
    weights[0, 0] = 0
    weights[1, 1, 0] = 0.75
    weights[2, 1] = 0
    student = weights.copy()
    student[2, 1, 2] = 1.5  # Only two of the four rejected proposals change sign.
    states = np.zeros((44, 3, 5))
    states[1:, 1, 0] = 0.05
    return dict(
        decisions=choices,
        checked_weights=weights,
        student_weights=student,
        policy_weights=states,
        old=np.ones((n, 4, 44, 48), np.uint8),
        panel=np.ones((n, 5, 11, 48), np.uint8),
        alternatives=np.ones((44, 2, 55, 48), np.uint8),
    )


class LayoutTests(unittest.TestCase):
    def test_stable_sort_includes_both_orientations_and_all_companions(self):
        sample = unit(0)
        text = [capture.prompt(sample, j, side) for side in (0, 1) for j in range(sum(tasks.SIZE))]
        ordered = sorted(text, key=length)
        mixed = False
        for side in (0, 1):
            slots = layout.original_positions(tokenize, sample, side)
            for pos, offset in zip(slots, physical.ROWS, strict=True):
                target = capture.prompt(sample, sum(tasks.SIZE[:-1]) + offset, side)
                k = ordered.index(target)
                start = k // scale.BATCH * scale.BATCH
                self.assertEqual(pos.row, k % scale.BATCH)
                self.assertEqual(pos.prompts, tuple(ordered[start : start + scale.BATCH]))
                mixed |= len({"A. left" in p for p in pos.prompts}) == 2
        self.assertTrue(mixed)

    def test_controls_are_local_without_replacement_and_stratified(self):
        patch = layout.Patch(np.zeros(5))

        def case(slot, *, step=2, saved=1, changed=False):
            return layout.Case(
                "student",
                "candidate",
                step,
                step,
                slot,
                patch,
                saved,
                0.5,
                -0.5 if changed else 0.5,
            )

        rows = [
            case(0, step=1),
            case(0, changed=True),
            case(1),
            case(2, changed=True),
            case(3),
            case(0, step=3, saved=None),
            case(1, step=3, saved=None),
        ]
        self.assertEqual(layout.sample(rows), rows[1:6])
        self.assertEqual(layout.sample(rows, True), rows)

    @torch.inference_mode()
    def test_failed_forward_removes_hook_and_restores_weights(self):
        m = machine()
        patch = layout.Patch(np.ones(5))
        case = layout.Case("student", "candidate", 0, 1, 0, patch, None, 0.5, -0.5)
        pos = {(1, 0): layout.Position(("toy",), 0)}
        probes = {1: physical.Probe(("toy",), np.ones((1, 5)), np.ones((1, 5)))}
        original_hooks = len(m.core.proj._forward_pre_hooks)

        def interrupt(prompts):
            self.assertFalse(m.restored())
            raise RuntimeError("Synthetic interruption")

        m.encode = interrupt
        with self.assertRaisesRegex(RuntimeError, "Synthetic interruption"):
            layout.replay(decide.Voter(m), [case], (pos, pos), (probes, probes))
        self.assertTrue(m.restored())
        self.assertEqual(len(m.core.proj._forward_pre_hooks), original_hooks)

    @torch.inference_mode()
    def test_two_layouts_under_real_parameter_writes(self):
        m, data = machine(), record()
        panel, order = plan.schedule(0, 0)
        units = [unit(i) for i in range(60)]
        raw = capture.capture(m, units[0], scale.BATCH)
        archived = physical.probes(SimpleNamespace(read=lambda i: raw), m, units, 0)
        layouts = layout.positions(m, units, archived, panel, order)
        fixed, _ = scale_check.recapture(m, archived, panel, order)
        voter = decide.Voter(m)
        cases = layout.catalog(voter, data, archived, fixed, panel, order, 1.0)
        expected = dict(rows=1166, saved_rows=1090, changes=36, saved_changes=34)
        self.assertEqual(layout.counts(cases), expected)
        selected = layout.sample(cases)
        self.assertEqual(sum(c.changed for c in selected), 36)
        self.assertTrue(any(c.role == "panel" and c.step == 44 for c in selected))
        self.assertLess(len(selected), len(cases))
        prior = dict(batch_effects={}, policies={})
        for tag in physical.TAGS:
            effects = scale_check.batch_effects(
                tag, voter, data, archived, fixed, panel, order, 1.0
            )
            prior["batch_effects"][tag] = effects
            answers = {}
            for role, stats in effects.items():
                excluded = tag == "student" and role == "candidate"
                changes = stats["disagreements"] - (2 if excluded else 0)
                answers[role] = dict(
                    rows=stats["rows"],
                    archived_rows=100 if excluded else stats["rows"],
                    disagreements=0,
                    archived_disagreements=changes,
                    replay_disagreements=changes,
                )
            prior["policies"][tag] = dict(answers=answers)
        population = layout.by_role(cases, layout.counts)
        self.assertTrue(layout.matches_prior(population, prior))
        self.assertEqual(layout.previous_margin_drift(cases, prior), 0.0)
        prior["batch_effects"]["checked"]["panel"]["disagreements"] += 1
        self.assertFalse(layout.matches_prior(population, prior))

        results, log = layout.replay(voter, cases, layouts, (archived, fixed))
        summary = layout.summarize(cases, results)
        self.assertEqual(summary["changes_reproduced"], 36)
        self.assertEqual(summary["saved_changes_reproduced"], 34)
        self.assertEqual(summary["original"]["saved_disagreements"], 0)
        self.assertEqual(summary["fixed"]["saved_disagreements"], 34)
        for key in ("original", "fixed"):
            self.assertEqual(summary[key]["changed_z_rows"], 0)
            self.assertEqual(summary[key]["disagreements"], 0)
            self.assertLess(summary[key]["max_margin_error"], 1e-5)
        self.assertGreater(log["changed_installs"], 0)
        self.assertEqual(log["restores"], log["installs"])
        self.assertLess(log["original_batches"], len(cases))
        self.assertTrue(m.restored())
        tasks.serialize(summary)
        data["old"][plan.TRAJECTORIES.index("student"), 0, 0, 0] = 0
        with self.assertRaisesRegex(ValueError, "frozen answers"):
            layout.catalog(voter, data, archived, fixed, panel, order, 1.0)
