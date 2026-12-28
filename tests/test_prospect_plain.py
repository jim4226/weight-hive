"""Small forward passes and an independent full softmax for the side-effect audit."""

from contextlib import redirect_stdout
import io
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch

from prospect import decide, edit, plain, plain_sources, plain_summary


class Core(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.z = torch.nn.Embedding(23, 11)
        self.base = torch.nn.Embedding(23, 8)
        self.p = torch.nn.Linear(11, 8, bias=False)
        self.layers = [SimpleNamespace(mlp=SimpleNamespace(down_proj=self.p))]
        self.norm = torch.nn.RMSNorm(8, eps=1e-6)

    def forward(self, input_ids, use_cache=False):
        z = self.z(input_ids)
        return SimpleNamespace(last_hidden_state=self.norm(self.p(z) + self.base(input_ids)))


def machine():
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(891)
        core = Core().eval().requires_grad_(False)
        head = torch.nn.Linear(8, 23, bias=False).eval().requires_grad_(False)
    m = SimpleNamespace(
        core=core,
        weight=core.p.weight,
        original=core.p.weight.detach().clone(),
        dev=torch.device("cpu"),
        model=SimpleNamespace(lm_head=head),
        torch=torch,
        eps=1e-6,
        d=(head.weight[1] - head.weight[0]).double().numpy(),
        digit_outputs=head.weight[2:5],
    )
    m.restored = lambda: torch.equal(m.weight, m.original)
    return m


class NextToken(unittest.TestCase):
    def test_rms_and_full_loss_are_correct(self):
        rng = np.random.default_rng(14)
        a, r = rng.normal(size=(2, 17))
        t = rng.normal(size=23)
        gamma = rng.normal(size=17)
        head = rng.normal(size=(1203, 17))
        den = plain.component(r, a, t, 1e-6)
        z = r + t[:, None] * a
        actual = (z * gamma / np.sqrt((z * z).mean(-1, keepdims=True) + 1e-6)) @ head.T
        answer = actual.argmax(1)
        expected = np.logaddexp.reduce(actual, axis=1) - actual[:, 876]
        for size in (1, 4, 23, 45):
            loss, suggest = plain.token_scores(
                head @ (r * gamma), head @ (a * gamma), t, den, 876, size
            )
            np.testing.assert_allclose(loss, expected, atol=1e-11)
            np.testing.assert_array_equal(answer, suggest)
        with self.assertRaises(ValueError):
            plain.token_scores(r, a, t, den, 19)

    @torch.inference_mode()
    def test_live_and_resumed_passages(self):
        m = machine()
        rng = np.random.default_rng(31)
        texts = rng.integers(0, 23, size=(64, 128))
        weights = rng.normal(scale=0.1, size=(321, 11))
        weights[[0, 80]] = 0
        voter = decide.Voter(m)
        with (
            TemporaryDirectory() as td,
            patch.object(plain, "ROOT", Path(td)),
            redirect_stdout(io.StringIO()),
        ):
            record = plain.evaluate(voter, weights, texts, "toy")
            self.assertEqual(record, plain.evaluate(voter, weights, texts, "toy"))
        self.assertTrue(m.restored())
        self.assertEqual(record["live"]["patches"]["restores"], 5)
        for case in record["live"]["scores"].values():
            self.assertEqual(case["rows"], 32)
            self.assertLess(case["max_abs"], 1e-5)
        positions = list(plain_sources.POSITIONS)
        for corpus, text in zip(plain_summary.DOMAINS, np.split(texts, 2), strict=True):
            h = m.core(torch.tensor(text[:, :-1])).last_hidden_state[:, plain.ROWS]
            logits = m.model.lm_head(h).reshape(-1, 23).double()
            gold = torch.tensor(text[:, positions].ravel())
            nats = torch.nn.functional.cross_entropy(logits, gold, reduction="sum")
            true = (logits.argmax(-1) == gold).sum()
            logged = record["rows"][corpus]
            self.assertAlmostEqual(float(nats), logged["start"][0], places=4)
            self.assertEqual(int(true), logged["start"][1])
            self.assertEqual(logged["checked"][79], logged["start"])

    def test_previous_windows_and_repeat_sequences_are_excluded(self):
        stream = np.arange(7 * 128).reshape(7, 128)
        items = [
            ("m", stream[0], stream[1]),
            ("m", stream[1], stream[2]),
            ("m", stream[3], stream[4]),
            ("m", stream[0], stream[4]),
            ("m", stream[3], np.ones(128, dtype=int)),
        ]
        got = plain_sources.eligible(items)
        self.assertEqual(len(got), 1)
        np.testing.assert_array_equal(got[0][1], stream[2])

    def test_recover_ignores_forks(self):
        rng = np.random.default_rng(41)
        a = edit.Views(rng.normal(size=(2, 48, 15)), rng.normal(size=(2, 48)))
        y = rng.integers(2, size=48)
        key = (13, 15, 18)
        got = plain.recover(
            {t: a for t in key}, {15: y}, key, 1, 0.1, [[2, 2], [1, 1], [1, 0]], "checked"
        )
        want = edit.propose(a.part(slice(16)), y[:16], np.zeros(15), 1, 0.1)
        np.testing.assert_array_equal(got, want)
