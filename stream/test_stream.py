"""Audit the editor, isolation of query labels, memory writes and scoring."""
import unittest

from model import Bank, DIM, Editor, SLOTS, candidates, fit, hand_route, torch
from run import stream
from study import competition, evaluate, world


class TestStream(unittest.TestCase):
    def setUp(self):
        torch.random.default_generator.manual_seed(700)
        self.net = Editor()
        self.params = {"hand_fixed": (9, 0.85, 3.)}

    def test_gate_changes_real_weights_by_the_logistic_gradient(self):
        w = torch.randn(2, 1, DIM, requires_grad=True)
        s = torch.randn(2, 12, DIM)
        loss = torch.nn.functional.softplus(-(w * s).sum(-1)).mean(1).sum()
        gradient, = torch.autograd.grad(loss, w)
        out, _, margins = candidates(w, s, self.net)
        _, a, h = self.net(w, s, margins)
        torch.testing.assert_close(out, a[:, :, None] * w - h[:, :, None] * gradient)
        self.assertEqual(sum(p.numel() for p in self.net.parameters()), 243)

    def test_only_one_slot_changes_and_fresh_is_always_available(self):
        b = Bank(1)
        self.assertEqual(b.valid().sum().item(), 1)
        for i in range(SLOTS):
            slot, fresh, evicted = b.write(torch.tensor([SLOTS]), torch.full((1, DIM), i + 1.))
            self.assertEqual((slot.item(), fresh.item(), evicted.item()), (i, True, False))
        b.write(torch.tensor([0]), torch.zeros(1, DIM))
        previous = b.heads.clone()
        slot, fresh, evicted = b.write(torch.tensor([SLOTS]), torch.zeros(1, DIM))
        self.assertEqual((slot.item(), fresh.item(), evicted.item()), (1, True, True))
        self.assertEqual((b.heads != previous).any(-1).sum().item(), 1)
        self.assertFalse(b.heads[:, SLOTS].any())

    def test_ridge_uses_only_the_signed_observations(self):
        x = torch.randn(4, 12, DIM)
        y = torch.sign(torch.randn(4, 12))
        w, _, _ = competition("ridge", x * y[:, :, None], Bank(4), None, {"ridge": 1.})
        for i in range(4):
            # Direct normal equations using the original X and labels.
            expected = torch.linalg.solve(x[i].T @ x[i] + torch.eye(DIM), x[i].T @ y[i])
            torch.testing.assert_close(w[i], expected)

    def test_hand_rule_ties_and_rejects_unoccupied_heads(self):
        valid = torch.tensor([[True, True, False, False, False, False, True]])
        margins = torch.full((1, 7, 12), 5.)
        margins[:, 0, :] = 1.
        margins[:, 1, :] = 2.
        margins[:, :2, :3] = -1.
        self.assertEqual(hand_route(margins, valid, 9).item(), 1)
        self.assertEqual(hand_route(margins, valid, 10).item(), SLOTS)

    def test_queries_and_scoring_ids_cannot_change_the_bank(self):
        visits, held = world(stream(700, 3), 8, 10, 16, probes=True)
        changed = [v._replace(answers=-v.answers, query=-v.query,
                              identity=(v.identity + 1) % 6) for v in visits]
        writes, other = [], []
        with torch.inference_mode():
            evaluate("learned_learned", self.net, self.params, visits, held, writes)
            evaluate("learned_learned", self.net, self.params, changed, held, other)
        self.assertEqual(writes, other)
        self.assertEqual(len(writes), 40)

    def test_read_only_probe_never_updates_or_touches_recency(self):
        b = Bank(3)
        for mode in ("learned_learned", "hand_fixed", "retrieve", "single_learned", "known_id"):
            params = dict(self.params, retrieve=(0.6, 1.))
            competition(mode, torch.randn(3, 12, DIM), b, self.net, params,
                        commit=False, privileged_id=torch.arange(3))
            self.assertEqual(b.tick, 0)
            self.assertTrue((b.last == -1).all())
            self.assertFalse(b.heads.any())

    def test_simulation_shift_recurrence_and_frozen_editor(self):
        visits, held = world(stream(701, 3), 7, 10, 16, probes=True)
        ids = torch.stack([v.identity for v in visits]).reshape(10, 4, 7)
        for i, sequence in enumerate(ids):
            expected = [0, 1, 4, 5] if 5 <= i < 8 else [0, 1, 2, 3]
            self.assertTrue((sequence.sort(0).values == torch.tensor(expected)[:, None]).all())
        self.assertEqual([v.identity[0].item() for v in held], [2, 3])
        fitted = fit(702, [visits[:4], visits[4:8]])
        self.assertTrue(all(not p.requires_grad and p.isfinite().all() for p in fitted.parameters()))


if __name__ == "__main__":
    unittest.main()
