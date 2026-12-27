"""Small deterministic audits for the matched single-head comparison."""
import unittest

from fair import SEEDS, STEPS, contrast, fit_single, propose, score_single
from model import DIM, Editor, fit, torch
from run import SEEDS as OLD_SEEDS, stream
from study import evaluate, world


class TestFair(unittest.TestCase):
    def setUp(self):
        torch.random.default_generator.manual_seed(700)
        self.net = Editor()

    def test_disjoint_streams_and_budget(self):
        self.assertEqual(STEPS * 48 * 12, 144000)
        self.assertEqual(len(SEEDS), 6)
        draws = [stream(seed, split).initial_seed()
                 for seed in (*SEEDS, *OLD_SEEDS) for split in range(4)]
        self.assertEqual(len(set(draws)), len(draws))
        self.assertEqual(torch.get_num_threads(), 1)
        self.assertEqual(torch.get_num_interop_threads(), 1)

    def test_identical_initialization_and_first_update(self):
        # First visit has exactly one valid option for all three learners.
        visits = world(stream(700, 1), 5, 1, 9)[0][:1]
        for batches in ([], [visits]):
            bank = fit(700, batches)
            for resettable in (False, True):
                net = fit_single(700, batches, resettable)
                for a, b in zip(bank.parameters(), net.parameters()):
                    torch.testing.assert_close(a, b)
                    self.assertFalse(b.requires_grad)

    def test_reset_or_overwrite_with_detached_state(self):
        support = torch.randn(4, 12, DIM)
        head = torch.ones(4, DIM)
        # A deterministic test policy assigns higher scores to fresh heads.
        def prefer_blank(heads, signed, margins):
            fresh = (heads.norm(dim=-1) == 0).float()
            return fresh, torch.ones_like(fresh), torch.ones_like(fresh)

        blank, first, _ = propose(None, support, prefer_blank, True)
        self.assertEqual(first.shape, (4, 1, DIM))
        reset, edits, _ = propose(head, support, prefer_blank, True)
        self.assertEqual(edits.shape, (4, 2, DIM))
        torch.testing.assert_close(reset, blank)
        only, _, _ = propose(head, support, prefer_blank, False)
        torch.testing.assert_close(only, edits[:, 0])
        self.assertFalse(torch.equal(reset, only))

        def tied(heads, signed, margins):
            _, keep, step = prefer_blank(heads, signed, margins)
            return torch.zeros_like(keep), keep, step

        winner, _, _ = propose(head, support, tied, True)
        torch.testing.assert_close(winner, only)
        chosen, edits, _ = propose(head, support, self.net, True)
        self.assertFalse(chosen.requires_grad)
        self.assertTrue(edits.requires_grad)

    def test_overwrite_scores_match_original_and_probes_are_read_only(self):
        visits, held = world(stream(700, 3), 8, 10, 16, probes=True)
        with torch.inference_mode():
            actual = score_single(self.net, False, visits, held)
            expected, _ = evaluate("single_learned", self.net, {}, visits, held)
            expected.pop("us_per_visit")
            self.assertEqual(actual, expected)
            other = [p._replace(support=-p.support) for p in held]
            for resettable in (False, True):
                before = score_single(self.net, resettable, visits, held)
                after = score_single(self.net, resettable, visits, other)
                for key in ("overall", "repeat", "shift_new", "shift_repeat", "return"):
                    self.assertEqual(before[key], after[key])

    def test_query_label_flips_only_reverse_scores(self):
        visits, held = world(stream(700, 3), 8, 10, 16, probes=True)
        flipped = [v._replace(answers=-v.answers) for v in visits]
        with torch.inference_mode():
            for resettable in (False, True):
                before = score_single(self.net, resettable, visits, held)
                after = score_single(self.net, resettable, flipped, held)
                for key in ("first", "repeat", "shift_new", "shift_repeat", "return", "overall"):
                    self.assertAlmostEqual(before[key] + after[key], 100., places=4)
                for key in ("probe_before", "probe_after", "forget_pp"):
                    self.assertEqual(before[key], after[key])

    def test_training_has_no_identity_input_or_cross_fit_mutation(self):
        visits = world(stream(700, 1), 4, 1, 8)[0]
        modified = [v._replace(identity=(v.identity + 1) % 6) for v in visits]
        saved = [[tensor.clone() for tensor in v] for v in visits]
        for resettable in (False, True):
            trained = fit_single(700, [visits], resettable)
            changed = fit_single(700, [modified], resettable)
            for a, b in zip(trained.parameters(), changed.parameters()):
                self.assertTrue(torch.equal(a, b))
            self.assertFalse(torch.equal(trained.net[0].weight, self.net.net[0].weight))
        for visit, copy in zip(visits, saved):
            for a, b in zip(visit, copy):
                self.assertTrue(torch.equal(a, b))

    def test_decisions_require_margin_and_five_strict_wins(self):
        def check(deltas, minimum=2.):
            rows = [{"a": {"repeat": 80. + delta}, "b": {"repeat": 80.}} for delta in deltas]
            return contrast(rows, "a", "b", minimum)

        self.assertTrue(check([3, 3, 2, 2, 2, 0])["passed"])
        self.assertFalse(check([5, 5, 5, 5, 0, 0])["passed"])
        self.assertFalse(check([1.99] * 6)["passed"])
        self.assertNotIn("passed", check([5.] * 6, None))


if __name__ == "__main__":
    unittest.main()
