"""Small direct counterexamples for the context guard. No model downloads required."""

from types import SimpleNamespace
import unittest

import numpy as np
from scipy.linalg import null_space

from forwarding import context_core as core
from forwarding import context_study as study
from forwarding import context_samples as samples
from scope.edits import Coordinates, Head


class ContextTests(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(889)
        self.r = self.rng.normal(size=(17, 8))
        self.z = self.rng.normal(size=(17, 11))
        self.g = self.rng.normal(size=(4, 11))
        self.t = self.rng.normal(size=(11, 3))

    def test_independent_least_squares_in_nullspace(self):
        u, info = core.protect_inputs(self.z, self.g, self.t)
        d = null_space(self.g)
        a = np.vstack((self.z, 0.1 * np.eye(11)))
        expected = d @ np.linalg.lstsq(a @ d, a @ self.t, rcond=None)[0]
        np.testing.assert_allclose(u, expected, rtol=0, atol=1e-11)
        np.testing.assert_allclose(self.g @ u, 0, rtol=0, atol=1e-12)
        self.assertLess(info["stationarity_max"], 1e-12)
        with self.assertRaises(ValueError):
            core.protect_inputs(self.z, self.g * 0, self.t)
        with self.assertRaises(ValueError):
            core.protect_inputs(self.z, self.g, self.t, 0)

    def test_full_coordinate_round_trip(self):
        c = Coordinates.fit(self.r, self.z, 11)
        a, b, _ = study.right_hand(c, self.z, self.g, self.t)
        np.testing.assert_allclose(self.z @ a, c.encode(self.r, self.z)[1] @ self.t, atol=1e-12)
        np.testing.assert_allclose(self.g @ b, 0, atol=1e-12)
        self.assertFalse(np.allclose(a, b))

    def test_channel_scaling_and_independence(self):
        a = self.r.T @ self.r
        b = self.r[:5].T @ self.r[:5]
        np.testing.assert_allclose(core.metric(a, b), core.metric(b / 3, a * 7))
        self.assertAlmostEqual(float(np.diag(core.metric(a, b)).mean()), 1.25)
        with self.assertRaises(ValueError):
            core.metric(np.zeros((3, 3)))

    def test_filter_keeps_only_fresh_prefixes(self):
        prior = [[3, 4, 99], [5, 6, 33]]
        test = [[3, 4, 98], [4, 4, 8], [4, 4, 3], [1, 2, 12], [2, 4], [6, 3, 63]]
        x, y, size = samples.independent(test, prior, width=2, count=2)
        self.assertEqual(size, 2)
        self.assertEqual(set(map(tuple, np.column_stack((x, y)))), {(1, 2, 12), (6, 3, 63)})

    def test_call_never_moves_skipped_inputs(self):
        state = dict(
            earlier=self.r[:3].T,
            mixed=self.r[3:6].T,
            old_right=self.t,
            new_right=self.t * 2,
            cutoff=0.0,
            residual=np.eye(8)[0],
            z=np.zeros(11),
            intercept=0.0,
        )
        raw = self.r, self.z
        call = self.r[:, 0] > 0
        self.assertTrue(call.any() and (~call).any())
        for service in ("banking", "prose"):
            out = study.changes(state, raw, service)
            for gated, source in (("call", "earlier"), ("combined", "both")):
                scores, left, fired = out[gated]
                np.testing.assert_array_equal(fired, call)
                np.testing.assert_array_equal(scores[~call], 0.0)
                np.testing.assert_array_equal(scores[call], out[source][0][call])
                self.assertIs(left, out[source][1])
            np.testing.assert_array_equal(
                out["ideal"][0], out["earlier"][0] if service == "banking" else 0.0
            )
        heads = Head(self.r[:3].T, np.zeros(3))
        c = Coordinates.fit(*raw, 11)
        rows = [SimpleNamespace(source=i, label=i % 3) for i in range(17)]
        stats = study.bank(state, raw, rows, heads, c, {i: i // 2 for i in range(17)})
        for key, (right, left, _) in out.items():
            if key == "ideal":
                continue
            actual = heads(c.encode(self.r + right @ left.T, self.z)[0]).argmax(1)
            self.assertEqual(
                stats["methods"][key]["correct"], int((actual == np.arange(17) % 3).sum())
            )

    def test_grouped_pairs_and_strict_pass_conditions(self):
        ci = core.intervals(dict(one=[-1, 1, 0, 0]), [1, 1, 2, 2], draws=20)["one"]
        self.assertEqual(ci, dict(low=0, high=0, change=0))
        keys = ("earlier", "mixed", "both", "call", "combined")
        terms = {k: dict(mean_kl=0.1 if k != "earlier" else 1.0) for k in keys}
        paired = {k + "_divergence": dict(high=-0.01) for k in keys}
        paired.update({k + "_loss": dict(change=0.01) for k in keys})
        language = dict(methods=terms, intervals=paired)
        bank = dict(rows=1000, methods={k: dict(correct=900) for k in keys})
        old = dict(methods={k: dict(pooled=0, routed=0) for k in keys})
        bank["methods"]["both"]["correct"] = 895
        old["methods"]["call"]["routed"] = 1
        paired["mixed_divergence"]["high"] = 0.0
        paired["combined_loss"]["change"] = 0.0101
        outcome = core.goals(language, bank, old)
        self.assertEqual([k for k, d in outcome.items() if d["passed"]], ["both"])
        bank["methods"]["both"]["correct"] = 894
        self.assertFalse(core.goals(language, bank, old)["both"]["passed"])


if __name__ == "__main__":
    unittest.main()
