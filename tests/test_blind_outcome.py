import copy
import unittest
from unittest.mock import patch

import numpy as np

from blind import outcome, study, calibrate


def fixture(n=8):
    rng = np.random.default_rng(9116)
    groups = []
    for _ in range(n):
        rows = []
        for returning in (False, True, False, True):
            ok = bool(rng.random() > 0.2) == returning
            votes = {name: ok for name in (*outcome.RULES, "text_gate")}
            base = 3.1 + rng.normal() * 0.03
            shift = 0.04 if returning else -0.055
            methods = dict(leave=[base * 96, 41, 0, 0])
            for name in ("w0.01", "w0.003", "cache", "adaptive", "combined", "text"):
                methods[name] = [
                    (base - shift) * 96,
                    43 if returning else 40,
                    5,
                    3 if returning else 6,
                ]
            rows.append(dict(votes=votes, returning=returning, scores=methods))
        groups.append(rows)
    return groups, dict(
        tuned="w0.003", decisions=dict(weights=dict(chosen="activation", fixed="leave"))
    )


class TestResults(unittest.TestCase):
    def test_block_accuracy_and_conditional_opportunity(self):
        groups, plan = fixture()
        summary = outcome.report(groups, plan, draws=70)
        diff = summary["comparisons"]["known_over_write"]
        self.assertAlmostEqual(diff["nats"]["gain"], 0.055 / 2)
        self.assertAlmostEqual(diff["accuracy"]["gain"], 1 / 192)
        self.assertAlmostEqual(diff["returning"], 0)
        self.assertAlmostEqual(diff["unfamiliar"], 0.055)
        self.assertAlmostEqual(outcome.crossover(0.04, -0.055), 0.055 / 0.095)
        self.assertIsNone(outcome.crossover(0.04, 0.055))
        self.assertIsNone(outcome.crossover(0.03, 0.03))
        for k, r in summary["use"].items():
            self.assertEqual(r["calls"], r["helped"] + r["harmed"] + r["tied"])
            self.assertEqual(r["missed"] + r["avoided"] + r["calls"], 32)
            expected = (
                summary["methods"]["leave"]["overall"]["nats"]
                - summary["methods"][k]["overall"]["nats"]
            )
            self.assertAlmostEqual(r["gains"] - r["costs"], expected)
            self.assertAlmostEqual(
                r["missed_gains"] - r["avoided_costs"] + expected, (0.04 - 0.055) / 2
            )

    def test_bootstrap_recomputes_random_control_per_draw(self):
        groups, plan = fixture()
        draws = 1024
        rng = np.random.default_rng(777)
        saved = []
        for sample in rng.integers(0, len(groups), (draws, len(groups))):
            picks = [item for i in sample for item in groups[i]]
            calls = sum(q["votes"]["chosen"] for q in picks)
            score = sum((0.04 if q["returning"] else -0.055) for q in picks if q["votes"]["chosen"])
            saved.append((score - calls * (0.04 - 0.055) / 2) / len(picks))
        bounds = np.quantile(saved, [0.025, 0.975])
        estimate = outcome.report(groups, plan, draws=draws, seed=777)["comparisons"][
            "chosen_over_random"
        ]["nats"]
        np.testing.assert_allclose([estimate["low"], estimate["high"]], bounds, atol=1e-14)

    def test_bad_pair_and_bad_vote_rejected(self):
        groups, plan = fixture()
        wrong = copy.deepcopy(groups)
        wrong[0][0]["returning"] = True
        with self.assertRaises(ValueError):
            outcome.report(wrong, plan, draws=12)
        groups[1][0]["votes"]["chosen"] = not groups[1][0]["votes"]["activation"]
        with self.assertRaises(ValueError):
            outcome.report(groups, plan, draws=12)

    def test_fit_refuses_partial_groups(self):
        with self.assertRaises(ValueError):
            calibrate.train([], [])

    def test_each_decision_precedes_reading_the_continuation(self):
        from types import SimpleNamespace

        events = []

        class Tool:
            def bytes_used(self):
                return {}

        def preview(rt, v, t, x):
            self.assertEqual(x.shape, (4, 32))
            self.assertIsNone(x.base)
            events.append("preview")
            return dict(weights=1, text=2)

        def decision(model, x):
            events.append(f"decision {x}")
            return dict.fromkeys((*outcome.RULES, "chosen"), np.zeros(4, dtype=bool))

        def forecast(rt, v, t, x, m):
            self.assertEqual(x.shape, (4, 128))
            events.append("score")
            return {"leave": np.zeros((4, 4))}

        rt = SimpleNamespace(restored=lambda: True, pace=lambda: None)
        with (
            patch("blind.engine.enroll", return_value=Tool()),
            patch("blind.engine.preview", side_effect=preview),
            patch("blind.engine.alternatives", side_effect=forecast),
            patch("blind.gate.predict", side_effect=decision),
        ):
            study.one(
                rt,
                None,
                np.arange(1024).reshape(2, 4, 128),
                np.random.default_rng(8),
                dict(weights={}, text={}),
                None,
            )
        self.assertEqual(events, ["preview", "decision 1", "decision 2", "score"])
