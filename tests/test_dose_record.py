"""Fail closed even in optimized Python with no inference dependencies."""

import unittest

from tools import audit_dose as audit


METHODS = ("leave", "call", "write", "gated", "nearest")


def synthetic():
    rows = []
    for owner in [0, 0, 1, 2, 4, 8] * 2:
        metrics = {k: [187.0, 36, 2, 1] for k in METHODS}
        metrics["leave"] = [190.0, 35, 0, 0]
        if not owner:
            metrics["gated"] = metrics["leave"].copy()
        rows.append(
            dict(
                owner=owner,
                nearest=1,
                gated=int(bool(owner)),
                actions=[45, 30, 21],
                transitions=2,
                weight=[0.3, 0.3, 0.4],
                large_fraction=0.60,
                metrics=metrics,
            )
        )
    return dict(
        target_norm=1.45, rescale=0.75, expert_scales=[1.0] * 4, relative_error=1e-7, rows=rows
    )


class DoseArchive(unittest.TestCase):
    def test_balanced_sample_and_real_lock(self):
        audit.validate_group(synthetic(), METHODS)
        plan = audit.protocol()
        self.assertEqual(plan["per_domain"], 23)
        self.assertEqual(plan["paired"][0], ["call", "write"])

    def test_reject_invalid_scales(self):
        for key, value in (
            ("target_norm", 0),
            ("target_norm", float("nan")),
            ("rescale", 0.24),
            ("relative_error", 1.01e-5),
            ("expert_scales", [1.0, 1.0, 1.0, 1.01]),
            ("expert_scales", [0.0, 1.0, 1.0, 1.0]),
        ):
            with self.subTest(key=key, value=value), self.assertRaises(ValueError):
                audit.validate_group(dict(synthetic(), **{key: value}), METHODS)

    def test_reject_impossible_feedback_and_assignments(self):
        for key, value in (
            ("weight", [0.0, 0.5, 0.5]),
            ("weight", [1 / 3, 1 / 3, 1 / 4]),
            ("large_fraction", 1),
            ("actions", [0, 96, 0]),
            ("actions", [2, 50, 45]),
            ("actions", [94, 1, 1.0]),
            ("owner", 1),
            ("nearest", True),
            ("gated", 4),
            ("transitions", 1),
            ("transitions", 96),
        ):
            sample = synthetic()
            sample["rows"][0][key] = value
            with self.subTest(key=key, value=value), self.assertRaises(ValueError):
                audit.validate_group(sample, METHODS)

    def test_reject_inconsistent_prediction_counts_and_copied_scores(self):
        for k, v in (
            ("nearest", [188.0, 36, 1, 1]),
            ("write", [100.0, 97, 62, 0]),
            ("gated", [140.0, 35, 0, 0]),
            ("call", [-1.0, 35, 0, 0]),
            ("leave", [190.0, 35, 1, 1]),
        ):
            sample = synthetic()
            sample["rows"][0]["metrics"][k] = v
            with self.subTest(k=k), self.assertRaises(ValueError):
                audit.validate_group(sample, METHODS)


if __name__ == "__main__":
    unittest.main()
