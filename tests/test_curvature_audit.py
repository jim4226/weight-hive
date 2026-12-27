"""Exercise the public curvature checks without model weights or measurement caches."""

from copy import deepcopy
import json
from pathlib import Path
import unittest
from unittest.mock import patch

from tools import audit_curvature as audit


FOLDER = audit.ROOT / "results/speech"


class CurvatureAuditTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        read = audit.scope.read_json
        cls.data = read(FOLDER / "curvature.json")
        cls.refinement = read(FOLDER / "refinement.json")
        cls.retention = read(FOLDER / "retention.json")
        cls.live = read(FOLDER / "retention_live.json")
        cls.baseline, _ = audit.old.baselines(audit.ROOT / "results/scope")

    def reject(self, *edits):
        # Run the consistency checks directly so the file hash cannot mask a missing check.
        for key, replacement, reason in edits:
            different = deepcopy(self.data)
            *parts, field = key.split(".")
            node = different
            for part in parts:
                node = node[part]
            node[field] = replacement
            with self.subTest(field=key), self.assertRaisesRegex(ValueError, reason):
                audit.check(different, self.baseline, self.refinement, self.retention, self.live)

    def test_archive(self):
        report = audit.verify(FOLDER)
        primary = report["policies"]["wide_all"]
        a, b = primary["protected"], primary["weighted"]
        self.assertEqual((a["top_changes"], b["top_changes"]), (28, 0))
        self.assertAlmostEqual(1 - b["mean_kl"] / a["mean_kl"], 0.8946706204)
        self.assertAlmostEqual(b["relative_norm"] / a["relative_norm"] - 1, 0.0354718410)
        self.assertLess(report["intervals"]["wide_all"]["high"], 0)

    def test_sources_and_sampling(self):
        self.reject(
            ("inputs.choice", "0" * 64, "identities"),
            ("inputs.scores", "0" * 64, "identities"),
            ("inputs.old_lock", "0" * 64, "identities"),
            ("calibration", 1024, "design"),
            ("tokens", 151936, "design"),
            ("families", 1024, "design"),
            ("prompts", 256, "design"),
            ("seed", 84019, "design"),
            ("policies.wide_late", {}, "methods"),
        )
        with patch.object(audit, "SOURCE", "0" * 64), self.assertRaisesRegex(ValueError, "source"):
            audit.verify(FOLDER)

    def test_prior_solutions_and_minimum_norm(self):
        self.reject(
            ("policies.wide_all.free.relative_norm", 0.41, "refinement norm"),
            ("policies.wide_late.protected.relative_norm", 0.3, "norm order"),
            ("policies.wide_all.weighted.relative_norm", 0.72, "norm order"),
            ("policies.write.protected.relative_norm", 0.14, "all-write norm"),
            ("policies.write.free.old.pooled.changed", 49, "all-write decisions"),
            ("policies.write.free.old.shared_score_shift", 0.4, "all-write drift"),
            ("policies.wide_all.weighted.relative_norm", float("inf"), "norm order"),
        )

    def test_protected_reads_and_old_scores(self):
        self.reject(
            ("policies.wide_all.free.old.routed.before", 4979, "Baseline"),
            ("policies.wide_all.free.old.routed.after", 4983, "Final hits"),
            ("policies.wide_all.free.old.routed.changed", 50, "changed total"),
            ("policies.wide_late.protected.old.pooled.changed", 1, "Pooled"),
            ("policies.wide_all.weighted.old.routed.changed", 1, "Registered"),
            ("policies.wide_all.weighted.old.shared_score_shift", 1e-5, "Registered"),
            ("policies.wide_all.weighted.old.call_changes", 1, "Gate"),
            ("policies.wide_all.weighted.old.lookup_changes", 1, "Lookup"),
            ("policies.wide_late.weighted.speech_changed", False, "Speech decisions"),
            ("policies.write.free.max_score_shift", 1e-3, "Speech score"),
        )

    def test_movement_and_interval_bounds(self):
        self.reject(
            ("policies.wide_late.free.mean_kl", float("nan"), "moments"),
            ("policies.wide_all.free.mean_kl", -0.001, "moments"),
            ("policies.wide_all.free.max_kl", 0.0001, "moments"),
            ("policies.write.free.max_kl", 0.2, "moments"),
            ("policies.write.weighted.top_changes", 1025, "top-token"),
            ("intervals.wide_all.change", 0.0008921425891671476, "KL change"),
            ("intervals.wide_all.low", -0.021, "support"),
            ("intervals.wide_all.high", -0.001, "support"),
            ("intervals.wide_all.low", -0.01, "Implausible"),
        )
        with self.assertRaisesRegex(ValueError, "top-token"):
            audit.check_language(dict(mean_kl=0.0, max_kl=0.0, top_changes=1), 1024)

    def test_plausible_private_measurement_rewrite_fails_post_run_digest(self):
        real = Path.read_bytes
        changed = deepcopy(self.data)
        changed["policies"]["wide_late"]["free"]["top_changes"] += 1

        def read(path):
            return json.dumps(changed).encode() if path == FOLDER / "curvature.json" else real(path)

        with patch.object(Path, "read_bytes", read), self.assertRaisesRegex(ValueError, "digest"):
            audit.verify(FOLDER)


if __name__ == "__main__":
    unittest.main()
