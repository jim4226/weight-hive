"""Exercise arithmetic and cross-record checks independently of the post-run hashes."""

from copy import deepcopy
import json
from pathlib import Path
import unittest
from unittest.mock import patch

from tools import audit_retention as audit


SPEECH = audit.ROOT / "results/speech"


class RetentionAuditTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        read = audit.scope.read_json
        cls.physical = read(SPEECH / "physical.json")
        cls.full = read(SPEECH / "retention.json")
        cls.live = read(SPEECH / "retention_live.json")
        cls.scores = read(SPEECH / "rotation.json")
        cls.routes = audit.vote.verify(SPEECH, orders_only=True)
        locales = read(SPEECH / "lock.json")["order"]
        groups = read(SPEECH / "summary.json")["by_locale"]
        cls.sizes = [groups[k]["rows"] for k in locales]
        cls.baseline, cls.sample = audit.baselines(audit.ROOT / "results/scope")
        cls.expected = audit.check_physical(cls.physical, cls.routes, cls.sizes, cls.scores)

    def test_release(self):
        full, live = audit.verify(SPEECH)
        self.assertEqual(self.baseline[0], dict(pooled=4960, routed=4980))
        self.assertEqual(self.sample[0], dict(pooled=202, routed=199))
        self.assertEqual(full["policies"]["centered"]["free"]["old"]["routed"]["changed"], 39)
        self.assertEqual(live["tests"]["registered"]["language"]["top_changed"], 4)
        self.assertEqual(sum(p["rows"] for p in self.physical["patches"].values()), 7974)

    def test_changed_includes_wrong_to_wrong(self):
        row = dict(before=8, after=8, fixed=1, broken=1, changed=3)
        audit.changes(row, 10, 8)
        for bad in (dict(changed=4), dict(changed=1), dict(after=7), dict(fixed=True),
                    dict(fixed=0, broken=9, after=0), dict(before=7, after=7)):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                audit.changes({**row, **bad}, 10, 8)

    def reject(self, data, validate, cases):
        for path, value, reason in cases:
            bad = deepcopy(data)
            target = bad
            *steps, field = path.split(".")
            for k in steps:
                target = target[k]
            target[field] = value
            with self.subTest(path=path), self.assertRaisesRegex(ValueError, reason):
                validate(bad)

    def test_locale_map_and_replay_union(self):
        keys = self.physical["checks"]["centered"]["patch_by_locale"].copy()
        keys[7], keys[8] = keys[8], keys[7]
        self.reject(self.physical, lambda d: audit.check_physical(d, self.routes, self.sizes,
                                                                 self.scores), [
            ("lock", "0" * 64, "inputs"),
            ("original_restored", 1, "restoration"),
            ("checks.centered.patch_by_locale", keys, "assignment"),
            ("checks.self.max_relative_logit_drift", 1e-9, "drift"),
            ("checks.count.different", 1, "totals"),
            ("checks.centered.changed_rows", 590, "totals"),
            (f"patches.{audit.ZERO}.rows", 5316, "Unique replay"),
            (f"patches.{keys[8]}.changed_weights", 917505, "weights"),
            (f"patches.{keys[8]}.restored", False, "restoration"),
        ])

    def test_projection(self):
        self.reject(self.full, lambda d: audit.check_full(d, self.baseline, self.scores), [
            ("inputs.old_lock", "0" * 64, "inputs"),
            ("ranks.pooled", 60, "ranks"),
            ("ranks.registered", 355, "ranks"),
            ("policies.centered.registered.norm_ratio", 1.0, "norms"),
            ("policies.write.free.new.before", 2323, "Baseline"),
            ("policies.centered.free.old.pooled.before", 4961, "Baseline"),
            ("policies.centered.free.old.routed.broken", 9, "Final hits"),
            ("policies.centered.free.old.shared_score_shift", 0.0, "Gate"),
            ("policies.centered.free.old.lookup_changes", 40, "Lookup"),
            ("policies.centered.pooled.old.pooled.changed", 1, "Pooled"),
            ("policies.write.registered.old.routed.changed", 1, "Registered"),
            ("policies.write.pooled.new.max_score_error", 1e-4, "Speech"),
        ])

    def test_live_identity_and_drift(self):
        def check(data):
            audit.check_live(data, self.sample, self.physical, self.expected, self.full)

        self.reject(self.live, check, [
            ("seed", 73518, "seed"),
            ("original_restored", False, "restoration"),
            ("baseline_rebatch.pooled.before", 199, "Baseline"),
            ("tests.free.speech_patches.7.patch_sha256", "a" * 64, "physical patches"),
            ("tests.pooled.speech_patches.11.relative_norm", 0.01, "patch norms"),
            ("tests.registered.shared.patch_sha256", "b" * 64, "Shared edit"),
            ("tests.registered.old.shared_score_shift", 1e-3, "Registered"),
            ("tests.pooled.new.changed", 1, "Speech"),
            ("tests.free.language.top_changed", 257, "KL"),
            ("tests.pooled.language.mean_kl_nats", float("nan"), "KL"),
            ("tests.registered.language.max_kl_nats", 0.5, "KL"),
        ])

    def test_plausible_rewrite_of_raw_measurement_fails_hash(self):
        raw = Path.read_bytes
        changed = deepcopy(self.live)
        changed["tests"]["registered"]["language"]["top_changed"] += 1

        def read(path):
            if path == SPEECH / "retention_live.json":
                return json.dumps(changed).encode()
            return raw(path)

        with patch.object(Path, "read_bytes", read), self.assertRaisesRegex(ValueError, "digest"):
            audit.verify(SPEECH)


if __name__ == "__main__":
    unittest.main()
