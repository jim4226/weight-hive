"""Check the public context lock and exercise later stages with synthetic summaries."""

from copy import deepcopy
import hashlib
import json
from pathlib import Path
import unittest
from unittest.mock import patch

from tools import audit_context as audit


def pair(value, spread=0.0):
    return dict(change=value, low=value - spread, high=value + spread)


def language():
    def row(hits, changes, kl, peak, loss, calls=0):
        return dict(hits=hits, top_changes=changes, mean_kl=kl, max_kl=peak, mean_loss=loss, calls=calls)

    rows = dict(
        original=row(512, 0, 0.0, 0.0, 3.0),
        earlier=row(500, 72, 0.1, 0.15, 3.09),
        mixed=row(490, 60, 0.062, 0.12, 3.04),
        both=row(510, 12, 0.008, 0.05, 3.006),
        call=row(509, 10, 0.01, 0.15, 3.011, 128),
        combined=row(511, 1, 0.001, 0.05, 3.001, 128),
        ideal=row(512, 0, 0.0, 0.0, 3.0),
    )
    intervals = {}
    for name, result in rows.items():
        intervals[name + "_loss"] = pair(result["mean_loss"] - 3, 0.01 if result["mean_kl"] else 0)
        intervals[name + "_divergence"] = pair(result["mean_kl"] - 0.1, 0 if name == "earlier" else 0.002)
    return dict(rows=1024, methods=rows, intervals=intervals)


def bank(ref):
    earlier, n = ref["correct"]["wide_all"], ref["rows"]
    previous = ref["comparisons"]["initial"]
    methods, intervals = {}, {}
    for k in audit.ALL:
        fixed, broken, changed = {
            "original": (previous["broken"], previous["fixed"], previous["disagree"]),
            "call": (1, 4, 7), "both": (4, 6, 14), "combined": (5, 10, 20),
        }.get(k, (0, 0, 0))
        after = earlier + fixed - broken
        calls = 2500 if k in audit.ROUTES else n if k == "ideal" else 0
        methods[k] = dict(correct=after, calls=calls, vs_earlier=dict(
            before=earlier, after=after, fixed=fixed, broken=broken, changed=changed))
        intervals[k] = pair((fixed - broken) / n, 0.01 if changed else 0.0)
    intervals["original"].update(low=-previous["high"], high=-previous["low"])
    return dict(rows=n, groups=ref["group_count"], methods=methods, intervals=intervals)


def readers():
    prior = dict(lock="1" * 64, reference="2" * 64, features="3" * 64,
                 comments=4, judgments=13, baseline=dict(blind=6, enabled=8))
    methods = {}
    for k in audit.EDITS:
        called = int(k in audit.ROUTES)
        row = methods[k] = dict(calls=called, called_judgments=called * 2)
        for name, before in prior["baseline"].items():
            if k == "ideal":
                fixed, broken, changed = 0, 0, 0
            elif name == "blind":
                fixed, broken, changed = (1, 0, 2) if called else (2, 1, 5)
            else:
                fixed, broken, changed = (0, 1, 1) if called else (1, 2, 4)
            row[name] = dict(correct=before + fixed - broken, fixed=fixed, broken=broken, changed=changed)
    return deepcopy(dict(prior, methods=methods)), (prior, [2, 3, 4, 4], 10)


def report(plan, refinement):
    digest = audit.ARCHIVE["lock.json"]
    sample = dict(rows=1024, eligible=1500, split="test", revision=audit.MODEL, device="cpu",
                  torch="2.5.1", validation=audit.prose.TEXT, test=audit.TEST, archive="f" * 64,
                  code=plan["recipe"]["files"]["context_samples.py"], plan=digest)
    rows = {k: dict(calls=38 if k in audit.ROUTES else 0, pooled=0, routed=0, routing=0, lookup=0)
            for k in audit.EDITS}
    reader, prior = readers()
    language_report, banking, assistant = language(), bank(refinement), dict(rows=7004, methods=rows)
    summary = dict(lock=digest, sample=sample, draws=10000, seed=343921, language=language_report,
                   banking=banking, assistant=assistant, reader=reader,
                   outcomes=audit.goals(language_report, banking, assistant))
    live = dict(lock=digest, features=sample["archive"], rows=128, revision=audit.MODEL, device="cpu",
                torch="2.5.1", changed_weights=4_358_144, restored=True, top_changes=3,
                mean_kl=0.007, peak_kl_difference=1e-7,
                original=dict(disagreements=0, peak_loss_difference=1e-5, hits=64, mean_loss=3.0),
                both=dict(disagreements=1, peak_loss_difference=1e-5, hits=63, mean_loss=3.006))
    return summary, live, prior


class ContextAuditTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        speech = audit.RESULTS / "speech"
        read = audit.scope.read_json
        cls.plan = read(audit.RESULTS / "guard/lock.json")
        cls.old = read(speech / "prose.json")
        cls.curve = read(speech / "curvature.json")
        cls.refit = read(speech / "refinement.json")
        cls.tuning = read(speech / "refinement_lock.json")["tuning"]
        cls.summary, cls.physical, cls.reference = report(cls.plan, cls.refit)

    def reject(self, source, validate, *cases):
        for key, value, message in cases:
            data = deepcopy(source)
            *steps, field = key.split(".")
            dest = data
            for k in steps:
                dest = dest[k]
            dest[field] = value
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, message):
                validate(data)

    def lock(self, data):
        audit.check_lock(data, self.old, self.curve, self.tuning)

    def check(self, data):
        audit.check_summary(data, audit.ARCHIVE["lock.json"], self.plan["recipe"],
                            self.curve, self.refit, self.reference)

    def test_complete_public_archive(self):
        stamps, plan, summary, live = audit.verify()
        self.assertEqual(stamps, audit.ARCHIVE)
        self.assertEqual(plan["primary"], "both")
        passed = [name for name, result in summary["outcomes"].items() if result["passed"]]
        self.assertEqual(passed, ["combined"])
        self.assertEqual(summary["banking"]["methods"]["combined"]["correct"], 2356)
        lang = summary["language"]
        self.assertEqual(lang["methods"]["combined"]["top_changes"], 6)
        # The loss requirement applies to the point estimate. The interval extends past it.
        combined = lang["intervals"]["combined_loss"]
        self.assertLess(combined["change"], 0.01)
        self.assertGreater(combined["high"], 0.01)
        self.assertEqual(summary["reader"]["methods"]["both"]["enabled"]["changed"], 5960)
        self.assertEqual(summary["reader"]["methods"]["combined"]["called_judgments"], 0)
        self.assertEqual(live["top_changes"], 13)
        self.assertEqual([live[k]["disagreements"] for k in ("original", "both")], [0, 0])

    def test_public_lock_and_calibration(self):
        self.assertEqual(audit.verify(lock_only=True)[1], self.plan)
        self.reject(self.plan, self.lock,
            ("primary", "call", "Primary"),
            ("recipe.files", {**self.plan["recipe"]["files"], "context_route.py": "0" * 64}, "Source"),
            ("recipe.prior.scores", "0" * 64, "evidence"),
            ("recipe.calibration_raw", "f" * 64, "metadata"),
            ("diagnostics.equality_max", 1e-7, "protection"),
            ("relative_norm.earlier", 0.51, "edit norms"),
            ("rule.triggered", 17, "Assistant calibration"),
            ("rule.cutoff", float("nan"), "cutoff"),
            ("validation.methods.original.correct", 931, "Original banking"),
            ("calibration.methods.mixed.mean_kl", -0.1, "KL moments"),
        )

    def test_capture_and_primary_endpoints(self):
        self.check(self.summary)
        self.reject(self.summary, self.check,
            ("lock", "a" * 64, "plan"),
            ("sample.eligible", 1023, "Eligible"),
            ("sample.archive", self.plan["recipe"]["calibration_raw"], "Reused"),
            ("sample.test", audit.prose.TEXT, "capture"),
            ("seed", 1234, "plan"),
            ("outcomes.both.passed", False, "Success"),
            ("outcomes.call.loss", True, "Success"),
        )

    def test_language_and_router_subsets(self):
        self.reject(self.summary["language"], lambda x: audit.check_language(x, 1024),
            ("methods.both.hits", 1025, "hits"),
            ("methods.ideal.calls", 1, "calls"),
            ("methods.combined.calls", 129, "calls"),
            ("methods.original.mean_loss", 0.0, "Ideal"),
            ("methods.both.mean_loss", 0.01, "floor"),
            ("methods.combined.top_changes", 13, "outside language"),
            ("methods.call.max_kl", 0.2, "KL outside"),
            ("intervals.mixed_loss.change", 0.05, "difference"),
            ("intervals.both_divergence.change", 0.092, "KL change"),
            ("intervals.combined_divergence.low", -0.105, "percentile"),
            ("intervals.earlier_divergence.low", -0.001, "reference"),
        )

    def test_banking_and_assistant(self):
        self.reject(self.summary, self.check,
            ("banking.groups", 2658, "Banking sample"),
            ("banking.methods.original.vs_earlier.changed", 312, "Refinement"),
            ("banking.methods.combined.vs_earlier.changed", 22, "outside"),
            ("banking.methods.call.vs_earlier.changed", 160, "outside"),
            ("banking.methods.mixed.vs_earlier.changed", 1, "target"),
            ("banking.intervals.combined.change", 0.0, "difference"),
            ("assistant.methods.earlier.routed", 1, "Previously"),
            ("assistant.methods.call.pooled", 1, "outside"),
            ("assistant.methods.ideal.routing", 1, "Known"),
        )

    def test_reader_is_measured_in_comments_and_judgments(self):
        self.reject(self.summary["reader"], lambda x: audit.check_reader(x, *self.reference),
            ("features", "f" * 64, "reference"),
            ("baseline.enabled", 9, "reference"),
            ("methods.call.called_judgments", 1, "Called judgments"),
            ("methods.combined.called_judgments", 3, "Judgment calls"),
            ("methods.call.blind.changed", 1, "blind outcomes"),
            ("methods.combined.enabled.changed", 3, "outside"),
            ("methods.ideal.enabled.changed", 1, "Known"),
        )

    def test_live_subset_and_restoration(self):
        audit.check_physical(self.physical, self.summary)
        self.reject(self.physical, lambda x: audit.check_physical(x, self.summary),
            ("features", "1" * 64, "provenance"),
            ("rows", 127, "provenance"),
            ("restored", 1, "provenance"),
            ("changed_weights", 4_358_145, "weights"),
            ("both.disagreements", True, "disagreements"),
            ("mean_kl", 0.060, "KL outside"),
            ("top_changes", 0, "hit changes"),
            ("top_changes", 15, "top changes outside"),
        )

    def test_thresholds_are_joint_and_unrounded(self):
        lang, banking, assistant = (deepcopy(self.summary[k]) for k in ("language", "banking", "assistant"))
        lang["methods"]["both"]["mean_kl"] = 0.1 * lang["methods"]["earlier"]["mean_kl"]
        lang["intervals"]["both_loss"]["change"] = 0.01
        banking["methods"]["both"]["correct"] = 2359 - 13
        self.assertTrue(audit.goals(lang, banking, assistant)["both"]["passed"])
        lang["intervals"]["both_divergence"]["high"] = 0.0
        lang["intervals"]["both_loss"]["change"] = 0.0100000001
        banking["methods"]["both"]["correct"] -= 1
        assistant["methods"]["both"]["routed"] = 1
        self.assertFalse(any(audit.goals(lang, banking, assistant)["both"].values()))

    def test_synthetic_candidate_and_pinned_archive(self):
        folder = audit.RESULTS / "guard"
        files = {folder / name: json.dumps(data).encode()
                 for name, data in (("summary.json", self.summary), ("physical.json", self.physical))}
        read, exists = Path.read_bytes, Path.exists
        pins = {p.name: hashlib.sha256(raw).hexdigest() for p, raw in files.items()}
        with (patch.object(Path, "read_bytes", lambda p: files[p] if p in files else read(p)),
              patch.object(Path, "exists", lambda p: p in files or exists(p)),
              patch.object(audit, "reader_reference", return_value=self.reference),
              patch.dict(audit.ARCHIVE, {k: None for k in pins})):
            self.assertEqual(audit.verify(candidate=True)[3], self.physical)
            audit.ARCHIVE.update(pins)
            self.assertEqual(audit.verify()[2], self.summary)
            files[folder / "physical.json"] += b"\n"
            with self.assertRaisesRegex(ValueError, "physical.json digest"):
                audit.verify()


if __name__ == "__main__":
    unittest.main()
