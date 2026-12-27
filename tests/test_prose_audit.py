"""Synthetic next-token probabilities and tamper checks, with no corpus or model."""

from copy import deepcopy
import hashlib
import json
import math
from pathlib import Path
import unittest
from unittest.mock import patch

from tools import audit_prose as audit


FOLDER = audit.ROOT / "results/speech"


def point(value):
    return dict(change=value, low=value, high=value)


def example(prior):
    """Identical predictions on 512 distinct synthetic prefixes. Token zero is correct."""
    base = (0.5, 0.35, 0.15)
    distributions = dict(free=(0.52, 0.30, 0.18), protected=(0.45, 0.46, 0.09),
                         weighted=(0.48, 0.36, 0.16))
    rows = {}
    initial = dict(hits=512, mean_loss=-math.log(base[0]))
    for k, probs in distributions.items():
        loss = -math.log(probs[0])
        divergence = math.fsum(p * math.log(p / q) for p, q in zip(base, probs, strict=True))
        norm = prior["policies"]["wide_all"][k]["relative_norm"]
        hits = 512 if probs[0] == max(probs) else 0
        rows[k] = dict(
            changed_weights=896 * 4864, relative_norm=norm * (1 + 1e-7), restored=True,
            hits=hits, top_changes=512 - hits, mean_loss=loss,
            loss_change=point(loss - initial["mean_loss"]), mean_kl=divergence, max_kl=divergence,
        )
    return dict(
        inputs=dict(text=audit.TEXT, evidence=audit.curve.ARCHIVE),
        device="cpu", torch="2.5.1+cpu", rows=512, eligible=600, context=64, tokens=151665,
        draws=10000, initial=initial, methods=rows, original_restored=True,
        primary=point(rows["weighted"]["mean_kl"] - rows["protected"]["mean_kl"]),
    )


class ProseAuditTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.prior = audit.scope.read_json(FOLDER / "curvature.json")
        cls.data = example(cls.prior)

    def reject(self, *cases):
        for key, value, error in cases:
            data = deepcopy(self.data)
            *steps, field = key.split(".")
            target = data
            for name in steps:
                target = target[name]
            target[field] = value
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, error):
                audit.check(data, self.prior)

    def test_paired_changes_allow_either_result(self):
        audit.check(self.data, self.prior)
        data = deepcopy(self.data)
        a, b = (data["methods"][k] for k in ("protected", "weighted"))
        for field in ("mean_kl", "max_kl", "mean_loss", "loss_change", "hits", "top_changes"):
            a[field], b[field] = b[field], a[field]
        data["primary"] = point(b["mean_kl"] - a["mean_kl"])
        self.assertGreater(data["primary"]["change"], 0)
        audit.check(data, self.prior)

    def test_inputs_and_denominators(self):
        self.reject(
            ("inputs.text", "0" * 64, "identities"),
            ("inputs.evidence", "0" * 64, "identities"),
            ("rows", 1024, "design"),
            ("context", 65, "design"),
            ("tokens", 151936, "design"),
            ("draws", 9999, "design"),
            ("eligible", 511, "prefixes"),
            ("eligible", 512.0, "prefixes"),
            ("device", "unknown", "runtime"),
            ("initial.text", "unreleased", "fields"),
            ("methods.extra", {}, "fields"),
        )
        with patch.object(audit, "SOURCE", "0" * 64), self.assertRaisesRegex(ValueError, "source"):
            audit.verify(FOLDER)

    def test_live_edit_consistency(self):
        self.reject(
            ("original_restored", 1, "restoration"),
            ("methods.weighted.restored", False, "restoration"),
            ("methods.free.changed_weights", True, "weights"),
            ("methods.free.changed_weights", 0, "weights"),
            ("methods.free.changed_weights", 896 * 4864 + 1, "weights"),
            ("methods.free.relative_norm", float("inf"), "norm"),
            ("methods.weighted.relative_norm", 0.54, "norm"),
        )

    def test_hits_and_true_token_loss(self):
        self.reject(
            ("initial.hits", True, "hits or loss"),
            ("initial.mean_loss", -0.2, "hits or loss"),
            ("initial.mean_loss", 14.0, "all-hit ceiling"),
            ("methods.protected.mean_loss", 0.66, "miss floor"),
            ("methods.protected.top_changes", 511, "hit changes"),
            ("methods.free.top_changes", 1, "hit changes"),
            ("methods.weighted.hits", 513, "hits or loss"),
            ("methods.weighted.loss_change.change", 0.0, "loss difference"),
            ("methods.free.loss_change.low", float("nan"), "loss interval"),
            ("methods.free.loss_change.high", 4.0, "Implausible loss interval"),
        )

    def test_probability_movement_and_comparison_direction(self):
        self.reject(
            ("methods.free.max_kl", -0.01, "moments"),
            ("methods.weighted.max_kl", 200.0, "moments"),
            ("methods.protected.mean_kl", float("nan"), "moments"),
            ("methods.protected.top_changes", 513, "top-token"),
            ("primary.change", -self.data["primary"]["change"], "KL change"),
            ("primary.high", 1.0, "support"),
            ("primary.low", 0.0, "support"),
        )
        data = deepcopy(self.data)
        data["methods"]["free"].update(mean_kl=0.0, max_kl=0.0)
        with self.assertRaisesRegex(ValueError, "Unchanged probabilities"):
            audit.check(data, self.prior)

    def test_unpublished_candidate_and_digest_on_unreproducible_measurements(self):
        raw = json.dumps(self.data).encode()
        real = Path.read_bytes
        path = FOLDER / "prose.json"

        def read(file):
            return raw if file == path else real(file)

        with patch.object(Path, "read_bytes", read):
            with patch.object(audit, "ARCHIVE", hashlib.sha256(raw).hexdigest()):
                self.assertEqual(audit.verify(FOLDER), self.data)
                changed = dict(self.data, eligible=self.data["eligible"] + 1)
                raw = json.dumps(changed).encode()
                with self.assertRaisesRegex(ValueError, "continuation digest"):
                    audit.verify(FOLDER)
                self.assertEqual(audit.verify(FOLDER, candidate=path), changed)


if __name__ == "__main__":
    unittest.main()
