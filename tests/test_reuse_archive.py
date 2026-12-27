"""Synthetic timings for the sixteen published blind requests. No model required."""

from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
import unittest
from unittest.mock import patch

from tools import audit_reuse as audit


def benchmark(prior):
    setup = [
        dict(
            store_text_ns=12,
            profile_ns=120,
            cache_ns=cost,
            text_bytes=2048,
            profile_bytes=prior["setup"][i]["bytes"]["features"],
            cache_bytes=6291456,
            cache_unchanged=True,
        )
        for i, cost in enumerate((181, 186, 193, 201))
    ]
    checks = {
        k: dict(
            requests=128 if k == "repeats" else 16,
            decision_disagreements=0,
            probe_disagreements=0,
            winner_disagreements=0,
            max_abs_loss=0.00001,
        )
        for k in ("cached_text", "cached_blind_text", "repeats")
    }
    methods = {}
    for key, ns in (("text", 230), ("blind_text", 325)):
        baseline = dict(prior["methods"][key], round_ns=[4800] * 3, p50_ns=300.0)
        methods[key] = baseline
        methods["cached_" + key] = dict(
            baseline,
            nll_sum=baseline["nll_sum"] + 0.001,
            round_ns=[16 * ns] * 3,
            p50_ns=float(ns),
            break_even_requests=3 if key == "text" else None,
        )
    return dict(
        prior,
        setup=setup,
        methods=methods,
        checks=checks,
        preview_disagreements=dict(blind_text=0, cached_blind_text=0),
    )


class ReuseArchiveTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        _, _, cls.summary = audit.source.verify()
        raw = (audit.source.RESULTS / "timing.json").read_bytes()
        cls.prior = audit.timing.check(json.loads(raw), cls.summary)

    def setUp(self):
        self.data = benchmark(self.prior)

    def reject(self, changes):
        for path, value in changes:
            with self.subTest(field=path), self.assertRaises(ValueError):
                bad = deepcopy(self.data)
                target = bad
                for key in path[:-1]:
                    target = target[key]
                target[path[-1]] = value
                audit.check(bad, self.summary, self.prior)

    def test_rounds_and_exact_break_even(self):
        checked = audit.check(self.data, self.summary, self.prior)
        # 190.25 ns setup and 70 ns saved per request. A median of 230
        # remains feasible when the last round alone gets faster.
        self.assertEqual(checked["methods"]["cached_text"]["break_even_requests"], 3)
        fast = self.data["methods"]["cached_text"]
        fast["round_ns"] = [3680, 3680, 2400]
        fast["break_even_requests"] = 2
        audit.check(self.data, self.summary, self.prior)
        self.assertIsNone(checked["methods"]["cached_blind_text"]["break_even_requests"])
        self.reject(
            [
                (("rounds",), 1),
                (("warmups_per_method_per_pair",), True),
                (("requests",), 48),
                (("methods", "cached_text", "round_ns"), [3600, 3600, 0]),
                (("methods", "cached_text", "break_even_requests"), 3),
                (("methods", "cached_blind_text", "break_even_requests"), 0),
                (("methods", "text", "p50_ns"), 300.25),
                (("methods", "text", "p50_ns"), 600.0),
                (("methods", "text", "round_ns"), [100, 100, 14200]),
                (("methods", "text", "peak_extra_bytes"), 1),
            ]
        )

    def test_cached_bytes_and_unchanged_payload(self):
        self.reject(
            [
                (("setup", 0, "cache_unchanged"), 1),
                (("setup", 0, "cache_bytes"), 3145728),
                (("setup", 1, "text_bytes"), 1024),
                (("setup", 2, "profile_bytes"), 69648),
                (("setup", 3, "profile_ns"), 0),
                (("setup", 2, "store_text_ns"), True),
                (("setup", 1, "cache_ns"), -1),
                (("setup", 0, "cache_ns"), 900),
            ]
        )

    def test_actions_and_numeric_agreement(self):
        cached = ("methods", "cached_blind_text")
        self.reject(
            [
                (cached + ("calls",), 16),
                (cached + ("probes",), 8),
                (cached + ("correct",), 759),
                (cached + ("nll_sum",), float("nan")),
                (("methods", "text", "nll_sum"), 4007.5),
                (
                    ("checks", "cached_text", "max_abs_loss"),
                    0.0,
                ),  # inconsistent with total difference
                (("checks", "cached_blind_text", "max_abs_loss"), 0.00011),
                (("checks", "cached_text", "winner_disagreements"), 1),
                (("checks", "repeats", "requests"), 32),
                (("checks", "repeats", "decision_disagreements"), 1),
                (("checks", "cached_blind_text", "probe_disagreements"), False),
                (("preview_disagreements", "blind_text"), 1),
            ]
        )
        # A matched change to the earlier timing and this report cannot
        # authorize a different answer from the original public block records.
        prior = deepcopy(self.prior)
        for methods in (prior["methods"], self.data["methods"]):
            methods["text"]["correct"] -= 1
        self.data["methods"]["cached_text"]["correct"] -= 1
        with self.assertRaises(ValueError):
            audit.check(self.data, self.summary, prior)

    def test_archive_chain_and_pins(self):
        plan = audit.protocol(audit.source.ARCHIVE["lock.json"], audit.timing.PIN)
        lock = json.dumps(plan).encode()
        data = dict(lock=sha256(lock).hexdigest(), benchmark=self.data, restored=True)
        raw = {"reuse_lock.json": lock, "reuse.json": json.dumps(data).encode()}
        read = Path.read_bytes
        with (
            patch.dict(audit.ARCHIVE, dict.fromkeys(raw)),
            patch.object(Path, "read_bytes", lambda p: raw[p.name] if p.name in raw else read(p)),
        ):
            self.assertEqual(audit.verify(), self.data)
            for bad in (dict(data, restored=False), dict(data, lock="0" * 64)):
                raw["reuse.json"] = json.dumps(bad).encode()
                with self.assertRaises(ValueError):
                    audit.verify()
            raw["reuse.json"] = json.dumps(data).encode()
            raw["reuse_lock.json"] = json.dumps(dict(plan, local="0" * 64)).encode()
            with self.assertRaisesRegex(ValueError, "recipe"):
                audit.verify()
            raw["reuse_lock.json"] = lock
            audit.ARCHIVE.update({k: sha256(v).hexdigest() for k, v in raw.items()})
            audit.verify()
            raw["reuse.json"] += b" "
            with self.assertRaisesRegex(ValueError, "fingerprint"):
                audit.verify()


if __name__ == "__main__":
    unittest.main()
