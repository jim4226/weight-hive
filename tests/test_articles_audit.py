"""Tamper checks on aggregate, synthetic interrupted-article records."""

from copy import deepcopy
from hashlib import sha256
from importlib.util import find_spec
import json
from pathlib import Path
import unittest
from unittest.mock import patch

from tools import audit_articles as audit


LOCK = audit.ARCHIVE["lock.json"]


def stream():
    turns = []
    for choice in (0, 1):
        metrics = {k: [1152.0, 192, 0, 0] for k in audit.METHODS}
        # The first decision breaks a tie in favor of leave. The first scored
        # block then favors local. Shared would win if the second block leaked.
        metrics["local"] = [1056.0 if choice == 0 else 1110.0, 196, 6, 2]
        metrics["shared"] = [1104.0 if choice == 0 else 900.0, 190, 1, 3]
        metrics["race"] = metrics[audit.ACTIONS[choice]].copy()
        metrics["signal"] = [1120.0, 193, 3, 2]
        counts = dict(race=choice, signal=[192, 96, 96], mass=48.0)
        turns.append(dict(counts=counts, methods=metrics))
    return dict(history=[3.0, 3.0, 3.0], turns=turns)


def archive():
    # Identical groups have deterministic percentile intervals.
    records = [stream() for _ in range(96)]
    a, b = [t["methods"] for t in records[0]["turns"]]
    methods = {}
    for key in audit.METHODS:
        loss, hits, fixed, spoiled = [96 * (x + y) for x, y in zip(a[key], b[key], strict=True)]
        methods[key] = dict(
            nats=loss / 73728, accuracy=hits / 73728, correct=hits, repaired=fixed, broken=spoiled
        )
    pairs = {}
    for key, (first, second) in audit.CONTRASTS.items():
        loss = methods[second]["nats"] - methods[first]["nats"]
        acc = methods[first]["accuracy"] - methods[second]["accuracy"]
        pairs[key] = dict(
            nats=dict(gain=loss, low=loss, high=loss),
            accuracy=dict(gain=acc, low=acc, high=acc),
            groups_lower=96 if loss > 0 else 0,
            groups_higher=96 if loss < 0 else 0,
        )
    return dict(
        lock=LOCK,
        device="cpu",
        torch="example",
        groups=96,
        targets=73728,
        vocabulary=151665,
        seed=239107,
        draws=10000,
        records=records,
        methods=methods,
        comparisons=pairs,
        choices=dict(
            race_blocks=[96, 96, 0], signal_tokens=[36864, 18432, 18432], mean_memory_mass=0.125
        ),
    )


def live():
    groups = [
        {
            k: dict(
                targets=384,
                winner_disagreements=1,
                max_abs_loss=0.00001,
                changed_weights=edits,
                restored=True,
            )
            for k, edits in (("unchanged", [0]), ("shared", [123]), ("local", [686] * 4))
        }
        for _ in range(2)
    ]
    return dict(
        lock=LOCK,
        device="cpu",
        torch="example",
        block=2,
        strengths=dict(shared=0.003, local=0.01),
        groups=groups,
    )


class ArticleAuditTests(unittest.TestCase):
    def rejects(self, check, original, changes):
        for path, value in changes:
            with self.subTest(path=path, value=value), self.assertRaises(ValueError):
                edited = deepcopy(original)
                row = edited
                for key in path[:-1]:
                    row = row[key]
                row[path[-1]] = value
                check(edited)

    def test_frozen_source_grids_and_validation(self):
        hashes, plan, _, _ = audit.verify(lock_only=True)
        self.assertEqual(hashes, {"lock.json": LOCK})
        self.assertEqual(plan["penalties"], {"action": 100.0, "gate": 10.0})
        self.rejects(
            audit.check_lock,
            plan,
            [
                (("inputs", "files", "fit.py"), "3" * 64),
                (("policy_sha",), plan["regression_input"]),
                (("eligible",), 603),
                (("grid", "leave-hits"), 0.333),
                (("grid", "shared_unit_1.0"), 0.0),
                (("grid", "cache_8.0_0.01"), 50.0),
                (("long_grid", "update_0.03"), 0.5),
                (("diagnostics", "action_counts", 1), 0),
                (("diagnostics", "fold_rows"), [3071, 3073, 3072, 3072]),
                (("diagnostics", "gate_gradient_max"), float("inf")),
                (("cv", 0, "action_nll"), plan["cv"][1]["action_nll"]),
                (("penalties", "gate"), 100.0),
            ],
        )

    def test_causal_choice_and_paired_counts(self):
        record = stream()
        audit.check_record(record)
        first = ("turns", 0, "methods")
        self.rejects(
            audit.check_record,
            record,
            [
                (("history", 1), 2.99),
                (("turns", 1, "counts", "race"), 2),
                (first + ("race", 0), 1100.0),
                (first + ("leave", 1), True),
                (first + ("local", 1), 195),
                (first + ("local", 0), 0.0),
                (first + ("shared",), [1900.0, 180, 192, 204]),
                (first + ("memory", 0), 1240.0),
                (first + ("retain_memory", 0), 1160.0),
                (first + ("tuned_memory", 0), 2500.0),
                (first + ("tuned_mixed", 0), 500.0),
                (("turns", 1, "counts", "mass"), 0.0),
                (("turns", 1, "counts", "signal"), [383, 1, 1]),
                (("turns", 0, "counts", "signal"), [384, 0, 0]),
                (first + ("signal",), [1120.0, 198, 9, 3]),  # Only seven possible repairs.
            ],
        )
        # Alter the race metric as well as the choice. The history still rules it out.
        second = record["turns"][1]
        second["counts"]["race"] = 2
        second["methods"]["race"] = second["methods"]["shared"]
        with self.assertRaisesRegex(ValueError, "Causal"):
            audit.check_record(record)

    def test_summary_intervals_and_verdict(self):
        report = archive()
        audit.check_summary(report, LOCK)
        self.assertEqual(audit.verdict(report), "shared")
        self.assertEqual(audit.verdict(report, "local_over_leave"), "local")
        self.assertEqual(audit.verdict(report, "memory_over_leave"), "inconclusive")
        pair = ("comparisons", "local_over_shared")
        self.rejects(
            lambda r: audit.check_summary(r, LOCK),
            report,
            [
                (("lock",), "a" * 64),
                (("draws",), 9999),
                (("groups",), 95),
                (("choices", "race_blocks"), [95, 97, 0]),
                (("choices", "mean_memory_mass"), 0.1),
                (("methods", "local", "nats"), 3.0),
                (("methods", "race", "repaired"), 1),
                (("methods", "local", "accuracy"), 0.5),
                (pair + ("groups_lower",), 1),
                (pair + ("accuracy", "gain"), -0.01),
                (pair + ("nats", "low"), -0.1),
                (pair + ("nats", "high"), 0.1),
            ],
        )

    def test_physical_edits_and_restoration(self):
        data = live()
        audit.check_physical(data, LOCK)
        self.rejects(
            lambda r: audit.check_physical(r, LOCK),
            data,
            [
                (("lock",), "b" * 64),
                (("block",), 3),
                (("strengths", "local"), 0.003),
                (("groups", 0, "shared", "restored"), 1),
                (("groups", 1, "unchanged", "changed_weights"), [5]),
                (("groups", 1, "local", "changed_weights"), [100]),
                (("groups", 1, "local", "changed_weights", 2), 0),
                (("groups", 1, "shared", "changed_weights", 0), 896 * 4864 + 1),
                (("groups", 0, "local", "max_abs_loss"), float("nan")),
                (("groups", 0, "local", "winner_disagreements"), 385),
            ],
        )

    def test_candidate_and_byte_pins(self):
        # Keep synthetic evaluation files entirely in memory.
        raw = {
            "summary.json": json.dumps(archive()).encode(),
            "physical.json": json.dumps(live()).encode(),
        }
        read = Path.read_bytes
        exists = Path.exists
        with (
            patch.object(Path, "read_bytes", lambda p: raw[p.name] if p.name in raw else read(p)),
            patch.object(Path, "exists", lambda p: p.name in raw or exists(p)),
            patch.dict(audit.ARCHIVE, dict.fromkeys(raw)),
        ):
            audit.verify(candidate=True)
            with self.assertRaises(ValueError):
                audit.verify()
            audit.ARCHIVE.update({k: sha256(v).hexdigest() for k, v in raw.items()})
            audit.verify()
            raw["summary.json"] += b" "
            with self.assertRaisesRegex(ValueError, "changed"):
                audit.verify(candidate=True)
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            json.loads('{"a": 1, "a": 2}', object_pairs_hook=audit.unique)

    @unittest.skipUnless(find_spec("numpy"), "Optional bootstrap replay requires NumPy")
    def test_variable_groups_and_exact_replay(self):
        from articles.outcome import report

        data = archive()
        for i, record in enumerate(data["records"]):
            row = record["turns"][0]["methods"]["neighbor"]
            row[0] += i % 17
            row[1] += i % 3
            row[2] += i % 3
        data.update(report(data["records"]))
        audit.check_summary(data, LOCK)
        audit.exact_intervals(data)
        pair = data["comparisons"]["local_over_neighbor"]["nats"]
        pair["high"] = 0.5 * (pair["high"] + pair["gain"])
        audit.check_summary(data, LOCK)  # Plausible interval, wrong random draws.
        with self.assertRaisesRegex(ValueError, "bootstrap"):
            audit.exact_intervals(data)


if __name__ == "__main__":
    unittest.main()
