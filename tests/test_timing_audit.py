"""Synthetic reader timing records. No benchmark, fitted state or dataset needed."""

import hashlib
import json
import subprocess
import sys
import unittest
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from tools import audit_timing as audit


def encode(obj):
    return json.dumps(obj, sort_keys=True).encode()


def digest(obj):
    return hashlib.sha256(encode(obj)).hexdigest()


def fixture():
    lock = {
        "code": audit.study_code(),
        "split": {"test": {"texts": 10199, "rows": 32710}},
        "dimensions": {"readers": 67, "classes": 28},
        "main": {"enabled": 31},
    }
    summary = {
        "lock": digest(lock),
        "rows": 32710,
        "comments": 10199,
        "readers": 67,
        "calls": {
            "eligible": {"total": 18000},
            "plain": {"total": 12000},
            "tight": {"total": 5000},
        },
        "certified_disagreements": {"plain": 0, "tight": 0, "local": 0},
        "comparisons": {"enabled_minus_table": {"different": 1900, "fixed": 900, "broken": 650}},
        "methods": {"enabled": {"correct": 18150}, "table": {"correct": 17900}},
    }
    # Distinct odd/even middle values and an outlier separate the median from the mean.
    order = [11, 2, 4, 13, 10000, 7, 0, 5, 14, 1, 9, 10, 6, 12, 3, 8]
    start = {k: (i + 1) * 100000 for i, k in enumerate(audit.MODES)}
    timing = {
        "lock": digest(lock),
        "scores": digest(summary),
        "code": {
            f: hashlib.sha256((audit.ROOT / "perspective" / f).read_bytes()).hexdigest()
            for f in audit.SOURCES
        },
        "compiler": {"name": "g++", "version": "13.2.0", "flags": audit.FLAGS.copy()},
        "system": "test",
        "machine": "synthetic",
        "python": "3.11",
        "numpy": "2.4",
        "seed": 934092,
        "warmups": 2,
        "passes": 16,
        "rows": 32710,
        "compile_gate_ns": 123456,
        "changed": 1900,
        "disagreements": 0,
        "calls": {
            "blind": 0,
            "table": 0,
            "enabled": 18000,
            "plain": 12000,
            "tight": 5000,
            "leader": 9500,
            "gap": 14000,
            "cascade": 6700,
        },
        "elapsed_ns": {k: [v + x for x in order] for k, v in start.items()},
        "median_ns_per_row": {k: (v + 7.5) / 32710 for k, v in start.items()},
    }
    return lock, summary, timing


class TimingAuditTest(unittest.TestCase):
    def setUp(self):
        self.folder = Path(self.enterContext(TemporaryDirectory()))
        self.lock, self.summary, self.timing = fixture()
        for name, obj in (("lock", self.lock), ("summary", self.summary), ("timing", self.timing)):
            (self.folder / (name + ".json")).write_bytes(encode(obj))

    def test_machine_can_be_unknown(self):
        path = self.folder / "timing.json"
        self.timing["machine"] = ""
        path.write_bytes(encode(self.timing))
        audit.verify(self.folder, candidate=True)
        for value in (None, True, 32, "   "):
            self.timing["machine"] = value
            path.write_bytes(encode(self.timing))
            with self.assertRaisesRegex(ValueError, "architecture"):
                audit.verify(self.folder, candidate=True)

    def test_candidate_cli_and_pin(self):
        cmd = [
            sys.executable,
            "-I",
            "-S",
            "-O",
            str(Path(audit.__file__)),
            "--results",
            str(self.folder),
            "--candidate",
        ]
        result = subprocess.run(cmd, capture_output=True, text=True, check=True, timeout=20)
        stamp = digest(self.timing)
        self.assertIn(stamp, result.stdout)
        with patch.object(audit, "TIMING_SHA256", stamp):
            self.assertEqual(audit.verify(self.folder), (self.timing, stamp))
            (self.folder / "timing.json").write_bytes(encode(self.timing) + b"\n")
            with self.assertRaisesRegex(ValueError, "archive digest"):
                audit.verify(self.folder)
            audit.verify(self.folder, candidate=True)

    def test_both_upstream_files_and_source_digests_are_bound(self):
        for name in ("lock", "summary"):
            path = self.folder / (name + ".json")
            before = path.read_bytes()
            path.write_bytes(before + b"\n")
            with self.subTest(name=name), self.assertRaises(ValueError):
                audit.verify(self.folder, candidate=True)
            path.write_bytes(before)
        for name in audit.SOURCES:
            data = deepcopy(self.timing)
            data["code"][name] = "0" * 64
            (self.folder / "timing.json").write_bytes(encode(data))
            with self.subTest(name=name), self.assertRaisesRegex(ValueError, "Benchmark source"):
                audit.verify(self.folder, candidate=True)
        self.lock["code"] = "0" * 64
        self.summary["lock"] = self.timing["lock"] = digest(self.lock)
        self.timing["scores"] = digest(self.summary)
        for name, obj in (("lock", self.lock), ("summary", self.summary), ("timing", self.timing)):
            (self.folder / (name + ".json")).write_bytes(encode(obj))
        with self.assertRaisesRegex(ValueError, "Study source"):
            audit.verify(self.folder, candidate=True)

    def test_invalid_calls_and_intersection_bounds(self):
        for mode, value in (
            ("blind", 1),
            ("table", False),
            ("enabled", 18001),
            ("plain", 12345),
            ("tight", 4999),
            ("cascade", 1899),
            ("cascade", 9501),
            ("cascade", 2000),  # Union exceeds 18,000, though both totals individually fit.
            ("gap", -1),
            ("leader", 12100),
        ):
            item = deepcopy(self.timing)
            item["calls"][mode] = value
            with self.subTest(mode=mode, value=value), self.assertRaises(ValueError):
                audit.check_calls(item, self.summary, self.lock)
        self.summary["comparisons"]["enabled_minus_table"]["broken"] += 1
        with self.assertRaisesRegex(ValueError, "repairs"):
            audit.check_calls(self.timing, self.summary, self.lock)

    def test_wrong_units_missing_passes_and_invalid_metadata(self):
        for keys, value in (
            (("warmups",), 1),
            (("passes",), 15),
            (("seed",), 42),
            (("compile_gate_ns",), 0),
            (("compiler", "version"), ""),
            (("compiler", "flags"), ["-ffast-math"]),
            (("machine",), 1),
            (("median_ns_per_row", "tight"), 500007.5),
            (("median_ns_per_row", "leader"), float("nan")),
            (("elapsed_ns", "enabled"), [4] * 15),
            (("elapsed_ns", "gap", 0), 0),
            (("elapsed_ns", "tight", 1), True),
            (("elapsed_ns", "cascade", 2), 2.5),
        ):
            item = target = deepcopy(self.timing)
            for key in keys[:-1]:
                target = target[key]
            target[keys[-1]] = value
            with self.subTest(keys=keys), self.assertRaises(ValueError):
                audit.check_timer(item)

    def test_candidate_rejects_duplicate_keys_and_disagreement(self):
        path = self.folder / "timing.json"
        path.write_bytes(b'{"seed":934092,' + encode(self.timing)[1:])
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            audit.verify(self.folder, candidate=True)
        self.timing["disagreements"] = 1
        path.write_bytes(encode(self.timing))
        with self.assertRaises(ValueError):
            audit.verify(self.folder, candidate=True)


if __name__ == "__main__":
    unittest.main()
