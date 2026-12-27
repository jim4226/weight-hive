"""Exercise the pinned speed evidence under optimized, isolated Python."""

import ast
from collections import Counter
from copy import deepcopy
import json
from pathlib import Path
import re
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
try:
    from tools import audit_speed as audit
finally:
    sys.path.pop(0)

RECORDS = ROOT / "results" / "reader"


class SpeedAuditTests(unittest.TestCase):
    def setUp(self):
        self.first = json.loads((RECORDS / "timing.json").read_bytes())
        self.record = json.loads((RECORDS / "speed.json").read_bytes())

    def test_recorded_methods_and_balanced_timed_passes(self):
        source = ROOT / "perspective"
        module = ast.parse((source / "speed.py").read_text(encoding="utf8"))
        for item in module.body:
            if isinstance(item, ast.Assign) and item.targets[0].id in ("FILES", "MODES"):
                self.assertEqual(ast.literal_eval(item.value),
                                 audit.SOURCES if item.targets[0].id == "FILES" else audit.MODES)
        cpp = (source / "next.cpp").read_text(encoding="utf8")
        bench = (source / "bench.cpp").read_text(encoding="utf8")
        self.assertIn("PASSES = 16", bench)
        self.assertIn("rep=-2;rep<PASSES", cpp)
        self.assertIn("const int mode=(turn+rep+4)%4;", cpp)
        self.assertIn("if (rep>=0)", cpp)
        self.assertLess(cpp.index("const auto stop=Clock::now()"), cpp.index("std::equal("))
        order = [int(x) for x in re.search(r"order\[\]=\{([0-9,]+)\}", cpp).group(1).split(",")]
        self.assertCountEqual(order, range(4))
        for turn in order:
            self.assertEqual(Counter((turn + i) % 4 for i in range(16)), {i: 4 for i in range(4)})

    def test_validation_and_half_call_boundaries(self):
        audit.check_run(self.record, self.first)
        calls = self.record["calls"]
        boundary = calls["enabled"] // 2
        for value, passed in ((self.first["changed"], True), (boundary, True),
                              (boundary + 1, False), (calls["cascade"], False)):
            calls["runner"] = value
            self.record["half_calls"] = passed
            audit.check_run(self.record, self.first)
            self.record["half_calls"] = not passed
            with self.assertRaisesRegex(ValueError, "Half-call"):
                audit.check_run(self.record, self.first)

    def test_reject_tampering_even_before_pin_check(self):
        for keys, value in (
            (("rows",), 10199), (("seed",), 0), (("compiler",), "unknown"),
            (("flags",), ["-ffast-math"]), (("disagreements",), False), (("disagreements",), 1),
            (("label_changes",), self.first["changed"] - 1), (("half_calls",), 1),
            (("calls", "table"), False), (("calls", "enabled"), 28434),
            (("calls", "cascade"), 15562), (("calls", "runner"), self.first["changed"] - 1),
            (("calls", "runner"), self.first["calls"]["cascade"] + 1),
            (("elapsed_ns", "table"), [1] * 15), (("elapsed_ns", "runner"), [1] * 17),
            (("elapsed_ns", "enabled", 0), 0), (("elapsed_ns", "cascade", 1), True),
            (("elapsed_ns", "runner", 7), 2**63), (("elapsed_ns", "runner", 3), 0.5),
            (("median_ns_per_row", "runner"), float("nan")),
            (("median_ns_per_row", "enabled"), self.first["median_ns_per_row"]["enabled"]),
            (("median_ns_per_row", "bad"), 1.0), (("extra",), True),
        ):
            row = target = deepcopy(self.record)
            for key in keys[:-1]:
                target = target[key]
            target[keys[-1]] = value
            with self.subTest(field=keys, value=value), self.assertRaises(ValueError):
                audit.check_run(row, self.first)

    def test_median_uses_both_middle_samples_and_all_judgments(self):
        times = [1_000_000, 7, 2, 13, 5, 6, 4, 8, 9, 10, 11, 12, 3, 14, 15, 1]
        self.record["elapsed_ns"]["runner"] = times
        values = self.record["median_ns_per_row"]
        values["runner"] = 8.5 / 32710
        audit.check_run(self.record, self.first)
        for wrong in (8.5, 8 / 32710, 8.5 / 10199, 8.5 / 8905, sum(times) / 16 / 32710):
            values["runner"] = wrong
            with self.assertRaisesRegex(ValueError, "median"):
                audit.check_run(self.record, self.first)

    def test_archive_chain_sources_and_optimized_cli(self):
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            for name in ("lock.json", "summary.json", "timing.json", "speed.json"):
                (folder / name).write_bytes((RECORDS / name).read_bytes())
            cmd = [sys.executable, "-B", "-I", "-S", "-O", audit.__file__, "--results", str(folder)]
            run = subprocess.run(cmd, capture_output=True, text=True, timeout=20, check=True)
            self.assertIn("8,905 calls", run.stdout)
            for path in folder.iterdir():
                raw = path.read_bytes()
                path.write_bytes(raw + b"\n")
                with self.subTest(name=path.name), self.assertRaises(ValueError):
                    audit.verify(folder)
                path.write_bytes(raw)
            path = folder / "speed.json"
            for name in audit.SOURCES:
                row = deepcopy(self.record)
                row["code"][name] = "0" * 64
                path.write_bytes(json.dumps(row).encode())
                with self.subTest(name=name), self.assertRaisesRegex(ValueError, "source digests"):
                    audit.verify(folder)
            path.write_bytes(json.dumps(dict(self.record, first="0" * 64)).encode())
            with self.assertRaisesRegex(ValueError, "Earlier timing"):
                audit.verify(folder)
            path.write_bytes(b'{"rows":32710,' + json.dumps(self.record).encode()[1:])
            run = subprocess.run(cmd, capture_output=True, text=True, timeout=20)
            self.assertEqual(run.returncode, 1)
            self.assertIn("Duplicate JSON key", run.stderr)


if __name__ == "__main__":
    unittest.main()
