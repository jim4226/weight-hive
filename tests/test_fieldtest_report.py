"""Generated domain counts and an isolated miniature release. No model or corpus."""

import json
import subprocess
import sys
import unittest
from copy import deepcopy
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from fieldtest import report
from tools import audit_fieldtest as audit


def trace(tag):
    if tag in ("base", "examples"):
        return []
    rows = []
    for t in range(12):
        probe = [8, 9, 8, 8, 8] if t else [8, 9, 0, 0, 0]
        audit_counts = probe.copy()
        if tag == "checked":
            vote = [2, 1, 1, 1, 2, 2, 2, 2, 0, 2, 1, 0][t]
            if t == 1:
                audit_counts[1] = 8
            elif t == 2:
                audit_counts[3] = 7
            elif t == 7:
                audit_counts[4] = 7
            action = 0 if t in (1, 2, 7) else vote
        elif tag == "count":
            if t == 1:
                probe[1] = 8
            elif t > 1:
                probe[3] = 6
            vote = action = 1 if not t else 0 if t == 1 else 2
        elif tag == "unchecked":
            vote = action = 2 if not t else 1 if t == 1 else 0
            audit_counts[1] = 0
        else:
            vote = action = 1 if tag == "share" else 2
        rows.append([vote, action, *probe, *audit_counts])
    return rows


def frozen(d, j):
    return 8 + d % 8 + 2 * j


def histories():
    result = []
    for fold in range(4):
        for seed in range(4):
            panel = list(range(fold, 16, 4))
            order = sorted(
                (d for d in range(16) if d not in panel),
                key=lambda d: sha256(
                    f"WH-fieldtest-{fold}-{seed}-{d}".encode()
                ).digest(),
            )
            policies = {}
            for tag in report.POLICIES:
                new, end = [], []
                for j in range(2):
                    curve = []
                    for step in (0, 0, 1, 1, 2):
                        curve.append(
                            [
                                frozen(d, j)
                                + (
                                    step * (-(1 + d % 2) if j else 1 + d % 3)
                                    if tag == "checked"
                                    else 0
                                )
                                for d in panel
                            ]
                        )
                    new.append(curve)
                    returns = []
                    for t, d in enumerate(order):
                        value = frozen(d, j)
                        if tag == "checked":
                            value += -1 if j else 1 + d % 4
                        if tag == "all" or (tag == "local" and t >= 8):
                            value += 2
                        if tag == "examples" and t >= 8:
                            value += 1
                        returns.append(value)
                    end.append(returns)
                policies[tag] = {"new": new, "end": end, "trace": trace(tag)}
            result.append(
                {"fold": fold, "seed": seed, "order": order, "policies": policies}
            )
    return result


def encode(value):
    return (json.dumps(value, sort_keys=True, separators=(",", ":")) + "\n").encode()


def package(records):
    files = {
        "fieldtest/report.py": Path(report.__file__).read_bytes(),
        "fieldtest/__init__.py": b"raise RuntimeError('Unneeded package import')",
        "fieldtest/engine.py": b"# synthetic\n",
        "fieldtest/plan.md": b"Synthetic test\n",
        "fieldtest/inputs.json": b"{}\n",
    }
    protocol = encode(
        {
            "version": audit.VERSION,
            "upstream": "1" * 64,
            "files": {k: sha256(v).hexdigest() for k, v in files.items()},
        }
    )
    files[audit.PUBLIC + "protocol.json"] = protocol
    files[audit.PUBLIC + "commitment.json"] = encode(
        {
            "version": audit.VERSION,
            "protocol": sha256(protocol).hexdigest(),
            "runs": {
                name: [sha256(encode([name, k])).hexdigest() for k in range(16)]
                for name in audit.MODELS
            },
        }
    )
    files[audit.PUBLIC + "physical.json"] = encode(
        {
            name: {"installed": 128, "restorations": 16, "mismatches": i}
            for i, name in enumerate(audit.MODELS)
        }
    )
    # Original-display endpoint totals split evenly across two synthetic groups.
    per_group = {"n": 1024}
    for tag in ("base", "checked"):
        per_group[tag] = (
            sum(sum(r["policies"][tag]["new"][0][-1]) for r in records) // 2
        )
    files[audit.PUBLIC + "overlap.json"] = encode(
        {name: {"seen": per_group, "unseen": per_group} for name in audit.MODELS}
    )
    for name in audit.MODELS:
        files[audit.PUBLIC + name + ".json"] = encode(
            {"records": records, "summary": report.summarize(records)}
        )
    return files


def install(root, files, extra=None):
    for name, raw in files.items():
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(raw)
    hashes = {k: sha256(v).hexdigest() for k, v in files.items()}
    hashes.update(extra or {})
    release = encode({"files": hashes, "version": audit.VERSION})
    (root / audit.PUBLIC / "release.json").write_bytes(release)
    return sha256(release).hexdigest()


class FieldReportTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.records = histories()
        cls.files = package(cls.records)

    def test_scores_memory_and_rewording(self):
        result = report.summarize(self.records)
        self.assertEqual(result, report.summarize(self.records[::-1]))
        self.assertEqual(result["base"]["end"], [35.9375, 42.1875])
        self.assertEqual(result["base"]["new"][0], [35.9375] * 5)
        checked = result["checked"]
        self.assertEqual(checked["votes"], [32, 64, 96])
        self.assertEqual(checked["actions"], [80, 32, 80])
        self.assertEqual(checked["saved"], 4)
        self.assertEqual(result["count"]["actions"], [16, 16, 160])
        self.assertEqual(result["all"]["saved"], 12)
        self.assertEqual(result["local"]["saved"], 4)
        self.assertEqual(result["unchecked"]["saved"], 1)
        self.assertEqual(result["examples"]["votes"], [0, 0, 0])
        self.assertEqual(checked["new_vs_base"][0]["delta"], 12.10938)
        self.assertEqual(checked["new_vs_count"][1]["delta"], -9.375)
        self.assertEqual(checked["end_vs_base"][0]["delta"], 7.8125)
        self.assertEqual(checked["end_vs_count"][1]["delta"], -3.125)
        self.assertEqual(result["all"]["end_vs_local"][0]["delta"], 4.16667)
        self.assertEqual(checked["end_reworded_minus_original"]["delta"], -4.6875)
        self.assertEqual(checked["end_gap_shift_vs_base"]["delta"], -10.9375)
        self.assertEqual(
            result["base"]["end_gap_shift_vs_base"]["interval"], [0.0, 0.0]
        )

    def test_domain_alignment_and_interpolation(self):
        records = deepcopy(self.records)
        delta = [
            121,
            53,
            -42,
            42,
            -100,
            69,
            59,
            -63,
            150,
            12,
            -6,
            -59,
            -14,
            131,
            -47,
            -85,
        ]
        visits = [0] * 16
        for r in records:
            for t, d in enumerate(r["order"]):
                q, rem = divmod(delta[d], 12)
                r["policies"]["checked"]["end"][0][t] = (
                    frozen(d, 0) + q + (visits[d] < rem)
                )
                visits[d] += 1
        self.assertEqual(visits, [12] * 16)
        # Sorted bootstrap sums (in correct counts) straddle -370/-368 and
        # 821/824 at the two quantiles. Nearest-rank intervals fail this check.
        self.assertEqual(
            report.summarize(records)["checked"]["end_vs_base"][0],
            {"delta": 3.59701, "interval": [-5.9904, 13.36385]},
        )

    def test_bad_counts_decisions_and_controls(self):
        for tag, key, indices, value in (
            ("checked", "new", (0, 2, 0), 33),
            ("checked", "new", (1, 2, 2), False),
            ("checked", "trace", (0, 4), 1),
            ("checked", "trace", (1, 1), 1),
            ("checked", "trace", (2, 1), 1),
            ("checked", "trace", (7, 1), 2),
            ("checked", "trace", (0, 2), 17),
            ("count", "trace", (0, 0), 2),
            ("share", "trace", (3, 0), 2),
            ("unchecked", "trace", (1, 1), 0),
            ("local", "new", (1, 2, 1), 30),
            ("local", "end", (1, 3), 29),
            ("local", "end", (0, 11), 28),
            ("examples", "end", (0, 0), 28),
            ("base", "end", (0, 4), 25),
            ("all", "end", (1, 5), -1),
        ):
            with self.subTest(tag=tag, key=key, indices=indices):
                records = deepcopy(self.records)
                part = records[0]["policies"][tag][key]
                for index in indices[:-1]:
                    part = part[index]
                part[indices[-1]] = value
                with self.assertRaises(ValueError):
                    report.summarize(records)

    def test_incomplete_or_stale_schedule(self):
        for mutate in (
            lambda r: r.pop(),
            lambda r: r.__setitem__(0, r[1]),
            lambda r: r[0]["order"].reverse(),
            lambda r: r[0]["policies"].pop("local"),
            lambda r: r[0]["policies"]["count"]["trace"].pop(),
            lambda r: r[0]["policies"]["base"]["new"][0].pop(),
        ):
            records = deepcopy(self.records)
            mutate(records)
            with self.assertRaises(ValueError):
                report.summarize(records)

    def test_isolated_optimized_audit(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            pin = install(root, self.files)
            script = root / "tools" / "audit_fieldtest.py"
            script.parent.mkdir()
            code = Path(audit.__file__).read_text(encoding="utf8")
            script.write_text(code.replace(audit.PIN, pin), encoding="utf8")
            cmd = [sys.executable, "-I", "-S", "-O", str(script)]
            ok = subprocess.run(
                cmd, cwd=root, capture_output=True, text=True, check=False
            )
            self.assertEqual(ok.returncode, 0, ok.stderr)
            self.assertIn("Physical mismatches 1 of 128", ok.stdout)
            (root / "fieldtest" / "engine.py").write_bytes(b"changed\n")
            bad = subprocess.run(
                cmd, cwd=root, capture_output=True, text=True, check=False
            )
            self.assertNotEqual(bad.returncode, 0)
            self.assertIn("Changed file", bad.stderr)

    def test_malformed_releases_and_recomputed_counts(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            for name, mutate in (
                ("qwen", lambda x: x["summary"]["base"]["end"].reverse()),
                ("large", lambda x: x.update(extra=1)),
                ("commitment", lambda x: x["runs"]["qwen"].pop()),
                ("protocol", lambda x: x["files"].pop("fieldtest/engine.py")),
                ("physical", lambda x: x["large"].update(mismatches=129)),
                ("overlap", lambda x: x["qwen"]["unseen"].update(checked=1)),
                ("overlap", lambda x: x["large"]["seen"].update(n=0)),
                (
                    "overlap",
                    lambda x: (
                        x["large"]["seen"].update(n=1028),
                        x["large"]["unseen"].update(n=1020),
                    ),
                ),
            ):
                with self.subTest(file=name):
                    files = self.files.copy()
                    key = audit.PUBLIC + name + ".json"
                    changed = json.loads(files[key])
                    mutate(changed)
                    files[key] = encode(changed)
                    pin = install(root, files)
                    with (
                        patch.object(audit, "ROOT", root),
                        patch.object(audit, "PIN", pin),
                        self.assertRaises(ValueError),
                    ):
                        audit.verify()
            pin = install(root, self.files, {"../elsewhere": "a" * 64})
            with (
                patch.object(audit, "ROOT", root),
                patch.object(audit, "PIN", pin),
                self.assertRaisesRegex(ValueError, "Unexpected public fields"),
            ):
                audit.verify()
