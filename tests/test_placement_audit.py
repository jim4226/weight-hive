"""Synthetic placement records and the already published speech aggregates only."""

import ast
from copy import deepcopy
from hashlib import sha256
from importlib.util import module_from_spec, spec_from_file_location
from itertools import product
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "tools" / "audit_placement.py"
SPEC = spec_from_file_location("audit_placement", SCRIPT)
audit = module_from_spec(SPEC)
SPEC.loader.exec_module(audit)


def replace(obj, path, value):
    obj = deepcopy(obj)
    node = obj
    *parts, last = path.split(".")
    for part in parts:
        node = node[part]
    node[last] = value
    return obj


def shape(digest):
    return dict(features=digest, lift_error=2e-14, scale_min=-0.1, scale_mean=0.95,
                scale_max=1.5, negative=4)


def choices(task):
    if task == "banking":
        return dict(counts=dict(call=1, leave=3, write=10), single="write",
                    assignments="4e855f96ea8806adf464c29d5bf19f9bf0e0ab406436c6890264509afccda801")
    return dict(counts=dict(call=1, leave=65, write=1), single="call",
                assignments=sha256(bytes([1, 2] + [0] * 65)).hexdigest())


def scores(task, hold):
    # Only the banking matched validation/test counts and validation decisions
    # are from published data. Outside test effects are synthetic throughout.
    n, m, units, _ = audit.DESIGN[task, hold]
    actions = choices(task)
    if task == "banking":
        if hold:
            initial, own, outside, chosen, active = 2257, (100, 25), (0, 0), 3614, 206
        else:
            initial, own, outside, chosen, active = 930, (40, 0), (25, 13), 2147, 89
    elif hold:
        initial, own, outside, chosen, active = 15000, (0, 2), (64, 1), -392, 321
    else:
        # One caller with a matching gain and 20 outside regressions,
        # one writer with one outside repair. All unused owners tie.
        initial, own, outside, chosen, active = 7900, (1, 0), (1, 20), 202, 174
    p = m - 1
    matched, other = own[0] - own[1], outside[0] - outside[1]
    net = dict(leave=0, call=3 * p * matched, write=4 * (p * matched + other), choose=chosen)
    programs = {}
    for key, scaled in net.items():
        rows = active if key == "choose" else n if key == "call" else 0
        programs[key] = dict(net_scaled=scaled, active=rows, accuracy=initial / n + scaled / n / (8*p),
                             call_rate=rows / n * 3 / 8)
    programs["single"] = programs[actions["single"]].copy()
    result = dict(rows=n, groups=m, clusters=units, initial=initial,
                  own=dict(fixed=own[0], broken=own[1]), others=dict(fixed=outside[0], broken=outside[1]),
                  programs=programs)
    if hold:
        gains = {a + "_minus_" + b: (programs[a]["net_scaled"] - programs[b]["net_scaled"]) / (8*p*n)
                 for a, b in audit.PAIRS}
        gains.update(matching=matched / n, unrelated=other / (p * n))
        intervals = {k: dict(gain=v, low=v, high=v) for k, v in gains.items()}
        result.update(draws=10000, seed=943715, intervals=intervals,
                      target_met=gains["choose_minus_single"] > 0)
    return result


def publish(folder):
    pins = {}

    def emit(name, record):
        data = json.dumps(record).encode()
        (folder / name).write_bytes(data)
        pins[name] = sha256(data).hexdigest()

    selected = dict(selected=dict(correct=7900))
    emit("lock.json", dict(dimensions=dict(readers=67, classes=28), installed=True,
                           write=selected, base=dict(selected=dict(correct=7880)),
                           features=dict(tune="a" * 64)))
    validation = {k: dict(actions=choices(k), scores=scores(k, False)) for k in ("readers", "banking")}
    emit("placement_lock.json", dict(lock=pins["lock.json"], source=audit.sources(),
                                     shape=shape("a" * 64), validation=validation))
    emit("summary.json", dict(lock=pins["lock.json"], methods=dict(blind=dict(correct=15000)),
                              features="b" * 64))
    emit("placement.json", dict(plan=pins["placement_lock.json"], shape=shape("b" * 64),
                                readers=scores("readers", True), banking=scores("banking", True)))
    return pins


class Choices(unittest.TestCase):
    def test_registered_actions_and_pairs(self):
        tree = ast.parse((ROOT / "perspective" / "placement.py").read_text(encoding="utf8"))
        found = {node.targets[0].id: ast.literal_eval(node.value) for node in tree.body
                 if isinstance(node, ast.Assign) and node.targets[0].id in ("ACTIONS", "COMPARISONS")}
        self.assertEqual(found, {"ACTIONS": audit.ACTIONS, "COMPARISONS": audit.PAIRS})

    def test_speech_validation_recovered(self):
        old, _ = audit.read(ROOT / "results" / "speech", audit.SPEECH, "lock.json")
        frozen = scores("banking", False)
        routing, actual = audit.speech_choice(old, frozen)
        self.assertEqual(actual, choices("banking"))
        self.assertEqual(routing.count(2), 10)
        self.assertEqual(frozen["programs"]["write"]["net_scaled"], 2128)
        for key, value in (
            ("programs.choose.net_scaled", 2148), ("programs.call.net_scaled", 1561),
            ("programs.write.net_scaled", 2127), ("others.fixed", 24), ("initial", 929),
        ):
            with self.subTest(key=key), self.assertRaises(ValueError):
                audit.speech_choice(old, replace(frozen, key, value))

    def test_ties_and_owner_feasibility(self):
        frozen, actions = scores("readers", False), choices("readers")
        audit.check_scores(frozen, actions, "readers", False)
        for key, val in (("single", "write"), ("counts.leave", 64), ("counts.call", True),
                         ("assignments", "Z" * 64)):
            with self.subTest(key=key), self.assertRaises(ValueError):
                audit.check_scores(frozen, replace(actions, key, val), "readers", False)
        # The one write must strictly improve on leaving. Scaling by 4
        # also forces the validation sum to be 2 modulo 4 here.
        for false in (198, 200, 201, 203, 206):
            altered = replace(frozen, "programs.choose.net_scaled", false)
            self.assertFalse(audit.possible_choice(altered, actions["counts"], 1, True))
        zero = deepcopy(frozen)
        for field in ("own", "others"):
            zero[field] = dict(fixed=0, broken=0)
        zero["programs"] = {k: dict(zero["programs"]["leave"]) for k in audit.PROGRAMS}
        zero["programs"]["call"].update(active=zero["rows"], call_rate=0.375)
        all_leave = audit.describe([0] * 67, 0)
        audit.check_scores(zero, all_leave, "readers", False)
        with self.assertRaisesRegex(ValueError, "global choice"):
            audit.check_scores(zero, dict(all_leave, single="call"), "readers", False)
        with self.assertRaisesRegex(ValueError, "Uniform digest"):
            audit.check_scores(zero, dict(all_leave, assignments="0" * 64), "readers", False)

    def test_exhaustive_small_populations(self):
        # Check every pattern of gains for three equally frequent owners.
        # A given baseline outcome can allow repairs or regressions, never both.
        options = set(product([0, 1], repeat=3)) | set(product([0, -1], repeat=3))
        for diff in product(options, repeat=3):
            own = [row[i] for i, row in enumerate(diff)]
            off = [x for i, row in enumerate(diff) for j, x in enumerate(row) if j != i]
            total, rules = 0, []
            for i, d in enumerate(own):
                pay = (0, 6 * d, 4 * (d + sum(row[i] for row in diff)))
                rules.append(pay.index(max(pay)))
                total += max(pay)
            row = dict(rows=3, groups=3, initial=sum(min(r) < 0 for r in diff),
                       own=dict(fixed=own.count(1), broken=own.count(-1)),
                       others=dict(fixed=off.count(1), broken=off.count(-1)),
                       programs=dict(choose=dict(active=rules.count(1), net_scaled=total)))
            counts = audit.describe(rules, 0)["counts"]
            self.assertTrue(audit.possible_choice(row, counts, 1, True))
            self.assertTrue(audit.possible_choice(row, counts, 1, False))

    def test_strict_write_tie_break(self):
        # 66 outside owners. Two matching repairs and 33 other regressions
        # give the caller and the writer exactly 396 units each.
        row = dict(rows=1000, groups=67, initial=500, own=dict(fixed=2, broken=0),
                   others=dict(fixed=0, broken=33), programs=dict(choose=dict(active=20, net_scaled=396)))
        call = dict(call=1, write=0, leave=66)
        write = dict(call=0, write=1, leave=66)
        self.assertTrue(audit.possible_choice(row, call, 1, True))
        row["programs"]["choose"]["active"] = 0
        self.assertFalse(audit.possible_choice(row, write, 1, True))
        self.assertTrue(audit.possible_choice(row, write, 1, False))


class Accounting(unittest.TestCase):
    def test_contrast_limits(self):
        for action, reference, limit in (
            (0, "write", 1), (2, "leave", 1), (1, "write", 5/8),
            (2, "call", 5/8), (1, "leave", 3/8), (2, "write", 0),
        ):
            counts = audit.describe([action] * 14, 0)["counts"]
            self.assertEqual(audit.contrast_limit(counts, reference), limit)
        item = scores("banking", True)
        bad = replace(item, "intervals.write_minus_leave.high", 0.2)
        with self.assertRaisesRegex(ValueError, "No off-owner"):
            audit.check_scores(bad, choices("banking"), "banking", True)
        bad = replace(item, "intervals.choose_minus_call.high", 0.65)
        with self.assertRaisesRegex(ValueError, "contrast range"):
            audit.check_scores(bad, choices("banking"), "banking", True)

    def test_scales(self):
        row = shape("c" * 64)
        audit.check_shape(row, "c" * 64, 100)
        for key, value in (
            ("scale_min", 0.1), ("scale_max", float("inf")), ("scale_mean", 1.49),
            ("lift_error", 1.01e-7), ("lift_error", -0.5), ("negative", True),
            ("negative", 100), ("features", "c" * 63), ("other", 0),
        ):
            with self.subTest(field=key), self.assertRaises(ValueError):
                audit.check_shape(dict(row, **{key: value}), "c" * 64, 100)

    def test_scaled_net_and_pair_units(self):
        row, plan = scores("readers", True), choices("readers")
        audit.check_scores(row, plan, "readers", True)
        self.assertEqual(row["programs"]["call"]["net_scaled"], -396)
        self.assertEqual(row["programs"]["write"]["net_scaled"], -276)
        self.assertEqual(row["intervals"]["matching"]["gain"], -2 / 32710)
        self.assertEqual(row["intervals"]["unrelated"]["gain"], 63 / (66 * 32710))
        for key, value in (
            ("rows", 32709), ("groups", 66), ("clusters", 32710), ("initial", 15001),
            ("seed", 0), ("draws", True), ("target_met", 1), ("target_met", False),
            ("own.fixed", 17711), ("own.broken", -1), ("others.broken", 15000 * 66 + 1),
            ("programs.write.net_scaled", -275), ("programs.call.net_scaled", -395),
            ("programs.choose.net_scaled", -390), ("programs.leave.net_scaled", False),
            ("programs.call.call_rate", 1.0), ("programs.choose.call_rate", 321 / 32710),
            ("programs.choose.accuracy", (15000 - 392) / 32710),
            ("programs.single.active", 0), ("intervals.matching.gain", -1 / 32710),
            ("intervals.unrelated.gain", 63 / 32710), ("intervals.extra", {}),
            ("intervals.choose_minus_single.gain", 4 / 32710),
            ("intervals.choose_minus_single.low", 0.0), ("intervals.matching.high", 0.01),
            ("intervals.call_minus_leave.low", -0.1), ("intervals.call_minus_write.low", -0.7),
            ("intervals.write_minus_leave.high", float("nan")), ("intervals.choose_minus_leave.low", 0.05),
        ):
            with self.subTest(field=key), self.assertRaises(ValueError):
                audit.check_scores(replace(row, key, value), plan, "readers", True)
        with self.assertRaisesRegex(ValueError, "global choice"):
            audit.check_scores(scores("readers", False), dict(plan, single="leave"), "readers", False)
        # An unseen outcome can favor leaving. The validation-selected call
        # must still be reported as the single policy.
        altered = deepcopy(row)
        altered["programs"]["single"] = altered["programs"]["leave"]
        with self.assertRaisesRegex(ValueError, "Frozen single"):
            audit.check_scores(altered, plan, "readers", True)

    def test_zero_lower_endpoint_fails(self):
        row = scores("readers", True)
        for key in ("choose_minus_call", "choose_minus_single"):
            row["intervals"][key]["low"] = 0.0
        with self.assertRaisesRegex(ValueError, "target"):
            audit.check_scores(row, choices("readers"), "readers", True)
        row["target_met"] = False
        audit.check_scores(row, choices("readers"), "readers", True)


class Pins(unittest.TestCase):
    def test_candidate_cli_and_complete_pins(self):
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            pins = publish(folder)
            with patch.object(audit, "ARCHIVE", dict.fromkeys(pins)):
                with self.assertRaisesRegex(ValueError, "archive pin"):
                    audit.verify(folder)
                audit.verify(folder, candidate=True)
            with patch.object(audit, "ARCHIVE", pins):
                audit.verify(folder)
                for name in pins:
                    path = folder / name
                    content = path.read_bytes()
                    path.write_bytes(content + b"\n")
                    with self.subTest(name=name), self.assertRaisesRegex(ValueError, "archive pin"):
                        audit.verify(folder, candidate=True)
                    path.write_bytes(content)
            # A pre-test run must be possible without the test summaries.
            for name in ("summary.json", "placement.json"):
                (folder / name).unlink()
            with patch.object(audit, "ARCHIVE", pins):
                audit.verify(folder, lock_only=True)
            result = subprocess.run(
                [sys.executable, "-B", "-I", "-S", "-O", str(SCRIPT), "--candidate",
                 "--lock-only", "--results", str(folder)], capture_output=True, text=True,
            )
            if audit.ARCHIVE["lock.json"] is None:
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertIn("Candidate check", result.stdout)
            else:
                self.assertNotEqual(result.returncode, 0)
                self.assertIn("archive pin", result.stderr)

    def test_candidate_sources_and_cross_links(self):
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            pins = publish(folder)
            for name, field, value, error in (
                ("placement_lock.json", "lock", "0"*64, "Reader lock"),
                ("placement_lock.json", "source.placement", "0"*64, "source digests"),
                ("placement_lock.json", "validation.banking.actions.assignments", "0"*64, "Recovered"),
                ("placement_lock.json", "shape.features", "0"*64, "Feature link"),
                ("summary.json", "lock", "0"*64, "summary linkage"),
                ("summary.json", "methods.blind.correct", 14999, "Reader test"),
                ("placement.json", "plan", "0"*64, "Placement lock"),
                ("placement.json", "shape.features", "0"*64, "Feature link"),
            ):
                path = folder / name
                original = path.read_bytes()
                changed = replace(json.loads(original), field, value)
                path.write_bytes(json.dumps(changed).encode())
                with self.subTest(field=field), patch.object(audit, "ARCHIVE", dict.fromkeys(pins)):
                    with self.assertRaisesRegex(ValueError, error):
                        audit.verify(folder, candidate=True)
                path.write_bytes(original)
            with self.assertRaisesRegex(ValueError, "Repeated JSON"):
                json.loads('{"a": 1, "a": 2}', object_pairs_hook=audit.unique)


if __name__ == "__main__":
    unittest.main()
