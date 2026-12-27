"""Offline, synthetic records exercise the reader audit without importing the model."""

import ast
from collections import Counter
from copy import deepcopy
import hashlib
from importlib.util import module_from_spec, spec_from_file_location
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
SPEC = spec_from_file_location("audit_reader", ROOT / "tools" / "audit_reader.py")
audit = module_from_spec(SPEC)
SPEC.loader.exec_module(audit)


def grid(penalties, loss):
    entries = [dict(correct=8150, penalty=p, loss=loss) for p in penalties]
    return dict(grid=entries, selected=entries[-1].copy())


def history_metric(hits, n, loss):
    return dict(correct=hits, percentage=100 * hits / n, loss=loss)


def zero_pair(main=False):
    pair = dict(fixed=0, broken=0, change=0.0, low=0.0, high=0.0, groups=[[3, 0, 8086], [4, 0, 2113]])
    if main:
        pair.update(different=0, readers_up=0, readers_down=0, omit_one_low=0.0, omit_one_high=0.0)
    return pair


def plan(installed=True):
    summary = dict(
        bias=grid(audit.BIAS, 1.55), matrix=grid(audit.MATRIX, 1.45),
        enabled=29, validation=dict(correct=8150, loss=1.48),
    )
    training = dict(
        rows=audit.TUNE, bias_penalty=audit.BIAS[-1], matrix_penalty=audit.MATRIX[-1],
        blind=history_metric(8150, audit.TUNE, 1.4 if installed else 1.6), prefixes={},
    )
    for key in audit.CAPS:
        training["prefixes"][key] = dict(
            feedback_rows=40559 if key == "full" else int(key) * audit.READERS,
            enabled_readers=29,
            methods={
                k: history_metric(8150, audit.TUNE, loss)
                for k, loss in (("table", 1.55), ("all", 1.45), ("enabled", 1.48))
            },
            comparisons={k: {"change": 0.0} for k in audit.contrasts(audit.HISTORY)},
        )
    return dict(
        code=audit.code_hash(),
        split={
            name: dict(texts=n, rows=rows, signature=str(i) * 64)
            for i, (name, (n, rows)) in enumerate(audit.SPLITS.items())
        },
        dimensions=dict(classes=28, readers=67),
        features=dict(fit="4" * 64, feedback="5" * 64, tune="6" * 64),
        parameters="7" * 64,
        base=grid(audit.HEAD, 1.6),
        write=grid(audit.HEAD + (64.0,), 1.4 if installed else 1.7),
        installed=installed, patch=dict(width=1024, rank=27, frobenius=2.0),
        main=dict(deepcopy(summary), common=grid(audit.COMMON, 1.4)),
        local=summary, history=training,
        refit=grid(audit.HEAD, 1.3), refit_bias=grid(audit.BIAS, 1.2),
    )


def report():
    def call(n, unanimous):
        return dict(total=n, unanimous=unanimous, split=n - unanimous)

    history = dict(
        rows=audit.ROWS, comments=audit.COMMENTS, seed=audit.SEED, draws=audit.DRAWS,
        blind=history_metric(15000, audit.ROWS, 1.5), prefixes={},
    )
    for key in audit.CAPS:
        history["prefixes"][key] = dict(
            methods={k: history_metric(15000, audit.ROWS, 1.5) for k in ("table", "enabled", "all")},
            comparisons={k: zero_pair() for k in audit.contrasts(audit.HISTORY)},
        )
    return dict(
        rows=audit.ROWS, readers=audit.READERS, comments=audit.COMMENTS,
        draws=audit.DRAWS, seed=audit.SEED, features="8" * 64, lock="9" * 64,
        unanimous=dict(comments=2800, rows=8400), split=dict(comments=7399, rows=24310),
        blind_ceiling=23198,
        methods={
            k: dict(correct=15000, loss=1.5, macro=15000 / audit.ROWS, unanimous=4800, split=10200)
            for k in audit.METHODS.split()
        },
        calls=dict(eligible=call(19000, 5000), local_eligible=call(19000, 5000),
                   plain=call(7000, 1800), tight=call(4000, 1000), local=call(4000, 1000)),
        certified_disagreements=dict(plain=0, tight=0, local=0),
        comparisons={k: zero_pair(main=True) for k in audit.contrasts(audit.PAIRS)},
        goals=dict(personalize=False, added_value=False, shared_edit=False, half_calls=True),
        lift_error=1e-10, history=history,
    )


def physical(installed=True):
    result = dict(lock="9" * 64, torch="2.5.1", device="cpu", selected=installed,
                  comments=512, judgments=1600, changed=896 * 1024, relative_norm=0.015,
                  restored=True, max_centered_logit_difference=0.00001, top_changed=1)
    if installed:
        result.update(routed_changed=1, calls_changed=2)
    return result


def replace(data, where, value):
    data = deepcopy(data)
    here = data
    keys = where.split(".")
    for part in keys[:-1]:
        here = here[int(part) if type(here) is list else part]
    last = keys[-1]
    here[int(last) if type(here) is list else last] = value
    return data


class SelectionTests(unittest.TestCase):
    def test_digest_matches_the_two_source_manifests(self):
        folder = ROOT / "perspective"

        def source_list(module, function):
            tree = ast.parse((folder / (module + ".py")).read_text(encoding="utf8"))
            fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == function)
            return next(ast.literal_eval(n.iter) for n in fn.body if isinstance(n, ast.For))

        def block(base, names):
            return "".join((base / name).read_text(encoding="utf8") for name in names).encode()

        recipe = hashlib.sha256(block(ROOT, source_list("capture", "recipe"))).hexdigest()
        study = block(folder, source_list("study", "code"))
        self.assertEqual(audit.code_hash(), hashlib.sha256(recipe.encode() + study).hexdigest())

    def test_expected_comparisons_match_experiment_source(self):
        for module, name, pairs in (("outcomes", "CONTRASTS", audit.PAIRS),
                                    ("history", "PAIRS", audit.HISTORY)):
            tree = ast.parse((ROOT / "perspective" / (module + ".py")).read_text(encoding="utf8"))
            literal = next(ast.literal_eval(obj.value) for obj in tree.body
                           if isinstance(obj, ast.Assign) and obj.targets[0].id == name)
            expected = audit.contrasts(pairs)
            self.assertCountEqual(literal, expected.values())
        self.assertEqual(len(audit.contrasts(audit.PAIRS)), 21)
        self.assertEqual(len(audit.contrasts(audit.HISTORY)) * len(audit.CAPS), 25)

    def test_validation_ties_and_authorization_boundary(self):
        lower = dict(loss=1.0, correct=499)
        original = dict(loss=1.1, correct=500)
        self.assertTrue(audit.permitted(original, lower, 200))
        self.assertFalse(audit.permitted(original, lower, 199))
        self.assertFalse(audit.permitted(original, dict(lower, loss=1.1), 200))
        record = grid(audit.HEAD, 1.0)
        self.assertEqual(audit.grid(record, audit.HEAD, "head")["penalty"], 16)
        record["selected"] = record["grid"][0]
        with self.assertRaises(ValueError):
            audit.grid(record, audit.HEAD, "head")

    def test_lock_and_history_tampering(self):
        frozen = plan()
        audit.check_lock(frozen)
        for key, value in (
            ("code", "0" * 64), ("split.feedback.rows", 40558), ("dimensions.classes", 27),
            ("base.grid.1.loss", 1.5), ("refit.grid.1.penalty", 2.0), ("refit_bias.grid.1.correct", True),
            ("installed", 1), ("installed", False), ("patch.rank", 28), ("patch.width", 1023),
            ("patch.frobenius", float("inf")), ("main.validation.correct", 8000),
            ("local.validation.loss", 1.6), ("local.matrix.selected.loss", 1.42),
            ("main.common.grid.0.loss", 0.01), ("history.blind.loss", 1.6),
            ("history.bias_penalty", 1.5), ("history.matrix_penalty", 20.0),
            ("history.prefixes.4.feedback_rows", 267), ("history.prefixes.64.feedback_rows", 4289),
            ("history.prefixes.full.feedback_rows", 40558),
            ("history.prefixes.16.comparisons.table_minus_blind.change", -0.1),
            ("history.prefixes.full.methods.table.loss", 1.56),
            ("history.prefixes.256.methods.enabled.percentage", 49.0),
            ("history.prefixes.256.enabled_readers", 0), ("history.prefixes.full.enabled_readers", 28),
        ):
            with self.subTest(field=key), self.assertRaises(ValueError):
                audit.check_lock(replace(frozen, key, value))

    def test_rejected_update_reuses_local_models(self):
        frozen = plan(False)
        audit.check_lock(frozen)
        audit.check_summary(report(), frozen)
        frozen["local"]["enabled"] = 28
        with self.assertRaisesRegex(ValueError, "Rejected update"):
            audit.check_lock(frozen)


class OutcomeTests(unittest.TestCase):
    def test_one_repair_has_to_agree_across_comparisons(self):
        data, frozen = report(), plan()
        # One reader changes a wrong answer to a correct one on a 3-vote
        # comment, in both the all-reader and enabled-reader versions.
        full = data["history"]["prefixes"]["full"]
        for arm in ("enabled", "all"):
            row = data["methods"][arm]
            row.update(correct=15001, split=10201, macro=row["macro"] + 1 / (500 * audit.READERS))
            full["methods"][arm] = history_metric(15001, audit.ROWS, 1.5)
        for part, spec in ((data, audit.PAIRS), (full, audit.HISTORY)):
            for name, (a, b) in audit.contrasts(spec).items():
                if a not in ("enabled", "all") or b == "all":
                    continue
                p = part["comparisons"][name]
                p.update(fixed=1, change=1 / audit.ROWS, high=3 / audit.ROWS,
                         groups=[[3, 0, 8085], [3, 1, 1], [4, 0, 2113]])
                if part is data:
                    p.update(different=1, readers_up=1, omit_one_high=1 / (audit.ROWS - 600))
        audit.check_summary(data, frozen)
        for part, key in ((data, "enabled_minus_table"), (full, "all_minus_blind")):
            pair = part["comparisons"][key]
            with self.subTest(pair=key), patch.dict(pair, groups=[[3, 0, 8086], [4, 0, 2112], [4, 1, 1]]):
                with self.assertRaisesRegex(ValueError, "net by comment size"):
                    audit.check_summary(data, frozen)
        pairs = data["comparisons"]
        with patch.dict(pairs["enabled_minus_table"], different=2):
            with self.assertRaisesRegex(ValueError, "label differences"):
                audit.check_summary(data, frozen)
        with patch.dict(pairs["enabled_minus_table"], fixed=2, broken=1, different=3):
            with self.assertRaisesRegex(ValueError, "paired correctness"):
                audit.check_summary(data, frozen)

    def test_unequal_comment_sizes_and_hidden_cancellation(self):
        pair = dict(fixed=2, broken=2, change=0.0, groups=[[2, 0, 1], [3, -1, 1], [3, 1, 1]],
                    low=-1 / 3, high=1 / 3)
        with patch.multiple(audit, ROWS=8, COMMENTS=3, READERS=4):
            hits = dict(correct=4)
            self.assertEqual(audit.check_pair(pair, hits, hits), {2: 1, 3: 2})
            for change in (
                dict(fixed=0, broken=0), dict(fixed=2, broken=1), dict(change=0.01),
                dict(low=-0.01), dict(high=0.01), dict(low=float("nan")), dict(high=0.34),
                dict(groups=[[2, 0, 1], [3, 0, 1], [3, 0, 1]]),
                dict(groups=[[2, 0, 1], [3, 1, 1], [3, -1, 1]]),
                dict(groups=[[2, -3, 1], [3, 0, 1], [3, 3, 1]]),
                dict(groups=[[2, 0, True], [3, -1, 1], [3, 1, 1]]),
                dict(groups=[[2, 0, 1], [3, 0, 2]]),
            ):
                with self.subTest(change=change), self.assertRaises(ValueError):
                    audit.check_pair(dict(pair, **change), hits, hits)

    def test_leave_one_reader_endpoints(self):
        row = dict(readers_up=1, readers_down=1, fixed=3, broken=2, change=1 / audit.ROWS,
                   omit_one_low=-2 / (audit.ROWS - 500), omit_one_high=3 / (audit.ROWS - 600))
        a = b = dict(macro=0.5)
        audit.check_reader_effects(row, a, b)
        for trial in (
            dict(readers_up=0), dict(readers_down=3), dict(omit_one_low=0.1),
            dict(omit_one_high=3.11 / 29999), dict(omit_one_low=-4 / (audit.ROWS - 500)),
        ):
            with self.subTest(trial=trial), self.assertRaises(ValueError):
                audit.check_reader_effects(dict(row, **trial), a, b)
        with self.assertRaisesRegex(ValueError, "No reader lost"):
            audit.check_reader_effects(dict(row, readers_down=0, broken=3, change=0.0), a, b)

    def test_calls_partition_repairs_and_disagreements(self):
        frozen = plan()
        data = report()
        pairs = data["comparisons"]
        pairs["enabled_minus_table"].update(fixed=3, broken=1, different=5)
        pairs["enabled_minus_all"].update(fixed=1, broken=2, different=4)
        pairs["all_minus_table"].update(fixed=5, broken=2, different=9)
        audit.check_calls(data, frozen)
        for path, value in (
            ("comparisons.all_minus_table.fixed", 4), ("comparisons.all_minus_table.broken", 1),
            ("comparisons.all_minus_table.different", 8),
            ("comparisons.local_minus_local_table.different", 4001),
            ("comparisons.enabled_minus_all.different", 13711),
            ("calls.tight", dict(total=4, unanimous=1, split=3)),
            ("calls.tight", dict(total=6000, unanimous=1900, split=4100)),
            ("calls.plain.total", 6000),
        ):
            with self.subTest(path=path), self.assertRaises(ValueError):
                audit.check_calls(replace(data, path, value), frozen)

    def test_goal_boundaries(self):
        data = report()
        pairs = data["comparisons"]
        pairs["enabled_minus_blind"].update(change=0.01, low=0.0001)
        pairs["enabled_minus_table"].update(change=0.0025, low=0.0001)
        pairs["enabled_minus_local"].update(change=0.0002, low=0.0001)
        data["calls"]["tight"]["total"] = 9500
        self.assertTrue(all(audit.goals(data).values()))
        pairs["enabled_minus_blind"]["low"] = 0.0
        pairs["enabled_minus_table"]["change"] = 0.00249
        pairs["enabled_minus_local"]["low"] = 0.0
        data["calls"]["tight"]["total"] += 1
        self.assertFalse(any(audit.goals(data).values()))
        data["calls"]["eligible"]["total"] = data["calls"]["tight"]["total"] = 0
        self.assertFalse(audit.goals(data)["half_calls"])

    def test_summary_tampering(self):
        data, frozen = report(), plan()
        self.assertEqual(audit.check_summary(data, frozen), {3: 8086, 4: 2113})
        for key, value in (
            ("seed", 0), ("draws", 10001), ("lift_error", 1e-6),
            ("features", "5" * 64), ("certified_disagreements.tight", False),
            ("readers", 68), ("split.comments", 7400), ("blind_ceiling", 18000),
            ("methods.unknown", {}), ("methods.blind.loss", 1.61),
            ("methods.common.macro", 1.0), ("methods.all.unanimous", 1),
            ("calls.local", dict(total=23000, unanimous=5000, split=18000)),
            ("calls.tight.total", 4001), ("goals.personalize", True), ("goals.added_value", 0),
            ("goals.half_calls", False), ("comparisons.extra", {}), ("unexpected", True),
            ("comparisons.enabled_minus_refit.fixed", 1),
            ("comparisons.enabled_minus_constant.readers_up", 1),
            ("comparisons.local_minus_base.omit_one_low", -0.01),
            ("comparisons.write_minus_base.low", -0.001),
            ("comparisons.enabled_minus_table.groups.0.2", 8085),
            ("history.rows", audit.ROWS - 1), ("history.seed", 10),
            ("history.prefixes.4.methods.all.percentage", 46.0),
            ("history.prefixes.4.comparisons.table_minus_blind.change", 0.1),
            ("history.prefixes.16.comparisons.all_minus_table.groups.0.0", 2),
            ("history.prefixes.64.comparisons.all_minus_blind.broken", 1),
            ("history.prefixes.256.comparisons.enabled_minus_blind.high", 0.01),
            ("history.prefixes.full.methods.table.loss", 2.0),
            ("history.prefixes.full.comparisons.enabled_minus_table.high", 0.01),
        ):
            with self.subTest(field=key), self.assertRaises(ValueError):
                audit.check_summary(replace(data, key, value), frozen)
        missing = deepcopy(data)
        del missing["comparisons"]["all_minus_common"]
        with self.assertRaises(ValueError):
            audit.check_summary(missing, frozen)


class ArchiveTests(unittest.TestCase):
    def test_measurements_include_candidate_after_rejection(self):
        sizes = Counter({3: 8086, 4: 2113})
        for installed in (True, False):
            frozen, record = plan(installed), physical(installed)
            audit.check_physical(record, frozen, sizes)
            for name, value in (
                ("comments", 511), ("judgments", 1500), ("selected", not installed),
                ("changed", 0), ("changed", 896 * 1024 + 1), ("top_changed", 513),
                ("restored", 1), ("restored", False), ("relative_norm", -0.001),
                ("max_centered_logit_difference", float("inf")), ("calls_changed", 1601),
            ):
                with self.subTest(field=name), self.assertRaises(ValueError):
                    audit.check_physical(dict(record, **{name: value}), frozen, sizes)

    def test_digest_pins_and_explicit_linkage(self):
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            pins = {}

            def write(name, payload):
                raw = json.dumps(payload).encode()
                (folder / name).write_bytes(raw)
                pins[name] = hashlib.sha256(raw).hexdigest()

            write("lock.json", plan())
            data = dict(report(), lock=pins["lock.json"])
            live = dict(physical(), lock=pins["lock.json"])
            write("summary.json", data)
            write("physical.json", live)
            with patch.object(audit, "ARCHIVE", pins):
                self.assertEqual(audit.verify(folder), data)
                for filename in pins:
                    f = folder / filename
                    raw = f.read_bytes()
                    f.write_bytes(raw + b"\n")
                    with self.assertRaisesRegex(ValueError, "archive digest"):
                        audit.verify(folder)
                    f.write_bytes(raw)
                write("physical.json", dict(live, lock="0" * 64))
                with self.assertRaisesRegex(ValueError, "lock linkage"):
                    audit.verify(folder)
                write("physical.json", live)
                write("summary.json", dict(data, lock="0" * 64))
                with self.assertRaisesRegex(ValueError, "lock linkage"):
                    audit.verify(folder)
        with self.assertRaisesRegex(ValueError, "Duplicate JSON"):
            json.loads('{"rows": 1, "rows": 2}', object_pairs_hook=audit.unique)


if __name__ == "__main__":
    unittest.main()
