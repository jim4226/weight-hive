"""Check that the archive readers reject plausible but inconsistent totals."""

from copy import deepcopy
import json
import unittest

from tools import audit_handoff as fixed
from tools import audit_metastep as learned
from tools import audit_single as new


def first(module, mode="every"):
    return json.loads((module.PATH / "summary.json").read_bytes())["groups"][mode][0]


def methods(module):
    return json.loads((module.PATH / "lock.json").read_bytes())["inputs"]["methods"]


class ArchiveTests(unittest.TestCase):
    def test_programs_agree_on_well_formed_rows(self):
        for k in ("every", "quarter"):
            fixed.check_group(first(fixed, k), k)
            learned.row(first(learned, k), first(fixed, k), methods(learned))
            new.group(first(new, k), methods(new))

    def test_report_cannot_credit_hits_without_repairing_errors(self):
        r = first(fixed)
        r["stages"]["first4"]["right"]["guard"][1] += 1
        with self.assertRaises(ValueError):
            fixed.check_group(r, "every")

    def test_no_feedback_during_first_four_predictions(self):
        r = first(fixed, "quarter")
        r["stages"]["first4"]["right"]["three"][0] += 0.25
        with self.assertRaises(ValueError):
            fixed.check_group(r, "quarter")

    def test_different_numbers_of_judgments(self):
        r = first(learned)
        r["n"] += 1
        with self.assertRaises(ValueError):
            learned.row(r, first(fixed), methods(learned))

    def test_values_enforced_for_both_versions(self):
        old = first(fixed)
        for module in (learned, new):

            def check(r):
                if module is learned:
                    learned.row(r, old, methods(learned))
                else:
                    new.group(r, methods(new))

            base = first(module)
            for name, arm, field, value in (
                ("guard_dense", 0, 0, float("nan")),
                ("guard_dense", 1, 0, float("inf")),
                ("guard_dense", 0, 1, -1),
                ("guard_dense", 0, 1, True),
                ("fresh_dense", 1, 1, base["fresh_dense"][1][1] - 1),
                ("fresh_dense", 1, 2, 1),
                ("guard_dense", 1, 2, 0),
            ):
                with self.subTest(archive=module.__name__, method=name, field=field, value=value):
                    r = deepcopy(base)
                    r[name][arm][field] = value
                    with self.assertRaises(ValueError):
                        check(r)

    def test_unconditional_calls_include_all_alternatives(self):
        r = first(new)
        r["static"][1][2] -= 1
        with self.assertRaises(ValueError):
            new.group(r, methods(new))

    def test_no_empty_sessions(self):
        r = first(new)
        r["sessions"] = r["n"]
        with self.assertRaises(ValueError):
            new.group(r, methods(new))


if __name__ == "__main__":
    unittest.main()
