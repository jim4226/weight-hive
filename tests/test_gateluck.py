"""Synthetic practice, forecasts and counts only. No model or study input is needed."""

import unittest
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from gateluck import grade, run
from gateluck import summary as s
from probation import learn
from probation import predict as base
from prospect import plan, seal, stream
from prospect.edit import Views


class Share:
    machine = SimpleNamespace(restored=lambda: True)

    def choose(self, u, counts):
        return stream.SHARE


def examples(signs):
    a = np.array([1, -1] * 24)
    v = Views(np.tile(a[None, :, None], (2, 1, 1)), np.zeros((2, 48)))
    return {k: v for k in signs}, {k: (a * z > 0).astype("uint8") for k, z in signs.items()}


class Gates(unittest.TestCase):
    def test_extremes_match_probation(self):
        signs = dict(enumerate((1, -1, -1, 1, -1, 1, 1)))
        order = tuple(signs)
        replay = [plan.replay(0, 0, order, t) for t in range(len(order))]
        for j in (0, 1):
            args = (*examples(signs), order, replay, j, 20.0)
            for install in (True, False):
                with patch.object(s, "admit", return_value=install):
                    h = run.trajectory("adaptive", *args, Share(), 0, 0)
                with patch.object(learn, "promote", return_value=install):
                    expected = learn.learn("probation", *args, 10, Share())
                direct = learn.learn("wait" if install else "private", *args, 10, Share())
                np.testing.assert_array_equal(h.paths, expected.paths)
                np.testing.assert_array_equal(h.paths[:, 2:11], direct.paths[:, 2:11])
                self.assertTrue(h.admissions)
                self.assertEqual(h.admissions.keys(), expected.admissions.keys())
                for ref in (expected, direct):
                    np.testing.assert_array_equal(h.parents, ref.parents)
                    self.assertEqual(h.ranks, ref.ranks)
                    self.assertEqual(h.clones.keys(), ref.clones.keys())
                    for key in h.clones:
                        np.testing.assert_array_equal(h.clones[key], ref.clones[key])

    def test_rejected_probe_still_updates_only_future_draws(self):
        signs = dict(enumerate((1, 1, -1, -1, 1)))
        x, y = examples(signs)
        with patch.object(s, "admit", return_value=False) as draw:
            h = run.trajectory("adaptive", x, y, tuple(signs), [()] * 5, 0, 20, Share(), 1, 2)
        self.assertEqual(
            [c.args[4:] for c in draw.call_args_list], [(0, 0, 0), (1, 1, 1), (2, 1, 2), (3, 2, 3)]
        )
        self.assertEqual(run.record(h.paths), "RrRrp")
        self.assertEqual(len(h.clones), 5)
        self.assertTrue(np.all(np.array(h.parents) == 0))

    def test_exact_hash_and_history(self):
        spec = s.RUNS[0]
        for tag, numerator, denominator in (
            ("adaptive", 2, 5),
            ("p25", 1, 4),
            ("p50", 2, 4),
            ("p75", 3, 4),
        ):
            for f, seed, j, _, _ in s.RUNS:
                for t in (0, 17, 42):
                    src = f"wh-test-and-fork-1|gateluck-1|{f}|{seed}|{j}|{t}".encode("ascii")
                    draw = int.from_bytes(sha256(src).digest(), "big")
                    self.assertEqual(
                        s.admit(tag, f, seed, j, t, 1, 3), draw * denominator < (numerator << 256)
                    )
        # The first draw is between .25 and .50. The final offer cannot be checked.
        record = "R" + "k" * 42 + "p"
        self.assertEqual(s.account("p25", spec, record)["saved"], 2)
        for tag, value in (("p50", record), ("probation", record), ("p25", record[:-1] + "a")):
            with self.assertRaises(ValueError):
                s.account(tag, spec, value)

    def test_non_pending_steps_leave_estimate_unchanged(self):
        with patch.object(s, "admit", return_value=False) as draw:
            totals = s.account("adaptive", s.RUNS[0], "fkRkrr" + "k" * 37 + "p")
        self.assertEqual(
            [c.args[4:] for c in draw.call_args_list], [(2, 0, 0), (4, 1, 1), (5, 1, 2)]
        )
        self.assertEqual((totals["kept"], totals["saved"], totals["shared"]), (39, 5, 0))

    def test_task_pairing_over_all_schedules(self):
        # Different widths must have the same task weight. Each trajectory has one
        # positive gate. On the panel only, installing it raises accuracy to 100%.
        widths = [16, 32] + [0] * 53
        counts, records = {}, {}
        for tag in s.NAMES:
            history = []
            writes = [0] * 5
            for fold, seed, j, _, _ in s.RUNS:
                accepted = tag == "probation" or s.admit(tag, fold, seed, j, 0, 0, 0)
                writes[fold] += accepted
                history.append(("A" if accepted else "R") + "k" * 43)
            records[tag] = history
            before = [8 * w for w in widths]
            after = [w * (16 + writes[i % 5]) // 2 for i, w in enumerate(widths)]
            counts[tag] = {f: [32 * w for w in widths] for f in s.FIELDS[1:]}
            counts[tag]["panel"] = [before] + [after] * 4
        result = s.scores({"sizes": widths, "counts": counts, "records": records})
        delta = result["contrasts"]["probation-adaptive"]["new"]
        rows = records["adaptive"]
        d = [50 * sum(r[0] == "R" for r in rows[t : t + 16]) / 16 for t in (0, 16)]
        self.assertEqual(delta["delta"], sum(d) / 2)
        self.assertEqual(delta["interval"], sorted(d))
        self.assertEqual(result["results"]["probation"]["shared_per_run"], 1.0)


class Forecasts(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.spec = s.RUNS[0]
        fold, seed, j, panel, order = cls.spec
        x, y = examples(dict.fromkeys(plan.STUDY, 1))
        cls.widths = {k: 18 if k == panel[0] else 32 for k in plan.STUDY if k != order[-1]}
        q = {k: x[k].part(slice(0, w)) for k, w in cls.widths.items()}
        cls.truth = {k: y[k][:w].tolist() for k, w in cls.widths.items()}
        cls.args = ("qwen", Share(), x, y, q, 20.0, 10.0, "bank", 1, cls.spec)
        h = learn.learn(
            "probation",
            {k: x[k] for k in order},
            {k: y[k] for k in order},
            order,
            base.predict.sample(fold, seed),
            j,
            20.0,
            10.0,
            Share(),
        )
        fields = ("paths", "probes", *s.FIELDS[1:])
        cls.reference = {
            k: np.stack([a] * (run.REFERENCE + 1))
            for k, a in zip(fields, (h.paths, *base.project(h, q, panel, order, j)), strict=True)
        }
        tmp = TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.cache = Path(tmp.name)
        with (
            patch.object(run, "CACHE", cls.cache),
            patch.object(run, "checked", return_value="protocol"),
        ):
            run.predict_one(*cls.args)
            cls.data = base.unpack(run.path("qwen", 1))

    def test_resume_requires_same_source(self):
        with (
            patch.object(run, "CACHE", self.cache),
            patch.object(run, "checked", return_value="protocol"),
            patch.object(run, "episode", side_effect=AssertionError("Failed to resume")),
        ):
            run.predict_one(*self.args)
            with self.assertRaises(ValueError):
                run.predict_one(*self.args[:7], "wrong-bank", 1, self.spec)

    def test_timing_padding_and_placement(self):
        run.validate(self.data, self.spec, self.widths, self.reference)
        a = s.GATES.index("p25")
        self.assertEqual(self.data["paths"][a, 0, 10], stream.FORK)
        self.assertEqual(self.reference["paths"][run.REFERENCE, 0, 10], stream.SHARE)
        for field, idx in (
            ("first", (a, 1, 0)),
            ("end", (a, -1, 0)),
            ("cap", (a, 0, 0)),
            ("panel", (a, 0, 0, 0)),
            ("paths", (a, 0, 10)),
        ):
            with self.subTest(field=field), self.assertRaises(ValueError):
                changed = {**self.data, field: self.data[field].copy()}
                changed[field][idx] = (int(changed[field][idx]) + 1) % 2
                run.validate(changed, self.spec, self.widths, self.reference)

    def test_scores_from_synthetic_answers(self):
        def commitment(h):
            return {"hashes": [seal.digest(h)]}

        with (
            patch.object(s, "RUNS", (self.spec,)),
            patch.object(base, "unpack", side_effect=[self.reference, self.data]),
        ):
            raw = grade.score("qwen", self.truth, commitment(self.data), commitment(self.reference))
        panel, order = self.spec[3:]
        counts = raw["counts"]["probation"]
        self.assertEqual([row[panel[0] - 5] for row in counts["panel"]], [9, 18, 18, 18, 18])
        self.assertEqual([counts["first"][k - 5] for k in order[:3]], [16, 16, 32])
        self.assertEqual(counts["end"][order[-1] - 5], 0)
        self.assertEqual(raw["records"]["probation"], ["A" + "k" * 43])

    def test_no_grading_before_seals(self):
        with TemporaryDirectory() as temp, patch.object(s, "LOCK", Path(temp) / "bad"):
            s.LOCK.write_bytes(b"changed")
            with (
                patch.object(run, "manifest", return_value=b"expected"),
                patch.object(grade.fresh, "answers") as answers,
            ):
                with self.assertRaises(ValueError):
                    grade.grade()
                answers.assert_not_called()


if __name__ == "__main__":
    unittest.main()
