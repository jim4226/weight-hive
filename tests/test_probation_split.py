"""Generated questions and an in-memory file store. No study files required."""

from contextlib import contextmanager
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from probation import fresh
from prospect import fetch, plan, tasks


def unit():
    return dict(instruction="Choose", options=["second", "first"], text=[])


def source(n0, n1):
    rows = [
        dict(id=f"{y}-{j}", input=f"value {y} {j}", output=[option])
        for y, (n, option) in enumerate(((n0, " SECOND. "), (n1, "First")))
        for j in range(n)
    ]
    return {"Definition": ["Choose"], "Instances": rows}


class OldRow(dict):
    def __getitem__(self, field):
        if field == "output":
            raise AssertionError("Prior annotations must not be consulted")
        return super().__getitem__(field)


class FreshSplitTests(unittest.TestCase):
    def test_bounds_and_existing_option_order(self):
        for sizes, expected in [((27, 40), 32), ((8, 18), 16), ((9, 22), 18), ((20, 7), 0)]:
            records = source(*sizes)
            records["Instances"] += [
                OldRow(id="old", input="PREVIOUS input!"),
                OldRow(id="demo", input="Demonstration"),
                dict(id="invalid", input="<|marker", output=["first"]),
                dict(id="many", input="invalid", output=["first", "second"]),
            ]

            def run():
                guard = fresh.exclusions(["previous input"], ["demonstration"])
                return fresh.select("task", records, unit(), guard)

            selected, y, extra = run()
            self.assertEqual(len(y), expected)
            self.assertEqual(len(selected["text"]), expected)
            self.assertEqual(sum(y) * 2, expected)
            self.assertEqual([int(s.split()[1]) for s in selected["text"]], y)
            self.assertEqual(selected["options"], ["second", "first"])
            self.assertEqual(extra, sum(min(16, n) for n in sizes) - expected)
            records["Instances"].reverse()
            self.assertEqual(run(), (selected, y, extra))

    def test_nontransitive_near_duplicates_of_demos(self):
        text = [" ".join(f"w{i}" for i in range(k, k + 20)) for k in range(3)]
        old, demonstration, candidate = text
        original = tasks.Dedup()
        self.assertTrue(original.admit(old))
        self.assertFalse(original.admit(demonstration))
        self.assertTrue(original.admit(candidate))
        protected = fresh.exclusions([old], [demonstration])
        self.assertFalse(protected.admit(candidate))
        self.assertTrue(protected.admit("other fresh question"))

    def test_global_demos_and_only_retained_tasks_block_later_questions(self):
        # A pilot, a rejected task, a retained task and a later task whose demo
        # belongs to the retained task's otherwise eligible pool.
        items = [dict(name=str(i), blob=str(i)) for i in range(4)]
        original = [
            dict(unit(), text=[f"old {i} {j}" for j in range(sum(tasks.SIZE))]) for i in range(4)
        ]
        sources = [source(0, 0), source(7, 7), source(10, 8), source(8, 8)]
        sources[0]["Positive Examples"] = [{"input": "value 0 9"}]
        sources[3]["Negative Examples"] = [{"input": "value 0 8"}]
        spec = tasks.serialize(dict(revision=fetch.REV, tasks=items, dev=1, sizes=tasks.SIZE))
        manifest = SimpleNamespace(read_bytes=lambda: spec)

        def read_inputs(name):
            self.assertEqual(name, "inputs")
            return original

        with (
            patch.object(plan, "STUDY", (1, 2, 3)),
            patch.object(tasks, "DEV", 1),
            patch.object(tasks, "MANIFEST", manifest),
            patch.object(tasks, "load", read_inputs),
            patch.object(tasks, "read", lambda name, blob: sources[int(name)]),
        ):
            x, y, meta = fresh.collect()
        self.assertEqual(meta["counts"], {"2": 16})
        self.assertEqual(set(meta["excluded"]), {"1", "3"})
        self.assertEqual(meta["demonstration_inputs"], 2)
        self.assertEqual(sum(y["2"]), 8)
        self.assertTrue(all(int(s.split()[-1]) < 8 for s in x["2"]["text"]))

    def test_independent_reads_and_write_once(self):
        files = {}
        prompts = {"5": dict(unit(), text=[f"new {j}" for j in range(16)])}
        labels = {"5": [0, 1] * 8}
        summary = dict(
            prior_questions=60 * sum(tasks.SIZE),
            demonstration_inputs=3,
            retained=1,
            counts={"5": 16},
            questions=16,
            excluded={str(i): "insufficient" for i in plan.STUDY[1:]},
        )

        @contextmanager
        def open_file(path, mode):
            self.assertEqual(mode, "xb")
            if path in files:
                raise FileExistsError()
            with BytesIO() as f:
                yield f
                files[path] = f.getvalue()

        x = fresh.ROOT / "inputs.json"
        y = fresh.ROOT / "answers.json"
        with (
            patch.object(fresh, "sources", return_value={"synthetic": True}),
            patch.object(fresh, "collect", return_value=(prompts, labels, summary)),
            patch.object(Path, "exists", lambda p: p in files),
            patch.object(Path, "mkdir", lambda *a, **k: None),
            patch.object(Path, "open", open_file),
            patch.object(Path, "read_bytes", lambda p: files[p]),
        ):
            meta = fresh.prepare()
            self.assertEqual(meta, fresh.prepare())
            self.assertEqual(set(files), {x, y, fresh.MANIFEST})
            self.assertEqual(fresh.check(), sha256(files[fresh.MANIFEST]).hexdigest())
            self.assertNotIn(b"new 0", files[fresh.MANIFEST])
            self.assertEqual(fresh.answers(), {5: labels["5"]})
            answers = files.pop(y)
            self.assertEqual(fresh.inputs(), {5: prompts["5"]})
            files[y] = b"modified"
            self.assertEqual(fresh.inputs(), {5: prompts["5"]})
            with self.assertRaisesRegex(ValueError, "digest changed"):
                fresh.answers()
            with self.assertRaisesRegex(ValueError, "Refusing to replace"):
                fresh.prepare()
            self.assertEqual(files[y], b"modified")
            files[y], files[x] = answers, b"modified"
            self.assertEqual(fresh.answers(), {5: labels["5"]})
            with self.assertRaisesRegex(ValueError, "digest changed"):
                fresh.inputs()
