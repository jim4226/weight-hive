"""Small artificial decoding and scoring cases. No data, GPU or checkpoint."""

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

from fieldtest import engine
from paired import decode, grade, run
from prospect import tasks

EOS = decode.STOPS[0]


class FakeTokenizer:
    def get_vocab_size(self):
        return 20

    def encode(self, text, **kw):
        return SimpleNamespace(ids=[int(text[0])])

    def decode(self, ids, **kw):
        return "".join(" " if i == 9 else str(i) for i in ids)


class PairTests(unittest.TestCase):
    def test_greedy_reuses_only_identical_prefixes(self):
        sizes = []

        def step(keys, refs):
            sizes.append(len(keys))
            answers = {"a": [[5, EOS], [4, 7, EOS]], "b": [[5, EOS], [3, EOS]]}
            return {
                name: [answers[name][i][len(keys[j][1])] for i, j in a]
                for name, a in refs.items()
            }

        result = decode.generate(("a", "b"), 2, step)
        self.assertEqual(sizes, [2, 3, 1])
        self.assertEqual(
            result, {"a": [[5, EOS], [4, 7, EOS]], "b": [[5, EOS], [3, EOS]]}
        )

    def test_keep_only_parent_writes(self):
        learner = SimpleNamespace(initial="", fit=lambda x, k: x + str(k))
        self.assertEqual(
            run.rebuild_state(learner, [3, 5, 1, 7], [[1, 2], [1, 1], [2, 0], [1, 1]]),
            "57",
        )
        with self.assertRaises(ValueError):
            run.rebuild_state(learner, [0], [[0, 3]])
        with self.assertRaises(ValueError):
            run.rebuild_state(learner, [2, 4], [[2, 1]])

    def test_stopping_and_cap(self):
        result = decode.generate(
            ("a",),
            3,
            lambda k, r: {"a": [[1, decode.STOPS[1], EOS][i] for i, _ in r["a"]]},
        )
        self.assertEqual(result["a"], [[1] * decode.CAP, [decode.STOPS[1]], [EOS]])
        hits, _ = grade.counts(
            [[1] * decode.CAP, [2, EOS]], ["1" * decode.CAP, "2"], FakeTokenizer()
        )
        self.assertEqual(hits, [0, 0, 1, 1, 1, 0, 2, 0, 0])

    def test_grade_complete_pair(self):
        paths = [
            [1, 2, EOS],
            [3, EOS],
            [9, 1, 2, EOS],
            [3, EOS],
            [2, EOS],
            [2, EOS],
            [1, 20, EOS],
            [3, EOS],
        ]
        hits, success = grade.counts(
            paths, ["12", "3"] * 4, FakeTokenizer(), [False, True, True, False]
        )
        self.assertEqual(hits, [1, 2, 4, 5, 8, 1, 5, 1, 2])
        self.assertEqual(success, [True, False, False, False])

    def test_cap_and_paths(self):
        old = [str(i) for i in range(16)]
        tags = run.tags("7", old)
        self.assertEqual(len(run.tags("extra", old)), 49)
        self.assertEqual(len(tags), 13)
        self.assertTrue(all(x.startswith("3-") for x in tags[1:]))
        with TemporaryDirectory() as tmp, patch.object(run, "OUT", Path(tmp)):
            path = run.source("qwen", 0)
            path.parent.mkdir()
            rec = {
                "model": "qwen",
                "protocol": "x",
                "domain": "7",
                "paths": {tag: [[2, EOS]] * 32 for tag in tags},
                "physical": {tag: [8, 0, 0] for tag in tags[:4]},
            }
            path.write_bytes(tasks.serialize(rec))
            self.assertEqual(run.read("qwen", 0, "x", "7", old), rec)
            for example in (
                [],
                [5],
                [EOS, 3],
                [1] * 17,
                [decode.VOCAB, EOS],
                [True, EOS],
            ):
                tampered = json.loads(json.dumps(rec))
                tampered["paths"][tags[2]][0] = example
                path.write_bytes(tasks.serialize(tampered))
                with self.assertRaises(ValueError):
                    run.read("qwen", 0, "x", "7", old)

    def test_prompt_no_key(self):
        item = {
            "text": "The seats are blue and the car is green.",
            "field": "Color of the seats",
        }
        self.assertNotIn("blue", decode.prompt(item).split("Field: ")[1])
        self.assertEqual(
            len(run.tags("unused", [])), 1 + 3 * engine.FOLDS * engine.SEEDS
        )

    def test_guard(self):
        with self.assertRaises(ValueError):
            decode.generate(("a",), 1, lambda x, y: {})
        with self.assertRaises(ValueError):
            decode.generate(("a",), 1, lambda x, y: {"a": [-1]})
