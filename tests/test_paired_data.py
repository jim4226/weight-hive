"""Synthetic checks for paired sampling. No real questions or grading keys."""

import json
import unittest
from copy import deepcopy
from dataclasses import replace
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from paired import data
from paired.data import old


def dialogue(text, names):
    slots = [
        {"slot": name, "start": text.index(v), "exclusive_end": text.index(v) + len(v)}
        for name, v in names
    ]
    frame = {"service": "Desk_1", "slots": slots}
    return {
        "dialogue_id": "7",
        "turns": [{"speaker": "USER", "utterance": text, "frames": [frame]}],
    }


FIELDS = {("Desk_1", k): "Field " + k for k in ("cost", "city", "time")}
REQUEST = dialogue("Book North Park for 12.50 dollars", [("city", "North Park"), ("cost", "12.50")])


def length(value):
    return tuple(range(len(value.split())))


def scan(turns, tokens=length, fields=FIELDS, used=(), texts=()):
    return list(data.pairs("train", turns, fields, tokens, used, texts))


class Pairs(unittest.TestCase):
    def test_exact_spans_and_token_bounds(self):
        domain, pair = scan(REQUEST)[0]
        self.assertEqual(domain, "Desk")
        self.assertEqual({s.answer for s in pair.ordered()}, {"North Park", "12.50"})
        self.assertTrue(scan(REQUEST, lambda _: tuple(range(12))))
        for n in (0, 13):
            self.assertEqual(scan(REQUEST, lambda _, count=n: tuple(range(count))), [])
        self.assertFalse(scan(REQUEST, fields=dict.fromkeys(FIELDS, "Identical field")))

    def test_screening(self):
        for case in (
            dialogue("Newark to NEW today", [("city", "Newark"), ("time", "NEW")]),
            dialogue("Use Red Valley Hall now", [("city", "Red Valley"), ("cost", "Valley Hall")]),
            dialogue("Use A-B and a b now", [("city", "A-B"), ("cost", "a b")]),
            dialogue("Use 8 and 9", [("city", "8"), ("cost", "9")]),
            dialogue("Find a cost of ... in Rome", [("city", "Rome"), ("cost", "...")]),
            dialogue(
                "Go to Oslo or Rome at noon", [("city", "Oslo"), ("city", "Rome"), ("time", "noon")]
            ),
        ):
            self.assertEqual(scan(case), [])
        for speaker, n in (("SYSTEM", 1), ("USER", 2)):
            item = deepcopy(REQUEST)
            item["turns"][0]["speaker"] = speaker
            item["turns"][0]["frames"] *= n
            self.assertFalse(scan(item))

    def test_prior_ids_text_and_fresh_priority(self):
        self.assertFalse(scan(REQUEST, used={("train", "7")}))
        self.assertTrue(scan(REQUEST, used={("dev", "7")}))
        norm = old.normalized("BOOK north park FOR 12.50  dollars!")
        self.assertFalse(scan(REQUEST, texts={norm}))
        pair = scan(REQUEST)[0][1]
        altered = tuple(replace(x, field="New", answer="Other", tokens=(8,)) for x in pair.slots)
        clone = replace(pair, text="Edited", slots=altered)
        for purpose in ("sample", "order", "display"):
            self.assertEqual(pair.priority(purpose), clone.priority(purpose))
        reversed_input = deepcopy(REQUEST)
        reversed_input["turns"][0]["frames"][0]["slots"].reverse()
        self.assertEqual(pair.ordered(), scan(reversed_input)[0][1].ordered())

    def test_small_pool_first_and_global_exclusions(self):
        pair = scan(REQUEST)[0][1]
        a = replace(pair, dialogue=("test", "1"), text="Same words here")
        b = replace(pair, dialogue=("test", "2"), text="Another question")
        c = replace(pair, dialogue=("test", "3"), text="Same words HERE!")
        d = replace(pair, dialogue=("test", "4"), text="One fresh turn")
        larger = [replace(a, text="Same dialogue"), c, d, pair]
        selected, _ = old.select({"A": larger, "B": [a, b]}, n=2)
        self.assertEqual(list(selected), ["B", "A"])
        self.assertEqual(set(selected["A"]), {pair, d})
        reversed_order = {"B": [b, a], "A": larger[::-1]}
        self.assertEqual(selected, old.select(reversed_order, n=2)[0])

    def test_prior_selection_is_authenticated(self):
        names = [f"D{i:02d}" for i in range(16)]
        sample = {
            name: [
                old.Example(
                    ("train", f"{name}-{j}"),
                    0,
                    "Desk_1",
                    "city",
                    f"Synthetic turn {name} {j}",
                    "City",
                    "Town",
                    "Test",
                    7,
                    1,
                )
                for j in range(80)
            ]
            for name in names
        }
        selected, available = old.select(sample)
        original = {
            "inputs": [
                [{"text": x.text, "field": x.field, "alternate": x.alternate} for x in selected[d]]
                for d in names
            ],
            "practice": [[7] * 48] * 16,
            "grade": [[7] * 32] * 16,
        }
        files = {k: sha256(old.encode(v)).hexdigest() for k, v in original.items()}
        manifest = {"domains": names, "available": available, "files": files}
        with (
            patch.object(old, "check", return_value=data.PRIOR),
            patch.object(old, "metadata", return_value=manifest),
            patch.object(old, "encoder", return_value=None),
            patch.object(old, "candidates", return_value=(sample, {})),
            patch.object(old, "load", side_effect=AssertionError("Unexpected key access")),
        ):
            used, texts = data.exclusions(b"", None)
            self.assertEqual((len(used), len(texts)), (1280, 1280))
            files["grade"] = "0" * 64
            with self.assertRaisesRegex(ValueError, "reproduce"):
                data.exclusions(b"", None)

    def test_local_banks_are_aligned_and_separate(self):
        pair = scan(REQUEST)[0][1]
        names = [f"D{i:02d}" for i in range(18)]
        bank = {
            d: [
                replace(pair, dialogue=("test", f"{d}-{t}"), text=f"{pair.text} {d} {t}")
                for t in range(16)
            ]
            for d in names
        }
        with (
            TemporaryDirectory() as temp,
            patch.object(data, "CACHE", Path(temp)),
            patch.object(data, "MANIFEST", Path(temp) / "public.json"),
            patch.object(data, "exclusions", return_value=(set(), set())),
            patch.object(data, "encoder", return_value=None),
            patch.object(data, "candidates", return_value=bank),
            patch.object(data, "domains", return_value=names),
            patch.object(old, "check", return_value=data.PRIOR),
        ):
            public, files = data.prepare(b"", None)
            for secret in (b"North Park", b"12.50", b"Field city", b"D00-0"):
                self.assertNotIn(secret, public)
            old.write_once(data.MANIFEST, public)
            old.write_once(data.CACHE / "inputs.json", files["inputs"])
            prompts = data.load("inputs")
            self.assertEqual(len(prompts), 18)
            self.assertEqual(json.loads(public)["target_tokens"]["2"], 288)
            with self.assertRaises(FileNotFoundError):
                data.load("grade")
            old.write_once(data.CACHE / "grade.json", files["grade"])
            expected = {"Field city": "North Park", "Field cost": "12.50"}
            for group, answers in zip(prompts, data.load("grade"), strict=True):
                self.assertEqual(len(group), 16)
                for items, gold in zip(group, answers, strict=True):
                    self.assertEqual(items[0]["text"], items[1]["text"])
                    self.assertEqual([expected[r["field"]] for r in items], gold)
            (data.CACHE / "grade.json").write_bytes(b"[]")
            with self.assertRaises(ValueError):
                data.load("grade")
            self.assertEqual(data.load("inputs"), prompts)


if __name__ == "__main__":
    unittest.main()
