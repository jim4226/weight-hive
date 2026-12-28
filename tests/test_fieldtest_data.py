"""Synthetic field sampling, integrity checks and file separation. No real answer keys."""

import json
import sys
import unittest
from dataclasses import replace
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock, patch

from fieldtest import data


def example(key, text, split="train"):
    return data.Example(
        (split, key), 0, "Desk_1", "name", text, "Mayfield", "May day", "May", 7, 1
    )


def schema(service, first, last):
    return [
        {
            "service_name": service,
            "slots": [
                {
                    "name": name,
                    "description": name + " field",
                    "is_categorical": False,
                    "possible_values": [],
                }
                for name in (first, last)
            ],
            "intents": [
                {
                    "required_slots": [first],
                    "optional_slots": {last: "x"},
                    "result_slots": [last],
                }
            ],
        }
    ]


class FieldData(unittest.TestCase):
    def test_variant_uses_original_slot_lookup(self):
        old = schema("Desk_1", "from", "to")
        new = schema("Desk_15", "sender", "recipient")
        fields = data.slot_map(old, new)
        self.assertEqual(fields["Desk_1", "to"], ("to field", "recipient field"))
        new[0]["slots"].reverse()
        with self.assertRaisesRegex(ValueError, "intent"):
            data.slot_map(old, new)
        with self.assertRaises(ValueError):
            data.slot_map(old, schema("Desk_25", "sender", "recipient"))

    def test_exact_annotations_only(self):
        def turn(text, pairs):
            slots = [
                {
                    "slot": name,
                    "start": text.index(value),
                    "exclusive_end": text.index(value) + len(value),
                }
                for name, value in pairs
            ]
            return {
                "utterance": text,
                "speaker": "USER",
                "frames": [{"service": "Desk_1", "slots": slots}],
            }

        valid = turn("Please ask Ada at 3pm", [("name", "Ada"), ("time", "3pm")])
        repeated = turn("Please ask Ada and Max", [("name", "Ada"), ("name", "Max")])
        rows = [
            valid,
            repeated,
            {**valid, "speaker": "SYSTEM"},
            {**valid, "frames": valid["frames"] * 2},
            turn("Ask Ada", [("name", "Ada")]),
            turn("Please use X now", [("name", "X")]),
            turn("Please ask Ada May tomorrow", [("name", "Ada May")]),
            turn("Please ask Multitoken now", [("name", "Multitoken")]),
        ]
        token = Mock(side_effect=lambda s: 0 if s == "Ada" else None)
        source = {"dialogue_id": "1", "turns": rows}
        fields = {("Desk_1", "name"): ("who", "person")}
        result = list(data.examples("dev", source, fields, token))
        self.assertEqual(len(result), 1)
        self.assertEqual(
            [c.args[0] for c in token.call_args_list], ["Ada", "Multitoken"]
        )
        row = result[0]
        self.assertEqual(
            (row.dialogue, row.target, row.token, row.annotations),
            (("dev", "1"), "Ada", 0, 2),
        )

    def test_global_exclusion_and_order(self):
        small = [
            example("1", "Visit the library."),
            example("2", "Which way is north?"),
        ]
        big = [
            example("1", "Same dialogue and different turn"),
            example("2", "\uff36ISIT   THE LIBRARY!", "dev"),
            example("1", "Different split, same number", "dev"),
            example("3", "Find the nearest station"),
        ]
        bank = {"Big": big, "Small": small, "Tiny": small[:1]}
        got, _ = data.select(bank, 2)
        self.assertEqual(list(got), ["Small", "Big"])
        self.assertEqual(set(got["Big"]), set(big[2:]))
        permuted = {k: bank[k][::-1] for k in reversed(bank)}
        self.assertEqual(got, data.select(permuted, 2)[0])
        changed = replace(
            big[0], token=0, target="Other", field="Other", alternate="Test"
        )
        for purpose in ("sample", "order"):
            self.assertEqual(big[0].priority(purpose), changed.priority(purpose))

    def test_substring_is_not_whole_word(self):
        rows = [example(str(i), "Request") for i in range(80)]
        rows[0] = replace(rows[0], alternate="may day")
        stats = data.describe([rows])
        self.assertEqual(stats["literal_in_field"], [16, 16, 16, 32])
        self.assertEqual(stats["whole_word_in_field"], [0, 0, 0, 0])
        self.assertEqual(stats["whole_word_in_alternate"], [15, 16, 16, 32])
        self.assertEqual(stats["grade_rows_seen_in_fit"], 32)

    def test_independent_local_files_and_public_counts(self):
        bank = {
            f"D{i:02d}": [
                example(f"{i}-{t}", f"Private request {i} number {t}")
                for t in range(80)
            ]
            for i in range(16)
        }
        bank.update({name: [] for name in data.EXCLUDED})
        with patch.object(data, "candidates", return_value=(bank, {"train": 1280})):
            report, files = data.prepare(b"", None)
        self.assertNotIn(b"Private request", report)
        self.assertNotIn(b"May", report)
        self.assertEqual(json.loads(report)["overall"]["dialogues"], 1280)
        with (
            TemporaryDirectory() as folder,
            patch.object(data, "CACHE", Path(folder)),
            patch.object(data, "MANIFEST", Path(folder) / "public.json"),
        ):
            data.write_once(data.MANIFEST, report)
            for key in ("inputs", "practice"):
                data.write_once(data.CACHE / (key + ".json"), files[key])
            self.assertEqual(
                set(data.load("inputs")[0][0]), {"text", "field", "alternate"}
            )
            self.assertEqual(data.load("practice"), [[7] * 48] * 16)
            with self.assertRaises(FileNotFoundError):
                data.load("grade")
            data.write_once(data.CACHE / "grade.json", files["grade"])
            self.assertEqual(data.load("grade"), [[7] * 32] * 16)
            (data.CACHE / "grade.json").write_bytes(b"[]")
            self.assertEqual(len(data.load("practice")[0]), 48)
            with self.assertRaises(ValueError):
                data.load("grade")
            with self.assertRaises(ValueError):
                data.load("../grade")

    def test_digest_checks_precede_use(self):
        loader = Mock()
        with (
            TemporaryDirectory() as folder,
            patch.object(data, "CACHE", Path(folder)),
            patch.object(data, "urlopen", return_value=BytesIO(b"changed archive")),
            patch.dict(sys.modules, {"tokenizers": SimpleNamespace(Tokenizer=loader)}),
        ):
            with self.assertRaises(ValueError):
                data.archive(True)
            self.assertFalse((data.CACHE / "public.tar.gz").exists())
            path = data.CACHE / "test.json"
            path.write_bytes(b"synthetic")
            with self.assertRaises(ValueError):
                data.encoder(path)
            loader.from_file.assert_not_called()
            processor = loader.from_file.return_value
            processor.encode.return_value.ids = [7]
            processor.decode.return_value = "May"
            with patch.object(data, "TOKENIZER_SHA", sha256(b"synthetic").hexdigest()):
                token = data.encoder(path)
                self.assertEqual(token("May"), 7)
                processor.encode.assert_called_once_with(
                    "May", add_special_tokens=False
                )
                processor.encode.return_value.ids = [7, 8]
                self.assertIsNone(token("Multi"))


if __name__ == "__main__":
    unittest.main()
