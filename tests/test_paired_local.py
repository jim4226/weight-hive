"""Compare the original token grader and the cached reply checker on artificial data."""

import random
import unittest
from types import SimpleNamespace

from paired import grade
from tools.check_paired_local import compare


class ArtificialTokenizer:
    values = (" ", "a", "b", "c", "ab", "c ", "d", "A")

    def get_vocab_size(self):
        return len(self.values)

    def encode(self, text, **_):
        return SimpleNamespace(ids=[self.values.index(text)])

    def decode(self, ids, **_):
        return "".join(self.values[i] for i in ids)


class PairedLocalTest(unittest.TestCase):
    def test_set_and_direct_grades_match(self):
        rng = random.Random(144)
        tokenizer = ArtificialTokenizer()
        stops = [151643, 151645]

        def decode(reply):
            if reply[-1] not in stops or max(reply[:-1], default=0) >= 8:
                return None
            return tokenizer.decode(reply[:-1])

        for _ in range(40):
            targets = [rng.choice(("ab", "c", "b", "A")) for _ in range(32)]
            first = [tokenizer.encode(t).ids[0] for t in targets]
            answers = [
                rng.choice(
                    (
                        [151643],
                        [1, 2, 151645],
                        [2, 151645],
                        [8, 2, 151643],
                        [4, 151643],
                        [5, 151645],
                        [1] * 16,
                        [7, 151645],
                        [0, 3, 151643],
                    )
                )
                for _ in targets
            ]
            old = [bool(rng.randrange(2)) for _ in range(16)]
            reference = {i for i, v in enumerate(old) if v}
            direct, hits = grade.counts(answers, targets, tokenizer, old)
            paired, values = compare(answers, targets, first, decode)
            self.assertEqual(paired, {j for j, v in enumerate(hits) if v})
            self.assertEqual(
                direct, values + [len(paired - reference), len(reference - paired)]
            )

    def test_incomplete_turn_group(self):
        with self.assertRaises(ValueError):
            compare([], [], [], None)
