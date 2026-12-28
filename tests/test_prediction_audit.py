"""Exercise both independent scorer implementations on synthetic histories."""

from copy import deepcopy
import unittest

import numpy as np

from paper.journal import verify_from_predictions as audit
from replaycheck import design, grade, seal


class TestAnswerAudit(unittest.TestCase):
    def test_order(self):
        for h, (_, _, j, panel, stream) in enumerate(design.runs()):
            self.assertEqual((j, list(panel), list(stream)), audit.schedule(h))

    def test_digest(self):
        rng = np.random.default_rng(71)
        files = {
            "rows": rng.integers(0, 90, (3, 30, 10), dtype=np.int16),
            "shadows": rng.integers(0, 10, (30, 2), dtype=np.uint8),
            "answers": rng.integers(0, 256, (3, 2, 30, 2, 37, 6), dtype=np.uint8),
        }
        expected = seal.content(files)
        self.assertEqual(expected, audit.forecast_hash(files))
        files["answers"][1, 0, 19, 1, 13, 5] ^= 1
        self.assertNotEqual(expected, audit.forecast_hash(files))

    def test_counts_and_negative_controls(self):
        rng = np.random.default_rng(12)
        key = rng.integers(0, 2, (37, 48), dtype=np.uint8)
        for h in (0, 1, 87, 138, 294, 295):
            j, panel, order = audit.schedule(h)
            raw = rng.integers(0, 256, (2, 30, 2, 37, 6), dtype=np.uint8)
            rows = [[0, int(a)] for a in rng.permutation([0, 1, 2] * 10)]
            for t in range(1, 30):
                raw[:, t, 0] = raw[:, t-1, int(rows[t-1][1] == design.SHARE)]
            expected = grade.measure(raw, rows, panel, order, j, key)
            counts = audit.compare(raw, np.packbits(key, axis=1))
            audit.check_steps(counts, rows, panel, order, j, expected)
            for i in range(10):
                corrupt = deepcopy(expected)
                corrupt["tasks"][12][i] += 1
                with self.assertRaisesRegex(ValueError, "effect|return"):
                    audit.check_steps(counts, rows, panel, order, j, corrupt)
            for i in range(4):
                corrupt = deepcopy(expected)
                corrupt["panel"][i][0] += 1
                with self.assertRaisesRegex(ValueError, "panel"):
                    audit.check_steps(counts, rows, panel, order, j, corrupt)
            counts[1-j, 20, 0, 0] += 1
            with self.assertRaisesRegex(ValueError, "parent chain"):
                audit.check_steps(counts, rows, panel, order, j, expected)


if __name__ == "__main__":
    unittest.main()
