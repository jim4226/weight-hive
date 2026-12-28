"""No task data or checkpoints needed for these numerical sensitivity tests."""

import unittest
from copy import deepcopy

import numpy as np

from layoutcheck import run
from prospect import plan
from prospect.edit import Views


class LayoutTests(unittest.TestCase):
    def test_no_prompt_crosses_a_role_or_display_boundary(self):
        lengths = np.random.default_rng(9).integers(1, 250, (2, 96))
        rows = list(run.batches(lengths))
        self.assertEqual(len(rows), 24)
        seen = []
        for display, ids in rows:
            roles = np.searchsorted((16, 32, 48, 96), ids, side="right")
            self.assertEqual(len(np.unique(roles)), 1)
            self.assertEqual(len(ids), 8)
            seen.extend((display, int(n)) for n in ids)
        self.assertEqual(sorted(seen), [(j, i) for j in range(2) for i in range(96)])
        lengths[:, 48:] += 1000
        changed = list(run.batches(lengths))
        for (j, idx), (k, other) in zip(rows, changed, strict=True):
            self.assertEqual(j, k)
            if idx.min() < 48:
                np.testing.assert_array_equal(idx, other)
        with self.assertRaises(ValueError):
            list(run.batches(lengths[:, :48]))

    def test_panel_and_queries_cannot_affect_votes(self):
        class Rule:
            def choose(self, u, counts):
                return int(np.argmax(counts))

        rng = np.random.default_rng(91)
        spec = next(plan.runs())
        order = spec[-1]

        def group():
            return Views(rng.normal(size=(2, 48, 6)), rng.normal(size=(2, 48)))

        x = {k: group() for k in order}
        y = {k: rng.integers(0, 2, size=48) for k in order}
        q = {k: group() for k in plan.STUDY}
        a = run.episode(spec, x, y, q, 4.0, Rule())
        b = run.episode(spec, x, y, {k: group() for k in plan.STUDY}, 4.0, Rule())
        np.testing.assert_array_equal(a["decisions"], b["decisions"])
        self.assertFalse(np.array_equal(a["panel"], b["panel"]))
        a.update(index=np.array(1), stamp=np.array("fixed"))
        run.checked_run(a, 1, "fixed")
        with self.assertRaises(ValueError):
            run.checked_run(a, 2, "fixed")
        with self.assertRaises(ValueError):
            run.checked_run(a, 1, "other")
        corrupt = deepcopy(a)
        corrupt["decisions"][5, 1] = 3
        with self.assertRaises(ValueError):
            run.checked_run(corrupt, 1, "fixed")
        corrupt = deepcopy(a)
        corrupt["panel"][0, 0, 0] = 2
        with self.assertRaises(ValueError):
            run.checked_run(corrupt, 1, "fixed")


if __name__ == "__main__":
    unittest.main()
