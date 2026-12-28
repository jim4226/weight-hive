import unittest

import numpy as np

from prospect import edit
from swaptest import run
from swaptest.summary import NAMES, scores


class Order(unittest.TestCase):
    def test_training_scope(self):
        rng = np.random.default_rng(100)
        x = edit.Views(rng.normal(size=(2, 32, 11)), rng.normal(size=(2, 32)))
        y = rng.integers(0, 2, size=32)
        for both in (0, 1):
            a = run.fit("one", x, y, both, 2)
            b = edit.propose(x.part(slice(16)), y[:16], np.zeros(11), both, 2)
            self.assertTrue(np.array_equal(a, b))
            c = run.fit("both", x, y, both, 2)
            self.assertTrue(np.array_equal(c, run.fit("both", x, y, 1 - both, 2)))
            y2 = y.copy()
            y2[16:] = 1 - y[16:]
            for mode in NAMES:
                w = run.fit(mode, x, y, both, 2)
                w2 = run.fit(mode, x, y2, both, 2)
                self.assertLessEqual(np.linalg.norm(w), 2.0000001)
                self.assertEqual(mode != "more", np.array_equal(w, w2))
        with self.assertRaises(ValueError):
            run.fit("one", x, np.zeros(33), 0, 1.0)

    def test_counts(self):
        values = {i: [0, 1] * (9 if i == 7 else 16) for i in range(5, 60)}
        a = np.zeros((5, 2, 2, 1746), dtype="uint8")
        truth = np.array([x for z in values.values() for x in z])
        a[1, :, 0] = truth
        a[1, :, 1] = 1 - truth
        n = run.cells(a, values)
        self.assertEqual(n["one"][2], [[0, 0, 18, 0]] * 2)
        self.assertEqual(n["both"][0], [[16, 0, 0, 16]] * 2)
        r = scores(dict(cells=n, sizes=[len(y) for y in values.values()]))
        self.assertEqual(r["crossover"], 0.5)
        self.assertEqual(r["both_minus"]["one"]["both"]["interval"], [50.0, 50.0])


if __name__ == "__main__":
    unittest.main()
