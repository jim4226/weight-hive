"""Cross-format tests use generated values only. No saved prompts or keys."""

import unittest
from itertools import product
import numpy as np

from beyond import data, predict as p, analysis, grade
from prospect import edit, plan


class OtherExam(unittest.TestCase):
    def test_input_separation(self):
        rows = [
            dict(
                question="who " + str(i),
                choices=["one", "two", "three", "four"],
                answer=i % 4,
                subject="demo",
            )
            for i in range(6)
        ]
        rows[0]["choices"][2] = "all of the above"
        rows[1]["choices"][1] = "both A and C"
        prompts, keys, ids = data.select("demo", rows, data.tasks.Dedup(), 4)
        self.assertEqual(sorted(ids), [2, 3, 4, 5])
        for row, key, idx in zip(prompts, keys, ids):
            self.assertEqual(set(row), {"stem", "pair", "full"})
            self.assertEqual(row["pair"][key[0]], rows[idx]["choices"][idx % 4])
            self.assertEqual(row["full"][key[1]], row["pair"][key[0]])
            for symbols in data.FORMATS:
                codes = ". " + row["pair"][key[0]]
                seen = []
                for j in range(len(symbols)):
                    prompt = data.prompt(row, symbols, j)
                    seen.extend(s[0] for s in prompt.splitlines() if s[1:] == codes)
                self.assertEqual(sorted(seen), sorted(symbols))
                if symbols == "BA":
                    self.assertIn("A or B for", prompt)

    def test_neither_member_of_the_retained_pair_is_disclosed(self):
        row = dict(
            question="sample", choices=["one", "two", "three", "four"], subject="demo"
        )
        matched = {}
        for ans in range(4):
            q, y, _ = data.select(
                "demo", [dict(row, answer=ans)], data.tasks.Dedup(), 1
            )
            pair = tuple(q[0]["pair"])
            matched.setdefault(pair, []).append(y[0][0])
        self.assertEqual(len(matched), 2)
        self.assertTrue(all(sorted(r) == [0, 1] for r in matched.values()))

    def test_positions_and_letters_are_distinguishable(self):
        patterns = np.asarray(list(product([0, 1], repeat=4)), dtype="uint8").T[None]
        self.assertEqual(
            grade.partition(patterns[:, :2], patterns[:, 2:], np.zeros(16, np.uint8)),
            [1, 1, 2, 2, 10, 20],
        )
        # Always select the first physical row, then the first letter.
        scores = np.tile(np.array([1.0, 0.0]), (1, 80, 1))
        ab, ba = p.rotated(scores, "AB"), p.rotated(scores[:, :, ::-1], "BA")
        y = np.ones(40, dtype="uint8")
        self.assertEqual(grade.partition(ab, ab, y)[3], 40)
        self.assertEqual(grade.partition(ab, ba, y)[2], 40)

    def test_transport_and_rotation(self):
        rng = np.random.default_rng(892)
        g = rng.normal(size=(4, 5))
        r = rng.normal(size=(24, 5))
        z = rng.normal(size=(24, 8))
        v = rng.normal(size=(7, 8))
        a = edit.axis(g[1] - g[0])
        logits = p.forward(z, r, g, a, v, 1e-5)
        got = p.rotated(logits, "ABCD")
        for k, u in enumerate(v):
            numerator = (r + z @ np.outer(a, u).T) @ g.T
            for j in range(4):
                self.assertTrue(
                    np.array_equal(
                        got[k, j], (numerator[j * 6 : (j + 1) * 6].argmax(1) + j) % 4
                    )
                )
            for t in range(6):
                aligned = [
                    sum(logits[k, j * 6 + t, (truth - j) % 4] for j in range(4))
                    for truth in range(4)
                ]
                self.assertEqual(got[k, 4, t], np.argmax(aligned))
        self.assertRaises(ValueError, p.rotated, logits[:, :23], "ABCD")

    def test_moved_direction_obeys_budget(self):
        g = np.diag([0.0, 2.0, 0.0, 0.01])
        a = edit.axis(g[1] - g[0])
        u = np.array([[0.0, 0.0], [0.1, 0.0]])
        translated, cd, info = p.encoding(g, u, 0.1, a)
        self.assertEqual(info["dc"], 0.0)
        self.assertAlmostEqual(cd @ (g[3] - g[2]), 1.0)
        self.assertEqual(info["reprojected"], 1)
        self.assertAlmostEqual(np.linalg.norm(np.outer(cd, translated[1])), 0.1)
        self.assertTrue(np.array_equal(translated[0], u[0]))

    def test_only_shared_edits_change_exam_answers(self):
        rng = np.random.default_rng(101)
        view = edit.Views(rng.normal(size=(2, 48, 9)), rng.normal(size=(2, 48)))
        order = range(44)
        x = dict.fromkeys(order, view)
        records = [[2, 2] for _ in order]
        for tag in p.ARMS:
            W = p.recover(x, None, order, 0, 1.0, records, tag)
            self.assertEqual(W.shape, (5, 9))
            self.assertTrue((W == 0.0).all())
        records[33] = [1, 1]
        W = p.recover(x, None, order, 0, 1.0, records, "blind")
        self.assertTrue((W[:-1] == 0.0).all())
        self.assertGreater(np.linalg.norm(W[-1]), 0.0)
        self.assertEqual(tuple(plan.CHECKS), (0, 11, 22, 33, 44))

    def test_counts_accounting(self):
        rng = np.random.default_rng(105)
        d = {
            k: rng.integers(
                len(k.strip("*")),
                size=(1 + p.ADDED, len(k.strip("*")) + 1, 40),
                dtype=np.uint8,
            )
            for k in p.MEASURES
        }
        d["CD*"][0] = d["CD"][0]
        truth = rng.integers(2, size=40)
        c = {t: {} for t in p.ARMS}
        for k in d:
            for rule, sl in (
                ("single", slice(None, -1)),
                ("consensus", slice(-1, None)),
            ):
                rows = grade.counts(d[k][:, sl], truth)
                for tag, row in zip(p.ARMS, rows):
                    c[tag].setdefault(k, {})[rule] = [row] * 21
        patterns = {k: [v] * 21 for k, v in grade.switches(d, truth).items()}
        check = analysis.behavior(patterns, c)
        self.assertAlmostEqual(
            sum(v for k, v in check["checked"].items() if k != "mixed_correct_pp"),
            100.0,
        )
        # Counts must be positional. A change of which wrong answer was chosen
        # is possible on a four-way display only.
        for k in p.MEASURES:
            for tag in p.ARMS:
                analysis.audit(
                    c[tag][k]["single"][0], 3200 * len(k.strip("*")), len(k.strip("*"))
                )
        with self.assertRaises(ValueError):
            analysis.audit([80, 80, 80, 80, 80, 1, 1, 3], 6400, 2)
        self.assertEqual(analysis.paired([1] * 21, 100)["interval"], [1.0, 1.0])
        patterns["base"][0][2] += 1
        self.assertRaises(ValueError, analysis.behavior, patterns, c)


if __name__ == "__main__":
    unittest.main()
