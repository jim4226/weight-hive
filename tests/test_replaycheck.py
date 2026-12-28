"""Invariants of the prospective experiment. No model, network or real answers."""

from collections import Counter
import itertools
import unittest
from unittest.mock import patch

import numpy as np

from prospect.edit import Views
from prospect.stream import play as legacy
from replaycheck import design as d, play, predict, grade, sources, verify, stats, seal


class DummyVoter:
    def choose(self, parent, menu):
        return int(np.argmax(menu))


class ReplayRules(unittest.TestCase):
    def test_treatment_pairs(self):
        specs = list(d.runs())
        self.assertEqual(len(specs), 296)
        coverage = Counter()
        for k, (fold, seed, j, pane, seq) in enumerate(specs):
            self.assertEqual((pane, seq), d.schedule(fold, seed))
            self.assertEqual(len(pane), 7)
            self.assertEqual(len(set(seq)), 30)
            self.assertFalse(set(pane) & set(seq))
            self.assertEqual(j, k % 2)
            coverage.update(pane)
        self.assertEqual(coverage, Counter(dict.fromkeys(range(37), 56)))

    def test_budget_no_repeats_immunity(self):
        for n in range(32):
            keys = tuple(range(n))
            prior = d.priority(0, 1, keys)
            for cut in range(n + 1):
                protected = set(keys[:cut])
                a, b, c, f = d.samples(prior, protected)
                self.assertEqual(a, prior[:16])
                for rule in (a, b, c, f):
                    self.assertEqual(len(rule), 16 if n else 0)
                    self.assertEqual(len(set(rule)), len(rule))
                    self.assertTrue(set(rule) <= set(prior))
                if cut == n:
                    self.assertEqual((a, a), (b, c))
                else:
                    for key, _ in b + c:
                        self.assertNotIn(key, protected)
                    h = Counter(i for i, k in b)
                    self.assertEqual(len(h), min(16, n - cut))
                    self.assertLessEqual(max(h.values()) - min(h.values()), 1)

    def test_no_gratuitous_changes(self):
        for vote, toss in itertools.product(range(3), [True, False]):
            for delta in (-2, 0):
                self.assertEqual(d.actions(vote, delta, (7, 5, 0, 0), True, toss), (0,) * 5)
            self.assertEqual(d.actions(vote, 1, (0, 0, 0, 0), False, toss), (vote,) * 5)
        self.assertEqual(d.actions(1, 3, (-1, 1, 2, -2), True, False), (0, 1, 0, 1, 0))
        self.assertEqual(d.actions(2, 3, (-1, 1, 2, -2), True, True), (2,) * 5)
        self.assertTrue(d.coin(1, 0, 9, (1, 1)))
        self.assertFalse(d.coin(1, 0, 9, (0, 1)))

    def test_arm_invariants_and_scoring(self):
        spec = next(d.runs())
        fold, seed, j, panel, seq = spec
        rng = np.random.default_rng(263)
        inputs = {i: Views(rng.normal(size=(2, 48, 9)), rng.normal(size=(2, 48))) for i in seq}
        labels = {i: rng.integers(0, 2, size=48) for i in seq}
        # Editable directions that generalize enough for a nondegenerate toy run.
        for i in seq:
            labels[i] = (inputs[i].x[0, :, i % 9] > 0).astype("uint8")
        q = [
            (rng.normal(size=(d.FAMILIES * d.TEST, 9)), rng.normal(size=d.FAMILIES * d.TEST))
            for _ in (0, 1)
        ]
        v = DummyVoter()
        cap = 12
        answer = rng.integers(0, 2, size=(d.FAMILIES, d.TEST))
        a = predict.rollout(spec, inputs, labels, q, v, cap, [2, 5])
        ordinary = legacy(
            "checked", inputs, labels, seq, [s[:16] for s in play.banks(0, 0)], j, cap, v, 0, 0
        )
        self.assertTrue(np.array_equal([r.row() for r in ordinary.records], a["rows"][0]))
        observed = [
            grade.measure(p, r, panel, seq, j, answer) for p, r in zip(a["answers"], a["rows"])
        ]
        record = dict(
            sha256=seal.content(a), rows=a["rows"].tolist(), shadows=a["shadows"].tolist()
        )
        info = verify.trace(spec, record, [2, 5], observed)
        obj = stats.new_data()
        stats.collect(0, spec, obj, record, observed, info)
        metric = stats.shadow_stats(obj["shadows"]["original"])
        self.assertAlmostEqual(
            metric["earlier_loss"], obj["steps"][0, 0, :, 3].mean() * 100 / d.TEST
        )
        self.assertAlmostEqual(metric["gain"], obj["steps"][0, 0, :, 2].mean() * 100 / d.TEST)
        self.assertAlmostEqual(
            obj["shadows"]["count_matched"]["share"], obj["shadows"]["exposed"]["share"]
        )
        for arm, log in enumerate(a["rows"]):
            bank = np.unpackbits(a["answers"][arm], axis=-1)
            scored = grade.measure(a["answers"][arm], log, panel, seq, j, answer)
            before = bank[j, 0, 0].copy()
            reverse = bank[1 - j, 0, 0].copy()
            saved = set()
            total = 0
            for t, (key, r) in enumerate(zip(seq, log)):
                count = scored["tasks"][t]
                self.assertEqual(count[0], (before[key] == answer[key]).sum())
                if r[1] == 1:
                    total += count[2]
                    for i in set(range(d.FAMILIES)) - saved:
                        before[i] = bank[j, t, 1, i]
                        reverse[i] = bank[1 - j, t, 1, i]
                if r[1] == 2:
                    saved.add(key)
                    before[key] = bank[j, t, 1, key]
                    reverse[key] = bank[1 - j, t, 1, key]
            for i, row in zip(seq, scored["tasks"]):
                self.assertEqual(row[6], (before[i] == answer[i]).sum())
                self.assertEqual(row[8], (reverse[i] == answer[i]).sum())
            self.assertEqual(
                total, sum(row[6] - row[int(r[1] != 0)] for row, r in zip(scored["tasks"], log))
            )
        observed[0]["tasks"][0][6] += 1
        with self.assertRaises(ValueError):
            verify.trace(spec, record, [2, 5], observed)
        with self.assertRaises(ValueError):
            play.run(
                "exposed",
                fold,
                seed,
                seq,
                0,
                inputs,
                {**labels, seq[0]: np.zeros(96)},
                v,
                cap,
                [1, 2],
            )
        with self.assertRaises(ValueError):
            play.run(
                "exposed",
                fold,
                seed,
                seq,
                0,
                {**inputs, panel[0]: inputs[seq[0]]},
                labels,
                v,
                cap,
                [1, 2],
            )

    def test_paired_uncertainty(self):
        w = stats.weights()
        self.assertTrue(np.allclose(w.sum(1), 1))
        # Opposite mappings must remain paired even under resampling.
        effect = np.tile([-2, 4], d.FAMILIES * d.ORDERS)
        self.assertTrue(np.allclose(stats.interval(effect, w), [1, 1, 1]))
        for block in w[:20]:
            self.assertTrue(np.allclose(block.reshape(d.FAMILIES, -1).sum(1), 1 / d.FAMILIES))

    def test_source_and_answer_barriers(self):
        rows = [{"input": str(x)} for x in range(101)]
        train, held = sources.partition(dict(examples=[*rows, *rows[:3]]))
        self.assertEqual((81, 20), (len(train), len(held)))
        self.assertFalse({r["input"] for r in train} & {r["input"] for r in held})
        with self.assertRaises(ValueError):
            sources.source("exam")
        with patch.object(grade.seal, "check", side_effect=RuntimeError("No seal")):
            with self.assertRaisesRegex(RuntimeError, "No seal"):
                grade.main()


if __name__ == "__main__":
    unittest.main()
