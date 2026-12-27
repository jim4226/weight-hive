"""Offline checks for the independent frozen collector."""

import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from hive.intent_data import SEEDS
from hive.online import BLOCK
from replication import collector
from replication.data import Item, N, Task


class CollectorTest(unittest.TestCase):
    def setUp(self):
        self.a = np.eye(20, dtype=np.float32)
        self.labels = tuple(f"class-{i}" for i in range(20))

    def test_frozen_decisions_keep_history_fixed_and_protect_controls(self):
        a = self.a
        first = 0.8 * a[[0, 2]] + 0.6 * a[[1, 16]]
        later = 0.6 * a[0] + 0.8 * a[1]
        protected = 0.66 * a[2] + 0.75 * a[16]
        protected /= np.linalg.norm(protected)
        # The adapted head would now correctly answer 0. The frozen collector
        # keeps choosing 1, so no later example should enter either store.
        x = np.vstack((np.tile(first, (BLOCK // 2, 1)), np.tile(later, (N - BLOCK, 1))))
        y = np.zeros(N, dtype=int)
        y[1:BLOCK:2] = 2
        q = np.vstack((later, protected, a[13]))
        blocks = []
        record = collector.Memory.record

        def observe(memory, features, guesses, ok):
            blocks.append(guesses.copy())
            record(memory, features, guesses, ok)

        with patch.object(collector.Memory, "record", observe):
            pred, stats = collector.evaluate(a, x, y, q, self.labels)
        np.testing.assert_array_equal(np.stack(blocks), x.argmax(1).reshape(-1, BLOCK))
        self.assertEqual(stats["retained"], BLOCK)
        self.assertEqual(stats["kept_classes"], 2)
        self.assertEqual(stats["extra_bytes"]["confirmed"], 16 * 21 * 4)
        for p in collector.MEMORY:
            self.assertEqual(stats["extra_bytes"][p], BLOCK * 21 * 4)
        for p, answers in pred.items():
            expected = 0 if p in ("confirmed", "open") else 1
            np.testing.assert_array_equal(answers, [expected, 16, 13])
        np.testing.assert_array_equal(a, np.eye(20))

    def test_no_correct_guesses_and_invalid_training_streams(self):
        a = self.a
        x = np.tile(a[16], (N, 1))
        y = np.zeros(N, dtype=int)
        pred, stats = collector.evaluate(a, x, y, a, self.labels)
        self.assertEqual(stats["retained"], 0)
        self.assertEqual(stats["extra_bytes"]["open"], 0)
        for answers in pred.values():
            np.testing.assert_array_equal(answers, np.arange(20))
        for bad in (y[:-1], y[:, None], y - 1, y + 16):
            with self.assertRaises(ValueError):
                collector.evaluate(a, x, bad, a, self.labels)

    def test_archive_covers_all_draws_and_weights_each_intent_once(self):
        # Cached features use sorted, noncontiguous row IDs. Each draw reorders them.
        used = np.arange(1, 2 * N, 2)
        draws = {s: np.random.default_rng(s).permutation(used) for s in SEEDS}
        train = tuple(Item("unused text", (i // 2) % 16) for i in range(2 * N))
        groups = []
        for truth in ([0, 0, 0, 1, 16], [1, 16], [0, 1, 2, 16]):
            test = tuple(Item("unused text", y) for y in truth)
            groups.append(Task(self.labels, train, test, draws, used))

        def synthetic_cache(name, task):
            return dict(
                initial=self.a,
                train=self.a[[task.train[i].target for i in task.used]],
                test=self.a[[16 if t.target == 16 else 0 for t in task.test]],
            ), {}

        with (
            TemporaryDirectory() as temp,
            patch.object(collector, "tasks", return_value=groups),
            patch.object(collector, "read", side_effect=synthetic_cache),
        ):
            root = Path(temp)
            out = root / "scores"
            collector.run(root, root, out)
            with self.assertRaises(FileExistsError):
                collector.run(root, root, out)
            with (out / "predictions.csv").open(encoding="utf8", newline="") as f:
                reader = csv.DictReader(f)
                self.assertEqual(
                    reader.fieldnames, ["menu", "seed", "row", "target", *collector.METHODS]
                )
                rows = [{k: int(v) for k, v in row.items()} for row in reader]
            data = json.loads((out / "summary.json").read_text(encoding="utf8"))

        keys = {(r["menu"], r["seed"], r["row"]) for r in rows}
        self.assertEqual(len(keys), len(rows))
        self.assertEqual(len(keys), 11 * len(SEEDS))
        self.assertEqual(len(data["draws"]), 3 * len(SEEDS))
        self.assertTrue(all(d["retained"] == N for d in data["draws"]))
        summary = data["summary"]
        self.assertEqual(summary["active_classes"], 6)
        self.assertEqual((summary["unique_active"], summary["unique_control"]), (8, 3))
        for p in collector.METHODS:
            score = summary["scores"][p]
            self.assertEqual(score["per_menu"], [0.5, 0, 1 / 3])
            self.assertAlmostEqual(score["macro"], 2 / 6)
            self.assertEqual(score["active"], 0.5)
            self.assertEqual(score["control"], 1)
            self.assertTrue(all(r[p] == (16 if r["target"] == 16 else 0) for r in rows))
        self.assertEqual(summary["scores"]["open"]["mean_extra_bytes"], N * 21 * 4)


if __name__ == "__main__":
    unittest.main()
