"""Synthetic tests for isolated speech proposals, recording groups and control replay."""

from copy import deepcopy
import json
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

from forwarding.learning import apply, as_batch
from perspective import speech_adapter as adapter
from scope.edits import Head


class SpeechAdapterTests(unittest.TestCase):
    def setUp(self):
        self.coords = SimpleNamespace(encode=lambda x, z: (x, z))
        self.head = Head(np.zeros((1, 3)), np.array([1.0, 0.0, 0.0]))
        self.bank = np.array([[[0.0, 2.0, 0.0]], [[0.0, 0.0, 3.0]]])
        self.raw = np.zeros((4, 1)), np.array([[1.0], [1.0], [0.0], [1.0]])
        self.rows = [SimpleNamespace(source=i, region=g, label=y) for i, (g, y) in
                     enumerate([(0, 1), (1, 2), (0, 0), (1, 2)])]
        records = {0: 91, 1: 37, 2: 180, 3: 37}
        self.data = adapter.batch(self.head, self.bank, self.coords, self.raw, self.rows, records)

    def test_each_column_is_a_fresh_shared_edit_even_on_foreign_rows(self):
        base, winners, owners, targets, cluster = self.data
        np.testing.assert_array_equal(base, [0, 0, 0, 0])
        np.testing.assert_array_equal(winners, [[1, 2], [1, 2], [0, 0], [1, 2]])
        np.testing.assert_array_equal(owners, [0, 1, 0, 1])
        np.testing.assert_array_equal(targets, [1, 2, 0, 2])
        np.testing.assert_array_equal(cluster, [1, 0, 2, 0])
        query = as_batch(self.coords, self.raw, self.rows, 3, labels=False)
        for j, route in enumerate(([1, 0], [0, 1])):
            scores, _ = apply(self.head, self.bank, query, np.array(route))
            np.testing.assert_array_equal(scores.argmax(1), winners[:, j])
        scores, _ = apply(self.head, self.bank, query, np.array([2, 2]))
        np.testing.assert_array_equal(scores.argmax(1), winners[np.arange(4), owners])

    def test_reject_labels_and_nonfinite_updates(self):
        query = as_batch(self.coords, self.raw, self.rows, 3)
        with self.assertRaisesRegex(ValueError, "without targets"):
            adapter.isolated(self.head, self.bank, query)
        query = as_batch(self.coords, self.raw, self.rows, 3, labels=False)
        self.bank[1, 0, 2] = np.nan
        with self.assertRaises(ValueError):
            adapter.isolated(self.head, self.bank, query)

    def test_validation_checks_every_trial(self):
        history = [
            dict(locale=0, placement="leave", correct=[1, 2, 2]),
            dict(locale=1, placement="leave", correct=[1, 3, 3]),
        ]
        adapter.check_tune(self.data, history)
        with self.assertRaisesRegex(ValueError, "coverage"):
            adapter.check_tune(self.data, history[:-1])
        for bad in (dict(placement="write"), dict(correct=[1, 2, 3]), dict(locale=0)):
            with self.subTest(bad=bad), self.assertRaisesRegex(ValueError, "Validation"):
                adapter.check_tune(self.data, [history[0], {**history[1], **bad}])

    def test_locale_checks_catch_reassigned_hits_with_the_same_total(self):
        def stats(rows, hits):
            return dict(rows=rows, correct=dict(initial=hits, call=rows),
                        calls=dict(initial=0, call=rows))

        summary = dict(**stats(4, 1), group_count=3, by_locale={"a": stats(2, 1), "b": stats(2, 0)})
        adapter.check_test(self.data, ["a", "b"], summary)
        wrong = deepcopy(summary)
        wrong["by_locale"] = {"a": stats(2, 0), "b": stats(2, 1)}
        incorrect = dict(summary, correct=dict(initial=1, call=3))
        for bad in (wrong, dict(summary, group_count=4), incorrect):
            with self.assertRaises(ValueError):
                adapter.check_test(self.data, ["a", "b"], bad)

    def test_unknown_lock_fails_before_feature_loading(self):
        with (patch.object(adapter, "digest", return_value="0" * 64),
              patch.object(adapter, "inputs") as inputs):
            with self.assertRaisesRegex(ValueError, "locks"):
                next(adapter.batches())
            inputs.assert_not_called()

    def test_generator_defers_holdout_validation_until_second_request(self):
        codes = [str(i) for i in range(14)]
        lock = dict(order=codes, early=1, history={"self": []})
        records = {"lock.json": adapter.LOCK, "order.json": adapter.ORDER, "summary.json": "changed"}
        archive = Mock()
        archive.__enter__ = Mock(return_value=dict(head=np.zeros((896, 14)), bias=np.zeros(14),
                                                   updates=np.zeros((14, 1024, 14))))
        archive.__exit__ = Mock(return_value=False)
        inputs = (codes, codes, {"tune": self.rows}, {}, np.array([True]), self.coords, None)
        with (patch.object(adapter, "digest", side_effect=lambda p: records[p.name]),
              patch.object(adapter, "checked"), patch.object(adapter, "inputs", return_value=inputs),
              patch.object(Path, "read_bytes", return_value=json.dumps(lock).encode()),
              patch.object(np, "load", return_value=archive), patch.object(adapter, "load") as load,
              patch.object(adapter, "batch", return_value=self.data), patch.object(adapter, "check_tune")):
            batches = adapter.batches()
            load.assert_not_called()
            self.assertIs(next(batches), self.data)
            with self.assertRaisesRegex(ValueError, "summary"):
                next(batches)
            load.assert_called_once_with(Path("cache/speech"), "tune", self.rows)


if __name__ == "__main__":
    unittest.main()
