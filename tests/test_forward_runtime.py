"""Test the CPU timing paths without a checkpoint, dataset or timing assertions."""

from collections import Counter
from dataclasses import replace
from itertools import count
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

from forwarding import runtime
from forwarding.budget import fold
from scope.edits import Batch, Coordinates, Head
from scope.gate import Hybrid
from scope.reuse import Reuse, Switch, features
from scope.selection import top_margin


class ForwardRuntimeTest(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(2317)
        self.r = rng.normal(size=(16, 4)).astype(np.float32)
        self.z = rng.normal(size=(16, 6)).astype(np.float32)
        self.locale = np.tile(np.arange(4), 4)
        coords = Coordinates.fit(self.r, self.z, 3)
        sample = Batch(*coords.encode(self.r, self.z), self.locale, None)
        switch = Switch.learn([[0, 1, 2], [2, 0, 1], [1, 0, 2], [0, 1, 2]])

        def head():
            return Head(rng.normal(size=(7, 3)), rng.normal(size=3))

        start = head()
        model = Hybrid(Reuse(start, start, switch), tuple(head() for _ in range(4)))
        margin = top_margin(start(features(sample)))
        cutoff = float(np.median(margin))
        self.runner = runtime.Classifier(coords, model, fold(start, model.tools, 0.25), 0.25, cutoff)
        self.saved = dict(locale=self.locale, margin=margin)
        for name, threshold in (("shared", "never"), ("selective", cutoff), ("always", "always")):
            labels, calls, lookups, _ = model.predict(sample, dict(mix=0.25, threshold=threshold))
            self.saved[name] = labels
            if name == "selective":
                self.saved.update(call=calls.astype(int), lookup=lookups.astype(int))
        self.saved["folded"] = self.saved["always"]

    def test_both_batch_sizes_reproduce_the_original_policy_in_mixed_locales(self):
        self.assertEqual(self.saved["call"].sum(), 8)
        for size in runtime.SIZES:
            parts = runtime.batches(self.r, self.z, self.locale, size)
            self.assertEqual(runtime.verify(self.runner, parts, self.saved),
                             dict.fromkeys(runtime.METHODS, 16))
            self.assertTrue(np.shares_memory(self.r, parts[0][0]))
        with self.assertRaises(ValueError):
            runtime.batches(self.r, self.z, self.locale, 3)

    def test_shared_folded_and_no_call_paths_skip_specialist_heads(self):
        spies = tuple(Mock(w=h.w, side_effect=h) for h in self.runner.model.tools)
        runner = replace(self.runner, model=replace(self.runner.model, tools=spies), cutoff=None)
        for method in ("shared", "folded", "selective"):
            runner.predict(method, self.r, self.z, self.locale)
        for spy in spies:
            spy.assert_not_called()
        runner.predict("always", self.r, self.z, self.locale)
        for spy in spies:
            self.assertEqual(spy.call_count, 1)
            self.assertEqual(spy.call_args.args[0].shape[0], 4)

    def test_changed_decisions_calls_lookups_and_margins_fail_preflight(self):
        parts = runtime.batches(self.r, self.z, self.locale, 16)
        for key in (*runtime.METHODS, "call", "lookup", "margin"):
            with self.subTest(key=key):
                altered = {**self.saved, key: self.saved[key].copy()}
                altered[key][0] += 1
                with self.assertRaisesRegex(ValueError, "before timing"):
                    runtime.verify(self.runner, parts, altered)

    def test_both_sizes_are_checked_before_any_measurement(self):
        def changed(method, r, z, locale):
            labels, *extra = self.runner.predict(method, r, z, locale)
            if method == "folded" and len(r) == 16:
                labels[0] += 1
            return (labels, *extra)

        fixture = (SimpleNamespace(predict=changed), self.r, self.z, self.saved, {})
        with (
            patch.object(runtime, "load", return_value=fixture),
            patch.object(runtime, "measure") as measure,
            self.assertRaisesRegex(ValueError, "folded decisions"),
        ):
            runtime.run(SimpleNamespace(out=Path("unused-test-timing.json")))
        measure.assert_not_called()

    def test_balanced_positions_and_predecessors(self):
        for position in zip(*runtime.ORDERS):
            self.assertCountEqual(position, runtime.METHODS)
        pairs = Counter(pair for row in runtime.ORDERS for pair in zip(row, row[1:]))
        self.assertEqual(len(pairs), 12)
        self.assertEqual(set(pairs.values()), {1})

    def test_warmups_excluded_and_units_are_per_invocation_and_per_message(self):
        runner = Mock()
        ticks = count(0, 16000)
        parts = runtime.batches(self.r, self.z, self.locale, 16)
        with patch.object(runtime, "perf_counter_ns", side_effect=lambda: next(ticks)):
            stats = runtime.measure(runner, parts, 16)
        self.assertEqual(runner.predict.call_count, 4 * (runtime.WARMUPS + runtime.PASSES))
        for result in stats.values():
            self.assertEqual(result["timed_calls"], runtime.PASSES)
            self.assertEqual(result["call_us"]["median"], 16)
            self.assertEqual(result["median_pass_us_per_message"], 1)
        # Occasional expensive calls contribute to the mean even if the median hides them.
        skewed = runtime.summarize(np.array([[1000, 1000, 10000]]), 1)
        self.assertEqual(skewed["call_us"]["median"], 1)
        self.assertEqual(skewed["median_pass_us_per_message"], 4)
