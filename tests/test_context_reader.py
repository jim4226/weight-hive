"""Synthetic replay of two simultaneous last-projection edits. No cached data."""

from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from forwarding import context_reader as check
from perspective import capture, data, model
from scope.edits import Coordinates


def fixture(installed=True):
    votes = (
        ((0, 0), (1, 1), (2, 2)),
        ((0, 0), (1, 1)),
        ((0, 1), (1, 1)),
        ((0, 1), (1, 0)),
    )
    items = [data.Item("", str(i), row) for i, row in enumerate(votes)]
    n, d = len(items), capture.WIDTH
    x = np.zeros((n, d), dtype=np.float32)
    z = np.zeros((n, capture.SLOTS), dtype=np.float32)
    mid = np.zeros_like(x)
    x[:, 0] = [1, 1, 3, 3]
    z[:, 0] = [0, 2, 0, -2]
    z[:, 1] = [1, 3, 5, 7]
    mid[:, 2] = [3, 3, 3, 3.5]
    raw = dict(x=x, z=z, middle=mid)
    coords = Coordinates(np.zeros(d), np.ones(d), np.array([0, 1]), np.ones(2), np.array([0., 1.]))
    coords.center[0] = 2
    coords.scale[:2] = [2, 5]
    enc = model.Encoding(coords, np.zeros(d), np.ones(d))
    enc.center[2], enc.scale[2] = 3, 3
    direction = np.array([-0.5, 0.5, 0.0])
    head = np.zeros((2 * d + 1, 3))
    head[0] = np.sqrt(2) * 2 * direction
    head[1] = np.sqrt(2) * 5 * np.array([-0.5, -0.5, 1.0])
    head[d + 2] = np.sqrt(2) * 3 * direction
    head[-1] = [0, 0, -2]
    bias = np.zeros((3, 3))
    bias[2, 2] = 4
    bank = np.zeros((3, 3, 3))
    # Enabled reader 0 reverses mild preferences between the first two labels.
    # Reader 1 has the same matrix but no permission. Reader 2 uses an offset.
    bank[:2, 0, :] = [-2, 2, 0]
    bank[:2, 1, :] = [2, -2, 0]
    state = dict(
        **enc.to_arrays(), initial=head, patch=np.vstack([direction, [-10, 7, 3]]),
        main_bias=bias, main_bank=bank, main_enabled=np.array([True, False, False]),
    )
    plan = dict(installed=installed, dimensions=dict(classes=3, readers=3))
    return items, raw, plan, state


def edit(corrections, mask):
    scores = np.zeros((len(corrections), 14), dtype=np.float32)
    scores[:, 0] = corrections
    directions = np.zeros((capture.WIDTH, 14))
    directions[0, 0] = 1
    return scores, directions, np.asarray(mask, dtype=bool)


class ProjectionTests(unittest.TestCase):
    def test_two_physical_changes_match_frozen_readout(self):
        rng = np.random.default_rng(179)
        for accepted in (False, True):
            with self.subTest(accepted=accepted):
                items, raw, _, state = fixture(accepted)
                enc = model.Encoding.restore(state)
                x, z = raw["x"].astype(float), raw["z"].astype(float)
                # A second independent 896 x 4 physical projection, expressed
                # as fourteen score coordinates times a frozen direction map.
                scores = z[:, :4] @ rng.normal(size=(4, 14))
                vectors = rng.normal(size=(capture.WIDTH, 14))
                actual = x + scores @ vectors.T
                if accepted:
                    delta = enc.lift(state["initial"], state["patch"])
                    actual += z[:, enc.coords.slots] @ delta.T
                features, _ = enc.features(dict(raw, x=actual))
                want = model.classify(features, state["initial"])
                start, weights = check._shared(raw, state, accepted)
                change = scores, vectors, np.zeros(len(items), dtype=bool)
                with patch.object(capture, "SHARD", 2):
                    got, invoked, affected = check._edited(start, weights, change)
                np.testing.assert_allclose(got, want, atol=1e-12, rtol=1e-12)
                self.assertTrue(affected.all())
                self.assertFalse(invoked.any())

    def test_invalid_changes(self):
        _, raw, _, state = fixture()
        base, weight = check._shared(raw, state, True)
        scores, directions, mask = edit([2, 0, 0, 0], [1, 0, 0, 0])
        for invalid in (
            (scores, directions), (scores.T, directions, mask), (scores, directions.T, mask),
            (scores[:, :13], directions[:, :13], mask), (scores, directions, mask[:, None]),
            (scores, directions, mask.astype(int)), (scores, directions, ~mask),
            (scores.astype(complex), directions, mask), (scores, directions.astype(object), mask),
            (np.full_like(scores, np.nan), directions, mask),
            (scores, np.full_like(directions, np.inf), mask),
            (scores, directions * np.finfo(float).max, mask),
        ):
            with self.assertRaises(ValueError):
                check._edited(base, weight, invalid)
        with self.assertRaisesRegex(ArithmeticError, "zero correction"):
            check._compare(np.array([0]), np.array([1]), np.array([1]), np.array([False]))


class ReplayTests(unittest.TestCase):
    def setUp(self):
        self.items, self.raw, self.plan, self.state = fixture()
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.lock = self.root / "lock.json"
        self.ref = self.root / "summary.json"
        self.lock.write_bytes(json.dumps(self.plan).encode())
        self.signature = "e" * 64
        self.summary = dict(
            lock=sha256(self.lock.read_bytes()).hexdigest(), features=self.signature,
            methods=dict(blind=dict(correct=5), enabled=dict(correct=6)),
            comments=4, rows=9, readers=3,
        )
        self.parts = dict(test=self.items)

    def evaluate(self, transform):
        self.ref.write_bytes(json.dumps(self.summary).encode())
        source = (["a", "b", "c"], 3, self.parts)
        with (
            patch.object(check.data, "load", return_value=source) as load,
            patch.object(check.study, "validate_lock", return_value=(self.plan, self.state)) as validate,
            patch.object(check.capture, "read", return_value=(self.raw, self.signature)) as read,
        ):
            result = check.evaluate(transform, lock=self.lock, reference=self.ref,
                                    cache=self.root, root=self.root)
            load.assert_called_once_with(self.root)
            validate.assert_called_once_with(self.lock, self.root, self.parts)
            read.assert_called_once_with(self.root, "test", self.items)
        return result

    def test_separate_edits_and_personal_recalculation(self):
        seen = []

        def transform(pair):
            seen.append(1)
            self.assertEqual(len(pair), 2)
            for got, name in zip(pair, ("x", "z")):
                self.assertEqual(got.dtype, np.float32)
                self.assertFalse(got.flags.writeable)
                self.assertTrue(np.shares_memory(got, self.raw[name]))
                np.testing.assert_array_equal(got, self.raw[name])
            return dict(
                routed=edit([2, 0, 0, 0], [1, 0, 0, 0]),
                shared=edit([2, -2, -2, 0], [0, 0, 0, 0]),
                identity=edit([0] * 4, [0] * 4),
                called_zero=edit([0] * 4, [0, 1, 0, 1]),
            )

        report = self.evaluate(transform)
        self.assertEqual(seen, [1])
        self.assertTrue(all(a.flags.writeable for a in self.raw.values()))
        unchanged = dict(
            blind=dict(correct=5, changed=0, fixed=0, broken=0),
            enabled=dict(correct=6, changed=0, fixed=0, broken=0),
        )
        expected = dict(
            lock=self.summary["lock"], reference=sha256(self.ref.read_bytes()).hexdigest(),
            features=self.signature, comments=4, judgments=9, baseline=dict(blind=5, enabled=6),
            methods=dict(
                routed=dict(
                    calls=1, called_judgments=3,
                    blind=dict(correct=5, changed=3, fixed=1, broken=1),
                    enabled=dict(correct=8, changed=2, fixed=2, broken=0),
                ),
                shared=dict(
                    calls=0, called_judgments=0,
                    blind=dict(correct=3, changed=7, fixed=2, broken=4),
                    enabled=dict(correct=6, changed=6, fixed=3, broken=3),
                ),
                identity=dict(calls=0, called_judgments=0, **unchanged),
                called_zero=dict(calls=2, called_judgments=4, **unchanged),
            ),
        )
        self.assertEqual(json.loads(json.dumps(report, allow_nan=False)), expected)

    def test_rejected_reader_update(self):
        self.plan["installed"] = False
        self.lock.write_bytes(json.dumps(self.plan).encode())
        self.summary["lock"] = sha256(self.lock.read_bytes()).hexdigest()
        self.summary["methods"]["enabled"]["correct"] = 2
        report = self.evaluate(lambda _: {"identity": edit([0] * 4, [0] * 4)})
        self.assertEqual(report["baseline"], dict(blind=5, enabled=2))

    def test_stale_reference_rejected_before_transform(self):
        for key, value in (("lock", "0" * 64), ("features", "1" * 64), ("comments", 5),
                           ("rows", 8), ("readers", 2)):
            with self.subTest(key=key), patch.dict(self.summary, {key: value}):
                with self.assertRaises(ValueError):
                    self.evaluate(lambda _: self.fail("Transform called on a stale reference"))
        for key in ("blind", "enabled"):
            with patch.dict(self.summary["methods"][key], correct=4):
                with self.assertRaisesRegex(ValueError, "baseline changed"):
                    self.evaluate(lambda _: self.fail("Transform called before baseline verification"))
        self.plan["dimensions"]["readers"] = 2
        with self.assertRaisesRegex(ValueError, "selection changed"):
            self.evaluate(lambda _: self.fail("Transform called with wrong dimensions"))

    def test_method_names_and_input_arrays(self):
        for invalid in (None, {}, [], {" ": None}, {3: None}):
            with self.assertRaises(ValueError):
                self.evaluate(lambda _: invalid)
        self.raw["x"] = self.raw["x"].astype(float)
        with self.assertRaisesRegex(ValueError, "Invalid activation"):
            self.evaluate(lambda _: None)


if __name__ == "__main__":
    unittest.main()
