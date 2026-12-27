"""Synthetic, CPU-only checks for the two-stage lookup and costly classifier call."""

import json
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

import numpy as np

from scope.analysis import grouped, intervals
from scope.edits import Batch, Coordinates, Head
from scope.gate import (
    Hybrid,
    activation,
    ask_tools,
    combine,
    compare,
    tune_policy,
)
from scope.reuse import (
    Reuse,
    Switch,
    assignments,
    features,
    linear,
    mappings,
    objective,
    remap,
)
from scope.study import (
    PROBLEMS,
    bindings,
    check_lock,
    digest,
    pack_state,
    sources,
    state_file,
    unpack,
)


class ScopeGateTests(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(45)
        self.r = self.rng.normal(size=(128, 12))
        self.z = self.rng.normal(size=(128, 25))
        self.coords = Coordinates.fit(self.r[:64], self.z[:64], 16)
        self.batch = Batch(
            *self.coords.encode(self.r, self.z), np.arange(128) % 4, np.eye(4)[np.arange(128) % 4]
        )

        def classifier():
            w = self.rng.normal(size=(28, 4))
            w -= w.mean(1, keepdims=True)
            return Head(w, self.rng.normal(size=(4,)))

        self.switch = Switch.learn(
            np.array([[0, 1, 2, 3], [0, 1, 2, 3], [0, 2, 1, 3], [0, 1, 3, 2]])
        )
        self.model = Hybrid(
            Reuse(classifier(), classifier(), self.switch), tuple(classifier() for _ in range(4))
        )

    def test_opaque_targets(self):
        mask = {"mix": 0.25, "threshold": 1.1}
        altered = replace(self.batch, y=None)
        for a, b in zip(
            self.model.predict(self.batch, mask), self.model.predict(altered, mask), strict=True
        ):
            np.testing.assert_array_equal(a, b)
        ans, _ = self.model.system.predict(altered)
        np.testing.assert_array_equal(ans["reuse"], ans["always_map"])

    def test_columns_can_be_inverted(self):
        eye = np.eye(4)
        actions = np.tile(eye, (40, 1))
        languages = np.repeat(np.arange(4), 40)
        truth = np.einsum("nd,ndc->nc", actions, eye[self.switch.local[languages]])
        writes = Batch(actions, np.zeros_like(actions), languages, truth)
        head = Head(np.vstack([eye * np.sqrt(2), eye]), np.zeros(4))
        decision = mappings(head, writes)
        np.testing.assert_array_equal(decision, self.switch.local)
        np.testing.assert_array_equal(remap(writes, decision), actions)
        self.assertEqual(int(self.switch.needed.sum()), 4)
        for v in [np.ones((1, 4), dtype=int), np.array([[0.0, 1.0]])]:
            with self.assertRaises(ValueError):
                Switch.learn(v)
        with self.assertRaises(ValueError):
            assignments(np.ones((2, 3)))

    def test_compilation_equivalent_after_edit(self):
        plain, edit, tools = self.model.compiled(self.coords)
        changed = self.r + self.z[:, self.coords.slots] @ edit.T
        x, z = self.coords.encode(changed, self.z)
        new = replace(self.batch, x=x, z=z)
        shared = self.model.system.model(features(self.batch))
        np.testing.assert_allclose(shared, plain(x), atol=1e-9)
        for q in [0, 0.2, 1]:
            mask = self.rng.random(128) < q
            real = ask_tools(tools, features(new), new.group, mask)
            expected = ask_tools(self.model.tools, features(self.batch), self.batch.group, mask)
            np.testing.assert_allclose(real, expected, atol=1e-9)
            np.testing.assert_allclose(combine(shared, real, 0.5, mask)[~mask], shared[~mask])

    def test_unused_head_never_runs(self):
        def blocked(x):
            raise RuntimeError("A skipped expert was run")

        blocked.w = self.model.tools[0].w  # Preserve output metadata, fail on any call.

        x = features(self.batch)
        take = self.batch.group == 2
        ans = ask_tools((blocked, blocked, self.model.tools[2], blocked), x, self.batch.group, take)
        np.testing.assert_allclose(ans, self.model.tools[2](x[take]))
        empty = ask_tools(self.model.tools, x, self.batch.group, np.zeros(len(x), dtype=bool))
        self.assertEqual(empty.shape, (0, 4))

    def test_calls_and_clipped_budget(self):
        plan = tune_policy(self.model, self.batch)
        guess, flags = compare(self.model, self.batch, plan)
        self.assertEqual(int(flags["ask"].sum()), plan["selected"]["calls"])
        self.assertEqual(
            int((guess["adaptive"] == self.batch.y.argmax(1)).sum()), plan["selected"]["correct"]
        )
        for lang in range(4):
            self.assertEqual(
                flags["ask"][self.batch.group == lang].sum(),
                flags["random_call"][self.batch.group == lang].sum(),
            )
        m = np.array([0.1, 0.2, 0.3])
        np.testing.assert_array_equal(activation(m, 0.2), [True, True, False])
        self.assertFalse(activation(m, "never").any())
        self.assertTrue(activation(m, "always").all())
        with self.assertRaises(ValueError):
            activation(m, -1.0)

    def test_family_bootstrap(self):
        family = np.repeat([11, 4, 67], 4)
        areas = np.tile(np.arange(4), 3)
        out = grouped(family, areas)
        np.testing.assert_array_equal(family[out][:, 0], [4, 11, 67])
        for bad in [np.zeros(12, dtype=int), areas[:-1]]:
            with self.assertRaises(ValueError):
                grouped(family, bad)
        ci = intervals(np.tile([-0.25, 0.5, 0.0], (11, 1)), draws=131)
        np.testing.assert_allclose(ci, [[-0.25, -0.25], [0.5, 0.5], [0.0, 0.0]])

    def test_solver_derivative(self):
        x = self.batch.x
        y = self.batch.y
        w = self.rng.normal(size=(48,))
        direction = self.rng.normal(size=(48,))
        reg = 0.005
        _, gradient = objective(w, x, y, reg)
        plus = objective(w + direction * 1.0e-5, x, y, reg)[0]
        minus = objective(w - direction * 1.0e-5, x, y, reg)[0]
        self.assertAlmostEqual(gradient @ direction, (plus - minus) / 2.0e-5, 6)
        np.testing.assert_allclose(linear(x, y, reg, 10).w.sum(axis=1), 0.0, atol=1e-8)

    def test_lock_covers_array_bytes(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name in ("base", "write", "guard", "tune"):
                (root / (name + ".npz")).write_bytes(name.encode())
            plans = {}
            for key in PROBLEMS:
                path = state_file(root, key)
                pack_state(
                    path,
                    self.model,
                    self.model.system.model,
                    self.model.system.model,
                    np.ones((4, 4, 4)),
                )
                plans[key] = dict(state=digest(path))
                actual = unpack(path)[0]
                np.testing.assert_array_equal(actual.tools[-1].w, self.model.tools[-1].w)
            lock = root / "lock.json"
            lock.write_text(
                json.dumps(dict(source=sources(), inputs=bindings(root), plans=plans)),
                encoding="utf8",
            )
            check_lock(root, lock)
            with state_file(root, "native").open("ab") as f:
                f.write(b"changed")
            with self.assertRaises(ValueError):
                check_lock(root, lock)


if __name__ == "__main__":
    unittest.main()
