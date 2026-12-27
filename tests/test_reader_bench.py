import shutil
import subprocess
import tempfile
from pathlib import Path
import unittest

import numpy as np

from perspective.certify import make_bounds
from perspective.timing import MODES, PASSES, build, measure, prepare


def sample(seed=741, n=1500, m=5):
    rand = np.random.default_rng(seed)
    bank = rand.normal(size=(m, 28, 28))
    raw = rand.normal(size=(n, 28)) * rand.uniform(0.02, 15, size=(n, 1))
    readers = rand.integers(m, size=n)
    state = {
        "enabled": np.arange(m) % 2 == 0,
        "bias": rand.normal(size=(m, 28)),
        "bank": bank,
        "bounds": make_bounds(bank),
    }
    return raw, readers, state


class Bench(unittest.TestCase):
    def test_reference_counts_and_labels(self):
        _, calls, labels, _ = prepare(*sample())
        self.assertEqual(set(labels), set(MODES))
        self.assertGreater(calls["tight"].sum(), 0)
        self.assertGreater(calls["enabled"].sum(), calls["tight"].sum())
        self.assertTrue((calls["plain"] <= calls["enabled"]).all())
        self.assertTrue((calls["cascade"] <= calls["leader"]).all())
        self.assertTrue((labels["leader"] == labels["tight"]).all())
        self.assertTrue((labels["enabled"] == labels["gap"]).all())

    def test_disabled_readers_and_invalid_bounds(self):
        a, reader, state = sample()
        state["enabled"][:] = False
        _, calls, labels, _ = prepare(a, reader, state)
        self.assertFalse(any(np.any(v) for v in calls.values()))
        np.testing.assert_array_equal(labels["enabled"], labels["table"])
        state["bounds"][:] = 0.0
        with self.assertRaises(ValueError):
            prepare(a, reader, state)

    @unittest.skipUnless(shutil.which("g++"), "Optional C++ compiler not found")
    def test_native_replay_validates_every_prediction_and_call(self):
        with tempfile.TemporaryDirectory() as tmp:
            cmd, _ = build(Path(tmp))
            raw, reader, state = sample(32, 5000, 10)
            raw[:20] = -state["bias"][reader[:20]]
            stream, _, _, _ = prepare(raw, reader, state)
            ns = measure(cmd, stream)
            self.assertEqual(set(ns), set(MODES))
            self.assertTrue(all(len(v) == PASSES for v in ns.values()))
            for bad in (
                stream[:-1],
                stream + b"x",
                stream[:-1] + bytes([stream[-1] ^ 128]),
                stream[:-1] + bytes([stream[-1] ^ 1]),
            ):
                with self.assertRaises(subprocess.CalledProcessError):
                    measure(cmd, bad)
