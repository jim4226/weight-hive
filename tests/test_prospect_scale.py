"""Synthetic small CPU tensors only. No checkpoint, study questions or network required."""

import unittest
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

from hive.live_check import merged
from hive.online_data import FeatureReader
from prospect import capture, scale, second, tasks


class TinyCore:
    def __init__(self):
        down = torch.nn.Linear(3, 2, bias=False, dtype=torch.bfloat16)
        down.weight.detach().copy_(torch.eye(2, 3))
        self.layers = [SimpleNamespace(mlp=SimpleNamespace(down_proj=down))]
        self.norm = torch.nn.RMSNorm(2, eps=scale.EPS, dtype=torch.bfloat16)

    def __call__(self, x, use_cache):
        assert not use_cache
        residual = x[..., :2] + self.layers[-1].mlp.down_proj(x)
        return self.norm(residual)


class ScaleTests(unittest.TestCase):
    def test_tail_preserves_sub_bf16_edit_and_restores(self):
        core = TinyCore()
        down = core.layers[-1].mlp.down_proj
        head = torch.nn.Linear(2, 8, bias=False, dtype=torch.bfloat16)
        ids = torch.tensor([4, 6, 0, 1, 2])
        readout = scale.fp32_tail(SimpleNamespace(model=core, lm_head=head), ids)
        self.assertEqual(head.weight.dtype, torch.bfloat16)
        self.assertTrue(torch.equal(readout, head.weight[ids].float()))
        self.assertEqual(readout.dtype, torch.float32)
        self.assertEqual(core.norm.weight.dtype, torch.float32)
        self.assertEqual(down.weight.dtype, torch.float32)
        saved = down.weight.detach().clone()
        delta = torch.zeros_like(saved)
        delta[0, 0] = 2**-14
        self.assertTrue(torch.equal((saved + delta).bfloat16(), saved.bfloat16()))
        x = torch.tensor([[[1.0, 2.0, -1.0]]], dtype=torch.bfloat16)
        with torch.inference_mode(), FeatureReader(core) as reader:
            base = reader({"x": x})
            with merged(down.weight, delta):
                current = reader({"x": x})
                actual = core(x, use_cache=False)
                self.assertEqual(actual.dtype, torch.float32)
                self.assertEqual((actual @ readout.T).dtype, torch.float32)
            np.testing.assert_array_equal(base.z, current.z)
            np.testing.assert_array_equal(
                current.residual, base.residual + current.z @ delta.numpy().T
            )
            self.assertFalse(np.array_equal(current.residual, base.residual))
            self.assertTrue(torch.equal(down.weight, saved))
            np.testing.assert_array_equal(reader({"x": x}).residual, base.residual)

    def test_source_and_shapes(self):
        self.assertNotIn(scale.name(0), (capture.name(0), second.name(0)))
        self.assertNotIn(scale.identifier(0), (capture.identifier(0), second.identifier(0)))
        self.assertNotEqual(scale.identifier(0), scale.identifier(1))
        n = sum(tasks.SIZE)
        row = {
            "z": np.zeros((2, n, scale.INTERMEDIATE), np.float32),
            "r": np.zeros((2, n, scale.HIDDEN), np.float32),
            "d": np.ones(scale.HIDDEN, np.float64),
            "source": np.asarray("synthetic"),
            "device": np.asarray("cuda"),
            "batch": np.asarray(12),
            "eps": np.asarray(1e-6),
        }
        self.assertIs(scale.checked(row, "synthetic"), row)
        for key, bad in (
            ("source", np.asarray("old")),
            ("device", np.asarray("cpu")),
            ("z", row["z"][:, :-1]),
            ("r", row["r"].astype(np.float16)),
            ("d", np.full_like(row["d"], np.nan)),
            ("eps", np.asarray(1e-5)),
            ("batch", np.asarray(11)),
        ):
            with self.subTest(key=key), self.assertRaises(ValueError):
                scale.checked({**row, key: bad}, "synthetic")

    def test_pinned_download_and_recheck(self):
        data = b"tiny"
        files = {"model.safetensors": sha256(data).hexdigest()}
        with (
            TemporaryDirectory() as tmp,
            patch.object(scale, "FILES", files),
            patch.object(scale, "WEIGHT_BYTES", len(data)),
            patch.object(scale, "urlopen", return_value=BytesIO(data)) as fetch,
        ):
            folder = scale.prepare(Path(tmp))
            self.assertIn(scale.REVISION, fetch.call_args.args[0])
            scale.prepare(Path(tmp))
            fetch.assert_called_once()
            (folder / "extra.json").write_bytes(b"{}")
            with self.assertRaises(ValueError):
                scale.verified(Path(tmp))
            (folder / "extra.json").unlink()
            (folder / "model.safetensors").write_bytes(b"oops")
            with self.assertRaises(ValueError):
                scale.prepare(Path(tmp))

    def test_no_cpu_fallback(self):
        with self.assertRaisesRegex(ValueError, "CUDA BF16"):
            scale.start(Path("synthetic"), "cpu")
