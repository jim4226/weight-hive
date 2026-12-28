"""Supplemental 1.5B capture. Frozen BF16 trunk, FP32 final projection and readouts."""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import urlopen

import numpy as np

from direct.run import Machine, atomic_npz
from hive.intent_data import digest

from . import capture, pace, tasks
from .fetch import ROOT

# https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct (Apache 2.0)
MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
REVISION = "989aa7980e4cf806f80c7fef2b1adb7bc71aa306"
MODEL_DIR = MODEL.split("/")[-1]
FILES = {
    "config.json": "98d2ff8cc47488d08a2b0b3acf4eb99ef210779b42bd48605f6b8e36acdbf670",
    "generation_config.json": "e558847a8b4402616f1273797b015104dc266fe4b520056fca88823ba8f8ebe6",
    "tokenizer_config.json": "5b5d4f65d0acd3b2d56a35b56d374a36cbc1c8fa5cf3b3febbbfabf22f359583",
    "tokenizer.json": "c0382117ea329cdf097041132f6d735924b697924d6f6fc3945713e96ce87539",
    "LICENSE": "832dd9e00a68dd83b3c3fb9f5588dad7dcf337a0db50f7d9483f310cd292e92e",
    "model.safetensors": "dd924a11b4c220f385b51ffa522daea7c9f3d850e31b162bb5661df483c6d3ee",
}
WEIGHT_BYTES = 3_087_467_144
HIDDEN, INTERMEDIATE, EPS = 1536, 8960, 1e-6
BATCH = 12
SCOPE = "supplemental-1.5b-bf16-fp32-tail-v1"
FEATURES = ROOT / "scale"
COHORT = Path("results/prospect/cohort.json")


def verified(assets: Path):
    """Check every file before Transformers sees the directory, including on resume."""
    path = assets / MODEL_DIR
    if {item.name for item in path.iterdir()} != set(FILES):
        raise ValueError("Expected exactly the pinned Qwen 1.5B files")
    if (path / "model.safetensors").stat().st_size != WEIGHT_BYTES:
        raise ValueError("Wrong Qwen 1.5B checkpoint size")
    for name, expected in FILES.items():
        if digest(path / name) != expected:
            raise ValueError("Qwen 1.5B file changed: " + name)
    return path


def prepare(assets: Path):
    """Stream a pinned public release without a hub client or credentials."""
    folder = assets / MODEL_DIR
    folder.mkdir(parents=True, exist_ok=True)
    for name, expected in FILES.items():
        dest = folder / name
        if dest.exists():
            continue
        limit = WEIGHT_BYTES if name == "model.safetensors" else 8 * 1024**2
        url = f"https://huggingface.co/{MODEL}/resolve/{REVISION}/{name}"
        with TemporaryDirectory(dir=folder) as staging:
            temp = Path(staging) / name
            with urlopen(url, timeout=120) as src, temp.open("xb") as dst:
                for block in iter(lambda: src.read(1024**2), b""):
                    if dst.tell() + len(block) > limit:
                        raise ValueError("Oversized checkpoint file: " + name)
                    dst.write(block)
            if digest(temp) != expected:
                raise ValueError("Invalid checkpoint file: " + name)
            temp.replace(dest)
    return verified(assets)


def _float_input(module, args):
    return (args[0].float(),)


def fp32_tail(model, ids):
    """Promote the edited multiply and residual sum before FeatureReader attaches."""
    core = model.model
    down = core.layers[-1].mlp.down_proj.float()
    down.register_forward_pre_hook(_float_input, prepend=True)
    core.norm.float()
    # Only these rows are needed. The full head shares its BF16 weights with the embedding.
    return model.lm_head.weight.detach().index_select(0, ids).float()


class ScaleMachine(Machine):
    def __init__(self, assets: Path, device: str):
        import torch

        if device != "cuda" or not torch.cuda.is_bf16_supported(including_emulation=False):
            raise ValueError("The supplemental recipe requires native CUDA BF16")
        path = verified(assets)
        os.environ.setdefault("USE_TF", "0")
        os.environ.setdefault("USE_FLAX", "0")
        os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.torch = torch
        self.dev = torch.device(device)
        self.pace = lambda: None
        torch.manual_seed(91071)
        torch.set_float32_matmul_precision("highest")
        torch.backends.cuda.matmul.allow_tf32 = False
        local = {"local_files_only": True, "trust_remote_code": False}
        self.tokenizer = AutoTokenizer.from_pretrained(path, use_fast=True, **local)
        self.tokenizer.padding_side = "left"
        if self.tokenizer.pad_token_id is None or not self.tokenizer.chat_template:
            raise ValueError("Expected a chat template and padding token")
        tokens = [self.tokenizer.encode(c, add_special_tokens=False) for c in "AB012"]
        if any(len(t) != 1 for t in tokens) or len({t[0] for t in tokens}) != 5:
            raise ValueError("The five response tokens must be distinct single tokens")
        self.model = (
            AutoModelForCausalLM.from_pretrained(
                path,
                torch_dtype=torch.bfloat16,
                attn_implementation="sdpa",
                use_safetensors=True,
                **local,
            )
            .to(self.dev)
            .eval()
            .requires_grad_(False)
        )
        self.core = self.model.model
        ids = torch.tensor([t[0] for t in tokens], device=self.dev)
        readout = fp32_tail(self.model, ids)
        self.outputs, self.digit_outputs = readout[:2], readout[2:]
        self.digits = ids[2:]
        self.weight = self.core.layers[-1].mlp.down_proj.weight
        self.eps = float(self.core.norm.variance_epsilon)
        if self.weight.shape != (HIDDEN, INTERMEDIATE) or self.eps != EPS:
            raise ValueError("Unexpected Qwen 1.5B final layer")
        self.original = self.weight.detach().clone()
        direction = self.outputs[1].double() - self.outputs[0].double()
        self.d = (direction * self.core.norm.weight.double()).cpu().numpy()


def start(assets: Path, device: str):
    return ScaleMachine(assets, device)


def name(i):
    return FEATURES / f"{i:03d}.npz"


def identifier(i):
    return tasks.hashed(
        [
            SCOPE,
            capture.identifier(i),
            REVISION,
            capture.sha(Path(__file__)),
            capture.sha(Path(pace.__file__)),
            capture.sha(COHORT),
            BATCH,
        ]
    )


def checked(row, source):
    n = sum(tasks.SIZE)
    if (
        row["source"].item() != source
        or row["device"].item() != "cuda"
        or int(row["batch"]) != BATCH
        or float(row["eps"]) != EPS
        or row["r"].shape != (2, n, HIDDEN)
        or row["z"].shape != (2, n, INTERMEDIATE)
        or row["d"].shape != (HIDDEN,)
        or row["r"].dtype != np.float32
        or row["z"].dtype != np.float32
        or row["d"].dtype != np.float64
        or not np.any(row["d"])
        or not all(np.isfinite(row[k]).all() for k in ("z", "r", "d"))
    ):
        raise ValueError("Invalid supplemental Qwen 1.5B capture")
    return row


def read(i):
    with np.load(name(i), allow_pickle=False) as f:
        return checked({k: f[k] for k in f.files}, identifier(i))


def collect(partition, assets, device):
    if partition not in ("pilot", "study"):
        raise ValueError("Unknown capture partition")
    frozen = json.loads(COHORT.read_bytes())["files"]
    if frozen != {k: capture.sha(Path(k)) for k in frozen}:
        raise ValueError("Cohort code has changed")
    units = tasks.load("inputs")
    if len(units) != 60:
        raise ValueError("Unexpected schedule")
    indices = range(tasks.DEV) if partition == "pilot" else range(tasks.DEV, len(units))
    m = start(assets, device)
    pace.throttle(m)
    begin = time.perf_counter()
    print(MODEL, REVISION, SCOPE, flush=True)
    with m.torch.inference_mode():
        for i in indices:
            if name(i).exists():
                read(i)
                continue
            out = capture.capture(m, units[i], BATCH)
            m.restored()
            atomic_npz(name(i), **out, source=identifier(i), device=device)
            read(i)
            print("Captured", i, "seconds", round(time.perf_counter() - begin, 1), flush=True)
    m.restored()
    print("Peak GPU MB", round(m.torch.cuda.max_memory_allocated() / 1e6))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("fetch", "pilot", "study"))
    p.add_argument("--assets", type=Path, default=Path("assets"))
    p.add_argument("--device", choices=("cuda",), default="cuda")
    p.add_argument("--batch", type=int, choices=(BATCH,), default=BATCH)
    args = p.parse_args()
    if args.stage == "fetch":
        prepare(args.assets)
        print("Verified", MODEL, REVISION)
    else:
        collect(args.stage, args.assets, args.device)


if __name__ == "__main__":
    main()
