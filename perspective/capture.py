"""Capture one frozen Qwen activation per distinct comment. No labels enter Qwen."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np

from direct.run import Machine, atomic_npz
from hive.intent_data import REVISION, digest
from hive.online_data import FeatureReader
from scope.study import write_new

TRAIN = ("fit", "feedback", "tune")
WIDTH = 896
SLOTS = 4864
BATCH = 16
SHARD = 512


def prompt(text):
    # Treat public comments as quoted text. Never interpret a result as code or an action.
    quoted = json.dumps(text, ensure_ascii=False).replace("<|", r"\u003c|")
    return (
        "Read this comment. What single emotion does the author express? "
        "A neutral reaction is possible.\nComment: " + quoted + "\nEmotion:"
    )


def recipe():
    base = Path(__file__).resolve().parents[1]
    h = hashlib.sha256()
    for p in (
        "perspective/capture.py",
        "perspective/data.py",
        "direct/run.py",
        "hive/extract.py",
        "hive/online_data.py",
        "hive/intent_data.py",
    ):
        h.update((base / p).read_text(encoding="utf8").encode())
    return h.hexdigest()


def encode(machine, texts):
    """Read the last residual and down projection input, plus the midpoint residual."""
    if not texts or any(not isinstance(q, str) or not q.strip() for q in texts):
        raise ValueError("Expected nonempty comments")
    out = {k: [] for k in ("x", "z", "middle")}
    layers = machine.core.layers

    def save_middle(module, values):
        t = values[0][:, -1, :]
        out["middle"].append(t.detach().float().cpu().numpy().copy())

    # Use the input to the 13th block, before the last-layer change.
    hook = layers[len(layers) // 2].register_forward_pre_hook(save_middle)
    try:
        with FeatureReader(machine.core) as capture:
            for off in range(0, len(texts), BATCH):
                machine.pace()
                encoded = machine.encode([prompt(q) for q in texts[off : off + BATCH]])
                if encoded["input_ids"].shape[1] > 1024:
                    raise ValueError("Unexpectedly long prompt")
                features = capture(encoded)
                out["x"].append(features.residual)
                out["z"].append(features.z)
    finally:
        hook.remove()
    machine.restored()
    return validate({k: np.vstack(v) for k, v in out.items()}, len(texts))


def validate(values, n):
    if set(values) != {"x", "z", "middle"} or n < 1:
        raise ValueError("Missing feature or row")
    for k, d in (("x", WIDTH), ("z", SLOTS), ("middle", WIDTH)):
        x = values[k]
        if x.shape != (n, d) or x.dtype != np.float32 or not np.isfinite(x).all():
            raise ValueError("Invalid activation " + k)
    return values


def chunks(items):
    # Group similar lengths for left padding. The learning code restores the original order.
    order = sorted(range(len(items)), key=lambda i: len(items[i].text))
    for start in range(0, len(order), SHARD):
        yield start, order[start : start + SHARD]


def identity(name, start, samples, device, torch_version):
    from .data import fingerprint

    return dict(
        split=name,
        start=start,
        rows=len(samples),
        checkpoint=REVISION,
        data=fingerprint(samples),
        code=recipe(),
        device=device,
        torch=str(torch_version),
    )


def shard(folder, split, start):
    p = folder / split / f"{start:06d}.npz"
    return p, p.with_suffix(".json")


def inspect(path, meta, header):
    actual = json.loads(meta.read_bytes())
    if actual != dict(**header, features=digest(path)):
        raise ValueError("Feature shard changed or belongs to another recipe")
    return actual


def read(folder, split, items):
    if not items:
        raise ValueError("Empty split")
    values = {
        k: np.empty((len(items), w), np.float32)
        for k, w in (("x", WIDTH), ("z", SLOTS), ("middle", WIDTH))
    }
    signature = hashlib.sha256()
    system = None
    for start, idx in chunks(items):
        p, meta = shard(folder, split, start)
        if system is None:
            header = json.loads(meta.read_bytes())
            system = (header["device"], header["torch"])
        record = identity(split, start, [items[i] for i in idx], *system)
        inspect(p, meta, record)
        with np.load(p, allow_pickle=False) as f:
            part = validate(dict(f), len(idx))
            for k in values:
                values[k][idx] = part[k]
        signature.update(meta.read_bytes())
    return values, signature.hexdigest()


def run(a):
    from .data import load

    if not 0 <= a.pause <= 120:
        raise ValueError("Invalid delay")
    _, _, parts = load(a.root)
    splits = TRAIN
    if a.test_with_lock:
        from .study import validate_lock

        validate_lock(a.test_with_lock, a.cache, parts)
        splits = ("test",)
    machine = Machine(a.assets, a.device, lambda: time.sleep(a.pause))
    with machine.torch.inference_mode():
        for split in splits:
            items = parts[split]
            for start, idx in chunks(items):
                p, meta = shard(a.cache, split, start)
                batch = [items[i] for i in idx]
                desc = identity(split, start, batch, a.device, machine.torch.__version__)
                if not p.exists() and not meta.exists():
                    values = encode(machine, [r.text for r in batch])
                    atomic_npz(p, **values)
                    write_new(meta, dict(**desc, features=digest(p)))
                inspect(p, meta, desc)
                print(split, start + len(idx), "of", len(items), flush=True)
    machine.restored()


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--assets", type=Path, default=Path("assets"))
    cli.add_argument("--root", type=Path, default=Path("cache/perspective"))
    cli.add_argument("--cache", type=Path, default=Path("cache/reader"))
    cli.add_argument("--test-with-lock", type=Path)
    cli.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    cli.add_argument("--pause", type=float, default=0)
    run(cli.parse_args())
