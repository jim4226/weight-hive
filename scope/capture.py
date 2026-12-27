"""One neutral, menu-free Qwen pass per message. No modules are fetched at runtime."""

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
from routing.collect import neutral

from .data import TRAIN, checked, fingerprint

BATCH = 16


def recipe():
    h = hashlib.sha256()
    root = Path(__file__).resolve().parents[1]
    for key in ("scope/data.py", "scope/capture.py", "direct/run.py", "hive/extract.py",
                "hive/online_data.py", "routing/collect.py"):
        h.update((root / key).read_text(encoding="utf8").encode())
    return h.hexdigest()


def packed(x):
    return np.ascontiguousarray(x, dtype=np.float32)


def encode(machine, messages, batch=BATCH):
    """Only strings enter the model. Per-row region and targets stay with the caller."""
    if not messages or not all(isinstance(q, str) for q in messages):
        raise ValueError("Need non-empty batches of text")
    z, r = [], []
    with FeatureReader(machine.core) as capture:
        for i in range(0, len(messages), batch):
            machine.pace()
            tokens = machine.encode([neutral(q) for q in messages[i:i + batch]])
            features = capture(tokens)
            z.append(features.z)
            r.append(features.residual)
            if (i + batch) % 512 == 0:
                print("  encoded", min(len(messages), i + batch), flush=True)
    machine.restored()
    return packed(np.vstack(r)), packed(np.vstack(z))


def load(cache, name, data):
    path = cache / (name + ".npz")
    meta = json.loads((cache / (name + ".json")).read_bytes())
    if (meta["sha256"] != digest(path) or meta["recipe"] != recipe()
            or meta["data"] != fingerprint(data) or meta["checkpoint"] != REVISION):
        raise ValueError("Feature bundle changed")
    with np.load(path, allow_pickle=False) as f:
        r, z = f["r"], f["z"]
    if (r.shape != (len(data), 896) or z.shape != (len(data), 4864)
            or not np.isfinite(z).all() or not np.isfinite(r).all()):
        raise ValueError("Invalid Qwen activations")
    return r, z


def extract(assets, cache, device, pause, lock=None):
    import torch
    if pause < 0:
        raise ValueError("Invalid duration")
    _, groups = checked(assets)
    cache.mkdir(exist_ok=True, parents=True)
    keys = tuple(TRAIN)
    if lock is not None:
        from .study import check_lock
        check_lock(cache, lock)
        keys = ("hold",)
    machine = Machine(assets, device, lambda: time.sleep(pause))
    with torch.inference_mode():
        for name in keys:
            data = groups[name]
            path = cache / (name + ".npz")
            meta = path.with_suffix(".json")
            if not path.exists() and not meta.exists():
                start = time.perf_counter()
                r, z = encode(machine, [a.text for a in data])
                seconds = round(time.perf_counter() - start, 2)
                atomic_npz(path, r=r, z=z)
                settings = dict(checkpoint=REVISION, device=device, torch=str(torch.__version__),
                                data=fingerprint(data), recipe=recipe(), sha256=digest(path))
                with meta.open("xb") as dst:
                    dst.write((json.dumps(settings, indent=2) + "\n").encode())
                print(name, "seconds", seconds, flush=True)
            load(cache, name, data)
            print("Checked", name, len(data), flush=True)
        if device == "cuda":
            print("Peak tensor memory (MiB)", round(torch.cuda.max_memory_allocated() / 2**20))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--assets", type=Path, default=Path("assets"))
    cli.add_argument("--cache", type=Path, default=Path("cache/scope"))
    cli.add_argument("--device", choices=("cuda", "cpu"), default="cpu")
    cli.add_argument("--pause", type=float, default=0.0)
    cli.add_argument("--hold-with-lock", type=Path)
    a = cli.parse_args()
    extract(a.assets, a.cache, a.device, a.pause, a.hold_with_lock)
