"""Record one neutral Qwen representation per request in an ignored local folder."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np

from hive.intent_data import REVISION, digest
from .data import CACHE, texts


def read_features(path, n):
    a = np.load(path, allow_pickle=False)
    if a.shape != (n, 896) or a.dtype != np.float64 or not np.isfinite(a).all():
        raise ValueError("Expected a finite, aligned float64 Qwen feature array")
    return a


def binding(path, requests):
    payload = json.dumps(requests, ensure_ascii=False, separators=(",", ":")).encode()
    return dict(model=REVISION, sha256=digest(path),
                inputs=hashlib.sha256(payload).hexdigest())


def checked_test(cache, rows):
    path = cache / "test.npy"
    info = json.loads((cache / "test-capture.json").read_bytes())
    if info["source"] != binding(path, [r.text for r in rows]):
        raise ValueError("Test feature file or request order changed")
    return read_features(path, len(rows))


def capture(part, assets, cache, device, pause):
    import torch
    from direct.run import Machine
    from routing.collect import embed

    requests = texts(part, cache)
    path = cache / f"{part}.npy"
    meta = cache / f"{part}-capture.json"
    if path.exists() or meta.exists():
        raise FileExistsError("Refusing to overwrite a previous feature capture")
    machine = Machine(assets, device, lambda: time.sleep(pause))
    with torch.inference_mode():
        features = embed(machine, requests)
        machine.restored()
    with path.open("xb") as out:
        np.save(out, features, allow_pickle=False)
    read_features(path, len(requests))
    record = dict(source=binding(path, requests), device=device, torch=str(torch.__version__))
    with meta.open("xb") as out:
        out.write((json.dumps(record, indent=2) + "\n").encode())
    print(part, len(requests), "neutral Qwen vectors")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("part", choices=("train", "test"))
    cli.add_argument("--assets", type=Path, default=Path("assets"))
    cli.add_argument("--cache", type=Path, default=CACHE)
    cli.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    cli.add_argument("--pause", type=float, default=0.0)
    a = cli.parse_args()
    if not 0 <= a.pause <= 120:
        cli.error("Pause must be between 0 and 120 seconds")
    capture(a.part, a.assets, a.cache, a.device, a.pause)
