"""Fetch SmolLM2 or capture the same unlabeled prompts used for Qwen."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

import numpy as np

from direct.run import atomic_npz
from . import capture, replica, tasks
from .fetch import ROOT
from .replica import start

FEATURES = ROOT / "replica"
BATCH = 12
COHORT = Path("results/prospect/cohort.json")


def name(i):
    return FEATURES / f"{i:03d}.npz"


def identifier(i):
    return tasks.hashed(
        [
            capture.identifier(i),
            replica.REVISION,
            capture.sha(Path(replica.__file__)),
            capture.sha(Path(__file__)),
            BATCH,
        ]
    )


def read(i):
    """Check that the cached state belongs to this checkpoint and capture recipe."""
    with np.load(name(i), allow_pickle=False) as f:
        return checked({key: f[key] for key in f.files}, identifier(i))


def checked(row, source):
    if row["source"].item() != source:
        raise ValueError("Changed SmolLM2 capture inputs")
    n = sum(tasks.SIZE)
    if (
        row["r"].shape != (2, n, replica.HIDDEN)
        or row["z"].shape != (2, n, replica.INTERMEDIATE)
        or row["d"].shape != (replica.HIDDEN,)
        or row["r"].dtype != np.float32
        or row["z"].dtype != np.float32
        or row["d"].dtype != np.float64
        or not np.any(row["d"])
        or not all(np.isfinite(row[k]).all() for k in ("z", "r", "d"))
        or float(row["eps"]) != replica.EPS
        or int(row["batch"]) != BATCH
        or row["device"].item() not in ("cpu", "cuda")
    ):
        raise ValueError("Invalid SmolLM2 capture")
    return row


def collect(partition, assets, device):
    from .pace import throttle

    if partition not in ("pilot", "study"):
        raise ValueError("Unknown capture partition")
    if partition == "study":
        frozen = json.loads(COHORT.read_bytes())["files"]
        if frozen != {k: capture.sha(Path(k)) for k in frozen}:
            raise ValueError("Cohort code has changed")
    units = tasks.load("inputs")
    if len(units) != 60:
        raise ValueError("Unexpected schedule")
    indices = range(tasks.DEV) if partition == "pilot" else range(tasks.DEV, len(units))
    m = start(assets, device)
    throttle(m)
    begin = time.perf_counter()
    print(replica.MODEL, replica.REVISION, device, flush=True)
    with m.torch.inference_mode():
        for i in indices:
            if name(i).exists():
                if read(i)["device"].item() != device:
                    raise ValueError("Different SmolLM2 collection device")
                continue
            out = capture.capture(m, units[i], BATCH)
            m.restored()
            atomic_npz(name(i), **out, source=identifier(i), device=device)
            print("Captured", i, "seconds", round(time.perf_counter() - begin, 1), flush=True)
    m.restored()
    if device == "cuda":
        print("Peak GPU MB", round(m.torch.cuda.max_memory_allocated() / 1e6))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=["fetch", "pilot", "study"])
    p.add_argument("--assets", type=Path, default=Path("assets"))
    p.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    p.add_argument("--batch", type=int, choices=[BATCH], default=BATCH)
    args = p.parse_args()
    if args.stage == "fetch":
        replica.prepare(args.assets)
        print("Verified", replica.MODEL, replica.REVISION)
        return
    collect(args.stage, args.assets, args.device)


if __name__ == "__main__":
    main()
