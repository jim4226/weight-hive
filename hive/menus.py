"""Prepare five independent menus. Data and activations stay in a local cache."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

import numpy as np

from .intent_data import CLINC_FILES, INTENTS, digest
from .online_data import LABELS, read_cache, record


def partition(names):
    remaining = sorted(set(names)-set(INTENTS)-set(LABELS))
    if len(remaining) != 110:
        raise ValueError("unexpected set of label names")
    labels = np.random.default_rng(271828).permutation(remaining).tolist()
    return tuple(tuple(labels[i:i+20]) for i in range(0,100,20))


def menus(root):
    path = root/"clinc"/"data_full.json"
    if digest(path) != CLINC_FILES["data/data_full.json"]:
        raise ValueError("CLINC file changed")
    return partition(name for _, name in json.loads(path.read_bytes())["train"])


def prepare(root, dest, device, batch=16, pace=None):
    for i, labels in enumerate(menus(root)):
        folder = dest/f"menu-{i+1}"
        if (folder/"run.json").exists():
            read_cache(folder, labels)
            print("Reusing checked menu", i+1, flush=True)
            continue
        print("Encoding menu", i+1, flush=True)
        record(root, folder, device, batch, labels, pace=pace)
        read_cache(folder, labels)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--assets", type=Path, default=Path("assets"))
    cli.add_argument("--cache", type=Path, default=Path("cache/menus"))
    cli.add_argument("--device", default="cpu", choices=["cpu","cuda"])
    cli.add_argument("--batch", type=int, default=16)
    cli.add_argument("--pause", type=float, default=0., help="Optional seconds between batches")
    args = cli.parse_args()
    prepare(args.assets, args.cache, args.device, args.batch,
            (lambda:time.sleep(args.pause)) if args.pause else None)
