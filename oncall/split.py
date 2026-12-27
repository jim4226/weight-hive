"""Keep the final replay disjoint from all previous Banking77 requests."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from direct.core import load_rows, normalized
from routing.split import checked

LOCK = Path(__file__).with_name("stream.json")
TOTAL = 2048
SEED = 121987


def prepare(root):
    pairs, support, first = checked(root)
    names = [name for group in pairs for name in group]
    ids = {name: i for i, name in enumerate(names)}
    train, test = (load_rows(root, s) for s in ("train", "test"))
    seen = {normalized(q) for g in support for _, q, _ in g}
    seen.update(normalized(q) for _, q, _ in first)
    seen.update(normalized(q) for g in test.values() for _, q in g)
    pool = []
    for label in sorted(train):
        for i, q in train[label]:
            s = normalized(q)
            if not s or s in seen:
                continue
            seen.add(s)
            if label in ids:
                pool.append((i, q, ids[label]))
    if len(pool) != 7447:
        raise ValueError("Unexpected eligible population")
    rows = [pool[i] for i in np.random.default_rng(SEED).choice(len(pool), TOTAL, replace=False)]
    return names, support, rows


def spec(rows):
    return {"seed": SEED, "count": TOTAL, "rows": [r[0] for r in rows]}


def verified(root):
    names, support, rows = prepare(root)
    if spec(rows) != json.loads(LOCK.read_bytes()):
        raise ValueError("Changed stream")
    return names, support, rows


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--assets", type=Path, default=Path("assets"))
    cli.add_argument("--lock", action="store_true", help="Freeze once, refuses to overwrite")
    opts = cli.parse_args()
    if opts.lock:
        with LOCK.open("x", encoding="utf8", newline="\n") as f:
            json.dump(spec(prepare(opts.assets)[2]), f, indent=2)
            f.write("\n")
    print("Disjoint rows", len(verified(opts.assets)[2]))
