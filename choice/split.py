"""Last fresh Banking77 sample, excluding every previously used request."""

from __future__ import annotations

import argparse
import json
import hashlib
from pathlib import Path
import numpy as np

from direct.core import normalized, load_rows
from oncall.split import verified
from routing.split import checked

LOCK = Path(__file__).with_name("holdout.json")
N = 1024
SEED = 610227


def prepare(root):
    names, table, prior = verified(root)
    _, _, first = checked(root)
    train, test = (load_rows(root, k) for k in ("train", "test"))
    ids = {n: i for i, n in enumerate(names)}
    used = {normalized(q) for g in table for _, q, _ in g}
    used.update(normalized(q) for _, q, _ in first + prior)
    used.update(normalized(q) for g in test.values() for _, q in g)
    items = []
    for name in sorted(train):
        for i, q in train[name]:
            sig = normalized(q)
            if sig and sig not in used:
                used.add(sig)
                if name in ids:
                    items.append((i, q, ids[name]))
    if len(items) != 5399:
        raise ValueError("Changed population")
    rows = [items[i] for i in np.random.default_rng(SEED).choice(len(items), N, replace=False)]
    return names, table, rows


def spec(rows):
    text = ",".join(str(i) for _, _, i in rows)
    return dict(
        seed=SEED,
        count=N,
        rows=[r[0] for r in rows],
        target_sha256=hashlib.sha256(text.encode("ascii")).hexdigest(),
    )


def sample(root):
    data = prepare(root)
    if json.loads(LOCK.read_bytes()) != spec(data[2]):
        raise ValueError("Fresh sample lock disagrees")
    return data


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--assets", type=Path, default=Path("assets"))
    cli.add_argument("--lock", action="store_true")
    args = cli.parse_args()
    if args.lock:
        with LOCK.open("x", encoding="utf-8", newline="\n") as f:
            json.dump(spec(prepare(args.assets)[2]), f, indent=2)
            f.write("\n")
    print("Disjoint requests", len(sample(args.assets)[2]))
