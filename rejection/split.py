"""Separate development from held-out messages after all earlier Banking77 experiments."""

import argparse
import json
import hashlib
from pathlib import Path
import numpy as np
from direct.core import load_rows, normalized
from routing.split import checked
from oncall.split import verified
from choice.split import sample

LOCK = Path(__file__).with_name("holdout.json")
SEED = 723904


def prepare(root):
    names, table, earlier = sample(root)
    _, _, stream = verified(root)
    _, _, dev = checked(root)
    ids = {name: i for i, name in enumerate(names)}
    seen = {normalized(q) for group in table for _, q, _ in group}
    seen.update(normalized(q) for g in load_rows(root, "test").values() for _, q in g)
    seen.update(normalized(q) for _, q, _ in earlier + stream + dev)
    rows = []
    original = load_rows(root, "train")
    for k in sorted(original):
        for rid, q in original[k]:
            key = normalized(q)
            if key and key not in seen:
                seen.add(key)
                if k in ids:
                    rows.append((rid, q, ids[k]))
    if len(rows) != 4375:
        raise ValueError("Unexpected reserve")
    test = [rows[i] for i in np.random.default_rng(SEED).choice(len(rows), 2048, replace=False)]
    allrows = test + stream + dev + earlier
    if len({normalized(q) for _, q, _ in allrows}) != len(allrows) or len(
        {rid for rid, _, _ in allrows}
    ) != len(allrows):
        raise ValueError("Requests overlap")
    return dict(train=stream, dev=dev, test=test)


def manifest(splits):
    return {
        k: dict(
            rows=[row[0] for row in r],
            target_sha256=hashlib.sha256(
                ",".join(str(row[2]) for row in r).encode("ascii")
            ).hexdigest(),
        )
        for k, r in splits.items()
    }


def locked(root):
    s = prepare(root)
    if manifest(s) != json.loads(LOCK.read_bytes()):
        raise ValueError("Unrecognized rows or target order")
    return s


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--assets", type=Path, default=Path("assets"))
    cli.add_argument("--lock", action="store_true")
    args = cli.parse_args()
    if args.lock:
        with LOCK.open("x", encoding="utf8", newline="\n") as f:
            json.dump(manifest(prepare(args.assets)), f, indent=2)
            f.write("\n")
    print({k: len(r) for k, r in locked(args.assets).items()})
