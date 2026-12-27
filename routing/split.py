"""Lock fresh queries without using model scores or raw text in the manifest."""

from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from direct.core import JOBS, normalized, pairs, load_rows, train_examples

PER_LABEL = 16
SEED = 146129
MANIFEST = Path(__file__).with_name("holdout.json")


def split(root):
    train, test = (load_rows(root, k) for k in ("train", "test"))
    jobs = pairs(train)
    table = [train_examples(train, n, j) for j, n in enumerate(jobs)]
    seen = {normalized(q) for group in table for _, q, _ in group}
    seen.update(normalized(q) for group in test.values() for _, q in group)
    pool = {}
    for name in sorted(train):
        pool[name] = []
        for row, q in train[name]:
            k = normalized(q)
            if k and k not in seen:
                pool[name].append((row, q))
                seen.add(k)
    choices = []
    rng = np.random.default_rng(SEED)
    for i, pair in enumerate(jobs):
        for k, name in enumerate(pair):
            for index in rng.choice(len(pool[name]), size=PER_LABEL, replace=False):
                row, q = pool[name][index]
                choices.append((row, q, 2 * i + k))
    rng.shuffle(choices)
    return jobs, table, choices


def manifest(choices):
    ids = [i for i, _, _ in choices]
    if len(set(ids)) != 2 * JOBS * PER_LABEL or len(ids) != len(
        set(normalized(q) for _, q, _ in choices)
    ):
        raise ValueError("Wrong number of unique queries")
    return dict(
        seed=SEED,
        per_label=PER_LABEL,
        ordered_id_digest=hashlib.sha256(",".join(map(str, ids)).encode()).hexdigest(),
        rows=ids,
    )


def checked(root):
    jobs, table, choices = split(root)
    if manifest(choices) != json.loads(MANIFEST.read_bytes()):
        raise ValueError("Locked query IDs differ")
    return jobs, table, choices


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets", type=Path, default=Path("assets"))
    parser.add_argument(
        "--lock", action="store_true", help="One-time creation, refuses an existing manifest"
    )
    opt = parser.parse_args()
    if opt.lock:
        selected = manifest(split(opt.assets)[2])
        with MANIFEST.open("x", encoding="utf8", newline="\n") as fp:
            json.dump(selected, fp, indent=2)
            fp.write("\n")
    print("Fresh requests verified", len(checked(opt.assets)[2]))
