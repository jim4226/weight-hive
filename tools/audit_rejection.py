"""Replay the reported development choices and scores from archived label IDs."""

import argparse
import csv
import hashlib
import json
import math
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SIZES = {"choice": 1024, "train": 2048, "dev": 1216, "test": 2048}
TRAIN = "frozen trust confirm reject signed".split()
ARMS = {"mean": "reject", "recent": "recent", "scalar": "scalar"}
DEV = [f"{arm}_{i}" for arm in ARMS for i in range(8)]
TEST = TRAIN + ["ridge", "recent", "scalar"] + ["tuned_" + arm for arm in ARMS]


def require(ok, message):
    if not ok:
        raise ValueError(message)


def read_json(path):
    def unique(pairs):
        data = dict(pairs)
        require(len(data) == len(pairs), f"{path.name} duplicate key")
        return data

    return json.loads(path.read_bytes(), object_pairs_hook=unique)


def read_split(path, spec, methods):
    fields = ["row", "target", *methods]
    rows = []
    with path.open(encoding="utf8", newline="") as f:
        reader = csv.reader(f, strict=True)
        header = next(reader, [])
        require(sorted(header) == sorted(fields), f"{path.name} columns")
        for n, cells in enumerate(reader, 2):
            require(len(cells) == len(fields), f"{path.name} line {n} width")
            row = dict(zip(header, map(int, cells)))
            require(all(0 <= row[k] < 76 for k in fields[1:]), f"{path.name} line {n} labels")
            rows.append(row)
    require([r["row"] for r in rows] == spec["rows"], f"{path.name} row order")
    targets = ",".join(str(r["target"]) for r in rows).encode("ascii")
    require(hashlib.sha256(targets).hexdigest() == spec["target_sha256"], f"{path.name} targets")
    return rows


def choose(dev):
    for r in dev:
        require(len({r[k + "_0"] for k in ARMS}) == 1, f"Different zero strengths at {r['row']}")
    correct = {p: sum(r[p] == r["target"] for r in dev) for p in DEV}
    # max returns the first tied index, with strengths listed from 0 to 1.
    return {k: max(range(8), key=lambda i: correct[f"{k}_{i}"]) for k in ARMS}


def score(test, selected):
    for arm, index in selected.items():
        if index in (0, 7):
            reference = "frozen" if index == 0 else ARMS[arm]
            require(
                all(r["tuned_" + arm] == r[reference] for r in test),
                f"tuned_{arm} differs from {reference}",
            )
    sizes = Counter(r["target"] for r in test)
    result = {}
    for method in TEST:
        hits = Counter(r["target"] for r in test if r[method] == r["target"])
        fixed = broken = 0
        for r in test:
            old = r["frozen"] == r["target"]
            new = r[method] == r["target"]
            fixed += new and not old
            broken += old and not new
        macro = math.fsum(hits[y] / n for y, n in sizes.items()) / len(sizes)
        result[method] = dict(correct=sum(hits.values()), fixed=fixed, broken=broken, macro=macro)
    return result


def passed(test):
    n = test["reject"]["correct"]
    return n >= test["frozen"]["correct"] + 21 and all(
        n > test[p]["correct"] for p in ("confirm", "recent", "scalar")
    )


def match(actual, expected, name="summary"):
    if type(expected) is dict:
        require(type(actual) is dict and actual.keys() == expected.keys(), f"{name} fields")
        for k, value in expected.items():
            match(actual[k], value, f"{name}.{k}")
    elif type(expected) is float:
        require(
            type(actual) is float and 0 <= actual <= 1 and abs(actual - expected) < 1e-12,
            f"{name} expected {expected}",
        )
    else:
        require(type(actual) is type(expected) and actual == expected, f"{name} expected {expected}")


def verify(root):
    folder = root / "rejection"
    split = read_json(ROOT / "rejection/holdout.json")
    excluded = read_json(ROOT / "choice/holdout.json")["rows"]
    require(type(split) is dict and set(split) == set(SIZES) - {"choice"}, "Holdout splits")
    seen = set()
    for name, n in SIZES.items():
        ids = excluded if name == "choice" else split[name]["rows"]
        require(
            type(ids) is list and len(ids) == n and all(type(i) is int and i >= 0 for i in ids),
            f"{name} IDs",
        )
        require(len(set(ids)) == n and seen.isdisjoint(ids), f"{name} overlapping IDs")
        seen.update(ids)
    train = read_split(folder / "train.csv", split["train"], TRAIN)
    counts = {m: sum(r[m] == r["target"] for r in train) for m in TRAIN}
    selected = choose(read_split(folder / "dev.csv", split["dev"], DEV))
    test = score(read_split(folder / "test.csv", split["test"], TEST), selected)
    expected = dict(train=counts, selected=selected, test=test, passed=passed(test))
    match(read_json(folder / "summary.json"), expected)
    return expected


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--results", type=Path, default=ROOT / "results")
    try:
        result = verify(cli.parse_args().results)
    except (OSError, ValueError, KeyError, TypeError, OverflowError, csv.Error) as error:
        cli.exit(1, f"Audit failed: {error}\n")
    print(
        f"Verified {SIZES['test']} test decisions. Strength indices {result['selected']}. "
        f"Passed: {result['passed']}"
    )
