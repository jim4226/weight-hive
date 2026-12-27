"""Count the exploratory rejections on top of the stronger readout."""

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if __package__:
    from .audit_rejection import TEST, read_json, read_split, require, match
else:
    sys.path.insert(0, str(ROOT / "tools"))
    from audit_rejection import TEST, read_json, read_split, require, match


def verify(results):
    folder = results / "ridge"
    spec = read_json(ROOT / "rejection/holdout.json")
    methods = [f"s{i}" for i in range(8)]
    train, dev, test = (
        read_split(folder / (s + ".csv"), spec[s], methods) for s in ("train", "dev", "test")
    )
    base = read_split(results / "rejection/test.csv", spec["test"], TEST)
    require(
        all(a["ridge"] == b["s0"] for a, b in zip(base, test, strict=True)),
        "Original ridge predictions",
    )
    require(
        all(len({r[k] for k in methods}) == 1 for r in train[:32]), "First block must be identical"
    )

    def counts(rows):
        return {k: sum(r[k] == r["target"] for r in rows) for k in methods}

    development = counts(dev)
    picked = max(methods, key=development.__getitem__)
    comparison = {}
    for k, n in counts(test).items():
        fact = {}
        for r in test:
            a = fact.setdefault(r["target"], [0, 0])
            a[0] += int(r[k] == r["target"])
            a[1] += 1
        comparison[k] = dict(
            correct=n,
            fixed=sum(r["s0"] != r["target"] == r[k] for r in test),
            broken=sum(r["s0"] == r["target"] != r[k] for r in test),
            macro=sum(num / den for num, den in fact.values()) / len(fact),
        )
    expected = dict(
        train=counts(train),
        dev=development,
        test=comparison,
        selected=methods.index(picked),
        passed=comparison[picked]["correct"] >= comparison["s0"]["correct"] + 21,
    )
    match(read_json(folder / "summary.json"), expected)
    return expected


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--results", type=Path, default=ROOT / "results")
    checked = verify(cli.parse_args().results)
    print("Exploratory ridge results verified. Selected index", checked["selected"])
