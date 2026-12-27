"""Repeat the equal-byte diagnostics from the original feature caches."""

import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path

from hive.evaluate import csv_out
from stress.study import inputs
from .study import evaluate, score

FILES = {"clinc": "coverage", "massive": "collector"}
CHECKS = {"clinc": ["frozen"], "massive": ["frozen", "head", "all"]}
ALIASES = {"head": "confirmed", "all": "open"}


def run(corpus, root, cache, refs):
    original = defaultdict(list)
    fields = CHECKS[corpus]
    with (refs / FILES[corpus] / "predictions.csv").open(encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            if int(r.get("support", 384)) == 384:
                original[int(r["menu"]), int(r["seed"])].append(
                    [int(r[ALIASES.get(k, k)]) for k in ("row", "target", *fields)]
                )
    rows, alloc = [], []
    for j, (names, initial, train, y, draws, test, target) in enumerate(
        inputs(corpus, root, cache), 1
    ):
        for seed, ids in draws.items():
            pred, mem = evaluate(names, initial, train[ids], y[ids], test)
            if mem["head"] != 57408 or mem["exact"] != 229440:
                raise ValueError("Unexpected dimensions.")
            alloc.append({"menu": j, "seed": seed, **mem})
            old = original.pop((j, seed))
            if len(target) != len(old):
                raise ValueError("Wrong reference length.")
            for i, label in enumerate(target):
                if [i, int(label), *(int(pred[k][i]) for k in fields)] != old[i]:
                    raise ValueError(f"Reference mismatch on {corpus} menu {j} draw {seed} row {i}.")
                rows.append(
                    dict(
                        menu=j,
                        seed=seed,
                        row=i,
                        target=int(label),
                        **{k: int(v[i]) for k, v in pred.items()},
                    )
                )
    if original:
        raise ValueError("Unused references.")
    result = score(rows)
    result["memory"] = alloc
    return rows, result


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--assets", type=Path, default=Path("assets"))
    cli.add_argument("--clinc", type=Path, default=Path("cache/menus"))
    cli.add_argument("--massive", type=Path, default=Path("cache/massive"))
    cli.add_argument("--reference", type=Path, default=Path("results"))
    cli.add_argument("--out", type=Path, required=True)
    args = cli.parse_args()
    if args.out.exists():
        cli.error("Choose a new output directory.")
    res = {k: run(k, args.assets, getattr(args, k), args.reference) for k in FILES}
    args.out.mkdir(parents=True)
    summary = {}
    for k, (rows, r) in res.items():
        csv_out(args.out / (k + ".csv"), rows)
        summary[k] = r
        print(k, r["changed"], {name: round(100 * s["macro"], 3) for name, s in r["scores"].items()})
    (args.out / "summary.json").write_bytes(
        (json.dumps(summary, indent=2, allow_nan=False) + "\n").encode("utf-8")
    )


if __name__ == "__main__":
    main()
