"""Recount correctness and check byte accounting using only the Python standard library."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
import json
from math import isclose
from pathlib import Path
from statistics import mean

SEEDS = (11, 23, 37, 53, 71)
METHODS = ("frozen", "head", "latest", "packed", "exact", "all")


def check(valid, why):
    if not valid:
        raise ValueError(why)


def verify_one(rows, ref, result, nmenus, ntest, active):
    den = Counter()
    hits = {k: Counter() for k in METHODS}
    fixes = Counter()
    losses = Counter()
    changed = 0
    history = {}
    records = list(rows)
    expected = [r for r in ref if int(r.get("support", "384")) == 384]
    check(len(records) == len(expected) == 5 * ntest == result["records"], "Wrong size")
    seen = set()
    for r, q in zip(records, expected, strict=True):
        v = {k: int(i) for k, i in r.items()}
        j, t, idx, g = v["menu"], v["seed"], v["row"], v["target"]
        check(1 <= j <= nmenus and t in SEEDS and idx >= 0 and 0 <= g < 20, "Bad id")
        key = (j, t, idx)
        check(key not in seen, "Duplicate record")
        seen.add(key)
        for field in ("menu", "seed", "row", "target", "frozen"):
            check(v[field] == int(q[field]), f"Changed benchmark field {field}")
        if "open" in q:
            check(
                v["all"] == int(q["open"]) and v["head"] == int(q["confirmed"]),
                "Shared collector mismatch",
            )
        history.setdefault((j, idx), g)
        check(g == history[j, idx], "Target drift")
        den[j, g] += 1
        changed += v["packed"] != v["exact"]
        for name in METHODS:
            guess = v[name]
            check(0 <= guess < 20 and (v["frozen"] < 16 or guess == v["frozen"]), "Guard or range")
            hits[name][j, g] += int(guess == g)
            if g < 16:
                fixes[name] += int(guess == g and v["head"] != g)
                losses[name] += int(guess != g and v["head"] == g)
    main = [k for k in den if k[1] < 16]
    ctrl = [k for k in den if k[1] >= 16]
    n = sum(den[k] for k in main)
    check(
        len(history) == ntest
        and n == 5 * active == result["active_records"]
        and result["changed"] == changed,
        "Count mismatch",
    )
    for name in METHODS:
        r = result["scores"][name]
        check((fixes[name], losses[name]) == (r["fixed"], r["lost"]), "Wrong edits")
        macro = {k: hits[name][k] / den[k] for k in main}
        for key, score in (
            ("macro", mean(macro.values())),
            ("micro", sum(hits[name][k] for k in main) / n),
            ("protected", sum(hits[name][k] for k in ctrl) / (len(records) - n)),
        ):
            check(isclose(r[key], score, rel_tol=0.0, abs_tol=1e-12), "Wrong average")
        check(len(r["menus"]) == nmenus, "Wrong number of menus")
        for i, value in enumerate(r["menus"], 1):
            check(
                isclose(
                    mean(v for k, v in macro.items() if k[0] == i), value, rel_tol=0, abs_tol=1e-12
                ),
                "Wrong menu score",
            )
    costs = defaultdict(set)
    check(len(result["memory"]) == 5 * nmenus, "Wrong number of runs")
    for row in result["memory"]:
        costs[row["menu"]].add(row["seed"])
        check(
            row["frozen"] == 0
            and row["packed"] == row["latest"] == row["head"] == 16 * (4 + 4 * 896),
            "Wrong fixed budget",
        )
        check(
            row["exact"] == 16 * (4 + 16 * 896)
            and row["all"] % 3588 == 0
            and 0 <= row["all"] // 3588 <= 384,
            "Bad unbounded charge",
        )
    check(all(costs[i] == set(SEEDS) for i in range(1, nmenus + 1)), "Wrong draw IDs")


def run(root):
    d = root / "capacity"
    summary = json.loads((d / "summary.json").read_bytes())
    for name, src, m, n, a in [
        ("clinc", "coverage", 5, 3000, 2400),
        ("massive", "collector", 3, 2974, 2185),
    ]:
        with (
            (d / (name + ".csv")).open(encoding="utf8", newline="") as f,
            (root / src / "predictions.csv").open(encoding="utf8", newline="") as r,
        ):
            verify_one(csv.DictReader(f), csv.DictReader(r), summary[name], m, n, a)
        print(
            "Passed",
            name,
            "|",
            n,
            "requests x 5 draws |",
            summary[name]["changed"],
            "packed vs exact differences.",
        )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--results", type=Path, default=Path(__file__).resolve().parents[1] / "results")
    run(cli.parse_args().results)
