"""Score real tool calls separately from diagnostics with known task identifiers."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import numpy as np

from direct.core import DRAWS, JOBS, paired
from direct.run import write_new
from direct.score import csv_write
from hive.fastweights import Features
from hive.intent_data import digest
from .collect import edit_file, require_frozen, router, support
from .split import PER_LABEL, checked

METHODS = ("raw", "old", "center", "writer", "blind", "correction", "nearest", "random")
COMPARISONS = {
    "call_vs_caller": ("routed_writer", "caller"),
    "call_vs_center": ("routed_writer", "routed_center"),
    "write_vs_center": ("given_writer", "given_center"),
    "write_vs_random": ("given_writer", "given_random"),
    "show_adjusted": ("given_writer", "given_blind"),
    "center_vs_raw": ("given_center", "given_raw"),
    "call_vs_nearest": ("routed_writer", "routed_nearest"),
    "call_vs_random": ("routed_writer", "routed_random"),
}


def check(x, msg):
    if not x:
        raise ValueError(msg)


def check_routes(cache, table):
    require = json.loads((cache / "route-lock.json").read_bytes())
    check(require == {"digest": digest(cache / "routing.npz")}, "Changed route cache")
    with np.load(cache / "support.npz", allow_pickle=False) as f:
        y = [2 * j + y for j, rows in enumerate(table) for _, _, y in rows]
        check(np.array_equal(f["y"], y), "Reference ordering")
    choose = router(cache)
    with np.load(cache / "routing.npz", allow_pickle=False) as f:
        x = f["vectors"]
        caller, nearest = choose.predict(x), choose.nearest(x)
        check(np.array_equal(caller, f["caller"]), "Changed caller")
        check(np.array_equal(nearest, f["nearest"]), "Changed memory answer")
        return caller, nearest


def score_rows(assets, direct, cache):
    jobs, table, fresh = checked(assets)
    require_frozen(cache, direct)
    caller, nearest = check_routes(cache, table)
    chosen = caller // 2
    y = np.array([label for _, _, label in fresh])
    check(len(caller) == len(y), "Fresh query count")
    truth = y // 2
    records = [
        dict(row=int(item[0]), target=int(y[k]), caller=int(caller[k]), memory=int(nearest[k]))
        for k, item in enumerate(fresh)
    ]
    gates = []
    files = json.loads((cache / "checked.json").read_bytes())
    check(len(files) == JOBS, "Incomplete evaluator")
    for j in range(len(jobs)):
        s = support(direct, j, table[j])
        with np.load(edit_file(cache, j), allow_pickle=False) as state:
            values, gate = s.rules(j, state)
        file = cache / "eval" / f"{j:02}.npz"
        check(digest(file) == files[j], "Evaluation changed")
        with np.load(file, allow_pickle=False) as f:
            ids = f["ids"]
            called = np.flatnonzero(chosen == j)
            extra = np.flatnonzero((chosen != j) & (truth == j))
            check(np.array_equal(ids, np.concatenate((called, extra))), "Wrong membership")
            x = Features(f["z"], f["residual"])
            pred = s.predict(x, values)
            probe = int(f["probe"])
            check(
                probe == np.flatnonzero(truth[ids] == j)[0] and bool(f["restored"]),
                "Live probe mismatch",
            )
            actual = float(f["live"][0]) - s.adjusted.mu
            estimated = s.basis.table(x).margin(values["writer"])[probe] - s.adjusted.mu
            error = float(abs(actual - estimated))
            check(error < 0.02 and (actual > 0) == pred["writer"][probe], "Real weight check failed")
        gates.append(
            dict(
                tool=j,
                threshold=s.adjusted.mu,
                live_error=error,
                calls=len(called),
                extra=len(extra),
                accepted=int(np.any(values["writer"])),
                blind_accepted=int(np.any(values["blind"])),
                **{f"{p}_{r}": hits[r] for p, hits in gate.items() for r in range(3)},
            )
        )
        for k, i in enumerate(ids):
            for scenario, task in (("routed", chosen[i]), ("given", truth[i])):
                if task != j:
                    continue
                for p in METHODS:
                    field = scenario + "_" + p
                    check(field not in records[i], "Repeated prediction")
                    records[i][field] = (
                        int(pred[p][:, k].sum()) if p == "random" else 2 * j + int(pred[p][k])
                    )
    return records, gates


def summarize(rows, gates):
    t = np.asarray([r["target"] for r in rows])
    caller = np.asarray([r["caller"] for r in rows])
    correct_route = caller // 2 == t // 2
    check(np.array_equal(np.bincount(t), np.full(JOBS * 2, PER_LABEL)), "Unbalanced query labels")
    hit = {}
    for name in (
        "caller",
        "memory",
        *(scenario + "_" + p for scenario in ("given", "routed") for p in METHODS),
    ):
        values = np.asarray([r[name] for r in rows])
        wrong = (~correct_route) if name.startswith("routed_") else np.zeros(len(t), dtype=bool)
        if name.endswith("_random"):
            prob = values / DRAWS
            check(((0 <= prob) & (prob <= 1)).all(), "Invalid random vote count")
            hit[name] = np.where(wrong, 0.0, np.where(t % 2 == 1, prob, 1.0 - prob))
        else:
            hit[name] = (values == t).astype(float)
        if name.startswith("routed_"):
            g = hit["given_" + name[7:]]
            check(
                np.array_equal(hit[name], g * correct_route),
                "Called and supplied routes inconsistent",
            )
    check(correct_route.any(), "No correct routes")
    rates = {k: float(v.mean()) for k, v in hit.items()}
    per = {name: np.bincount(t // 2, weights=v) / (PER_LABEL * 2) for name, v in hit.items()}
    conditional = {
        k[7:]: float(v[correct_route].mean()) for k, v in hit.items() if k.startswith("routed_")
    }
    diffs = {key: paired(per[a], per[b]) for key, (a, b) in COMPARISONS.items()}
    return dict(
        cases=len(t),
        routed_correctly=int(correct_route.sum()),
        accuracy=rates,
        within_route=conditional,
        comparisons=diffs,
        deployment=all(diffs[k]["passes"] for k in ("call_vs_caller", "call_vs_center")),
        numerical=all(diffs[k]["passes"] for k in ("write_vs_center", "write_vs_random")),
        fixed=int((hit["routed_writer"] > hit["caller"]).sum()),
        broken=int((hit["routed_writer"] < hit["caller"]).sum()),
        max_margin_error=max(r["live_error"] for r in gates),
        accepted_tools=sum(r["accepted"] for r in gates),
        blind_tools=sum(r["blind_accepted"] for r in gates),
        extra_diagnostic_calls=sum(r["extra"] for r in gates),
    )


def run(assets, direct, cache, out):
    if out.exists():
        raise FileExistsError("Specify a fresh output")
    rows, gates = score_rows(assets, direct, cache)
    summary = summarize(rows, gates)
    summary["environment"] = json.loads((cache / "environment.json").read_bytes())
    out.mkdir(parents=True)
    csv_write(out / "predictions.csv", rows)
    csv_write(out / "tools.csv", gates)
    write_new(out / "summary.json", summary)
    print(
        "76-way calls and supplied pairs",
        {p: round(v * 100, 3) for p, v in summary["accuracy"].items()},
    )
    print("Deployment", summary["deployment"], "Numerical edits", summary["numerical"])


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--assets", type=Path, default=Path("assets"))
    cli.add_argument("--direct", type=Path, default=Path("cache/direct"))
    cli.add_argument("--cache", type=Path, default=Path("cache/routing"))
    cli.add_argument("--out", type=Path, required=True)
    opt = cli.parse_args()
    run(opt.assets, opt.direct, opt.cache, opt.out)
