"""Evaluate a complete, frozen bank on the 38 independent binary tasks."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from .core import (
    DRAWS,
    N,
    JOBS,
    Basis,
    baselines,
    labels,
    load_rows,
    normalized,
    paired,
    pairs,
    select,
    test_examples,
    train_examples,
    unit,
)
from .run import paths, write_new
from hive.fastweights import Features
from hive.intent_data import digest


def solve(fitted, probe, train_y, j):
    """No query labels are available to the policies."""
    if not np.array_equal(fitted["restored"], [True, True, True]) or not bool(probe["restored"]):
        raise ValueError("A real weight failed restoration")
    x = Features(fitted["z"], fitted["residual"])
    query = Features(probe["z"], probe["residual"])
    basis = Basis.build(fitted["d"], x.select(slice(N)), float(fitted["eps"]))
    train = basis.table(x)
    test = basis.table(query)
    zero = np.zeros(N, dtype=int)
    c = zero
    actions = []
    proposals = fitted["proposals"]
    greedy = proposals[0, 0].copy()
    if proposals.shape != (2, 8, 8):
        raise ValueError("Unexpected proposal count")
    for r, steps in enumerate(proposals):
        c, idx, counts = select(train[N:], train_y[N:], c, steps)
        if idx != fitted["choices"][r] or not np.array_equal(counts, fitted["gate_hits"][r]):
            raise ValueError("Stored gate choice failed replay")
        if not r:
            first = c.copy()
        if r:
            ctrl = fitted["control"]
            edited_elsewhere = select(train[N:], train_y[N:], first, ctrl)[0]
            if not np.array_equal(edited_elsewhere, fitted["alternate"]):
                raise ValueError("Frozen writer replay mismatch")
            digits = int((ctrl != steps).sum())
            changed = int(not np.array_equal(edited_elsewhere, c))
        else:
            digits, changed = 0, 0
        actions.append(
            dict(
                task=j,
                round=r + 1,
                distinct=len(np.unique(steps, axis=0)),
                chosen=idx,
                before=int(counts[0]),
                after=int(counts[idx]),
                nonzero=int(np.count_nonzero(c)),
                attempts=len(steps),
                digit_changes=digits,
                alternate_changed=changed,
            )
        )
    if not np.array_equal(c, fitted["accepted"]):
        raise ValueError("Archived winner and replay differ")
    if not np.array_equal(probe["indices"], [0, 40]):
        raise ValueError("Unexpected live test indices")
    live = probe["actual"]
    expected = test.margin(c)[probe["indices"]]
    err = float(np.max(np.abs(live - expected)))
    if not np.isfinite(err) or err > 0.02 or np.any((live > 0) != (expected > 0)):
        raise ValueError(f"Real projection and replay disagree on task {j}. Max error {err}")
    corrected, bias, random = baselines(train, train_y, j)
    similarity = unit(query.z.astype(float)) @ unit(x.z[:N].astype(float)).T
    decisions = {
        "base": test.margin(zero) > 0,
        "greedy": test.margin(greedy) > 0,
        "round_one": test.margin(first) > 0,
        "writer": test.margin(c) > 0,
        "frozen_editor": test.margin(edited_elsewhere) > 0,
        "correction": test.margin(corrected) > 0,
        "bias": test.margin(zero) + bias > 0,
        "nearest": train_y[:N][similarity.argmax(1)] == 1,
    }
    toss = test.margin(random) > 0
    return decisions, toss, actions, err


def csv_write(path, rows):
    with path.open("x", encoding="utf8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def report(scores, actions, random_by_draw):
    methods = (
        "base",
        "greedy",
        "round_one",
        "writer",
        "frozen_editor",
        "correction",
        "bias",
        "nearest",
        "random",
    )
    matrix = {m: np.array([r[m] / r["total"] for r in scores]) for m in methods}
    acc = {m: float(v.mean()) for m, v in matrix.items()}
    if any(r["clean_total"] < 1 for r in scores):
        raise ValueError("A pair has no clean test query")
    clean = {m: float(np.mean([r[m + "_clean"] / r["clean_total"] for r in scores])) for m in methods}
    contrasts = {m: paired(matrix["writer"], v) for m, v in matrix.items() if m != "writer"}
    varied = np.asarray(random_by_draw).mean(axis=0)
    if varied.shape != (DRAWS,) or abs(varied.mean() - acc["random"]) > 1e-10:
        raise ValueError("Unequal random search accounting")
    selection = {}
    for r in (1, 2):
        group = [a for a in actions if a["round"] == r]
        selection[str(r)] = dict(
            accepted=sum(a["chosen"] != 0 for a in group),
            distinct=float(np.mean([a["distinct"] for a in group])),
            gate_before=sum(a["before"] for a in group),
            gate_after=sum(a["after"] for a in group),
            total=24 * JOBS,
        )
    return dict(
        tasks=JOBS,
        cases=sum(r["total"] for r in scores),
        overlaps=sum(r["total"] - r["clean_total"] for r in scores),
        accuracy=acc,
        without_exact_matches=clean,
        comparisons=contrasts,
        random_sd=float(varied.std(ddof=1)),
        random_runs=len(varied),
        accepted_tasks=sum(int(r["changed"]) for r in scores),
        decisions_changed=sum(r["flips"] for r in scores),
        repaired=sum(r["fixed"] for r in scores),
        spoiled=sum(r["broke"] for r in scores),
        selection=selection,
        live_cases=2 * JOBS,
        restoration_checks=4 * len(scores),
        changed_proposal_digits=sum(a["digit_changes"] for a in actions),
        changed_final_edits=sum(a["alternate_changed"] for a in actions),
        different_predictions=sum(r["editor_disagreements"] for r in scores),
        max_abs_margin_error=max(r["max_error"] for r in scores),
        criterion=all(contrasts[k]["passes"] for k in ("base", "random")),
        stronger=all(
            contrasts[k]["passes"]
            for k in ("base", "random", "bias", "nearest", "correction", "greedy", "round_one")
        ),
    )


def run(root, cache, out):
    if out.exists():
        raise FileExistsError("Results already exist. Choose a new destination.")
    for kind, slot in [("frozen", 0), ("evaluation", 1)]:
        if json.loads((cache / (kind + ".json")).read_bytes()) != [
            digest(paths(cache, j)[slot]) for j in range(JOBS)
        ]:
            raise ValueError(f"The {kind} cache differs from its record")
    train = load_rows(root, "train")
    test = load_rows(root, "test")
    scores, actions, predictions, draws = [], [], [], []
    for j, names in enumerate(pairs(train)):
        support = train_examples(train, names, j)
        eval_rows = test_examples(test, names)
        fit, probe = paths(cache, j)
        with np.load(fit, allow_pickle=False) as a, np.load(probe, allow_pickle=False) as b:
            preds, toss, events, err = solve(a, b, labels(support), j)
        actions.extend(events)
        seen = {normalized(r[1]) for r in support}
        clean = np.array([normalized(r[1]) not in seen for r in eval_rows])
        y = labels(eval_rows)
        correct = {k: (v == y) for k, v in preds.items()}
        r_ok = toss == y
        draws.append(r_ok.mean(axis=1))
        scores.append(
            dict(
                task=j,
                label_a=names[0],
                label_b=names[1],
                total=len(y),
                clean_total=int(clean.sum()),
                **{k: int(v.sum()) for k, v in correct.items()},
                random=float(r_ok.sum(axis=1).mean()),
                **{k + "_clean": int(v[clean].sum()) for k, v in correct.items()},
                random_clean=float(r_ok[:, clean].sum(axis=1).mean()),
                changed=events[-1]["nonzero"] > 0,
                flips=int((preds["writer"] != preds["base"]).sum()),
                fixed=int((correct["writer"] & ~correct["base"]).sum()),
                broke=int((~correct["writer"] & correct["base"]).sum()),
                max_error=err,
                editor_disagreements=int((preds["writer"] != preds["frozen_editor"]).sum()),
            )
        )
        for idx, (row, _, label) in enumerate(eval_rows):
            predictions.append(
                dict(
                    task=j,
                    row=row,
                    target=label,
                    overlap=int(not clean[idx]),
                    **{k: int(v[idx]) for k, v in preds.items()},
                    random_B_votes=int(toss[:, idx].sum()),
                )
            )
    info = report(scores, actions, draws)
    info["environment"] = json.loads((cache / "environment.json").read_bytes())
    out.mkdir(parents=True, exist_ok=False)
    csv_write(out / "tasks.csv", scores)
    csv_write(out / "rounds.csv", actions)
    csv_write(out / "predictions.csv", predictions)
    csv_write(
        out / "random.csv",
        [
            dict(task=i, **{f"r{j}": int(round(80 * v)) for j, v in enumerate(t)})
            for i, t in enumerate(draws)
        ],
    )
    write_new(out / "summary.json", info)
    print({k: round(v * 100, 3) for k, v in info["accuracy"].items()})
    print("Model edits useful:", info["criterion"], "Stronger test:", info["stronger"])


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--assets", type=Path, default=Path("assets"))
    cli.add_argument("--cache", type=Path, default=Path("cache/direct"))
    cli.add_argument("--out", type=Path, required=True)
    args = cli.parse_args()
    run(args.assets, args.cache, args.out)
