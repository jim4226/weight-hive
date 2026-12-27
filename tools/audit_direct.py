"""Verify public direct-edit score tables with the standard library. No model needed."""

import argparse
import csv
import json
import math
import statistics
from collections import Counter
from pathlib import Path

PAIRS = 38
DRAWS = 100
METHODS = ("base", "greedy", "round_one", "writer", "frozen_editor", "correction", "bias", "nearest")
RIVALS = ("base", "random", "correction", "bias", "nearest", "greedy", "round_one")


def check(x, field):
    if not x:
        raise ValueError(field)


def equal(x, y, field):
    check(math.isclose(float(x), float(y), rel_tol=0, abs_tol=1e-10), field)


def load(root, name, n):
    with (root / (name + ".csv")).open("r", encoding="utf-8", newline="") as src:
        rows = list(csv.DictReader(src))
    check(len(rows) == n and all(None not in row.values() for row in rows), name + " row count")
    return rows


def truth(r):
    y = int(r["target"])
    check(y in (0, 1), "nonbinary label")
    return y


def hits(group):
    correct = {k: 0 for k in METHODS + ("random",)}
    fixed = broken = 0
    for r in group:
        y = truth(r)
        for k in METHODS:
            v = int(r[k])
            check(v in (0, 1), "nonbinary choice")
            correct[k] += int(v == y)
        votes = int(r["random_B_votes"])
        check(0 <= votes <= DRAWS, "random votes")
        correct["random"] += (votes if y else DRAWS - votes) / DRAWS
        fixed += r["base"] != r["target"] == r["writer"]
        broken += r["base"] == r["target"] != r["writer"]
    return correct, fixed, broken


def contrast(a, b, record):
    diff = [x - y for x, y in zip(a, b)]
    avg = statistics.mean(diff)
    equal(avg, record["difference"], "contrast")
    wins = sum(x > 1e-12 for x in diff)
    equal(wins, record["wins"], "task wins")
    equal(sum(x < -1e-12 for x in diff), record["losses"], "task losses")
    lower, upper = record["interval"]
    check(-1 <= lower <= upper <= 1, "interval bounds")
    passed = avg >= 0.02 - 1e-12 and wins >= 20 and lower > 1e-12
    check(record["passes"] is passed, "decision rule")
    return passed


def verify(root, include_context):
    folder = root / "direct"
    d = json.loads((folder / "summary.json").read_bytes())
    rows = load(folder, "predictions", 80 * PAIRS)
    tasks = load(folder, "tasks", PAIRS)
    rounds = load(folder, "rounds", 2 * PAIRS)
    reps = load(folder, "random", PAIRS)
    check(len({int(r["row"]) for r in rows}) == len(rows), "duplicate test ID")
    check(
        len({t[k] for t in tasks for k in ("label_a", "label_b")}) == 2 * PAIRS, "overlapping tasks"
    )
    summaries = {k: [] for k in METHODS + ("random",)}
    clean = {k: [] for k in summaries}
    fixed = broken = changed = overlap = 0
    random_scores = [0] * DRAWS
    errors = []
    for j, task in enumerate(tasks):
        group = rows[80 * j : 80 * (j + 1)]
        check(
            int(task["task"]) == int(reps[j]["task"]) == j
            and all(int(r["task"]) == j for r in group),
            "mismatched task",
        )
        check(Counter(truth(r) for r in group) == {0: 40, 1: 40}, "binary balance")
        check(all(r["overlap"] in ("0", "1") for r in group), "overlap indicator")
        usable = [r for r in group if r["overlap"] == "0"]
        equal(task["total"], 80, "task count")
        equal(task["clean_total"], len(usable), "unique count")
        overlap += 80 - len(usable)
        agg, a, b = hits(group)
        aggc, _, _ = hits(usable)
        for m in summaries:
            equal(agg[m], task[m], m)
            equal(aggc[m], task[m + "_clean"], m + " clean")
            summaries[m].append(agg[m] / 80)
            clean[m].append(aggc[m] / len(usable))
        fixed += a
        broken += b
        equal(task["flips"], a + b, "flips")
        equal(task["fixed"], a, "fixed")
        equal(task["broke"], b, "broken")
        err = float(task["max_error"])
        check(0 <= err <= 0.02, "live margin error")
        errors.append(err)
        trials = [int(reps[j]["r" + str(k)]) for k in range(DRAWS)]
        check(all(0 <= v <= 80 for v in trials), "random search totals")
        equal(statistics.mean(trials), agg["random"], "random draws")
        for k, score in enumerate(trials):
            random_scores[k] += score
        one, two = rounds[2 * j : 2 * j + 2]
        for n, e in enumerate((one, two), 1):
            check(int(e["task"]) == j and int(e["round"]) == n, "round order")
            check(int(e["attempts"]) == 8 and 1 <= int(e["distinct"]) <= 8, "candidate budget")
            check(0 <= int(e["chosen"]) <= 8 and 0 <= int(e["nonzero"]) <= 8, "edit bounds")
            check(0 <= int(e["before"]) <= int(e["after"]) <= 24, "gate size")
            check((int(e["after"]) > int(e["before"])) == (int(e["chosen"]) != 0), "gate rule")
        equal(one["after"], two["before"], "gate continuity")
        diff = sum(r["writer"] != r["frozen_editor"] for r in group)
        equal(diff, task["editor_disagreements"], "editor comparison")
        check(int(one["digit_changes"]) == int(one["alternate_changed"]) == 0, "first round shared")
        check(
            0 <= int(two["digit_changes"]) <= 64 and int(two["alternate_changed"]) in (0, 1),
            "proposer digits",
        )
        if two["alternate_changed"] == "0":
            check(diff == 0, "same weights should give the same choices")
        if two["digit_changes"] == "0":
            equal(two["alternate_changed"], 0, "matched proposals")
        if two["chosen"] == "0":
            check(all(r["writer"] == r["round_one"] for r in group), "rejected second round")
        if one["chosen"] == "0":
            check(all(r["base"] == r["round_one"] for r in group), "rejected first round")
        if two["nonzero"] == "0":
            check(a + b == 0, "no-op changed choices")
        check(task["changed"] == str(two["nonzero"] != "0"), "changed indicator")
        changed += two["nonzero"] != "0"
    for i in (1, 2):
        seq = rounds[i - 1 :: 2]
        entry = d["selection"][str(i)]
        equal(
            entry["distinct"], statistics.mean(int(r["distinct"]) for r in seq), "proposal diversity"
        )
        equal(entry["accepted"], sum(int(r["chosen"]) > 0 for r in seq), "accepted")
        for k in ("before", "after"):
            equal(entry["gate_" + k], sum(int(r[k]) for r in seq), "gate " + k)
        equal(entry["total"], 24 * PAIRS, "gate total")
    for k, v in dict(
        tasks=PAIRS,
        cases=len(rows),
        overlaps=overlap,
        repaired=fixed,
        spoiled=broken,
        decisions_changed=fixed + broken,
        accepted_tasks=changed,
        max_abs_margin_error=max(errors),
        live_cases=2 * PAIRS,
        restoration_checks=4 * PAIRS,
        changed_proposal_digits=sum(int(r["digit_changes"]) for r in rounds),
        changed_final_edits=sum(int(r["alternate_changed"]) for r in rounds),
        different_predictions=sum(r["writer"] != r["frozen_editor"] for r in rows),
        random_runs=DRAWS,
    ).items():
        equal(v, d[k], k)
    equal(d["random_sd"], statistics.stdev(random_scores) / len(rows), "random standard deviation")
    conditions = {}
    for m in summaries:
        equal(statistics.mean(summaries[m]), d["accuracy"][m], m + " final")
        equal(statistics.mean(clean[m]), d["without_exact_matches"][m], m + " overlap")
        if m != "writer":
            conditions[m] = contrast(summaries["writer"], summaries[m], d["comparisons"][m])
    check(d["criterion"] is (conditions["base"] and conditions["random"]), "criterion")
    check(d["stronger"] is all(conditions[m] for m in RIVALS), "practical criterion")
    if include_context:
        other = root / "context"
        copies = load(other, "predictions", len(rows))
        result = json.loads((other / "summary.json").read_bytes())
        for a, b in zip(rows, copies):
            check(
                all(a[k] == b[k] for k in ("task", "row", "target", "base", "writer")),
                "context alignment",
            )
            check(b["context"] in ("0", "1"), "context answer")
            check(int(b["tokens"]) > int(b["short"]) > 0, "token budget")
        flag = [r["context"] == r["target"] for r in copies]
        for k in ("short", "tokens"):
            equal(result["totals"][k], sum(int(r[k]) for r in copies), k)
        for k in ("base", "writer"):
            equal(result["accuracy"][k], d["accuracy"][k], "context reference")
        equal(result["accuracy"]["context"], statistics.mean(flag), "context")
        c = [statistics.mean(flag[i : i + 80]) for i in range(0, len(flag), 80)]
        contrast(c, summaries["base"], result["context_minus_base"])
        contrast(summaries["writer"], c, result["writer_minus_context"])
    return d


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results", type=Path, default=Path(__file__).resolve().parents[1] / "results")
    p.add_argument("--skip-context", action="store_true")
    opts = p.parse_args()
    report = verify(opts.results, not opts.skip_context)
    print(
        "Verified",
        report["tasks"],
        "tasks,",
        report["cases"],
        "test calls,",
        report["random_runs"],
        "random runs" + ("." if opts.skip_context else " and the eight-shot comparison."),
    )
    print(
        "This checks aggregate arithmetic and the decision rule. It does not regenerate intervals or rerun the model."
    )
