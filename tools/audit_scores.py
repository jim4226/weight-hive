"""Recount the five public Qwen studies using Python's standard library.

Run python tools/audit_scores.py from the checkout. This checks consistency
of the published decisions, scores, summaries and online live references.
It cannot authenticate predictions, rerun the model or reconstruct feedback.
"""
import argparse
import csv
import json
import math
from collections import Counter
from functools import lru_cache
from itertools import product
from pathlib import Path
from random import Random
from statistics import fmean, quantiles

SEEDS = (11, 23, 37, 53, 71)
SIGNALS = ("self", "confirmed", "labeled")
TOPICS = ("planning", "vehicle", "kitchen", "navigation")
METHODS = {
    "intent": "base vote shared16 shared4 nearest centroid word_nn hive wrong oracle",
    "calibrated": ("raw cal1 cal3 names generated prototypes caller teacher hive unrestricted "
                   "wrong shared16 shared_route shared4 nearest centroid word_nn oracle"),
    "online": ("frozen centroid nearest shared routed_shared hive hive_caller same_centroid "
               "same_nearest same_shared same_routed_shared same_wrong self self_caller"),
    "heads": "frozen trust confirmed shuffled labels mlp",
    "coverage": "frozen trust confirmed unguarded shuffled nearest labels bypass",
}
KEYS = {"intent": "support signal seed", "calibrated": "signal seed", "online": "seed",
        "heads": "support seed", "coverage": "menu support seed"}
FLAGS = {"intent": "seen", "calibrated": "seen", "online": "generated support",
         "heads": "seen generated", "coverage": "seen generated"}
EXTRA = {"intent": "", "calibrated": "control_changed", "online": "control_changed vs fixed broke",
         "heads": "fixed broke", "coverage": "active_blocked active_blocked_correct controls_fixed controls_broken"}
COUNTS = "correct total control_correct control_total unique_correct unique_total"
BASE = {"intent": "base", "calibrated": "caller", "online": "frozen",
        "heads": "frozen", "coverage": "frozen"}
EPS = 1e-12


def require(ok, where):
    if not ok:
        raise ValueError(str(where))


def match(got, expected, where):
    """Require the exact keys and decisions. Intervals use an independent resample."""
    if type(expected) is dict:
        require(type(got) is dict and got.keys() == expected.keys(), f"{where} fields differ")
        for k, v in expected.items():
            match(got[k], v, f"{where}.{k}")
    elif type(expected) is list:
        require(type(got) is list and len(got) == len(expected), f"{where} length differs")
        if where.endswith("interval"):
            require(all(type(x) in (float, int) for x in got) and -1 <= got[0] <= got[1] <= 1,
                    f"{where} invalid bounds")
            require(all(abs(a-b) <= .01 for a, b in zip(got, expected)), f"{where} differs by over 1 pp")
            return
        for i, v in enumerate(expected):
            match(got[i], v, f"{where}[{i}]")
    else:
        if type(expected) is float:
            ok = type(got) in (int, float) and abs(got - expected) <= EPS
        else:
            ok = type(got) is type(expected) and got == expected
        require(ok, f"{where} expected {expected!r}, found {got!r}")


def read_json(path):
    def unique(pairs):
        obj = dict(pairs)
        require(len(obj) == len(pairs), f"{path} duplicate key")
        return obj

    def number(s):
        v = float(s)
        require(math.isfinite(v), f"{path} nonfinite number")
        return v
    return json.loads(path.read_bytes(), object_pairs_hook=unique, parse_float=number, parse_constant=number)


def records(path, fields):
    with path.open(encoding="utf-8", newline="") as file:
        rows = csv.reader(file, strict=True)
        names = next(rows, [])
        require(len(names) == len(fields) and set(names) == set(fields), f"{path} invalid columns")
        for i, row in enumerate(rows, 2):
            require(len(row) == len(names) and all(row), f"{path} line {i} invalid fields")
            yield {k: v if k in ("signal", "method", "vs") else int(v)
                   for k, v in zip(names, row)}


# An independent resample may move the empirical endpoints. Allow one
# percentage point there only. Counts and decisions must agree exactly.
@lru_cache(maxsize=2)
def draws(n):
    rng = Random(20261227)
    return [rng.choices(range(n), k=n) for _ in range(10000)]


def interval(values):
    n = len(values)
    samples = (sum(map(values.__getitem__, ids)) / n for ids in draws(n))
    cuts = quantiles(samples, n=40, method="inclusive")
    return [cuts[0], cuts[-1]]


def check_policy(study, r):
    def restricted(caller, answer):
        return caller == answer if caller >= 16 else caller // 4 == answer // 4

    if study == "online":
        return (r["hive_caller"] == r["same_centroid"] and
                all(restricted(r[m + "_caller"], r[m]) for m in ("hive", "self")))
    if study == "calibrated":
        return restricted(r["caller"], r["hive"])
    if study == "coverage":
        if r["frozen"] >= 16:
            return all(r[k] == r["frozen"] for k in ("trust", "confirmed", "shuffled", "nearest", "labels"))
        return r["confirmed"] == r["bypass"]
    return True


def recount(study, rows, method):
    """One seed, checkpoint, signal and menu. Keep the per-class counts for resampling."""
    hits = [0] * 20
    score = dict.fromkeys(COUNTS.split(), 0)
    score.update(dict.fromkeys(EXTRA[study].split(), 0))
    reference = BASE[study]
    if study == "online":
        adaptive = method in ("hive", "self")
        reference = method + "_caller" if adaptive else "frozen"
        score["vs"] = "adaptive_caller" if adaptive else "frozen"
    flags = FLAGS[study].split()
    for r in rows:
        y, a, base = r["target"], r[method], r[BASE[study]]
        hit = a == y
        hits[y] += hit
        if y < 16:
            score["total"] += 1
            score["correct"] += hit
            if not any(r[f] for f in flags):
                score["unique_total"] += 1
                score["unique_correct"] += hit
            if "fixed" in score:
                score["fixed"] += hit and r[reference] != y
                score["broke"] += not hit and r[reference] == y
            if study == "coverage" and base >= 16:
                score["active_blocked"] += 1
                score["active_blocked_correct"] += hit
        else:
            score["control_total"] += 1
            score["control_correct"] += hit
            if "control_changed" in score:
                score["control_changed"] += a != base
            if study == "coverage":
                score["controls_fixed"] += hit and base != y
                score["controls_broken"] += not hit and base == y
    return score, hits


def summarize(study, runs):
    """Balanced labels per draw. Resample intents or, for coverage, whole menus."""
    methods = METHODS[study].split()
    focus = "confirmed" if study in ("heads", "coverage") else "hive"
    coverage = study == "coverage"

    def rates(num, den, sample):
        return {m: fmean(g[m][num] / g[m][den] for g in sample) for m in methods}

    active = rates("correct", "total", runs)
    control = rates("control_correct", "control_total", runs)
    result = dict(accuracy=active, control_accuracy=control)
    if coverage:
        menus = [rates("correct", "total", runs[j:j+5]) for j in range(0, 25, 5)]
        result["by_menu"] = {k: [menu[k] for menu in menus] for k in methods}
        result["without_exact_matches"] = rates("unique_correct", "unique_total", runs)

    def contrast(a, b):
        gap, drop = active[a] - active[b], control[a] - control[BASE[study]]
        if coverage:
            diffs = [v[a] - v[b] for v in menus]
            wins = sum(v > EPS for v in diffs)
            extra = dict(mean=gap, by_menu=diffs, interval=interval(diffs))
        else:
            diffs = [fmean((g[a]["hits"][i] - g[b]["hits"][i]) * 16 / g[a]["total"]
                           for g in runs) for i in range(16)]
            wins = sum(g[a]["correct"] > g[b]["correct"] for g in runs)
            extra = dict(difference=gap, draws=len(runs), intent_interval=interval(diffs))
        key = "control_change_vs_frozen" if study in ("heads", "coverage") else "control_difference"
        return dict(extra, **{key: drop}, wins=wins, win=gap >= .02-EPS and wins >= 4 and drop >= -.02-EPS)

    if study in ("heads", "coverage"):
        pairs = {k: contrast(focus, k) for k in methods if k != focus}
        rivals = ["frozen", "trust"]
        if coverage:
            rivals += ["shuffled", "nearest"]
            result["trust_vs_frozen"] = contrast("trust", "frozen")
        result["differences" if coverage else "contrasts"] = pairs
        result["criterion"] = all(pairs[k]["win"] for k in rivals)
    else:
        eligible = [m for m in methods if m not in ("hive", "oracle", "wrong")]
        if study == "online":
            eligible = ["frozen", "centroid", "nearest", "shared", "routed_shared"]
        best = max(eligible, key=active.get)
        result.update(contrast(focus, best), best=best)
        if study == "online":
            auto = contrast("self", "frozen")
            auto["best"] = "frozen"
            for k in ("accuracy", "control_accuracy"):
                auto[k] = dict(hive=result[k]["self"], frozen=result[k]["frozen"])
            return dict(primary=result, self_as_hive_vs_frozen=auto)
    return result


def check_live(live, batches, revision):
    """Every topic was available by request 384. Check the first call in each."""
    match(live["model_revision"], revision, "live revision")
    count = len(SEEDS) * len(TOPICS)
    match(live["comparisons"], count, "live comparisons")
    require(len(live["rows"]) == count, "missing live rows")
    pending = set(product(SEEDS, TOPICS))
    seen = set()
    for entry in live["rows"]:
        seed, topic = entry["seed"], entry["tool"]
        require(type(seed) is int and (seed, topic) in pending, "duplicate or unknown live call")
        pending.remove((seed, topic))
        group = TOPICS.index(topic)
        source = next((r for r in batches[seed] if r["hive_caller"] // 4 == group), None)
        require(source is not None, f"no calls for {seed} {topic}")
        for key, method in (("row", "row"), ("merged_label", "hive"), ("compact_label", "centroid")):
            match(entry[key], source[method], f"live {seed} {topic} {key}")
        seen.add(entry["row"])
        for k in ("edit_size", "restore_error", "mlp_error", "affine_error"):
            require(type(entry[k]) in (int, float) and math.isfinite(entry[k]), f"invalid live {k}")
        require(entry["restore_error"] == 0 and entry["edit_size"] > .001 and
                0 <= entry["mlp_error"] < .001 and 0 <= entry["affine_error"] < .00001,
                f"failed live tolerance for {seed} {topic}")
    match(live["unique_requests"], len(seen), "live unique requests")
    return f"  Live MLP and centroid references agree on {count} checks over {len(seen)} requests."


def audit_study(root, study):
    path = root / study
    report = read_json(path / "summary.json")
    keys = KEYS[study].split()
    flags = FLAGS[study].split()
    methods = METHODS[study].split()
    menus = range(1, 6) if study == "coverage" else [1]
    counts = (96, 384) if "support" in keys else (384,)
    signals = SIGNALS if "signal" in keys else ("",)
    per = 20 if study in ("calibrated", "heads") else 30

    def key(row):
        return tuple(row[k] for k in keys)

    batches = {}
    for r in records(path / "predictions.csv", keys + ["row", "target"] + flags + methods):
        require(all(0 <= r[m] < 20 for m in methods) and all(r[f] in (0, 1) for f in flags)
                and check_policy(study, r), f"{study} {key(r)} row {r['row']} invalid answer, flag or route")
        batches.setdefault(key(r), []).append(r)
    scores = {}
    for r in records(path / "scores.csv", keys + ["method"] + COUNTS.split() + EXTRA[study].split()):
        point = key(r), r["method"]
        require(point not in scores, f"{study} duplicate score {point}")
        scores[point] = r

    results, order, messages = {}, {}, []
    frozen = "raw" if study == "calibrated" else BASE[study]
    for n, signal in product(counts, signals):
        runs, rows = [], []
        for menu, seed in product(menus, SEEDS):
            ids = dict(menu=menu, seed=seed, signal=signal, support=n)
            group = key(ids)
            where = f"{study} {group}"
            batch = sorted(batches.pop(group, []), key=lambda r: r["row"])
            targets = [r["target"] for r in batch]
            require([r["row"] for r in batch] == list(range(per * 20)), f"{where} missing or duplicate row")
            fixed = [(r["target"], r[frozen]) for r in batch]
            require(Counter(targets) == dict.fromkeys(range(20), per), f"{where} unbalanced targets")
            require(fixed == order.setdefault(menu, fixed), f"{where} changed targets or frozen predictions")
            run = {}
            for m in methods:
                values, hits = recount(study, batch, m)
                expected = dict(zip(keys, group), method=m, **values)
                match(scores.pop((group, m), None), expected, f"{where} {m}")
                run[m] = dict(values, hits=hits)
            rows.extend(batch)
            runs.append(run)
        summary = summarize(study, runs)
        name = f"{n}_{signal}" if study == "intent" else signal or str(n)
        results[name] = summary
        if n == 384:
            messages.append(describe(study, signal, summary.get("primary", summary), rows))
        if study == "online":
            online = {s: [r for r in rows if r["seed"] == s] for s in SEEDS}
            messages.append(check_live(read_json(path / "live.json"), online, report["run"]["model_revision"]))

    require(not batches and not scores, f"{study} unexpected batches or scores")
    if study == "online":
        for k, value in summary.items():
            match(report[k], value, f"{study}.{k}")
    else:
        match(report["summary"], results, study)
    if study == "coverage":
        label_sets = [r["labels"] for r in report["runs"]]
        require(len(label_sets) == 5 and all(len(labels) == 20 for labels in label_sets)
                and len(set().union(*label_sets)) == 100, "expected five disjoint menus")
    return messages


def describe(study, signal, summary, rows):
    focus = "confirmed" if study in ("coverage", "heads") else "hive"
    accuracy = summary["accuracy"]
    passed = summary.get("criterion", summary.get("win"))
    text = f"{study} {signal or focus} {accuracy[focus]:.3%}, criterion {'met' if passed else 'missed'}"
    if "best" in summary:
        best = summary["best"]
        text += f" vs {best} {accuracy[best]:.3%}"
    active = [r for r in rows if r["target"] < 16]
    if study in ("online", "calibrated"):
        caller, joint = ("hive_caller", "same_routed_shared") if study == "online" else ("caller", "shared_route")
        routed = sum(r[caller] // 4 == r["target"] // 4 for r in active)
        gap = 100 * (accuracy[focus] - accuracy[joint])
        return f"{text}, right topic {routed}/{len(active)}, vs routed shared {gap:+.2f} pp"
    if study == "coverage":
        cost = sum(r["frozen"] >= 16 and r["bypass"] == r["target"] for r in active)
        return f"{text}, guard blocked {cost}/{len(active)} active repairs, trust win {summary['trust_vs_frozen']['win']}"
    base = BASE[study]
    cases = active if study == "intent" else [r for r in rows if r["target"] >= 16]
    fixed = sum(r[base] != r["target"] == r[focus] for r in cases)
    broken = sum(r[base] == r["target"] != r[focus] for r in cases)
    kind = "active" if study == "intent" else "control"
    return f"{text}, {kind} pairs vs {base} {fixed} fixed, {broken} broken"


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--results", type=Path, default=Path(__file__).resolve().parents[1] / "results")
    cli.add_argument("--skip-coverage", action="store_true", help="Partial audit while coverage is pending")
    args = cli.parse_args()
    try:
        for study in METHODS:
            if study != "coverage" or not args.skip_coverage:
                print(*audit_study(args.results, study), sep="\n")
    except (OSError, csv.Error, ValueError, KeyError, TypeError, ArithmeticError) as error:
        cli.exit(1, f"Audit failed in {study}: {error}\n")
    scope = "PARTIAL (coverage skipped)" if args.skip_coverage else "all five studies"
    print(f"Scores verified for {scope}. Bootstrap endpoint tolerance is 1 pp.")


if __name__ == "__main__":
    main()
