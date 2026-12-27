"""Check archived decisions, dispatch, scores and goals without running Qwen or fitting models."""

import argparse
import csv
import hashlib
import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
# Published before the holdout pass. Rewriting the summary must not authorize a new plan.
LOCK = "4542b55c5c8f41b1ca0b5de7968d40063b515b854e510a8035177cb74c8507ea"
LANGUAGES = ("en-US", "es-ES", "de-DE", "fr-FR")
TASKS = ("native", "conflict")
FLAGS = ["ask", "random_call", "exception", "lookup", "bank_call"]
PILOT = [
    "start",
    "map_only",
    "semantic",
    "permanent",
    "always_map",
    "reuse",
    "adaptive",
    "adaptive_permanent",
    "semantic_after",
    "wrong_region",
    "always_blend",
    "always_same",
    "matched_calls",
    "specialist",
]
REFS = ["pooled", "concat", "local", "pooled_recent", "local_recent"]
EDITS = [
    "base",
    "merge",
    "call",
    "merge_unit",
    "call_unit",
    "blend",
    "learned",
    "all_calls",
    "no_tools",
    "shuffled",
]
METHODS = PILOT + REFS + ["nearest", "linear_pooled"] + ["edit_" + k for k in EDITS]
CONTRASTS = {
    "adaptive": [
        "reuse",
        "start",
        "permanent",
        "always_same",
        "always_blend",
        "specialist",
        "matched_calls",
        "linear_pooled",
        "pooled",
        "adaptive_permanent",
    ],
    "reuse": ["map_only", "permanent"],
    "edit_learned": [
        "edit_" + k for k in ["base", "merge", "call", "blend", "shuffled", "no_tools"]
    ],
}
REG = [0.005, 0.01, 0.025, 0.05, 0.125, 0.25, 0.5, 1.0, 4.0]
N_LABELS, FAMILIES, TUNE = 60, 1751, 1600


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read_json(path):
    def unique(items):
        data = dict(items)
        require(len(items) == len(data), f"{path.name} duplicate key")
        return data

    return json.loads(path.read_bytes(), object_pairs_hook=unique)


def same(actual, expected, name):
    # A numeric zero must not pass for a false decision flag.
    require(
        json.dumps(actual, sort_keys=True, allow_nan=False)
        == json.dumps(expected, sort_keys=True, allow_nan=False),
        f"{name} differs",
    )


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def source_hash(folder, names):
    h = hashlib.sha256()
    for name in names.split():
        h.update((folder / name).read_text(encoding="utf8").encode())
    return h.hexdigest()


def check_lock(folder, report):
    path = folder / "selection.json"
    require(digest(path) == report["lock"] == LOCK, "Selection digest")
    lock = read_json(path)
    require(
        set(report["tasks"]) == set(lock["plans"]) == set(lock["truth_sha256"]) == set(TASKS),
        "Unexpected tasks",
    )
    require(set(lock["inputs"]) == {"base", "write", "guard", "tune"}, "Training split")
    stamps = [
        report["hold"],
        *lock["inputs"].values(),
        *(p["state"] for p in lock["plans"].values()),
    ]
    require(all(re.fullmatch("[a-f0-9]{64}", s) for s in stamps), "Invalid cache digest")
    source = lock["source"]
    require(source["model"] == "7ae557604adf67be50417f59c2c2f167def9a775", "Checkpoint")
    code = source_hash(
        ROOT / "scope",
        "protocol.md decision.md split.json analysis.py capture.py "
        "data.py edits.py fit.py gate.py reuse.py selection.py study.py",
    )
    capture = source_hash(
        ROOT,
        "scope/data.py scope/capture.py direct/run.py hive/extract.py "
        "hive/online_data.py routing/collect.py",
    )
    require((code, capture) == (source["code"], source["capture"]), "Frozen source changed")
    return lock


def check_routing(routing):
    grid = routing["grid"]
    mixes = (0.125, 0.25, 0.375, 0.5, 0.75, 1.0)
    budgets = (0.05, 0.1, 0.15, 0.2, 0.25, 1 / 3, 0.5, 0.75, 1.0)
    settings = [(0.0, 0.0)] + [(q, m) for q in budgets for m in mixes]
    require([(r["quantile"], r["mix"]) for r in grid] == settings, "Routing grid")
    limits = {0.0: ("never", 0), 1.0: ("always", TUNE)}
    for r in grid:
        q, limit = r["quantile"], r["threshold"]
        if 0 < q < 1:
            require(math.isfinite(limit) and limit >= 0, "Invalid routing threshold")
        pair = limit, r["calls"]
        require(limits.setdefault(q, pair) == pair, "Inconsistent routing budget")
        require(
            all(
                type(r[k]) is int and 0 <= r[k] <= TUNE for k in ("calls", "correct", "exceptions")
            ),
            "Routing counts",
        )
    best = max(grid, key=lambda r: (100 * r["correct"] - r["calls"], -r["calls"]))
    full = max((r for r in grid if r["threshold"] == "always"), key=lambda r: r["correct"])
    same(routing["selected"], best, "Selected routing rule")
    same(routing["always"], full, "Always-call rule")


def check_plan(plan):
    for table in [plan["default"], *plan["table"]]:
        same(sorted(table), list(range(N_LABELS)), "Action permutation")
    require(len(plan["table"]) == len(LANGUAGES), "Action table count")
    # For these frozen tables, all the per-key winners already form a permutation.
    for k, choice in enumerate(plan["default"]):
        votes = Counter(t[k] for t in plan["table"])
        best = max(votes.values())
        require(votes[choice] == best and (votes[k] < best or choice == k), "Default action")
    routing, pilot = plan["routing"], plan["pilot"]
    check_routing(routing)
    require(
        set(pilot) == set(PILOT)
        and pilot["adaptive"] == routing["selected"]["correct"]
        and pilot["always_blend"] == routing["always"]["correct"]
        and pilot["always_map"] == pilot["reuse"] == routing["grid"][0]["correct"],
        "Pilot accuracy",
    )
    require(set(plan["refs"]) == set(REFS), "Reference models")
    for key, ref in plan["refs"].items():
        hits = ref["correct"]
        require(len(hits) == len(REG) and ref["reg"] == REG[hits.index(max(hits))], key)
    placement = plan["placement"]
    banks, grid = placement["banks"], placement["policy_grid"]
    require(len(banks) == 2 * len(REG) and len(grid) == 32, "Placement grid")
    same(placement["bank"], max(banks, key=lambda r: sum(r["correct"])), "Selected bank")
    best = max(grid, key=lambda r: (r["correct"], -r["calls"]))
    same(placement["selected"], best, "Selected placement")
    same(placement["tune"]["learned"], {k: best[k] for k in ("correct", "calls")}, "Tune")
    picks, rules = placement["picks"], placement["rules"]
    require(
        len(picks) == N_LABELS and set(picks) <= {0, 1, 2} and set(rules) == set(EDITS),
        "Placement choices",
    )
    learned = rules["learned"]
    for k, name in enumerate(("shared", "local"), 1):
        gain = placement["bank"]["gains"][k - 1]
        same(learned[name], [gain if p == k else 0.0 for p in picks], f"Placement {name}")
    same(rules["all_calls"], dict(learned, cutoff="full"), "All calls")
    same(rules["no_tools"], dict(learned, local=[0.0] * N_LABELS, cutoff="off"), "No tools")
    shuffled = rules["shuffled"]
    same(
        sorted(zip(shuffled["shared"], shuffled["local"], strict=True)),
        sorted(zip(learned["shared"], learned["local"], strict=True)),
        "Shuffled placements",
    )
    require(
        learned["cutoff"] == shuffled["cutoff"]
        and (learned["cutoff"] == "full") == (best["q"] == 1),
        "Placement threshold",
    )


def check_dispatch(r, plan, where):
    g, before, after = r["locale"], r["semantic"], r["semantic_after"]
    local, default = plan["table"][g], plan["default"]
    rule = plan["routing"]["selected"]
    limit = rule["threshold"]
    ask = limit == "always" or (limit != "never" and r["margin"] <= limit)
    expected = {
        "ask": ask,
        "map_only": local[r["start"]],
        "permanent": default[before],
        "reuse": local[before],
        "always_map": local[before],
        "lookup": local[before] != default[before],
        "adaptive_permanent": default[after],
        "adaptive": local[after],
        "exception": local[after] != default[after],
        "wrong_region": plan["table"][(g + 1) % 4][after],
        "matched_calls": r["always_same" if r["random_call"] else "reuse"],
        "edit_learned": r["edit_all_calls" if r["bank_call"] else "edit_no_tools"],
    }
    if not ask:
        expected["semantic_after"] = before
    else:
        expected["always_same"] = local[after]
    # The CSV carries the semantic margin only. A numeric cutoff for the separate
    # edit bank cannot be replayed from it, but unconditional rules are checkable.
    placement = plan["placement"]
    if placement["rules"]["learned"]["cutoff"] == "full":
        expected["bank_call"] = 2 in placement["picks"]
    for key, gain in zip(("merge", "call"), placement["bank"]["gains"], strict=True):
        if gain == 1:
            expected["edit_" + key] = r[f"edit_{key}_unit"]
    for k, v in expected.items():
        require(r[k] == v, f"{where} {k}")
    # Identical mixing coefficients must produce identical decisions on every message.
    mixes = {0.0: r["reuse"], 1.0: r["specialist"]}
    for name, key in (("selected", "always_same"), ("always", "always_blend")):
        mix = plan["routing"][name]["mix"]
        require(mixes.setdefault(mix, r[key]) == r[key], f"{where} {key} mix")


def read_rows(path, plan, target_hash):
    fields = ["family", "locale", "truth", "margin", *FLAGS, *METHODS]
    rows, truth = [], hashlib.sha256()
    balance = Counter()
    with path.open(encoding="utf8", newline="") as f:
        reader = csv.reader(f, strict=True)
        header = next(reader, [])
        require(sorted(header) == sorted(fields), f"{path.name} columns")
        for i, cells in enumerate(reader):
            where = f"{path.name} line {i + 2}"
            r = {
                k: float(v) if k == "margin" else int(v) for k, v in zip(header, cells, strict=True)
            }
            require(all(0 <= r[k] < N_LABELS for k in ["truth", *METHODS]), f"{where} label")
            require(all(r[k] in (0, 1) for k in FLAGS), f"{where} flags")
            require(math.isfinite(r["margin"]) and r["margin"] >= 0, f"{where} margin")
            g, family = r["locale"], r["family"]
            require(g == i % 4 and family >= 0, f"{where} locale order")
            if i:
                previous = rows[-1]["family"]
                require(family == previous if g else family > previous, f"{where} family")
            truth.update(f"{family},{g},{r['truth']}\n".encode("ascii"))
            check_dispatch(r, plan, where)
            balance[g] += r["ask"] - r["random_call"]
            rows.append(r)
    require(len(rows) == 4 * FAMILIES, f"{path.name} sample size")
    require(truth.hexdigest() == target_hash, f"{path.name} targets or order")
    require(not any(balance.values()), f"{path.name} unmatched calls within locale")
    return rows


def convolve(a, b):
    sums = defaultdict(float)
    for i, x in a.items():
        for j, y in b.items():
            sums[i + j] += x * y
    return {k: p for k, p in sums.items() if p > 1e-15}


def check_interval(diffs, low, high, name):
    """Check percentile ranks against the family bootstrap law, without NumPy's RNG.

    A draw sums one signed count per sampled family. Repeated squaring convolves
    that discrete distribution. The 0.01 rank tolerance exceeds six Monte Carlo
    standard errors at either tail for 10,000 draws. Allow ties and interpolation.
    """
    n = len(diffs)
    require(n > 0 and n % 4 == 0, f"{name} incomplete family")
    counts = Counter(sum(diffs[i : i + 4]) for i in range(0, n, 4))
    power = n // 4
    term, mass = {x: c / power for x, c in counts.items()}, {0: 1.0}
    while power:
        if power % 2:
            mass = convolve(mass, term)
        power //= 2
        if power:
            term = convolve(term, term)
    require(
        type(low) is float
        and type(high) is float
        and -1 <= low <= high <= 1
        and abs(sum(mass.values()) - 1) < 1e-8,
        f"{name} interval",
    )
    for endpoint, q in ((low, 0.025), (high, 0.975)):
        x = n * endpoint
        # Linear interpolation at 2.5% and 97.5% moves in fortieths of a count.
        require(abs(40 * x - round(40 * x)) < 1e-6, f"{name} percentile interpolation")
        left = sum(p for k, p in mass.items() if k < x - 1e-8)
        right = sum(p for k, p in mass.items() if k <= x + 1e-8)
        require(left <= q + 0.01 and right >= q - 0.01, f"{name} bootstrap percentile")


def recount(rows, intervals):
    n = len(rows)
    hits = {k: [r[k] == r["truth"] for r in rows] for k in METHODS}
    methods = {}
    for key, correct in hits.items():
        fixed = sum(a and not b for a, b in zip(correct, hits["start"]))
        broken = sum(hits["start"]) + fixed - sum(correct)
        changed = sum(r[key] != r["start"] for r in rows)
        methods[key] = {
            "correct": sum(correct),
            "fixed": fixed,
            "broken": broken,
            "changed": changed,
            "wrong_to_wrong": changed - fixed - broken,
            "by_language": {lang: sum(correct[g::4]) for g, lang in enumerate(LANGUAGES)},
        }
    pairs = {}
    for a, others in CONTRASTS.items():
        for b in others:
            name = f"{a}_minus_{b}"
            diff = [u - v for u, v in zip(hits[a], hits[b])]
            low, high = intervals[name]["low"], intervals[name]["high"]
            check_interval(diff, low, high, name)
            pairs[name] = {
                "net": sum(diff),
                "fixed": diff.count(1),
                "broken": diff.count(-1),
                "change": sum(diff) / n,
                "low": low,
                "high": high,
            }
    calls = {k: sum(r[k] for r in rows) for k in FLAGS}
    gain = pairs["adaptive_minus_reuse"]
    return {
        "cases": n,
        "families": n // 4,
        "draws": 10_000,
        "seed": 25477,
        "methods": methods,
        "comparisons": pairs,
        "calls": calls,
        "accuracy_goal": gain["net"] * 100 >= n and gain["low"] > 0,
        "economy_goal": 2 * calls["ask"] <= n
        and pairs["adaptive_minus_always_blend"]["low"] >= -0.005,
    }


def check_alignment(native, conflict, plans):
    """Verify a property of these particular fits. The second task recodes the same decisions."""
    tables = zip(plans["native"]["table"], plans["conflict"]["table"], strict=True)
    remap = [dict(zip(a, b, strict=True)) for a, b in tables]
    common = (
        "family",
        "locale",
        "start",
        "edit_base",
        "semantic",
        "semantic_after",
        "margin",
        "ask",
        "random_call",
    )
    recoded = (
        "truth",
        "adaptive",
        "reuse",
        "always_blend",
        "always_same",
        "specialist",
        "matched_calls",
        "local_recent",
    )
    for i, (a, b) in enumerate(zip(native, conflict, strict=True)):
        require(a["truth"] == native[i - i % 4]["truth"], "Native translations disagree")
        require(all(a[k] == b[k] for k in common), f"Cross-task identity at row {i + 1}")
        table = remap[a["locale"]]
        require(all(table[a[k]] == b[k] for k in recoded), f"Action recoding at row {i + 1}")


def verify(folder):
    report = read_json(folder / "summary.json")
    lock = check_lock(folder, report)
    results = {}
    for name in TASKS:
        path, plan = folder / f"{name}.csv", lock["plans"][name]
        actual = report["tasks"][name]
        file_hash = digest(path)
        require(file_hash == actual["sha256"], f"{name} CSV digest")
        check_plan(plan)
        rows = read_rows(path, plan, lock["truth_sha256"][name])
        if name == "native":
            native = rows
        else:
            check_alignment(native, rows, lock["plans"])
        expected = recount(rows, actual["comparisons"])
        expected["sha256"] = file_hash
        for k, v in expected.items():
            same(actual[k], v, f"{name}.{k}")
        require(set(actual) == set(expected), f"{name} fields")
        results[name] = expected
    return results


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--results", type=Path, default=ROOT / "results" / "scope")
    try:
        tasks = verify(cli.parse_args().results)
    except (
        OSError,
        ValueError,
        KeyError,
        IndexError,
        TypeError,
        OverflowError,
        csv.Error,
    ) as error:
        cli.exit(1, f"Audit failed: {error}\n")
    for name, task in tasks.items():
        change = task["comparisons"]["adaptive_minus_reuse"]
        print(
            f"Verified {task['cases']} {name} decisions in {task['families']} families. "
            f"{task['calls']['ask']} local calls fixed {change['fixed']} and broke {change['broken']}. "
            f"Accuracy goal {task['accuracy_goal']}, economy goal {task['economy_goal']}."
        )
    print("Native and conflict use the same messages and have identical adaptive correctness.")
    print("Checked bootstrap percentile plausibility. No model inference or refitting.")
