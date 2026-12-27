"""Check the public speech replay and retention measurements without running the models."""

import argparse
from collections import defaultdict
import csv
import hashlib
import math
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
if __package__:
    from . import audit_vote as vote
else:
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(ROOT / "tools"))
    import audit_vote as vote

scope, speech, same, require = vote.scope, vote.speech, vote.same, vote.require
INPUTS = dict(lock=speech.LOCK, record=vote.ORDER_SHA, old_lock=scope.LOCK)
MODES = ("free", "pooled", "registered")
ZERO = hashlib.sha256(bytes(1024 * 14 * 8)).hexdigest()  # Unedited float64 score matrix
# Frozen sorted family positions from numpy.random.default_rng(73517).choice(1751, 64,
# replace=False), the first draw in forwarding.retention.selections.
SAMPLE = (
    15, 17, 33, 40, 138, 142, 155, 175, 220, 229, 265, 294, 325, 396, 404, 417,
    438, 439, 464, 481, 531, 581, 613, 648, 685, 688, 692, 706, 710, 786, 851, 893,
    958, 988, 995, 1003, 1038, 1096, 1113, 1114, 1149, 1185, 1277, 1323, 1345, 1352,
    1393, 1405, 1417, 1460, 1461, 1479, 1480, 1509, 1510, 1524, 1558, 1583, 1594,
    1603, 1620, 1654, 1737, 1740,
)
# Post-run integrity pins. Raw weights, scores and language distributions are unavailable.
ARCHIVE = {
    "physical.json": "a14bd5663e73907b11c21e77636cd8d7b0af0b5ef76f17146bcbe685463d0956",
    "retention.json": "06b66793cb7f679f6ef584f0c9a76db9c835d2cbc2a0b8b17ceafb04d442777f",
    "retention_live.json": "112bdfef5939603bbc4c102778c505785c864e5a7121e58c609d5fbd687bbc3a",
}


def nonnegative(x):
    return type(x) in (float, int) and math.isfinite(x) and x >= 0


def baselines(folder):
    """Recount old-task scores and distances from the gate on both original cohorts."""
    summary = scope.read_json(folder / "summary.json")
    lock = scope.check_lock(folder, summary)
    task, plan = summary["tasks"]["native"], lock["plans"]["native"]
    scope.check_plan(plan)
    path = folder / "native.csv"
    require(scope.digest(path) == task["sha256"] ==
            "13f2d5e2c9cb3066a6ffa7a911b561e88ff972ac867d644d4ab1d65ed80840a5",
            "Old decisions digest")
    rows = scope.read_rows(path, plan, lock["truth_sha256"]["native"])
    limit = plan["routing"]["selected"]["threshold"]
    methods = {"pooled": "linear_pooled", "routed": "adaptive"}

    def cohort(items):
        hits = {m: sum(r[k] == r["truth"] for r in items) for m, k in methods.items()}
        return hits, [abs(r["margin"] - limit) for r in items]

    full = cohort(rows)
    for m, k in methods.items():
        same(full[0][m], task["methods"][k]["correct"], k)
    return full, cohort([rows[4 * i + j] for i in SAMPLE for j in range(4)])


def check_patch(patch, seen):
    require(patch["restored"] is True, "Patch restoration")
    require(speech.count(patch["changed_weights"], 896 * 1024) and patch["changed_weights"],
            "Changed weights")
    norm, key = patch["relative_norm"], patch["patch_sha256"]
    require(nonnegative(norm) and 0 < norm < 1, "Patch norm")
    require(re.fullmatch("[a-f0-9]{64}", key) and key not in seen, "Physical patch identity")
    seen.add(key)


def check_physical(data, routes, sizes, scores):
    same([data["lock"], data["order"]], [speech.LOCK, vote.ORDER_SHA], "Physical inputs")
    same(data["rows"], speech.HOLD, "Physical rows")
    require(data["original_restored"] is True, "Physical restoration")
    require(data["device"] in ("cpu", "cuda") and data["torch"], "Physical environment")
    checks, patches = data["checks"], data["patches"]
    require(set(checks) == set(routes) - {"write"}, "Physical policies")
    identities, needed, centered = {(): ZERO}, defaultdict(set), {}
    for policy, check in checks.items():
        route = routes[policy]
        shared = tuple(i for i, step in enumerate(route) if step == "write")
        calls = changed = 0
        for i, (step, key, n) in enumerate(zip(route, check["patch_by_locale"], sizes, strict=True)):
            local = step == "call"
            active = shared + ((i,) if local else ())
            require(re.fullmatch("[a-f0-9]{64}", key) and identities.setdefault(active, key) == key,
                    "Locale patch assignment")
            needed[key].add(i)  # Same replay can serve more than one policy.
            calls += n if local else 0
            changed += n if active else 0
            if policy == "centered":
                centered[str(i) if local else "shared"] = key
        same(calls, scores["calls"][policy], "Local calls")
        same([check["rows"], check["changed_rows"], check["different"]],
             [sum(sizes), changed, 0], "Physical replay totals")
        drift = check["max_relative_logit_drift"]
        require(nonnegative(drift) and drift <= (1e-4 if changed else 0), "Physical drift")
    require(len(identities) == len(needed) and set(needed) == set(patches), "Patch inventory")
    seen = set()
    for key, groups in needed.items():
        patch = patches[key]
        same(patch["rows"], sum(sizes[i] for i in groups), "Unique replay rows")
        if key == ZERO:
            same(patch, dict(rows=speech.HOLD, changed_weights=0, relative_norm=0.0, restored=True),
                 "Unedited replay")
        else:
            check_patch(patch, seen)
    return {name: {k: v for k, v in patches[key].items() if k != "rows"}
            for name, key in centered.items()}


def changes(row, n, before):
    require(all(speech.count(row[k], n) for k in ("before", "after", "fixed", "broken", "changed")),
            "Invalid decision count")
    fixed, broken = row["fixed"], row["broken"]
    same(row["before"], before, "Baseline hits")
    same(row["after"], before + fixed - broken, "Final hits")
    # Changed also includes wrong-to-wrong decisions, bounded by the original misses.
    require(broken <= before and fixed + broken <= row["changed"] <= n - before + broken,
            "Impossible changed total")


def check_old(old, baseline, mode, tolerance, rebatch=0.0):
    hits, distances = baseline
    n = len(distances)
    same(old["rows"], n, "Old rows")
    for name, correct in hits.items():
        changes(old[name], n, correct)
    pooled, shared = old["pooled_score_shift"], old["shared_score_shift"]
    require(nonnegative(pooled) and nonnegative(shared), "Old score drift")
    # Each top-two margin can move by at most twice the maximum centered score shift.
    possible = sum(d <= 2 * (shared + rebatch) + 1e-10 for d in distances)
    require(speech.count(old["call_changes"], possible), "Gate changes exceed drift bound")
    require(speech.count(old["lookup_changes"], old["routed"]["changed"]), "Lookup changes")
    if mode != "free":
        require(pooled <= tolerance and not old["pooled"]["changed"], "Pooled preservation")
    if mode == "registered":
        require(shared <= tolerance and not old["routed"]["changed"] and not old["call_changes"],
                "Registered preservation")


def check_new(new, rows, hits, tolerance):
    same(new["rows"], rows, "Speech rows")
    changes(new, rows, hits)
    error = new["max_score_error"]
    require(nonnegative(error) and error <= tolerance and new["changed"] == 0, "Speech preservation")


def check_full(report, baseline, scores):
    same(report["inputs"], INPUTS, "Projection inputs")
    ranks, policies = report["ranks"], report["policies"]
    p, r = ranks["pooled"], ranks["registered"]
    # Each centered old head contributes at most 59 independent directions.
    require(speech.count(p, scope.N_LABELS - 1) and speech.count(r, p + 5 * (scope.N_LABELS - 1))
            and 0 < p <= r <= 896 - 13, "Protection ranks")
    require(set(policies) == {"centered", "write"}, "Projection policies")
    for name, tests in policies.items():
        require(set(tests) == set(MODES), "Projection modes")
        previous = 1.0
        for mode in MODES:
            test = tests[mode]
            ratio = test["norm_ratio"]
            require(nonnegative(ratio) and ratio >= previous and (mode != "free" or ratio == 1),
                    "Nested protection norms")
            previous = ratio
            check_old(test["old"], baseline, mode, 1e-9)
            check_new(test["new"], speech.HOLD, scores["correct"][name], 1e-9)


def check_live(live, sample, physical, expected, full):
    same(live["inputs"], INPUTS, "Live inputs")
    same(live["seed"], 73517, "Sampling seed")
    require(live["original_restored"] is True, "Live restoration")
    for key in ("device", "torch"):
        same(live[key], physical[key], "Replay environment")
    base, tests = live["baseline_rebatch"], live["tests"]
    check_old(base, sample, "registered", 1e-3)
    require(set(tests) == set(MODES), "Live modes")
    same(tests["free"]["speech_patches"], expected, "Centered physical patches")
    seen, norms = set(), defaultdict(float)
    for mode in MODES:
        test = tests[mode]
        patches = test["speech_patches"]
        require(set(patches) == set(expected), "Live call map")
        same(test["shared"], patches["shared"], "Shared edit across services")
        for name, patch in patches.items():
            check_patch(patch, seen)
            require(patch["relative_norm"] >= norms[name], "Nested patch norms")
            norms[name] = patch["relative_norm"]
        ratio = norms["shared"] / expected["shared"]["relative_norm"]
        require(math.isclose(ratio, full["policies"]["centered"][mode]["norm_ratio"], rel_tol=1e-6),
                "Projected and physical norms")
        check_old(test["old"], sample, mode, 1e-4, base["shared_score_shift"])
        check_new(test["new"], 16 * 14, tests["free"]["new"]["before"], 1e-4)
        lang, n = test["language"], len(sample[1])
        same([lang["rows"], lang["valid_tokens"]], [n, 151665], "Language sample")
        mean, peak = lang["mean_kl_nats"], lang["max_kl_nats"]
        require(speech.count(lang["top_changed"], n) and nonnegative(mean) and nonnegative(peak)
                and mean <= peak <= n * mean and (mean or not lang["top_changed"]), "Language KL")


def verify(folder, old_folder=ROOT / "results/scope"):
    scores = vote.verify(folder)
    routes = vote.verify(folder, orders_only=True)
    locales = scope.read_json(folder / "lock.json")["order"]
    groups = scope.read_json(folder / "summary.json")["by_locale"]
    baseline, sample = baselines(old_folder)
    physical, full, live = [scope.read_json(folder / name) for name in ARCHIVE]
    expected = check_physical(physical, routes, [groups[k]["rows"] for k in locales], scores)
    check_full(full, baseline, scores)
    check_live(live, sample, physical, expected, full)
    for name, digest in ARCHIVE.items():
        require(scope.digest(folder / name) == digest, f"{name} measurement digest")
    return full, live


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--results", type=Path, default=ROOT / "results/speech")
    cli.add_argument("--scope", type=Path, default=ROOT / "results/scope")
    args = cli.parse_args()
    try:
        report, replay = verify(args.results, args.scope)
    except (OSError, ValueError, TypeError, KeyError, IndexError, OverflowError, csv.Error) as error:
        cli.exit(1, f"Audit failed: {error}\n")
    print("Checked physical replay assignments, restoration records and retention totals.")
    for mode in MODES:
        old = report["policies"]["centered"][mode]["old"]
        print(mode, "changed", old["pooled"]["changed"], "pooled and", old["routed"]["changed"],
              "routed decisions out of", old["rows"], "and",
              replay["tests"][mode]["language"]["top_changed"], "of 256 next-token choices.")
    print("Hashes pin the reported measurements. Recomputing model scores and KL requires raw inputs.")
