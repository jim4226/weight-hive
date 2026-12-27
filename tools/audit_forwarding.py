"""Replay the 612-family call policy and recount the saved decisions without model inference."""

import argparse
import csv
import hashlib
import math
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if __package__:
    from . import audit_scope as scope
else:
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(ROOT / "tools"))
    import audit_scope as scope

require, same = scope.require, scope.same
LOCK = "f4ed78f96ba9419540dd6a4759e202b92f109f02892db1a9a93e2d72d92aa5bc"
# Independent projection of the locked MASSIVE inputs onto their public numeric
# fields. This can be rebuilt before inference using forwarding.reserve.remaining.
TARGETS = "e6db7c3b081349bef5887278e07d98a5e9998f24555dbcefb7e819a1ecfa9a6d"
# One byte per call, from replaying the seed-2223 within-locale permutation
# on the threshold mask. Counts alone cannot detect swapped random decisions.
MATCHED = "db975b3bf969eb4682e50cfffb53c442f1c9e3cb05944bb8f5641c29d6e3e164"
FLAGS = ["call", "previous_call", "matched_call", "lookup"]
METHODS = [
    "selective",
    "shared",
    "always",
    "folded",
    "previous",
    "weight_only",
    "random",
    "plain",
    "no_table",
]


def boundary(rows):
    changed = [r["margin"] for r in rows if r["reuse"] != r["always_blend"]]
    limit = max(changed, default=None)
    return {
        "rows": len(rows),
        "changes": len(changed),
        "threshold": limit,
        "calls": sum(limit is not None and r["margin"] <= limit for r in rows),
    }


def target_hash(rows):
    h = hashlib.sha256()
    for r in rows:
        h.update(f"{r['family']},{r['locale']},{r['truth']}\n".encode("ascii"))
    return h.hexdigest()


def check_selection(folder, prior):
    file = folder / "lock.json"
    require(scope.digest(file) == LOCK, "Forwarding lock digest")
    lock = scope.read_json(file)
    source = scope.source_hash(
        ROOT / "forwarding", "budget.py reserve.py reserve.md ../replication/data.py"
    )
    require(source == lock["code"], "Forwarding source changed")
    report = scope.read_json(prior / "summary.json")
    original = scope.check_lock(prior, report)
    require(lock["prior"] == report["lock"], "Prior plan digest")
    path = prior / "native.csv"
    require(
        scope.digest(path) == lock["calibration"] == report["tasks"]["native"]["sha256"],
        "Prior decisions digest",
    )
    plan = original["plans"]["native"]
    scope.check_plan(plan)
    rows = scope.read_rows(path, plan, original["truth_sha256"]["native"])
    same(lock["old"], plan["routing"]["selected"], "Original rule")
    same(lock["mix"], plan["routing"]["always"]["mix"], "Unrestricted mix")
    same(lock["boundary"], boundary(rows), "Disagreement boundary")
    return lock, plan, {r["family"] for r in rows}


def check_row(r, lock, plan, where):
    gap = r["margin"]
    require(math.isfinite(gap) and gap >= 0, f"{where} margin")
    require(all(r[k] in (0, 1) for k in FLAGS), f"{where} call flags")
    require(all(0 <= r[k] < scope.N_LABELS for k in ["truth", *METHODS]), f"{where} label")
    threshold = lock["boundary"]["threshold"]
    call = threshold is not None and gap <= threshold
    old = gap <= lock["old"]["threshold"]
    shared, full, key = r["shared"], r["always"], r["no_table"]
    local = plan["table"][r["locale"]][key]
    require(r["call"] == call and r["previous_call"] == old, f"{where} threshold")
    require(r["selective"] == (full if call else shared), f"{where} selective")
    require(r["weight_only"] == (full if old else shared), f"{where} weight-only")
    require(r["random"] == (full if r["matched_call"] else shared), f"{where} matched")
    require(
        r["selective"] == local and r["lookup"] == (local != plan["default"][key]),
        f"{where} action lookup",
    )
    # The 12.5% blend lies between the shared and 25% scores. An agreed
    # winner at both ends must still win halfway, even on a multiclass task.
    if not old or shared == full:
        require(r["previous"] == shared, f"{where} previous")
    require(r["folded"] == full, f"{where} folded decision")


def read_reserve(path, lock, plan, used):
    fields = ["family", "locale", "truth", "margin", *FLAGS, *METHODS]
    rows, seen, balance = [], set(), Counter()
    with path.open(encoding="utf8", newline="") as f:
        reader = csv.reader(f, strict=True)
        header = next(reader, [])
        require(sorted(header) == sorted(fields), "Reserve CSV fields")
        for i, cells in enumerate(reader):
            where = f"{path.name} line {i + 2}"
            row = {
                k: float(v) if k == "margin" else int(v) for k, v in zip(header, cells, strict=True)
            }
            family, locale = row["family"], row["locale"]
            require(locale == i % 4 and family >= 0, f"{where} locale order")
            if locale == 0:
                require(family not in seen and family not in used, f"{where} repeated family")
                require(not rows or family > rows[-1]["family"], f"{where} family order")
                seen.add(family)
            else:
                require(
                    family == rows[-1]["family"] and row["truth"] == rows[-1]["truth"],
                    f"{where} translation mismatch",
                )
            check_row(row, lock, plan, where)
            balance[locale] += row["call"] - row["matched_call"]
            rows.append(row)
    require(len(rows) == lock["rows"] == 4 * len(seen) == 4 * lock["families"], "Reserve size")
    require(not any(balance.values()), "Unmatched calls within locale")
    return rows


def recount(rows, intervals):
    correct = {k: sum(r[k] == r["truth"] for r in rows) for k in METHODS}
    calls = {k: sum(r[k] for r in rows) for k in FLAGS}
    pairs = [("selective", k) for k in METHODS if k != "selective"] + [("folded", "always")]
    comparisons = {}
    n = len(rows)
    for a, b in pairs:
        name = f"{a}_minus_{b}"
        diffs = [(r[a] == r["truth"]) - (r[b] == r["truth"]) for r in rows]
        changed = [r["family"] for r in rows if r[a] != r[b]]
        low, high = intervals[name]["low"], intervals[name]["high"]
        scope.check_interval(diffs, low, high, name)
        comparisons[name] = {
            "fixed": diffs.count(1),
            "broken": diffs.count(-1),
            "net": sum(diffs),
            "change": sum(diffs) / n,
            "low": low,
            "high": high,
            "disagree": len(changed),
            "families_changed": len(set(changed)),
        }
    alone = comparisons["selective_minus_shared"]
    full = comparisons["selective_minus_always"]
    return {
        "rows": n,
        "families": n // 4,
        "draws": 10_000,
        "seed": 27801,
        "calls": calls,
        "correct": correct,
        "comparisons": comparisons,
        "economy_goal": 2 * calls["call"] <= n and full["low"] >= -0.005,
        "accuracy_goal": 100 * alone["net"] >= n and alone["low"] > 0,
    }


def verify(folder, prior):
    lock, plan, used = check_selection(folder, prior)
    path = folder / "reserve.csv"
    report = scope.read_json(folder / "summary.json")
    require(report["lock"] == LOCK and report["decisions"] == scope.digest(path), "Archive digest")
    rows = read_reserve(path, lock, plan, used)
    require(target_hash(rows) == TARGETS, "Reserve IDs, order or labels changed")
    mask = bytes(r["matched_call"] for r in rows)
    require(hashlib.sha256(mask).hexdigest() == MATCHED, "Seeded call placements changed")
    expected = recount(rows, report["comparisons"])
    # The archive includes decision IDs, not the underlying floating-point scores.
    error = report["max_fold_error"]
    require(type(error) is float and 0 <= error < 1e-9, "Reported fold error")
    expected.update(lock=LOCK, decisions=report["decisions"], max_fold_error=error)
    same(report, expected, "Forwarding summary")
    return expected


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--results", type=Path, default=ROOT / "results" / "forwarding")
    cli.add_argument("--prior", type=Path, default=ROOT / "results" / "scope")
    args = cli.parse_args()
    try:
        result = verify(args.results, args.prior)
    except (
        OSError,
        ValueError,
        KeyError,
        TypeError,
        IndexError,
        OverflowError,
        csv.Error,
    ) as error:
        cli.exit(1, f"Audit failed: {error}\n")
    contrast = result["comparisons"]["selective_minus_always"]
    print(
        f"Verified {result['rows']} decisions in {result['families']} families disjoint from the prior test. "
        f"{result['calls']['call']} calls, {result['correct']['selective']} correct. "
        f"{contrast['disagree']} disagreements with the unrestricted blend in "
        f"{contrast['families_changed']} families."
    )
    print(
        f"Economy goal {result['economy_goal']}, accuracy goal {result['accuracy_goal']}. "
        "Checked interval plausibility. No inference or timing checks."
    )
