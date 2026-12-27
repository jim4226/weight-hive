"""Check public speech placement ranks and call budgets without private predictions."""

import argparse
import sys
from bisect import bisect_left, bisect_right
from collections import Counter
from itertools import combinations
from math import comb
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if __package__:
    from . import audit_vote as vote
else:
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(ROOT / "tools"))
    import audit_vote as vote

scope, same, require = vote.scope, vote.same, vote.require
# The private scores behind the bins and unrestricted maximum cannot be regenerated here.
ARCHIVE = "ff72b0850cb242d2e7664c0a7925901e5e3f6311e286cba02a962eae77855bf5"
MIX = {"write": 8, "call": 3, "leave": 3}


def unpack(bins, expected, rows):
    values = []
    for score, freq in bins:
        require(
            type(score) is int and 0 <= score <= rows and (not values or score > values[-1]),
            "Invalid or repeated score",
        )
        require(type(freq) is int and 0 < freq <= expected - len(values), "Invalid frequency")
        values.extend([score] * freq)
    require(len(values) == expected > 0, "Infeasible placement count")
    # Inverse empirical CDF at 1/40 and 39/40, using zero-based order statistics.
    stats = {
        "histogram": bins,
        "policies": expected,
        "mean_correct": sum(values) / expected,
        "central_95": [values[(expected - 1) // 40], values[(39 * expected - 1) // 40]],
        "best_correct": values[-1],
    }
    return values, stats


def ranks(values, score):
    left, right = bisect_left(values, score), bisect_right(values, score)
    require(left < right, "Missing reference placement")
    return {"lower": left, "tied": right - left, "higher": len(values) - right}


def verify(folder):
    rotation = vote.verify(folder)
    primary = scope.read_json(folder / "summary.json")
    path = folder / "enumeration.json"
    result = scope.read_json(path)
    sizes = [row["rows"] for row in primary["by_locale"].values()]
    n, rows = len(sizes), primary["rows"]
    # Fix the local triple first. Shared writes can use any eight other locales.
    triples = Counter(sum(group) for group in combinations(sizes, MIX["call"]))
    per_triple = comb(n - MIX["call"], MIX["write"])
    total = comb(n, MIX["call"]) * per_triple
    values, stats = unpack(result["distribution"]["histogram"], total, rows)
    remaining = Counter(values)
    references = {}
    routes = vote.verify(folder, orders_only=True)
    for key in ("centered", "count"):
        same(dict(Counter(routes[key])), MIX, f"{key} placement counts")
        hits, calls = rotation["correct"][key], rotation["calls"][key]
        bins = result["references"][key]["same_calls"]["histogram"]
        subset, matched = unpack(bins, triples[calls] * per_triple, rows)
        # These two budgets are distinct, so no placement can occur in both sets.
        remaining.subtract(subset)
        references[key] = {
            "correct": hits,
            "calls": calls,
            "all": ranks(values, hits),
            "same_calls": {**matched, **ranks(subset, hits)},
        }
    require(min(remaining.values()) >= 0, "Matched bins exceed full histogram")
    best = result["unrestricted"]["best_correct"]
    require(
        type(best) is int and max(values[-1], *rotation["correct"].values()) <= best <= rows,
        "Impossible ceiling",
    )
    expected = {
        "lock": primary["lock"],
        "order": rotation["lock"],
        "rows": rows,
        "placement_counts": MIX,
        "distribution": stats,
        "references": references,
        "unrestricted": {"policies": 3**n, "best_correct": best},
    }
    same(result, expected, "Enumeration summary")
    require(scope.digest(path) == ARCHIVE, "Enumeration archive digest")
    return result


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--results", type=Path, default=ROOT / "results" / "speech")
    try:
        report = verify(cli.parse_args().results)
    except (OSError, ValueError, TypeError, KeyError, IndexError, OverflowError) as error:
        cli.exit(1, f"Audit failed: {error}\n")
    print(f"Verified histogram and ranks across {report['distribution']['policies']:,} placements.")
    for name, ref in report["references"].items():
        matched = ref["same_calls"]
        print(
            f"{name} at {ref['calls']} calls, {matched['higher']} of "
            f"{matched['policies']:,} matched placements scored higher."
        )
    print("Checked the archived ceiling and its bounds. No private predictions were recomputed.")
