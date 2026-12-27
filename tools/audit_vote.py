"""Replay both six-order vote histories and check the aggregate MInDS-14 comparisons."""

import argparse
from collections import Counter
from itertools import permutations
import math
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if __package__:
    from . import audit_speech as speech
else:
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(ROOT / "tools"))
    import audit_speech as speech

scope, same, require = speech.scope, speech.same, speech.require
ORDER_SHA = "13a845bfa0819342cd46be92e5c40b7761a0e002563c47651cebfdb8a636fab3"
ORDERS = tuple(permutations(range(3)))
TAGS = ("balanced", "centered")
CONTROLS = ("self", "count", "write")


def triple(values):
    return type(values) is list and len(values) == 3 and all(
        type(v) in (int, float) and math.isfinite(v) for v in values
    )


def decode(votes, centered):
    """Read digit columns back into action order, removing each prompt's common offset."""
    require(type(votes) is list and len(votes) == (12 if centered else 6)
            and all(triple(row) for row in votes), "Invalid vote matrix")
    by_action = [[], [], []]
    for i, order in enumerate(ORDERS):
        row = votes[i]
        if centered:
            row = [a - b for a, b in zip(row, votes[i + 6])]
        mean = math.fsum(row) / 3
        for digit, action in enumerate(order):
            by_action[action].append(row[digit] - mean)
    scores = [math.fsum(col) / 6 for col in by_action]
    winner = next(i for i, value in enumerate(scores) if value >= max(scores) - 1e-12)
    return winner, scores


def trace(history, record, n):
    """A common placement prefix implies identical counts for the next three trials."""
    routes = speech.check_history(history, n)
    first = history["self"][0]["correct"][0]
    expected, weights = {}, {(): 0}
    for key in ("self", "count"):
        before = first
        for i, event in enumerate(history[key]):
            prefix = tuple(routes[key][:i])
            if key == "self":
                counts = event["correct"]
                writes = tuple(j for j, k in enumerate(prefix) if k == "write")
                weights[writes] = event["edited_weights"]
            else:
                counts = [before + int(x) for x in speech.control(event, key)]
                before = max(counts)
            same(counts, expected.setdefault(prefix, counts), "Control prefix")

    for tag in TAGS:
        same([r["locale"] for r in record[tag]], list(range(n)), f"{tag} order")
        route = routes[tag] = []
        controls = {}
        before = first
        for row in record[tag]:
            counts, changed = row["correct"], row["edited_weights"]
            require(len(counts) == 3 and all(speech.count(c, speech.TUNE) for c in counts)
                    and counts[0] == before, f"{tag} validation path")
            same(counts, expected.setdefault(tuple(route), counts), f"{tag} common prefix")
            # Only prior shared placements enter the weight patch for this vote.
            writes = tuple(j for j, k in enumerate(route) if k == "write")
            require(speech.count(changed, 896 * 1024) and bool(changed) == bool(writes)
                    and weights.setdefault(writes, changed) == changed, f"{tag} edited weights")
            winner, scores = decode(row["votes"], tag == "centered")
            if tag == "centered":
                # Control prompts contain only the unchanged count and option order.
                neutral = row["votes"][6:]
                same(neutral, controls.setdefault((writes, before), neutral), "Repeated control")
                if len(set(counts)) == 1:
                    same(neutral, row["votes"][:6], "Identical trial and control")
            require(triple(row["combined"]) and all(
                abs(a - b) <= 1e-12 for a, b in zip(scores, row["combined"])
            ), f"{tag} combined logits")
            same(row["placement"], speech.OPTIONS[winner], f"{tag} placement")
            before = counts[winner]
            route.append(row["placement"])
    return {k: routes[k] for k in TAGS + CONTROLS}


def check_scores(report, prior, locales, routes):
    n = prior["rows"]
    same(report["rows"], n, "Holdout size")
    calls = {
        name: sum(prior["by_locale"][loc]["rows"] for loc, step in zip(locales, path, strict=True)
                  if step == "call")
        for name, path in routes.items()
    }
    same(report["calls"], calls, "Locale call totals")
    hits = report["correct"]
    require(set(hits) == set(routes) and all(speech.count(x, n) for x in hits.values()),
            "Correct totals")
    for key in CONTROLS:
        same(hits[key], prior["correct"][key], f"{key} control")
        same(calls[key], prior["calls"][key], f"{key} control calls")
    pairs = report["comparisons"]
    require(set(pairs) == {f"{a}_minus_{b}" for a in TAGS for b in CONTROLS}, "Comparison list")
    sizes = Counter()
    for size, _, freq in prior["comparisons"]["self_minus_count"]["clusters"]:
        sizes[size] += freq
    for a in TAGS:
        for b in CONTROLS:
            pair = pairs[f"{a}_minus_{b}"]
            # No per-locale hit counts were released for these two diagnostics.
            groups = speech.check_pair(pair, a, b, [dict(rows=n, correct=hits)], prior["group_count"])
            require(groups == sizes, "Different recording sizes")
            if routes[a] == routes[b]:
                require(pair["disagree"] == 0, "Same route changed answers")
            if routes[a] == routes["self"] and b != "self":
                same(pair, prior["comparisons"][f"self_minus_{b}"], "Same route comparison")
        for b, c in (("self", "count"), ("self", "write"), ("count", "write")):
            x, y = (pairs[f"{a}_minus_{k}"]["disagree"] for k in (b, c))
            z = prior["comparisons"][f"{b}_minus_{c}"]["disagree"]
            require(abs(x - y) <= z <= x + y, "Inconsistent pairwise disagreements")


def verify(folder, orders_only=False):
    lock, order = folder / "lock.json", folder / "order.json"
    plan, record = scope.read_json(lock), scope.read_json(order)
    require(scope.digest(lock) == record["prior"] == speech.LOCK, "Original selection digest")
    require(scope.digest(order) == ORDER_SHA, "Pre-test order digest")
    require(record["code"] == scope.source_hash(ROOT / "forwarding", "rotate.py rotate.md"),
            "Voting code or protocol changed")
    require(record["restored"] is True and record["device"] in ("cpu", "cuda"), "Restoration")
    routes = trace(plan["history"], record, plan["n_sources"])
    if orders_only:
        return routes
    report = scope.read_json(folder / "rotation.json")
    require(report["lock"] == ORDER_SHA, "Different order record")
    check_scores(report, speech.verify(folder), plan["order"], routes)
    return report


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--results", type=Path, default=ROOT / "results/speech")
    cli.add_argument("--orders-only", action="store_true", help="Check only pre-test records")
    args = cli.parse_args()
    try:
        result = verify(args.results, args.orders_only)
    except (OSError, ValueError, TypeError, KeyError, IndexError, OverflowError) as error:
        cli.exit(1, f"Audit failed: {error}\n")
    print("Verified six option orders for both vote rules across 14 locales.")
    if not args.orders_only:
        for tag in TAGS:
            print(tag, result["correct"][tag], "correct out of", result["rows"],
                  "with", result["calls"][tag], "local calls.")
        print("Checked aggregate and interval plausibility. Individual predictions are private.")
