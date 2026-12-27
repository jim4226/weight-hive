"""Audit public MInDS-14 votes, placement choices and paired aggregates without private records."""

import argparse
import math
import re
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

same, require = scope.same, scope.require
# The published pre-test lock must survive even if the summary is rewritten too.
LOCK = "3a7f7f8adc87fcb52f689ebc47084a80007442570e6a7bb195efc14031bc395b"
FIT, TUNE, HOLD, GROUPS = 3798, 1139, 2658, 2650
MIN_LOCALE = 14 * 7  # The public split has at least seven queries per locale and intent.
OPTIONS = ("leave", "write", "call")
POLICIES = ("initial", "write", "call", "count", "squared", "self")
CALLS = (*POLICIES, "selective", "random", "always", "joint")
METHODS = (*CALLS, "shared", "pooled_tuned", "joint_always")
PAIRS = {
    "self": ("write", "call", "initial", "count", "squared"),
    "write": ("call", "initial"),
    "count": ("write", "call"),
    "squared": ("write", "call"),
    "selective": ("always", "shared", "random"),
    "always": ("shared",),
    "joint": ("pooled_tuned", "joint_always", "selective"),
    "pooled_tuned": ("self", "write"),
}


def count(value, limit):
    return type(value) is int and 0 <= value <= limit


def check_vote(event):
    digits, scores = event["digits"], event["correct"]
    require(len(digits) == 3 and all(count(d, 2) for d in digits), "Vote digits")
    require(len(scores) == 3 and all(count(c, TUNE) for c in scores), "Validation counts")
    votes = [(rotation + d) % 3 for rotation, d in enumerate(digits)]
    # The first maximum is 'leave' for three different votes.
    winner = max(range(3), key=votes.count)
    same(event["choices"], votes, "Decoded votes")
    same(event["placement"], OPTIONS[winner], "Voted placement")
    same(event["maximizer"], scores[winner] == max(scores), "Validation maximizer")
    return scores[winner]


def control(event, metric):
    here, other = event["here"], event["elsewhere"]
    require(all(type(x) is float and math.isfinite(x) for x in (here, other)), "Control gains")
    if metric == "count":
        require(here.is_integer() and other.is_integer(), "Non-integer count gain")
    gains = [0.0, here + other, here]
    chosen = gains.index(max(gains))
    same(event["placement"], OPTIONS[chosen], f"{metric} placement")
    return gains


def check_history(history, n):
    require(set(history) == {"self", "count", "squared"}, "Placement controls")
    routes = {name: [option] * n for name, option in zip(POLICIES, OPTIONS)}
    for name, events in history.items():
        same([e["locale"] for e in events], list(range(n)), f"{name} locale order")
        routes[name] = [e["placement"] for e in events]
    expected = baseline = history["self"][0]["correct"][0]
    changed = 0
    for i, event in enumerate(history["self"]):
        require(event["correct"][0] == expected, "Validation history")
        expected = check_vote(event)
        weights = event["edited_weights"]
        require(count(weights, 896 * 1024), "Edited weight count")
        if i and routes["self"][i - 1] == "write":
            require(weights > 0, "Missing shared edit")
        else:
            require(weights == changed, "Unexpected shared edit")
        changed = weights
        control(history["squared"][i], "squared")
        delta = control(history["count"][i], "count")
        scores = [baseline + int(x) for x in delta]
        require(min(scores) >= 0 and max(scores) <= TUNE, "Count trajectory")
        if routes["self"][:i] == routes["count"][:i]:
            same(event["correct"], scores, "Identical placement prefix")
        baseline = max(scores)
    return routes


def check_grid(plan):
    grid = plan["grid"]
    grid_keys = [(a, p) for a in (0, 0.25, 0.5, 1, 2) for p in (0.0005, 0.005, 0.05)]
    require([(v["local_strength"], v["penalty"]) for v in grid] == grid_keys, "Grid settings")
    require(all(count(v["correct"], TUNE) for v in grid), "Grid counts")
    best = {}
    for key, choices in (("joint", grid), ("pooled_tuned", grid[:3])):
        best[key] = min(choices, key=lambda v: (-v["correct"], v["local_strength"], v["penalty"]))
    same(plan["chosen"], best, "Selected hyperparameters")
    for key in ("fixed", "joint"):
        rule = plan[key]
        changes, calls, threshold = rule["changes"], rule["calls"], rule["threshold"]
        require(
            rule["rows"] == TUNE and count(calls, TUNE) and count(changes, calls),
            f"{key} calibration counts",
        )
        if changes:
            require(type(threshold) is float and 0 <= threshold < math.inf, f"{key} threshold")
        else:
            require(calls == 0 and threshold is None, f"{key} empty gate")
    if best["joint"]["local_strength"] == 0:
        require(plan["joint"]["threshold"] is None, "Pooled fit requested calls")


def check_lock(folder, report):
    path = folder / "lock.json"
    require(scope.digest(path) == report["lock"] == LOCK, "Speech lock digest")
    plan = scope.read_json(path)
    basis = plan["basis"]
    code = scope.source_hash(
        ROOT / "forwarding",
        "speech_study.py speech_stats.py speech_protocol.md learning.py "
        "vote.py budget.py minds.py speech_capture.py ../hive/live_check.py",
    )
    require(basis["code"] == code, "Speech source changed")
    upstream = basis["upstream"]
    require(upstream["model"] == "7ae557604adf67be50417f59c2c2f167def9a775", "Checkpoint")
    fit = scope.source_hash(
        ROOT / "scope",
        "protocol.md decision.md split.json analysis.py "
        "capture.py data.py edits.py fit.py gate.py reuse.py selection.py study.py",
    )
    capture = scope.source_hash(
        ROOT,
        "scope/data.py scope/capture.py direct/run.py hive/extract.py "
        "hive/online_data.py routing/collect.py",
    )
    require((upstream["code"], upstream["capture"]) == (fit, capture), "Upstream code changed")
    require(set(basis["inputs"]) == {"fit", "tune"}, "Training inputs")
    stamps = [*basis["inputs"].values(), basis["state"], report["test_features"]]
    require(
        len(set(stamps)) == 4 and all(re.fullmatch("[a-f0-9]{64}", h) for h in stamps),
        "Cache digests",
    )
    require(plan["restored"] is True and plan["route_device"] in ("cpu", "cuda"), "Restoration")
    n = plan["n_sources"]
    require(
        n == 14 == len(plan["order"]) and plan["order"] == sorted(set(plan["order"])),
        "Locale order",
    )
    require(0 < plan["early"] < FIT and plan["early"] + plan["late"] == FIT, "Fit split")
    check_grid(plan)
    return plan, check_history(plan["history"], n)


def check_locale(row, plan, routes, locale):
    require(set(row) == {"rows", "calls", "correct"}, "Locale fields")
    n, calls, hits = row["rows"], row["calls"], row["correct"]
    require(count(n, HOLD) and n >= MIN_LOCALE, "Locale size")
    for data, fields in ((calls, CALLS), (hits, METHODS)):
        require(
            set(data) == set(fields) and all(count(v, n) for v in data.values()),
            "Locale method counts",
        )
    # Identical active patches on this locale imply identical predictions.
    active = {}
    for name, choices in routes.items():
        require(calls[name] == (n if choices[locale] == "call" else 0), f"{name} placement calls")
        patches = tuple(
            i for i, k in enumerate(choices) if k == "write" or (i == locale and k == "call")
        )
        require(
            active.setdefault(patches, hits[name]) == hits[name], "Same patches, different counts"
        )
    require(calls["always"] == n and calls["random"] == calls["selective"], "Locale call budgets")
    for key in ("selective", "random"):
        require(
            abs(hits[key] - hits["shared"]) <= calls[key]
            and abs(hits[key] - hits["always"]) <= n - calls[key],
            "Selective counts",
        )
    require(abs(hits["joint"] - hits["joint_always"]) <= n - calls["joint"], "Joint counts")
    if plan["chosen"]["pooled_tuned"]["penalty"] == 0.005:
        require(hits["shared"] == hits["pooled_tuned"], "Shared fit identity")
    if plan["chosen"]["joint"]["local_strength"] == 0:
        require(hits["joint"] == hits["pooled_tuned"] == hits["joint_always"], "Pooled identity")
    for key, method in (("fixed", "selective"), ("joint", "joint")):
        if plan[key]["threshold"] is None:
            require(not calls[method], "Empty gate made calls")


def sum_law(counts):
    """Distribution of the sum of n draws with replacement from a histogram of n clusters."""
    n = sum(counts.values())
    term = {x: c / n for x, c in counts.items()}
    mass = {0: 1.0}
    while n:
        if n % 2:
            mass = scope.convolve(mass, term)
        n //= 2
        if n:
            term = scope.convolve(term, term)
    require(abs(sum(mass.values()) - 1) < 1e-8, "Bootstrap mass")
    return mass


def check_interval(nets, sizes, low, high):
    """Bound each percentile using the two marginal laws, allowing dependent sums.

    At most 1e-5 of sampled row totals exceed the upper bound. A tolerance of
    0.01 on percentile rank covers six Monte Carlo standard errors at 10,000 draws.
    """
    require(type(low) is float and type(high) is float and -1 <= low <= high <= 1, "Interval")
    totals = sum_law(sizes)
    probability = 0.0
    for upper in sorted(totals):
        probability += totals[upper]
        if probability >= 1 - 1e-5:
            break
    lower = min(sizes) * sum(sizes.values())
    mass = sum_law(nets)
    for endpoint, q in ((low, 0.025), (high, 0.975)):
        left, right = sorted((endpoint * lower, endpoint * upper))
        below = sum(p for x, p in mass.items() if x < left - 1e-8)
        through = sum(p for x, p in mass.items() if x <= right + 1e-8)
        require(below <= q + 0.01001 and through >= q - 0.01001, "Bootstrap percentile")


def check_pair(pair, a, b, locales, groups):
    require(
        set(pair) == {"fixed", "broken", "disagree", "change", "low", "high", "clusters"},
        "Comparison fields",
    )
    n = sum(row["rows"] for row in locales)
    minimum = maximum = net = total_a = 0
    for row in locales:
        x, y = row["correct"][a], row["correct"][b]
        minimum += max(x - y, 0)
        maximum += min(x, row["rows"] - y)
        net += x - y
        total_a += x
    fixed, broken, different = (pair[k] for k in ("fixed", "broken", "disagree"))
    require(all(count(v, n) for v in (fixed, broken, different)), "Paired counts")
    require(minimum <= fixed <= maximum and fixed - broken == net, "Paired accuracy")
    require(fixed + broken <= different <= n - total_a + fixed, "Disagreements")
    same(pair["change"], net / n, "Accuracy difference")
    sizes, nets = Counter(), Counter()
    positive = negative = cancellation = 0
    previous = (0, 0)
    for size, delta, freq in pair["clusters"]:
        require(
            all(type(x) is int for x in (size, delta, freq))
            and 0 < freq <= groups
            and 0 < size <= n
            and abs(delta) <= size
            and previous < (size, delta),
            "Invalid cluster bin",
        )
        previous = size, delta
        sizes[size] += freq
        nets[delta] += freq
        positive += freq * max(delta, 0)
        negative += freq * max(-delta, 0)
        cancellation += freq * ((size - abs(delta)) // 2)
    require(
        sum(sizes.values()) == groups and sum(s * c for s, c in sizes.items()) == n,
        "Cluster denominators",
    )
    require(0 <= fixed - positive == broken - negative <= cancellation, "Cluster net and repairs")
    if all(delta * n == size * net for size, delta, _ in pair["clusters"]):
        same([pair["low"], pair["high"]], [net / n] * 2, "Constant cluster effect")
    check_interval(nets, sizes, pair["low"], pair["high"])
    return sizes


def check_identities(pairs, routes, rows):
    if routes["self"] == routes["initial"]:
        require(pairs["self_minus_initial"]["disagree"] == 0, "Unchanged policy")
        forward, reverse = pairs["self_minus_write"], pairs["write_minus_initial"]
        for k, opposite in (("fixed", "broken"), ("broken", "fixed"), ("disagree", "disagree")):
            require(forward[k] == reverse[opposite], "Reversed placement comparison")
        # Reversing the bins can change the order used by a finite bootstrap.
        flipped = sorted([size, -delta, freq] for size, delta, freq in forward["clusters"])
        same(reverse["clusters"], flipped, "Reversed placement clusters")
    # The shuffled and selective masks have equal size within each locale.
    # Their predictions can only differ where always and shared differ.
    possible = 0
    for row in rows:
        calls = row["calls"]["selective"]
        possible += 2 * min(calls, row["rows"] - calls)
    require(
        pairs["selective_minus_random"]["disagree"]
        <= min(possible, pairs["always_minus_shared"]["disagree"]),
        "Matched call disagreements",
    )


def goals(pairs, calls, n):
    def gain(name):
        return pairs[name]["change"] >= 0.01 and pairs[name]["low"] > 0

    return {
        "self_placement": gain("self_minus_write") and gain("self_minus_call"),
        "economy": 2 * calls["selective"] <= n and pairs["selective_minus_always"]["low"] >= -0.005,
        "accuracy": gain("selective_minus_shared"),
    }


def verify(folder):
    report = scope.read_json(folder / "summary.json")
    fields = (
        "lock test_features rows group_count draws seed by_locale correct calls comparisons goals"
    )
    require(set(report) == set(fields.split()), "Summary fields")
    plan, routes = check_lock(folder, report)
    same(
        [report[k] for k in ("rows", "group_count", "draws", "seed")],
        [HOLD, GROUPS, 10000, 629911],
        "Test design",
    )
    by_locale = report["by_locale"]
    require(set(by_locale) == set(plan["order"]), "Locale coverage")
    rows = [by_locale[k] for k in plan["order"]]
    for i, data in enumerate(rows):
        check_locale(data, plan, routes, i)
    require(sum(r["rows"] for r in rows) == HOLD, "Locale total")
    for field, methods in (("correct", METHODS), ("calls", CALLS)):
        same(report[field], {k: sum(r[field][k] for r in rows) for k in methods}, field)
    pairs = report["comparisons"]
    expected = {f"{a}_minus_{b}": (a, b) for a, keys in PAIRS.items() for b in keys}
    require(set(pairs) == set(expected), "Comparison coverage")
    sizes = None
    for key, (a, b) in expected.items():
        current = check_pair(pairs[key], a, b, rows, GROUPS)
        require(sizes is None or sizes == current, f"{key} cluster sizes")
        sizes = current
    check_identities(pairs, routes, rows)
    full = pairs["always_minus_shared"]
    used = pairs["selective_minus_shared"]
    skipped = pairs["selective_minus_always"]
    for k, opposite in (("fixed", "broken"), ("broken", "fixed"), ("disagree", "disagree")):
        require(full[k] == used[k] + skipped[opposite], f"Selective partition of {k}")
    calls = report["calls"]
    require(
        used["disagree"] <= calls["selective"] <= HOLD - skipped["disagree"],
        "Selective decision counts",
    )
    require(
        pairs["joint_minus_joint_always"]["disagree"] <= HOLD - calls["joint"],
        "Joint decision counts",
    )
    same(report["goals"], goals(pairs, calls, HOLD), "Goals")
    return report


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--results", type=Path, default=ROOT / "results" / "speech")
    try:
        result = verify(cli.parse_args().results)
    except (OSError, ValueError, KeyError, TypeError, IndexError, OverflowError) as error:
        cli.exit(1, f"Audit failed: {error}\n")
    print(
        f"Verified aggregate consistency across {result['rows']} requests and "
        f"{result['group_count']} recording groups. "
        f"The vote policy scored {result['correct']['self']} correct. "
        f"The selective rule made {result['calls']['selective']} calls and "
        f"got {result['correct']['selective']} correct."
    )
    achieved = result["goals"]
    print(
        f"Self-placement goal {achieved['self_placement']}, economy goal {achieved['economy']}, "
        f"accuracy goal {achieved['accuracy']}. Checked votes and interval plausibility."
    )
    print("No transcripts, model inference or individual test predictions were used.")
