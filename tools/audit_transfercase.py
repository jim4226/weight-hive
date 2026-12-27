"""Check the published HINT3 selection and aggregate results using Python alone.

The archive omits requests and predictions. It supports consistency checks on
paired counts, but cannot reproduce the bootstrap, per-intent scores or model fit.
"""

import argparse
import hashlib
import json
from pathlib import Path
from statistics import fmean


ROOT = Path(__file__).resolve().parents[1]
BOTS = ("curekart", "powerplay11", "sofmattress")
METHODS = ("base", "ordinary", "reweighted", "shared", "nearest", "gated_shared",
           "specialist", "policy")
ACTIONS = ("base", "shared", "specialist")
PENALTIES = (3, 1, 0.3, 0.1, 0.03, 0.01, 0.003, 0.001)
MARGINS = (0.75, 0.5, 0.25, 0, -0.25)
COUNTS = dict(base=[238, 191, 128], write=[227, 164, 116], pilot=[116, 85, 61])
TEST = (434, 304, 241)
PAIRS = (
    ("specialist", "shared"), ("specialist", "ordinary"), ("specialist", "reweighted"),
    ("policy", "shared"), ("policy", "base"), ("policy", "nearest"),
    ("specialist", "gated_shared"),
)
SOURCES = (
    "transfercase/data.py", "transfercase/policy.py", "transfercase/capture.py",
    "transfercase/metrics.py", "transfercase/study.py", "transfercase/protocol.md",
    "direct/run.py", "hive/extract.py", "hive/intent_data.py", "hive/online_data.py",
    "routing/collect.py", "routing/policy.py",
)
LOCK_SHA = "a532c6f6dc1c64d3ba305bc25bbc4fa4975a2294d2b9bea00e70d7ba5a16a4df"
# Also protect quantities that cannot be reconstructed, including interval endpoints.
RESULT_JSON_SHA = "c78c5ba3930f8c1234f9f469680bd9d03244a8000c51cf080436d95c019711d2"


def require(ok, message):
    if not ok:
        raise ValueError(message)


def unique(pairs):
    data = dict(pairs)
    require(len(data) == len(pairs), "Duplicate JSON key")
    return data


def count(n, maximum, where):
    require(type(n) is int and 0 <= n <= maximum, f"{where} invalid count")
    return n


def rate(x, where, low=0):
    require(type(x) in (int, float) and low <= x <= 1, f"{where} invalid rate")
    return x


def match(actual, expected, where):
    require(type(actual) in (int, float) and abs(actual - expected) < 1e-12, f"{where} mismatch")


def choose(options, scores):
    """Keep the first maximum, including ties between the two shared fits."""
    require(type(scores) is list and len(scores) == len(options), "Pilot grid shape")
    return max(zip(options, scores), key=lambda pair: rate(pair[1], "pilot grid"))[0]


def verify_selection(lock):
    require(lock["counts"] == COUNTS, "Training partition changed")
    grid = lock["grid"]
    pilot = lock["pilot"]
    for method in ("base", "ordinary", "reweighted", "specialist"):
        curve = grid["margins" if method == "specialist" else method]
        match(max(curve), pilot["methods"][method]["equal_business"], f"pilot {method} optimum")
    refits = ("ordinary", "reweighted")
    kind = choose(refits, [max(grid[k]) for k in refits])
    other = next(k for k in refits if k != kind)
    rows = grid["actions"]
    require(len(rows) == len(BOTS), "Pilot action rows")
    for bot, row in zip(BOTS, rows):
        for k, value in zip(ACTIONS, row, strict=True):
            match(value, pilot["by_focus"][bot][k]["equal_business"], f"{bot} {k} pilot")
    expected = dict(
        base_penalty=choose(PENALTIES, grid["base"]),
        shared_kind=kind,
        penalty=choose(PENALTIES, grid[kind]),
        alternative_penalty=choose(PENALTIES, grid[other]),
        margin=choose(MARGINS, grid["margins"]),
        actions=[choose(ACTIONS, row) for row in rows],
        fixed_action=choose(ACTIONS, [fmean(col) for col in zip(*rows)]),
    )
    require(lock["selected"] == expected, "Selected settings disagree with pilot")
    return expected


def recover(row, sizes, focus, where):
    """Recover three integer hit counts from the own count, total and macro mean."""
    own = count(row["target_correct"], sizes[focus], where)
    rest = count(row["correct"], sum(sizes), where) - own
    mean = rate(row["equal_business"], where)
    j, k = [i for i in range(3) if i != focus]
    # The two remaining denominators differ. Solve x/n_j + (rest-x)/n_k = rhs.
    rhs = 3 * mean - own / sizes[focus]
    x = round((rhs - rest / sizes[k]) / (1 / sizes[j] - 1 / sizes[k]))
    hits = [0, 0, 0]
    hits[focus], hits[j], hits[k] = own, count(x, sizes[j], where), count(rest - x, sizes[k], where)
    match(mean, fmean(a / n for a, n in zip(hits, sizes)), f"{where} equal_business")
    return hits


def changes(row, before, after, sizes, where):
    """Bound flips within each business even when individual pairings are absent."""
    fixed = count(row["fixed"], sum(sizes), where)
    broken = count(row["broken"], sum(sizes), where)
    require(count(row["correct"], sum(sizes), where) == sum(after) == sum(before) + fixed - broken,
            f"{where} change totals")
    minimum = sum(max(0, b - a) for a, b in zip(before, after))
    maximum = sum(min(n - a, b) for n, a, b in zip(sizes, before, after))
    require(minimum <= fixed <= maximum, f"{where} impossible paired counts")


def check_gate(row, hits, sizes, i, bot):
    n = sum(sizes)
    calls = count(row["calls"], n, bot)
    outside = count(row["calls_on_other"], n - sizes[i], bot)
    inside = count(calls - outside, sizes[i], bot)
    match(row["call_rate"], calls / n, f"{bot} call rate")
    base, spec, gated = (hits[k] for k in ("base", "specialist", "gated_shared"))
    s, g, u = (row[k] for k in ("specialist", "gated_shared", "shared"))
    others = [j for j in range(3) if j != i]
    # A narrow classifier cannot be right on a call from another business.
    require(all(spec[j] <= min(base[j], gated[j]) for j in others), f"{bot} out-of-scope gain")
    lost = sum(base[j] - spec[j] for j in others)
    require(lost <= outside <= sum(sizes[j] - spec[j] for j in others), f"{bot} outside calls")
    require(lost <= s["broken"] and s["fixed"] <= min(sizes[i] - base[i], spec[i])
            and s["fixed"] + s["broken"] - lost <= inside, f"{bot} specialist calls")
    require(g["fixed"] + g["broken"] <= calls and abs(gated[i] - base[i]) <= inside
            and sum(gated[j] - spec[j] for j in others) <= outside, f"{bot} gated calls")
    # Shared and gated shared can differ only on the uncalled requests.
    remaining = {k: u[k] - g[k] for k in ("fixed", "broken")}
    changes(dict(remaining, correct=u["correct"]), gated, hits["shared"], sizes, bot)
    require(sum(remaining.values()) <= n - calls, f"{bot} uncalled changes")
    return remaining


def tradeoff(row, hits, sizes, i, bot):
    delta = [(a - b) / n for a, b, n in zip(hits["specialist"], hits["shared"], sizes)]
    own = delta.pop(i)
    other = fmean(delta)
    record = row["specialist_minus_shared"]
    match(record["target"], own, f"{bot} source delta")
    match(record["other"], other, f"{bot} other delta")
    tie = -other / (own - other) if own != other else None
    if tie is not None and 0 <= tie <= 1:
        match(record["tie_share"], tie, f"{bot} traffic threshold")
    else:
        require(record["tie_share"] is None, f"{bot} no unique traffic threshold")


def verify_report(report, choice, sizes, intents):
    n = sum(sizes)
    for field, value in (("requests", n), ("decisions", 3 * n), ("intents", intents)):
        require(count(report[field], value, field) == value, f"Unexpected {field}")
    methods, batches = report["methods"], report["by_focus"]
    require(set(methods) == set(METHODS) and set(batches) == set(BOTS), "Unexpected study arms")
    rows = [batches[name] for name in BOTS]
    base = [r["base"]["target_correct"] for r in rows]
    cells = {k: [] for k in METHODS}
    uncalled = []
    for i, (bot, row) in enumerate(zip(BOTS, rows)):
        require(count(row["target_requests"], n, bot) == sizes[i], f"{bot} request count")
        hits = {k: recover(row[k], sizes, i, f"{bot} {k}") for k in METHODS}
        require(hits["base"] == base and row["base"]["fixed"] == row["base"]["broken"] == 0,
                f"{bot} changed base")
        require(row["shared"] == row[choice["shared_kind"]], f"{bot} shared fit")
        require(row["policy"] == row[choice["actions"][i]], f"{bot} policy action")
        for k in METHODS:
            changes(row[k], base, hits[k], sizes, f"{bot} {k}")
            cells[k].extend(hits[k])
        tradeoff(row, hits, sizes, i, bot)
        uncalled.append(check_gate(row, hits, sizes, i, bot))

    require(methods["shared"] == methods[choice["shared_kind"]], "Shared fit summary")
    scores = {}
    for k, counts in cells.items():
        result = methods[k]
        for field in ("correct", "fixed", "broken"):
            require(count(result[field], 3 * n, k) == sum(r[k][field] for r in rows),
                    f"{k} {field} total")
        # Rows are continuations and columns are incoming businesses. Their
        # diagonal is source traffic. Each of the nine cells gets one vote.
        ratios = [a / b for a, b in zip(counts, sizes * 3)]
        scores[k] = fmean(ratios)
        match(result["equal_business"], scores[k], f"{k} equal_business")
        match(result["target"], fmean(ratios[::4]), f"{k} target")
        match(result["other"], fmean(x for j, x in enumerate(ratios) if j % 4), f"{k} other")
        match(result["pooled"], sum(counts) / (3 * n), f"{k} pooled")
        rate(result["equal_intent"], f"{k} equal_intent")
    pair = report["specialist_vs_shared"]
    changes(pair, cells["shared"], cells["specialist"], sizes * 3, "specialist vs shared")
    # On uncalled cases the specialist keeps base. Its gains there are shared losses.
    called = dict(correct=pair["correct"], fixed=pair["fixed"] - sum(r["broken"] for r in uncalled),
                  broken=pair["broken"] - sum(r["fixed"] for r in uncalled))
    changes(called, cells["gated_shared"], cells["specialist"], sizes * 3, "called pairs")
    require(called["fixed"] + called["broken"] <= sum(r["calls"] for r in rows),
            "More changed pairs than calls")
    return scores


def passed(difference, lower):
    return difference >= 0.01 and lower > 0


def verify_comparisons(report, scores, kind):
    comparisons = report["comparisons"]
    require(set(comparisons) == {f"{a}_minus_{b}" for a, b in PAIRS}, "Comparison list")
    for a, b in PAIRS:
        key = f"{a}_minus_{b}"
        pair = comparisons[key]
        match(pair["difference"], scores[a] - scores[b], key)
        require(rate(pair["lower"], key, -1) <= rate(pair["upper"], key, -1), f"{key} interval")
    primary = comparisons["specialist_minus_shared"]
    require(primary == comparisons[f"specialist_minus_{kind}"], "Shared comparison changed")
    decision = passed(scores["specialist"] - scores["shared"], primary["lower"])
    require(report["specialist_advantage"] is decision, "Incorrect primary decision")


def verify(folder):
    raw = (folder / "selection.json").read_bytes()
    lock = json.loads(raw, object_pairs_hook=unique)
    report = json.loads((folder / "results.json").read_bytes(), object_pairs_hook=unique)
    require(hashlib.sha256(raw).hexdigest() == report["lock"] == LOCK_SHA, "Selection lock mismatch")
    source = hashlib.sha256()
    for file in SOURCES:
        source.update((ROOT / file).read_text(encoding="utf8").encode())
    require(source.hexdigest() == lock["source"]["code"], "Study source or protocol changed")
    choice = verify_selection(lock)
    verify_report(lock["pilot"], choice, COUNTS["pilot"], 92)
    scores = verify_report(report, choice, TEST, 95)
    verify_comparisons(report, scores, choice["shared_kind"])
    # A final integrity check covers even internally consistent edits to public inputs.
    canonical = json.dumps(report, sort_keys=True, separators=(",", ":"), allow_nan=False)
    require(hashlib.sha256(canonical.encode()).hexdigest() == RESULT_JSON_SHA,
            "Result differs from the published archive")
    return report


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--results", type=Path, default=ROOT / "transfercase",
                     help="Directory containing the published selection.json and results.json")
    try:
        result = verify(cli.parse_args().results)
    except (OSError, ValueError, KeyError, TypeError, OverflowError) as error:
        cli.exit(1, f"Audit failed: {error}\n")
    primary = result["comparisons"]["specialist_minus_shared"]
    print(f"HINT3 verified {result['requests']} requests and {result['decisions']} decisions.")
    print(f"Equal business weights gave {result['methods']['specialist']['equal_business']:.2%} "
          f"for specialist and {result['methods']['shared']['equal_business']:.2%} for shared "
          f"({primary['difference'] * 100:+.2f} pp). "
          f"Specialist advantage criterion {'met' if result['specialist_advantage'] else 'missed'}.")
    print("Paired counts were checked for consistency. Bootstrap intervals and per-intent "
          "scores were not recomputed.")
