"""Audit the published reader study from three aggregate JSON records and the source tree.

This checks recorded decisions and identities. It does not recover individual
ratings, run a model, reproduce its fits, or replay the original Monte Carlo draws.
"""

import argparse
from collections import Counter, defaultdict
from fractions import Fraction
from functools import lru_cache
import hashlib
from itertools import combinations
import json
import math
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[1]
# Raw byte digests. The decision record precedes evaluation. Result pins provide
# integrity for fields such as per-reader macro scores that cannot be reconstructed.
ARCHIVE = {
    "lock.json": "18182c088c2ce64e1f2b8c455086f57c4d72a9e6a0e5ff85d9b1a6cb2a4e4f8f",
    "summary.json": "ce96c10c0438a70f8639b0b58a3eca649c2e629d09de12cf2297c36d1d1858a0",
    "physical.json": "401ece9de2ae125d9059c99bd24b42a72b7b3ffb0351819f24ed622577f8ec99",
}
SPLITS = {
    "fit": (22460, 71890),
    "feedback": (12613, 40559),
    "tune": (5097, 16396),
    "test": (10199, 32710),
}
COMMENTS, ROWS = SPLITS["test"]
TUNE, READERS, CLASSES = SPLITS["tune"][1], 67, 28
DRAWS, SEED = 10000, 943715
CAPS = ("4", "16", "64", "256", "full")
HEAD = (0.25, 1.0, 4.0, 16.0)
BIAS = (0.5, 2.0, 8.0, 32.0, 128.0)
MATRIX = (0.1, 0.5, 2.0, 8.0, 32.0)
COMMON = (1.0, 4.0, 16.0, 64.0, 256.0)
METHODS = (
    "base write blind refit refit_table wrong_reader local local_table table all "
    "enabled common gated_common constant"
)
SLICES = ("unanimous", "split")
BLIND = ("base", "write", "blind", "refit")
PAIRS = {
    "enabled": "blind table common gated_common constant local base refit refit_table all wrong_reader",
    "all": "common table",
    "local": "local_table base",
    "table": "blind",
    "write": "base",
    "blind": "base",
    "refit": "base",
    "refit_table": "refit table",
}
HISTORY = {"table": "blind", "enabled": "blind table", "all": "blind table"}
CORE = "fixed broken change groups low high"
EXTRA = " different readers_up readers_down omit_one_low omit_one_high"


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def fields(row, names, where):
    expected = names.split() if isinstance(names, str) else names
    require(type(row) is dict and set(row) == set(expected), f"{where} fields")


def same(actual, expected, where):
    # Keep JSON booleans distinct from counts, including in nested structures.
    def canonical(x):
        return json.dumps(x, sort_keys=True, allow_nan=False)
    require(canonical(actual) == canonical(expected), f"{where} differs")


def count(n, limit, where, minimum=0):
    require(type(n) is int and minimum <= n <= limit, f"{where} invalid count")
    return n


def real(x, where, lo=0.0, hi=math.inf):
    require(type(x) is float and math.isfinite(x) and lo <= x <= hi, f"{where} invalid number")
    return x


def unique(items):
    obj = dict(items)
    require(len(obj) == len(items), "Duplicate JSON key")
    return obj


def code_hash():
    """Recreate capture.recipe() followed by study.code(), without importing the experiment."""
    capture = hashlib.sha256()
    for name in (
        "perspective/capture.py perspective/data.py direct/run.py hive/extract.py "
        "hive/online_data.py hive/intent_data.py"
    ).split():
        capture.update((ROOT / name).read_text(encoding="utf8").encode())
    h = hashlib.sha256(capture.hexdigest().encode())
    for name in (
        "protocol.md methods.md history.md history.py certify.py model.py outcomes.py "
        "study.py physical.py ../scope/edits.py ../hive/live_check.py"
    ).split():
        h.update((ROOT / "perspective" / name).read_text(encoding="utf8").encode())
    return h.hexdigest()


def check_metric(item, n, where, extra=""):
    fields(item, "correct loss " + extra, where)
    hits = count(item["correct"], n, where)
    # A wrong top label gives the observed class probability at most one half.
    require(real(item["loss"], where) + 1e-12 >= (n - hits) * math.log(2) / n, f"{where} log loss")
    if "percentage" in extra:
        same(item["percentage"], 100 * hits / n, where + " percentage")


def metric(row):
    return {k: row[k] for k in ("correct", "loss")}


def grid(record, penalties, name):
    fields(record, "grid selected", name)
    entries = record["grid"]
    require(type(entries) is list, f"{name} grid type")
    same([r["penalty"] for r in entries], list(penalties), f"{name} penalties")
    for r in entries:
        check_metric(r, TUNE, name, "penalty")
    best = min(entries, key=lambda r: (r["loss"], -r["penalty"]))
    same(record["selected"], best, f"{name} validation selection")
    return best


def permitted(before, after, n):
    return after["loss"] < before["loss"] and after["correct"] + 0.005 * n >= before["correct"]


def enabled_validation(bias, full, enabled, readers):
    count(readers, READERS, "Enabled readers")
    if not readers:
        same(metric(enabled), metric(bias), "No enabled readers")
    else:
        # Reader-specific permissions imply a necessary aggregate condition,
        # but the individual validation counts are not in the public record.
        active = TUNE - (READERS - readers)  # At least one validation row per other reader.
        require(enabled["loss"] <= bias["loss"] + 1e-12
                and enabled["correct"] + active * 0.005 >= bias["correct"], "Reader permissions")
        if readers == READERS:
            same(metric(enabled), metric(full), "Every reader enabled")


def contrasts(plan):
    return {f"{a}_minus_{b}": (a, b) for a, names in plan.items() for b in names.split()}


def check_training_history(lock):
    history, main = lock["history"], lock["main"]
    fields(history, "rows bias_penalty matrix_penalty blind prefixes", "Training history")
    same(history["rows"], TUNE, "Validation history rows")
    frozen = lock["write" if lock["installed"] else "base"]["selected"]
    check_metric(history["blind"], TUNE, "Validation blind", "percentage")
    same(metric(history["blind"]), metric(frozen), "Validation blind endpoint")
    table = main["bias"]["selected"]
    matrix = main["matrix"]["selected"]
    same(history["bias_penalty"], table["penalty"], "History offset penalty")
    same(history["matrix_penalty"], matrix["penalty"], "History matrix penalty")
    fields(history["prefixes"], CAPS, "Validation caps")
    # Total used at cap c is sum_g min(n_g, c). Its integer increments never
    # increase, and every reader contributes at least one feedback example.
    last, used, slope = 1, READERS, READERS
    for key in CAPS:
        part = history["prefixes"][key]
        fields(part, "feedback_rows enabled_readers methods comparisons", "Validation prefix")
        current = SPLITS["feedback"][0] if key == "full" else int(key)
        n = count(part["feedback_rows"], SPLITS["feedback"][1], "History usage", used)
        width = current - last
        require(n - used <= slope * width, "Nested history counts")
        slope, last, used = (n - used) // width, current, n
        m = part["methods"]
        fields(m, "table all enabled", "Validation methods")
        for name, report in m.items():
            check_metric(report, TUNE, key + name, "percentage")
        enabled_validation(m["table"], m["all"], m["enabled"], part["enabled_readers"])
        scores = dict(m, blind=history["blind"])
        expected = {
            name: {"change": (scores[a]["correct"] - scores[b]["correct"]) / TUNE}
            for name, (a, b) in contrasts(HISTORY).items()
        }
        same(part["comparisons"], expected, "Validation history comparisons")
    full = history["prefixes"]["full"]
    same(used, SPLITS["feedback"][1], "Full feedback history")
    same(full["enabled_readers"], main["enabled"], "Full enabled readers")
    for arm, source in (("table", table), ("all", matrix), ("enabled", main["validation"])):
        same(metric(full["methods"][arm]), metric(source), f"Full validation {arm}")


def check_lock(lock):
    fields(lock, "code split dimensions features parameters base write installed patch "
                 "main local history refit refit_bias", "Decision record")
    same(lock["code"], code_hash(), "Reader source or protocol")
    same(lock["dimensions"], dict(classes=CLASSES, readers=READERS), "Study dimensions")
    fields(lock["split"], SPLITS, "Study partitions")
    fields(lock["features"], "fit feedback tune", "Historical feature digests")
    for name, (texts, rows) in SPLITS.items():
        part = lock["split"][name]
        fields(part, "texts rows signature", name)
        same([part["texts"], part["rows"]], [texts, rows], name + " split")
    patch = lock["patch"]
    fields(patch, "rank width frobenius", "Proposed patch")
    same(patch["width"], 1024, "Edit coordinates")
    count(patch["rank"], CLASSES - 1, "Centered patch rank", 1)
    require(real(patch["frobenius"], "Patch norm") > 0, "Zero patch")
    before = grid(lock["base"], HEAD, "Initial head")
    after = grid(lock["write"], HEAD + (64.0,), "Proposed update")
    same(lock["installed"], permitted(before, after, TUNE), "Installation permission")
    grid(lock["refit"], HEAD, "Refit")
    grid(lock["refit_bias"], BIAS, "Refit offsets")
    for name in ("main", "local"):
        arm = lock[name]
        fields(arm, "bias matrix enabled validation" + (" common" if name == "main" else ""), name)
        bias = grid(arm["bias"], BIAS, name + " offsets")
        full = grid(arm["matrix"], MATRIX, name + " matrices")
        check_metric(arm["validation"], TUNE, name)
        enabled_validation(bias, full, arm["validation"], arm["enabled"])
    grid(lock["main"]["common"], COMMON, "Common matrix")
    if not lock["installed"]:
        same(lock["local"], {k: v for k, v in lock["main"].items() if k != "common"},
             "Rejected update local control")
    check_training_history(lock)


def convolution(a, b):
    out = defaultdict(float)
    for i, x in a.items():
        for j, y in b.items():
            out[i + j] += x * y
    return {i: p for i, p in out.items() if p > 1e-15}


def sum_law(histogram):
    """Marginal distribution for the sum of as many draws as there are comments."""
    n = sum(histogram.values())
    term = {x: freq / n for x, freq in histogram.items()}
    law = {0: 1.0}
    while n:
        if n & 1:
            law = convolution(law, term)
        n //= 2
        if n:
            term = convolution(term, term)
    require(abs(sum(law.values()) - 1) < 1e-7, "Lost bootstrap probability mass")
    return law


@lru_cache(maxsize=4)
def denominator_bounds(bins):
    mass = sum_law(dict(bins))

    def edge(values):
        cumulative = 0.0
        for x in values:
            cumulative += mass[x]
            if cumulative > 1e-5:
                return x
        raise ValueError("Missing bootstrap denominator mass")

    return edge(sorted(mass)), edge(sorted(mass, reverse=True))


def check_interval(pair, sizes, nets):
    """Check possible percentile ranks without assuming independence of net and size.

    The two marginal laws bound P(net / size <= x) by requiring a sampled
    denominator in a high-probability interval. Each tail costs at most 1e-5.
    Allow 0.01 in percentile rank for the 10,000 random draws, ties and rounding.
    """
    low = real(pair["low"], "Lower percentile", -1, 1)
    high = real(pair["high"], "Upper percentile", low, 1)
    lower, upper = denominator_bounds(tuple(sorted(sizes.items())))
    law = sum_law(nets)
    effects = [d / s for s, d, _ in pair["groups"]]
    require(min(effects) <= low <= high <= max(effects), "Percentile outside comment effects")
    for x, q in ((low, 0.025), (high, 0.975)):
        a, b = sorted((x * lower, x * upper))
        below = sum(p for k, p in law.items() if k < a - 1e-8)
        through = sum(p for k, p in law.items() if k <= b + 1e-8)
        require(below <= q + 0.010021 and through >= q - 0.010021, "Implausible percentile")


def check_reader_effects(pair, a, b):
    up = count(pair["readers_up"], min(pair["fixed"], READERS), "Readers gaining")
    down = count(pair["readers_down"], min(pair["broken"], READERS - up), "Readers losing")
    low = real(pair["omit_one_low"], "Leave-one-reader low", -1, 1)
    high = real(pair["omit_one_high"], "Leave-one-reader high", low, 1)
    change = pair["change"]
    # The complete rate is a weighted mean of the leave-one-out rates.
    require(low <= change <= high, "Leave-one-reader range")
    if not up and not down:
        require(low == high == 0 and a["macro"] == b["macro"], "Unchanged reader counts")
    elif not up:
        require(change < 0 and a["macro"] < b["macro"], "No reader gained")
    elif not down:
        require(change > 0 and a["macro"] > b["macro"], "No reader lost")
    for endpoint in (low, high):
        # Each reader can contribute at most once per comment. The endpoint
        # must admit an integer denominator and a feasible omitted net count.
        frac = Fraction(endpoint).limit_denominator(ROWS - 1)
        require(abs(float(frac) - endpoint) < 1e-14, "Nonintegral leave-one-reader rate")
        p, q = frac.numerator, frac.denominator
        for k in range((ROWS - COMMENTS + q - 1) // q, (ROWS - 1) // q + 1):
            omitted = ROWS - q * k
            d = pair["fixed"] - pair["broken"] - p * k
            if (-pair["broken"] <= d <= pair["fixed"] and abs(d) <= omitted
                    and (d <= 0 or up) and (d >= 0 or down)):
                break
        else:
            raise ValueError("Impossible leave-one-reader endpoint")


def check_pair(pair, first, second, *, main=False, blind=False):
    fields(pair, CORE + (EXTRA if main else ""), "Paired comparison")
    a, b = first["correct"], second["correct"]
    fixed = count(pair["fixed"], min(a, ROWS - b), "Repairs")
    broken = count(pair["broken"], min(b, ROWS - a), "Regressions")
    require(fixed - broken == a - b, "Net gain and method counts")
    same(pair["change"], (a - b) / ROWS, "Paired difference")
    if main:
        count(pair["different"], ROWS - a + fixed, "Changed labels", fixed + broken)
        require(fixed >= sum(max(0, first[k] - second[k]) for k in SLICES), "Stratum repairs")
        check_reader_effects(pair, first, second)

    sizes, nets = Counter(), Counter()
    positive = negative = capacity = affected = 0
    last = (0, 0)
    groups = pair["groups"]
    require(type(groups) is list and 0 < len(groups) <= COMMENTS, "Comment histogram")
    for row in groups:
        require(type(row) is list and len(row) == 3, "Comment bin shape")
        s, d, freq = row
        count(s, READERS, "Comment size", 2)
        count(d, s, "Comment net", -s)
        count(freq, COMMENTS, "Comment bin frequency", 1)
        require(last < (s, d), "Duplicated or unsorted comment bins")
        last = (s, d)
        sizes[s] += freq
        nets[d] += freq
        positive += max(d, 0) * freq
        negative += max(-d, 0) * freq
        capacity += (s - abs(d)) // 2 * freq
        if d:
            affected += s * freq
    require(sum(sizes.values()) == COMMENTS and sum(s * c for s, c in sizes.items()) == ROWS,
            "Comment histogram totals")
    require(0 <= fixed - positive == broken - negative <= capacity, "Comment repairs and cancellations")
    if blind:
        require(pair["different"] >= affected, "Reader-blind change must cover the whole comment")
    if all(d * ROWS == (a - b) * s for s, d, _ in groups):
        same([pair["low"], pair["high"]], [pair["change"]] * 2, "Constant comment effect")
    else:
        check_interval(pair, sizes, nets)
    return sizes


def check_triangles(comparisons, contrasts):
    """Check overlapping comparisons on the same cohort, including each comment size."""
    net, records = {}, {}
    for name, (a, b) in contrasts.items():
        pair = comparisons[name]
        by_size = Counter()
        for s, delta, freq in pair["groups"]:
            by_size[s] += delta * freq
        net[a, b], net[b, a] = by_size, {s: -d for s, d in by_size.items()}
        records[a, b] = records[b, a] = pair
    for a, b, c in combinations(sorted({x for x, _ in records}), 3):
        edges = ((a, b), (b, c), (c, a))
        if not all(k in records for k in edges):
            continue
        for size in net[a, b]:
            require(sum(net[k][size] for k in edges) == 0, "Inconsistent net by comment size")
        # At most two of three binary correctness flags can differ pairwise.
        pairs = [records[k] for k in edges]
        dist = [p["fixed"] + p["broken"] for p in pairs]
        require(2 * max(dist) <= sum(dist) <= 2 * ROWS, "Inconsistent paired correctness")
        if "different" in pairs[0]:
            changes = [p["different"] for p in pairs]
            require(2 * max(changes) <= sum(changes), "Inconsistent label differences")


def check_history(report, plan, sizes):
    hist = report["history"]
    fields(hist, "rows comments seed draws blind prefixes", "Held-out history")
    for key in ("rows", "comments", "seed", "draws"):
        same(hist[key], report[key], "History " + key)
    check_metric(hist["blind"], ROWS, "History blind", "percentage")
    same(metric(hist["blind"]), metric(report["methods"]["blind"]), "History blind result")
    fields(hist["prefixes"], CAPS, "History caps")
    expected = contrasts(HISTORY)
    for cap in CAPS:
        entry = hist["prefixes"][cap]
        fields(entry, "methods comparisons", cap)
        methods, comparisons = entry["methods"], entry["comparisons"]
        fields(methods, "table all enabled", "History methods")
        fields(comparisons, expected, "History comparisons")
        scores = dict(methods, blind=hist["blind"])
        for name, value in methods.items():
            check_metric(value, ROWS, cap + name, "percentage")
            if cap == "full":
                same(metric(value), metric(report["methods"][name]), f"Full test {name}")
        for key, (a, b) in expected.items():
            pair = comparisons[key]
            if cap == "full" and key in report["comparisons"]:
                original = report["comparisons"][key]
                same(pair, {k: original[k] for k in CORE.split()}, "Full history pair " + key)
            else:
                require(check_pair(pair, scores[a], scores[b]) == sizes, "History group sizes")
        check_triangles(comparisons, expected)
        for k in ("fixed", "broken"):
            require(comparisons["enabled_minus_table"][k] <= comparisons["all_minus_table"][k],
                    "History enabled changes outside all-tool changes")
        enabled = plan["history"]["prefixes"][cap]["enabled_readers"]
        if enabled in (0, READERS):
            source = "all" if enabled else "table"
            same(methods["enabled"], methods[source], f"{cap} permissions")
            same(comparisons["enabled_minus_blind"], comparisons[source + "_minus_blind"],
                 "History identical blind contrasts")
            if enabled:
                same(comparisons["enabled_minus_table"], comparisons["all_minus_table"],
                     "History every reader enabled")
            else:
                require(not comparisons["enabled_minus_table"]["fixed"], "History no enabled readers")


def check_calls(report, plan):
    calls, pairs, methods = report["calls"], report["comparisons"], report["methods"]
    fields(calls, "eligible local_eligible plain tight local", "Call policies")
    for key, row in calls.items():
        fields(row, "total unanimous split", key)
        for k in SLICES:
            count(row[k], report[k]["rows"], key)
        same(row["total"], sum(row[k] for k in SLICES), key + " calls")
    for key, arm in (("eligible", "main"), ("local_eligible", "local")):
        enabled = plan[arm]["enabled"]
        # Each reader is represented at least once, at most once per comment.
        count(calls[key]["total"], ROWS - READERS + enabled, key, enabled)
        for k in SLICES:
            part = report[k]
            n = calls[key][k]
            require(n <= enabled * part["comments"]
                    and part["rows"] - n <= (READERS - enabled) * part["comments"],
                    f"{key} inconsistent with reader permissions")
    for k in SLICES:
        e, t = calls["eligible"][k], calls["tight"][k]
        l, local = calls["local_eligible"][k], calls["local"][k]
        other = report[k]["rows"] - e
        require(t <= calls["plain"][k] <= e and local <= l, "Calls are not nested")
        for a, b, cap in (
            ("enabled", "table", t), ("local", "local_table", local),
            ("enabled", "all", other), ("constant", "table", e),
            ("gated_common", "table", e), ("gated_common", "common", other),
        ):
            require(abs(methods[a][k] - methods[b][k]) <= cap, f"{k} changes outside {a} calls")
    eligible = calls["eligible"]["total"]
    for key, cap in (
        ("enabled_minus_table", calls["tight"]["total"]),
        ("local_minus_local_table", calls["local"]["total"]),
        ("enabled_minus_all", ROWS - eligible),
        ("enabled_minus_constant", eligible),
        ("enabled_minus_gated_common", eligible),
    ):
        require(pairs[key]["different"] <= cap, f"{key} more changes than possible calls")

    # On enabled readers the full matrix replaces the table. On the others
    # the enabled method equals the table, so the second contrast is reversed.
    for key, reverse in (("fixed", "broken"), ("broken", "fixed"), ("different", "different")):
        same(pairs["all_minus_table"][key],
             pairs["enabled_minus_table"][key] + pairs["enabled_minus_all"][reverse],
             "Enabled and disabled changes")
    if eligible == 0:
        for key in ("enabled", "constant", "gated_common"):
            same(methods[key], methods["table"], "Inactive matrix result")
    if eligible == ROWS:
        same(methods["enabled"], methods["all"], "Every matrix enabled")
        same(methods["gated_common"], methods["common"], "Common matrix always enabled")
    if not calls["local_eligible"]["total"]:
        same(methods["local"], methods["local_table"], "No local matrix")
    if not plan["installed"]:
        same(calls["eligible"], calls["local_eligible"], "No shared change, same eligibility")
        same(calls["tight"], calls["local"], "No shared change, same tight calls")


def goals(report):
    pairs = report["comparisons"]
    eligible = report["calls"]["eligible"]["total"]

    def win(name, threshold):
        pair = pairs["enabled_minus_" + name]
        return pair["change"] >= threshold and pair["low"] > 0

    return dict(
        personalize=win("blind", 0.01),
        added_value=win("table", 0.0025),
        shared_edit=pairs["enabled_minus_local"]["low"] > 0,
        half_calls=eligible > 0 and 2 * report["calls"]["tight"]["total"] <= eligible,
    )


def check_methods(report, installed):
    methods, partitions = report["methods"], [report[k] for k in SLICES]
    fields(methods, METHODS, "Scored methods")
    for s in partitions:
        fields(s, "comments rows", "Agreement stratum")
        c = count(s["comments"], COMMENTS - 1, "Agreement comments", 1)
        count(s["rows"], c * READERS, "Agreement rows", 2 * c)
    same([sum(s[k] for s in partitions) for k in ("comments", "rows")], [COMMENTS, ROWS],
         "Agreement totals")
    split = report["split"]["comments"]
    ceiling = count(report["blind_ceiling"], ROWS - split, "Hindsight ceiling",
                    report["unanimous"]["rows"] + split)
    for key, item in methods.items():
        check_metric(item, ROWS, key, "macro unanimous split")
        for k in SLICES:
            count(item[k], report[k]["rows"], f"{key} {k}")
        hits = item["correct"]
        same(hits, sum(item[k] for k in SLICES), key + " agreement counts")
        macro = real(item["macro"], key + " reader macro", 0, 1)
        require(hits <= READERS * COMMENTS * macro + 1e-8
                and ROWS - hits <= READERS * COMMENTS * (1 - macro) + 1e-8, "Reader macro bounds")
        if key in BLIND:
            require(item["split"] <= ceiling - report["unanimous"]["rows"],
                    "Reader-blind score exceeds majority ceiling")
    same(methods["blind"], methods["write" if installed else "base"], "Selected blind method")
    if not installed:
        same(methods["local"], methods["enabled"], "No global change")
        same(methods["local_table"], methods["table"], "No global change, same offsets")


def check_summary(report, plan):
    fields(report, "rows readers comments draws seed blind_ceiling methods comparisons calls "
                   "unanimous split goals history lock features lift_error certified_disagreements",
           "Reader summary")
    for k, n in dict(rows=ROWS, readers=READERS, comments=COMMENTS, draws=DRAWS, seed=SEED).items():
        same(report[k], n, k)
    real(report["lift_error"], "Projection lift error", 0, 1e-7)
    same(report["certified_disagreements"], dict(plain=0, tight=0, local=0), "Certified labels")
    stamps = [*plan["features"].values(), plan["parameters"], report["features"]]
    stamps.extend(r["signature"] for r in plan["split"].values())
    require(all(re.fullmatch("[0-9a-f]{64}", h) for h in stamps)
            and len(set(stamps)) == len(stamps), "Feature, parameter and split digests")
    check_methods(report, plan["installed"])
    pairs, methods = report["comparisons"], report["methods"]
    expected = contrasts(PAIRS)
    fields(pairs, expected, "Executed comparisons")
    sizes = None
    for key, (a, b) in expected.items():
        bins = check_pair(pairs[key], methods[a], methods[b], main=True, blind=a in BLIND and b in BLIND)
        maximum = sum(min(methods[a][k], report[k]["rows"] - methods[b][k]) for k in SLICES)
        require(pairs[key]["fixed"] <= maximum, f"{key} too many stratum repairs")
        require(sizes is None or sizes == bins, f"{key} comment sizes")
        sizes = bins
    check_triangles(pairs, expected)
    if plan["installed"]:
        same(pairs["blind_minus_base"], pairs["write_minus_base"], "Installed update effects")
    else:
        for key in ("blind_minus_base", "enabled_minus_local"):
            same(pairs[key]["different"], 0, "Rejected global change")
        for key in ("enabled_minus_blind", "local_minus_base"):
            same(pairs[key], pairs["enabled_minus_base"], "Identical local comparison")
        same(pairs["enabled_minus_table"], pairs["local_minus_local_table"], "Identical table contrast")
    check_calls(report, plan)
    check_history(report, plan, sizes)
    same(report["goals"], goals(report), "Success decisions")
    return sizes


def check_physical(record, plan, sizes):
    live = plan["installed"]
    fields(record, "lock torch device selected comments judgments changed relative_norm restored "
                   "max_centered_logit_difference top_changed"
                   + (" routed_changed calls_changed" if live else ""), "Physical replay")
    same(record["selected"], live, "Physical installation decision")
    require(record["device"] in ("cpu", "cuda") and type(record["torch"]) is str
            and record["torch"].strip(), "Physical environment")
    require(record["restored"] is True, "Original weights were not restored")
    same(record["comments"], 512, "Physical sample size")
    ordered = sorted(sizes.elements())
    n = count(record["judgments"], sum(ordered[-512:]), "Live judgments", sum(ordered[:512]))
    count(record["changed"], 896 * plan["patch"]["width"], "Changed weights", 1)
    require(real(record["relative_norm"], "Relative edit norm") > 0, "Empty physical patch")
    real(record["max_centered_logit_difference"], "Live centered logit drift")
    count(record["top_changed"], 512, "Top-label drift")
    if live:
        count(record["routed_changed"], n, "Routed disagreements")
        count(record["calls_changed"], min(n, 512 * plan["main"]["enabled"]), "Changed calls")


def verify(folder):
    raw = {name: (folder / name).read_bytes() for name in ARCHIVE}
    for name, content in raw.items():
        require(hashlib.sha256(content).hexdigest() == ARCHIVE[name], name + " archive digest")
    plan, report, live = [
        json.loads(raw[name], object_pairs_hook=unique)
        for name in ("lock.json", "summary.json", "physical.json")
    ]
    require(report["lock"] == live["lock"] == ARCHIVE["lock.json"], "Evaluation lock linkage")
    check_lock(plan)
    sizes = check_summary(report, plan)
    check_physical(live, plan, sizes)
    return report


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--results", type=Path, default=ROOT / "results" / "reader")
    try:
        report = verify(cli.parse_args().results)
    except (OSError, ValueError, TypeError, KeyError, IndexError, OverflowError) as error:
        cli.exit(1, f"Audit failed: {error}\n")
    calls = report["calls"]
    print(f"Checked {report['rows']:,} judgments on {report['comments']:,} comments, "
          f"{len(contrasts(PAIRS))} main and {len(CAPS) * len(contrasts(HISTORY))} history comparisons.")
    print(f"Enabled model correct on {report['methods']['enabled']['correct']:,} judgments. "
          f"Eligible calls {calls['eligible']['total']:,}, plain {calls['plain']['total']:,}, "
          f"tight {calls['tight']['total']:,}, local {calls['local']['total']:,}.")
    print("Protocol goals", report["goals"])
    print("Checked aggregate consistency, percentile plausibility and physical replay records. "
          "No model execution, individual permission replay or exact bootstrap reproduction.")
