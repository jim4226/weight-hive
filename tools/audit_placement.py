"""Verify aggregate single-update placement decisions using only the standard library.

Validation choices can be recovered exactly for speech. The reader file omits
owner-level gains and paired cluster deltas. Check necessary constraints and
interval identities without claiming to recover those decisions or draws.
"""

import argparse
from hashlib import sha256
import json
import math
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[1]
SPEECH = {
    "lock.json": "3a7f7f8adc87fcb52f689ebc47084a80007442570e6a7bb195efc14031bc395b",
    "order.json": "13a845bfa0819342cd46be92e5c40b7761a0e002563c47651cebfdb8a636fab3",
    "summary.json": "67daa71d96e36b57f9f48dc39e7c06f4ffe77f8fc7b00f1aab76d86a7c9b59ff",
}
ARCHIVE = {
    "lock.json": "18182c088c2ce64e1f2b8c455086f57c4d72a9e6a0e5ff85d9b1a6cb2a4e4f8f",
    "placement_lock.json": "ffef146a39b625562d8bb8b2262d4102342d6d64429b6ac8146894bc70b3c835",
    "summary.json": "ce96c10c0438a70f8639b0b58a3eca649c2e629d09de12cf2297c36d1d1858a0",
    "placement.json": "99bed2df2f8e10ebd5b605151e50d9901470bcc35a9de2fd038d30977d9b3f4b",
}
ACTIONS = ("leave", "call", "write")
PROGRAMS = (*ACTIONS, "single", "choose")
PAIRS = (
    ("choose", "single"), ("choose", "leave"), ("choose", "call"), ("choose", "write"),
    ("call", "write"), ("write", "leave"), ("call", "leave"),
)
# Rows, owners, resampling units, minimum rows per owner.
DESIGN = {
    ("banking", False): (1139, 14, 1132, 42),
    ("banking", True): (2658, 14, 2650, 98),
    ("readers", False): (16396, 67, 5097, 1),
    ("readers", True): (32710, 67, 10199, 1),
}


def require(ok, why):
    if not ok:
        raise ValueError(why)


def fields(row, keys, why):
    names = keys.split() if isinstance(keys, str) else keys
    require(type(row) is dict and set(row) == set(names), why + " fields")


def same(x, y, why):
    require(json.dumps(x, sort_keys=True, allow_nan=False) == json.dumps(y, sort_keys=True), why)


def count(x, lo, hi, why):
    require(type(x) is int and lo <= x <= hi, why)
    return x


def real(x, why):
    require(type(x) is float and math.isfinite(x), why)
    return x


def close(x, target, why):
    require(abs(real(x, why) - target) <= 1e-13, why)


def unique(pairs):
    obj = dict(pairs)
    require(len(obj) == len(pairs), "Repeated JSON key")
    return obj


def read(folder, pins, name, candidate=False):
    raw = (folder / name).read_bytes()
    digest = sha256(raw).hexdigest()
    pin = pins[name]
    require(pin == digest or (pin is None and candidate), name + " missing or mismatched archive pin")
    return json.loads(raw, object_pairs_hook=unique), digest


def sources():
    return {
        name: sha256((ROOT / "perspective" / name).read_bytes()).hexdigest()
        for name in ("placement.md", "placement.py", "speech_adapter.py")
    }


def describe(actions, single):
    return dict(
        counts={key: actions.count(i) for i, key in enumerate(ACTIONS)},
        assignments=sha256(bytes(actions)).hexdigest(),
        single=ACTIONS[single],
    )


def speech_choice(plan, scores):
    """Each earlier speech vote left the initial model unchanged.

    Its validation record contains hits under initial, broadcast, and local
    application, in that order. Recover all three payoffs in integer units.
    """
    rows = plan["history"]["self"]
    n = len(rows)
    same(n, 14, "Speech locale count")
    choice, totals, selected = [], [0, 0, 0], 0
    repairs = dict(own=0, others=0)
    for j, event in enumerate(rows):
        base, shared, local = event["correct"]
        same([event["locale"], event["placement"], base], [j, "leave", scores["initial"]],
             "Speech validation base")
        own, others = local - base, shared - local
        repairs["own"] += max(own, 0)
        repairs["others"] += max(others, 0)
        gains = (0, 3 * (n - 1) * own, 4 * ((n - 1) * own + others))
        totals = [a + b for a, b in zip(totals, gains)]
        choice.append(gains.index(max(gains)))
        selected += max(gains)
    for key, lower in repairs.items():
        require(scores[key]["fixed"] >= lower, "Speech repairs by validation column")
    for key, total in zip((*ACTIONS, "choose"), (*totals, selected)):
        same(scores["programs"][key]["net_scaled"], total, "Speech validation gain " + key)
    return choice, describe(choice, totals.index(max(totals)))


def speech_hold(plan, report, scores, choice):
    same(report["lock"], SPEECH["lock.json"], "Original speech lock")
    same(scores["initial"], report["correct"]["initial"], "Speech starting count")
    # The earlier self vote left every patch unused. Reverse self-minus-call.
    pair = report["comparisons"]["self_minus_call"]
    same(scores["own"], dict(fixed=pair["broken"], broken=pair["fixed"]), "Speech matched counts")
    active = local = written = 0
    for code, action in zip(plan["order"], choice):
        row = report["by_locale"][code]
        delta = row["correct"]["call"] - row["correct"]["initial"]
        if action == 1:
            active += row["rows"]
            local += delta
        elif action == 2:
            written += delta
    chosen = scores["programs"]["choose"]
    same(chosen["active"], active, "Speech active rows by locale")
    # The older test has matching effects by locale but not every off-owner
    # result. The residual must be four times an attainable outside gain.
    residual = chosen["net_scaled"] - (len(choice) - 1) * (3 * local + 4 * written)
    outside = scores["others"]
    require(residual % 4 == 0 and -outside["broken"] <= residual // 4 <= outside["fixed"],
            "Speech held-out outside gain")


def check_shape(shape, digest, n):
    fields(shape, "features lift_error scale_min scale_max scale_mean negative", "Projection")
    require(re.fullmatch("[0-9a-f]{64}", digest) and shape["features"] == digest, "Feature link")
    require(0 <= real(shape["lift_error"], "Lift error") <= 1e-7, "Projection lift")
    lo, avg, hi = (real(shape["scale_" + k], "Scale") for k in ("min", "mean", "max"))
    neg = count(shape["negative"], 0, n, "Negative scales")
    require(lo <= hi and (lo < 0) == (neg > 0) and (hi < 0) == (neg == n), "Scale signs")
    # The extrema must each be attained. Each other score also has a known sign.
    if neg in (0, n):
        bottom, top = (n - 1) * lo + hi, (n - 1) * hi + lo
    else:
        bottom, top = neg * lo + hi, lo + (n - neg) * hi
    require(math.isfinite(bottom) and math.isfinite(top)
            and bottom / n - 1e-12 <= avg <= top / n + 1e-12, "Scale mean")


def repairs(scores, key, opportunities):
    row = scores[key]
    fields(row, "fixed broken", key)
    initial = scores["initial"]
    count(row["fixed"], 0, opportunities * (scores["rows"] - initial), key + " repairs")
    count(row["broken"], 0, opportunities * initial, key + " regressions")
    return row["fixed"] - row["broken"]


def ceil_div(a, b):
    return -((-a) // b)


def possible_choice(scores, counts, minimum, validation, maximum=None):
    """Bound the possible sum over call, write and leave owners.

    Let c and w be matching net gains on owners assigned call and write,
    and e the off-owner net for written patches. For p other owners,
    choose = 3*p*c + 4*(p*w + e). Enumerate feasible integers c. For
    each, intersect the implied bounds on w. These conditions are necessary,
    not a reconstruction of an individual owner's validation evidence.
    """
    n, m = scores["rows"], scores["groups"]
    maximum = n if maximum is None else maximum
    p, initial = m - 1, scores["initial"]
    a, b, x, y = (scores[k][field] for k in ("own", "others") for field in ("fixed", "broken"))
    calls, writes, leaves = (counts[k] for k in ("call", "write", "leave"))
    entry = scores["programs"]["choose"]
    active, chosen = entry["active"], entry["net_scaled"]
    count(active, max(minimum * calls, n - maximum * (m - calls)),
          min(maximum * calls, n - minimum * (m - calls)), "Active owner rows")
    write_rows = min(writes * maximum, n - active - minimum * leaves)
    leave_rows = min(leaves * maximum, n - active - minimum * writes)
    for c in range(max(-active, -b, calls if validation else -n), min(active, a) + 1):
        four = chosen - 3 * p * c
        if four % 4 or (not writes and four) or (validation and four < 4 * writes):
            continue
        # For write owners, r = p*w + e. Bound e by the remaining off-owner
        # repairs and regressions available in the selected columns.
        r = four // 4
        e_lo = max(-y, -writes * initial, x - y - (m - writes) * (n - initial))
        e_hi = min(x, writes * (n - initial), x - y + (m - writes) * initial)
        if validation:
            # Each call owner beats leave and ties or beats write. That costs
            # at least ceil(p*c/4) outside regressions, even before summing.
            required = max(calls * ceil_div(p, 4), ceil_div(p * c, 4))
            if required > y or x - y - r > -p * (a - b - c) - required:
                continue
            e_lo = max(e_lo, required - y)
            if not leaves:
                e_lo = max(e_lo, x - y + required)
        remaining = a - b - c
        lo = max(-write_rows, -b + max(-c, 0), remaining - leave_rows, ceil_div(r - e_hi, p))
        hi = min(write_rows, a - max(c, 0), remaining + leave_rows, (r - e_lo) // p)
        if validation:
            # Leave owners have nonpositive matching gains. Write owners must
            # strictly beat call in units divisible by gcd(p,4).
            lo = max(lo, remaining)
            hi = min(hi, (four - math.gcd(p, 4) * writes) // (3 * p))
        if lo <= hi:
            return True
    return False


def contrast_limit(counts, reference):
    """Largest row-level effect of the owner rule versus one fixed action.

    All entries on a row are repairs or all are regressions. Off-owner
    coefficients have one sign because the reference either writes every
    patch or writes none. The extremes are attained by taking all nonzero
    effects on the matching entry, outside entries, or both.
    """
    p = sum(counts.values()) - 1
    weight = dict(leave=0, call=3, write=4)
    limit = 0
    for name, owners in counts.items():
        if owners:
            own = p * (weight[name] - weight[reference])
            outside = 4 * (counts["write"] - (name == "write") - p * (reference == "write"))
            limit = max(limit, abs(own), abs(outside), abs(own + outside))
    return limit / (8 * p)


def check_intervals(scores, actions, own, others):
    n, p = scores["rows"], scores["groups"] - 1
    same([scores["draws"], scores["seed"]], [10000, 943715], "Paired draw settings")
    programs = scores["programs"]
    # Endpoints and gains are fractions of all rows. The two diagnostics
    # condition on matching and nonmatching owners, undoing the half mix.
    expected = {
        a + "_minus_" + b: (programs[a]["net_scaled"] - programs[b]["net_scaled"]) / (8 * p * n)
        for a, b in PAIRS
    }
    expected.update(matching=own / n, unrelated=others / (p * n))
    intervals = scores["intervals"]
    fields(intervals, expected, "Paired intervals")
    for key, gain in expected.items():
        row = intervals[key]
        fields(row, "gain low high", key)
        same(row["gain"], gain, key + " gain")
        lo, hi = real(row["low"], key), real(row["high"], key)
        require(-1 <= lo <= hi <= 1, key + " endpoints")
    for k, source in (("matching", "own"), ("unrelated", "others")):
        item, errors = intervals[k], scores[source]
        require(errors["fixed"] or item["high"] <= 0, "No positive " + k + " effects")
        require(errors["broken"] or item["low"] >= 0, "No negative " + k + " effects")
    # The same draws are used for every contrast. Calling every owner is
    # exactly 3/8 of the matching effect on every resampled set of rows.
    for k in ("low", "high"):
        close(intervals["call_minus_leave"][k], 3 / 8 * intervals["matching"][k],
              "Matching interval scale")
        require(abs(intervals["call_minus_write"][k]) <= 5 / 8, "Call versus write range")
        for name in ACTIONS:
            limit = contrast_limit(actions["counts"], name)
            require(abs(intervals["choose_minus_" + name][k]) <= limit, "Owner contrast range")
        if not scores["others"]["fixed"] and not scores["others"]["broken"]:
            close(intervals["write_minus_leave"][k], 0.5 * intervals["matching"][k],
                  "No off-owner effects")
            reverse = "high" if k == "low" else "low"
            close(intervals["call_minus_write"][k], -intervals["matching"][reverse] / 8,
                  "Reversed matching interval")
    fixed = actions["single"]
    same(intervals["choose_minus_single"], intervals["choose_minus_" + fixed],
         "Selected single-action interval")
    for name, num in actions["counts"].items():
        if num == p + 1:
            same(intervals["choose_minus_" + name], dict(gain=0.0, low=0.0, high=0.0),
                 "Uniform choice contrast")
    same(scores["target_met"], intervals["choose_minus_single"]["low"] > 0, "Placement target")


def check_scores(scores, actions, task, hold):
    n, m, clusters, minimum = DESIGN[task, hold]
    fields(scores, "rows groups clusters initial own others programs"
           + (" intervals draws seed target_met" if hold else ""), task)
    same([scores["rows"], scores["groups"], scores["clusters"]], [n, m, clusters], task + " shape")
    initial = count(scores["initial"], 0, n, "Initial hits")
    p = m - 1
    own = repairs(scores, "own", 1)
    others = repairs(scores, "others", p)
    fields(actions, "counts single assignments", "Frozen actions")
    counts = actions["counts"]
    fields(counts, ACTIONS, "Choice counts")
    same(sum(count(v, 0, m, "Owner count") for v in counts.values()), m, "Total owners")
    require(actions["single"] in ACTIONS and re.fullmatch("[0-9a-f]{64}", actions["assignments"]),
            "Action record")
    programs = scores["programs"]
    fields(programs, PROGRAMS, "Evaluated policies")
    totals = dict(leave=0, call=3 * p * own, write=4 * (p * own + others))
    if not hold:
        # The first maximizing action wins an exact integer tie.
        same(actions["single"], max(ACTIONS, key=totals.get), task + " global choice")
    same(programs["single"], programs[actions["single"]], "Frozen single action")
    for index, name in enumerate(ACTIONS):
        if counts[name] == m:
            same(actions["assignments"], sha256(bytes([index]) * m).hexdigest(), "Uniform digest")
            same(programs["choose"], programs[name], "Uniform owner action")
    scale = 8 * p
    for name, row in programs.items():
        fields(row, "net_scaled active accuracy call_rate", name)
        net = count(row["net_scaled"], -scale * initial, scale * (n - initial), name + " scaled net")
        active = count(row["active"], 0, n, name + " active")
        if name in totals:
            same([net, active], [totals[name], n if name == "call" else 0], name + " fixed program")
        same(row["accuracy"], initial / n + (net / n) / scale, name + " expected accuracy")
        same(row["call_rate"], (active / n) * 3 / 8, name + " expected call rate")
    if not hold:
        require(programs["choose"]["net_scaled"] >= max(totals.values()), "Validation optimum")
    # Each reader contributes at most once per comment. Related speech
    # segments from a recording can occupy multiple rows.
    maximum = clusters if task == "readers" else n
    require(possible_choice(scores, counts, minimum, not hold, maximum),
            task + " infeasible owner choices")
    if hold:
        check_intervals(scores, actions, own, others)


def verify(folder, *, candidate=False, lock_only=False):
    speech = ROOT / "results" / "speech"
    old, _ = read(speech, SPEECH, "lock.json")
    order, _ = read(speech, SPEECH, "order.json")
    same(order["prior"], SPEECH["lock.json"], "Speech order linkage")
    frozen, lock = read(folder, ARCHIVE, "lock.json", candidate)
    plan, digest = read(folder, ARCHIVE, "placement_lock.json", candidate)
    fields(plan, "lock source shape validation", "Placement lock")
    same(plan["lock"], lock, "Reader lock linkage")
    same(plan["source"], sources(), "Placement source digests")
    same(frozen["dimensions"], dict(readers=67, classes=28), "Reader dimensions")
    require(type(frozen["installed"]) is bool, "Reader permission")
    validation = plan["validation"]
    fields(validation, "banking readers", "Tasks")
    for task, record in validation.items():
        fields(record, "actions scores", task)
        check_scores(record["scores"], record["actions"], task, False)
    choice, expected = speech_choice(old, validation["banking"]["scores"])
    same(validation["banking"]["actions"], expected, "Recovered speech policy")
    selected = frozen["write" if frozen["installed"] else "base"]["selected"]
    same(validation["readers"]["scores"]["initial"], selected["correct"], "Reader validation base")
    check_shape(plan["shape"], frozen["features"]["tune"], DESIGN["readers", False][2])
    if lock_only:
        return plan

    summary, _ = read(folder, ARCHIVE, "summary.json", candidate)
    report, _ = read(folder, ARCHIVE, "placement.json", candidate)
    fields(report, "plan shape readers banking", "Placement results")
    same(summary["lock"], lock, "Reader summary linkage")
    same(report["plan"], digest, "Placement lock linkage")
    require(summary["features"] != frozen["features"]["tune"], "Reused feature digest")
    check_shape(report["shape"], summary["features"], DESIGN["readers", True][2])
    for task, record in validation.items():
        check_scores(report[task], record["actions"], task, True)
    same(report["readers"]["initial"], summary["methods"]["blind"]["correct"], "Reader test base")
    previous, _ = read(speech, SPEECH, "summary.json")
    speech_hold(old, previous, report["banking"], choice)
    return report


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--results", type=Path, default=ROOT / "results" / "reader")
    cli.add_argument("--candidate", action="store_true", help="permit missing reader archive pins")
    cli.add_argument("--lock-only", action="store_true", help="check validation without test files")
    args = cli.parse_args()
    try:
        result = verify(args.results, candidate=args.candidate, lock_only=args.lock_only)
    except (OSError, ValueError, KeyError, TypeError, IndexError, OverflowError) as error:
        cli.exit(1, f"Audit failed: {error}\n")
    print("Candidate check." if args.candidate else "Archive digests verified.")
    for task in ("banking", "readers"):
        if args.lock_only:
            actions = result["validation"][task]["actions"]
            print(task, "validation single", actions["single"], "owner choices", actions["counts"])
        else:
            row = result[task]
            effect = row["intervals"]["choose_minus_single"]
            rate = row["programs"]["choose"]["call_rate"]
            print(f"{task} separate minus single {100 * effect['gain']:+.6g} "
                  f"[{100 * effect['low']:+.6g}, {100 * effect['high']:+.6g}] percentage points, "
                  f"expected call rate {rate:.3%}, target met {row['target_met']}.")
    print("Checked aggregate arithmetic and recovered the speech choices. "
          "No individual reader decisions, model predictions or bootstrap draws were replayed.")
