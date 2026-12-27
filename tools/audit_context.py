"""Check the context experiment from its public lock, outcomes and physical replay."""

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
if __package__:
    from . import audit_prose as prose, audit_reader as reader
else:
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(ROOT / "tools"))
    import audit_prose as prose
    import audit_reader as reader

curve = prose.curve
scope, same, require = curve.scope, curve.same, curve.require
fields, count, real = reader.fields, reader.count, reader.real
RESULTS = ROOT / "results"
ARCHIVE = {
    "lock.json": "58b8d14591d16340fc7cca6322a78e51fcb70f2e9a5e67438e630d61d7aca2da",
    "summary.json": "dd49446a28f66c357cee8509f9df4e9467838c50a2bd843f8ff9d5ce477b172e",
    "physical.json": "ce3e862bbbb82dac1b6f8b2ed63092c0593a2480053662b3a1c2d940b999f8f5",
}
MODEL = "7ae557604adf67be50417f59c2c2f167def9a775"
TEST = "5f1bea067869d04849c0f975a2b29c4ff47d867f484f5010ea5e861eab246d91"
READER_LOCK = "18182c088c2ce64e1f2b8c455086f57c4d72a9e6a0e5ff85d9b1a6cb2a4e4f8f"
SOURCE = ("context.md context_samples.py context_core.py context_metric.py context_route.py "
          "context_reader.py context_study.py context_physical.py curvature.py prose.py "
          "retention.py refinement.py protection.py")
WRITES = ("earlier", "mixed", "both")
ROUTES = {"call": "earlier", "combined": "both"}
EDITS = (*WRITES, *ROUTES, "ideal")
ALL = ("original", *EDITS)
ZERO = dict(change=0.0, low=0.0, high=0.0)


def digest(value):
    require(type(value) is str and re.fullmatch("[a-f0-9]{64}", value), "Invalid SHA-256")
    return value


def runtime(report):
    require(report["device"] in ("cpu", "cuda") and type(report["torch"]) is str
            and report["torch"].strip(), "Invalid runtime")


def interval(pair, expected, support, variance):
    """Bound the paired mean, support and plausible percentile distance from the mean."""
    fields(pair, "change low high", "Paired interval")
    value = real(pair["change"], "Paired mean", -math.inf)
    require(math.isclose(value, expected, rel_tol=1e-12, abs_tol=1e-12), "Paired difference")
    low = real(pair["low"], "Lower endpoint", support[0] - 1e-12, value + 1e-12)
    high = real(pair["high"], "Upper endpoint", value - 1e-12, support[1] + 1e-12)
    # Cantelli's bound with 0.01 tail-rank slack for the 10,000 Monte Carlo draws.
    radius = math.sqrt(max(0.0, variance) * (1 / 0.015 - 1))
    require(low <= high and max(value - low, high - value) <= radius + 1e-12,
            "Implausible paired interval")


def calls(methods, n, *, banking=False):
    k = count(methods["call"]["calls"], n, "Calls")
    for name, row in methods.items():
        expected = k if name in ROUTES else n if banking and name == "ideal" else 0
        same(row["calls"], expected, f"{name} calls")
    return k


def loss_limit(row, n):
    hits = count(row["hits"], n, "True-token hits")
    mean = real(row["mean_loss"], "Mean loss")
    # A miss has probability at most 1/2. A hit has probability at least 1/vocabulary.
    require(n * mean + 1e-12 >= (n - hits) * math.log(2), "Loss below miss floor")
    if hits == n:
        require(mean <= math.log(151665) + 1e-12, "Loss above hit ceiling")
        return min(n * mean, math.log(151665))
    return n * mean - (n - hits - 1) * math.log(2)


def check_language(report, n):
    fields(report, "rows methods intervals", "Language")
    same(report["rows"], n, "Prefix count")
    rows, pairs = report["methods"], report["intervals"]
    fields(rows, ALL, "Language policies")
    fields(pairs, {k + t for k in ALL for t in ("_loss", "_divergence")}, "Language comparisons")
    base, reference = rows["original"], rows["earlier"]
    k = calls(rows, n)
    same(rows["ideal"], base, "Ideal nonbank service")
    same([base[t] for t in ("top_changes", "mean_kl", "max_kl")], [0, 0.0, 0.0], "Unedited text")
    limit0 = loss_limit(base, n)
    for name, row in rows.items():
        fields(row, "hits top_changes mean_kl max_kl mean_loss calls", "Language outcomes")
        limit = loss_limit(row, n)
        curve.check_language(row, n)
        a, b = base["hits"], row["hits"]
        require(abs(a - b) <= row["top_changes"] <= 2 * n - a - b, "Infeasible top changes")
        fields(pairs[name + "_divergence"], "change low high", "KL interval")
        curve.check_interval(pairs[name + "_divergence"], reference, row, n)
        diff = row["mean_loss"] - base["mean_loss"]
        second = limit * row["mean_loss"] + limit0 * base["mean_loss"]
        interval(pairs[name + "_loss"], diff, (-limit0, limit), (second - diff**2) / n)
        if row["max_kl"] == 0:
            same(row["mean_loss"], base["mean_loss"], "Identity loss")
            same(pairs[name + "_loss"], ZERO, "Identity interval")
            same(pairs[name + "_divergence"], pairs["original_divergence"], "Identity KL")
    same(pairs["earlier_divergence"], ZERO, "KL reference")
    for name, write in ROUTES.items():
        subset, full = rows[name], rows[write]
        # A routed policy equals its write on calls and the original elsewhere.
        changes = full["top_changes"] - subset["top_changes"]
        require(subset["top_changes"] <= k and abs(full["hits"] - subset["hits"]) <= changes <= n - k,
                "Changes outside language calls")
        kept = n * subset["mean_kl"]
        skipped = n * full["mean_kl"] - kept
        peak = full["max_kl"]
        require(subset["max_kl"] <= peak + 1e-12 and kept <= k * subset["max_kl"] + 1e-10
                and -1e-10 <= skipped <= (n - k) * peak + 1e-10
                and max(skipped, subset["max_kl"]) + 1e-10 >= peak, "KL outside language calls")
        for q in ("low", "high"):
            # Every column uses the same resampled paragraphs.
            v = pairs[name + "_divergence"][q]
            require(pairs["original_divergence"][q] - 1e-12 <= v
                    <= pairs[write + "_divergence"][q] + 1e-12, "Routed KL percentile")
        if k in (0, n):
            other = "original" if not k else write
            same(subset, dict(rows[other], calls=k), "Unconditional language policy")
            for suffix in ("_loss", "_divergence"):
                same(pairs[name + suffix], pairs[other + suffix], "Unconditional language interval")


def outcomes(row):
    """Three disjoint ways to change a classification relative to the same baseline."""
    a, b = row["fixed"], row["broken"]
    return a, b, row["changed"] - a - b


def difference(a, b):
    return tuple(x - y for x, y in zip(a, b, strict=True))


def subset(full, part, called, n):
    rest = difference(full, part)
    require(min(*rest, *part) >= 0 and sum(part) <= called and sum(rest) <= n - called,
            "Classification changes outside the route")
    return rest


def check_bank(report, n, groups, initial, earlier, previous=None):
    fields(report, "rows groups methods intervals", "Banking")
    same([report["rows"], report["groups"]], [n, groups], "Banking sample")
    methods, pairs = report["methods"], report["intervals"]
    fields(methods, ALL, "Banking policies")
    fields(pairs, ALL, "Banking comparisons")
    k = calls(methods, n, banking=True)
    same(methods["original"]["correct"], initial, "Original banking score")
    effects = {}
    for name, row in methods.items():
        fields(row, "correct calls vs_earlier", "Banking arm")
        changes = row["vs_earlier"]
        fields(changes, "before after fixed broken changed", "Banking changes")
        curve.old.changes(changes, n, earlier)
        same(row["correct"], changes["after"], "Banking hits")
        effects[name] = outcomes(changes)
        fixes, breaks, _ = effects[name]
        net = (fixes - breaks) / n
        # Group size is at most 1 plus all repeated rows. A draw's denominator is
        # at least the number of groups. Bound the variance of its centered numerator.
        radius = math.sqrt(n - groups + 1) * (math.sqrt(fixes + breaks) + abs(net) * math.sqrt(n))
        interval(pairs[name], net, (-int(breaks > 0), int(fixes > 0)), (radius / groups)**2)
        if not (fixes or breaks):
            same(pairs[name], ZERO, "Unchanged banking interval")
        if name in ("earlier", "mixed", "ideal"):
            same(changes["changed"], 0, "Unchanged banking target")
    # The call-only comparison contains exactly the skipped original rows. The
    # combined one adds the both-sides comparison restricted to the called rows.
    a_off = effects["call"]
    a_on = subset(effects["original"], a_off, n - k, n)
    b_on = difference(effects["combined"], a_off)
    b_off = subset(effects["both"], b_on, k, n)
    # Both proposals start with the same correct and incorrect rows in each subset.
    lower, upper = 0, 0
    for size, a, b in ((k, a_on, b_on), (n - k, a_off, b_off)):
        least = max(a[1], b[1])
        most = size - max(a[0] + a[2], b[0] + b[2])
        require(least <= most, "Incompatible routed baseline")
        lower += least
        upper += most
    require(lower <= earlier <= upper, "Incompatible banking baseline")
    if previous is not None:
        # The original refinement archive compared the same two systems in reverse.
        c = methods["original"]["vs_earlier"]
        same([c["fixed"], c["broken"], c["changed"]],
             [previous["broken"], previous["fixed"], previous["disagree"]], "Refinement comparison")
        reverse = sorted([s, -d, f] for s, d, f in previous["clusters"])
        pair = dict(pairs["original"], fixed=c["fixed"], broken=c["broken"],
                    disagree=c["changed"], clusters=reverse)
        references = [dict(rows=n, correct=dict(original=initial, earlier=earlier))]
        curve.old.speech.check_pair(pair, "original", "earlier", references, groups)


def check_lock(plan, live, curvature, tuning):
    fields(plan, "primary recipe diagnostics relative_norm rule validation calibration", "Lock")
    same(plan["primary"], "both", "Primary policy")
    recipe = plan["recipe"]
    fields(recipe, "revision files prior calibration calibration_raw state", "Recipe")
    same(recipe["revision"], MODEL, "Model revision")
    files = {k: scope.source_hash(ROOT / "forwarding", k) for k in SOURCE.split()}
    same(recipe["files"], files, "Source or protocol")
    same(recipe["prior"], dict(curve.old.INPUTS, choice=curve.ref.SELECTION,
         scores=curve.ref.ARCHIVE, curvature=curve.ARCHIVE, live=prose.ARCHIVE), "Prior evidence")
    private = {digest(recipe[k]) for k in ("calibration", "calibration_raw", "state")}
    require(len(private) == 3, "Reused cache digests")
    # Recreate the calibration metadata from the earlier prose run and recorded feature digest.
    meta = dict(rows=512, eligible=live["eligible"], split="calibration", revision=MODEL,
                device=live["device"], torch=live["torch"], validation=prose.TEXT, test=None,
                code=files["context_samples.py"], archive=recipe["calibration_raw"], plan=None)
    stamp = hashlib.sha256((json.dumps(meta, indent=2) + "\n").encode()).hexdigest()
    same(recipe["calibration"], stamp, "Calibration sample metadata")
    stats = plan["diagnostics"]
    fields(stats, "penalty train_relative_change stationarity_max equality_max", "Input constraints")
    same(stats["penalty"], 0.01, "Input penalty")
    real(stats["train_relative_change"], "Training change")
    for key in ("equality_max", "stationarity_max"):
        require(real(stats[key], key) < 1e-7, "Input protection accuracy")
    norms = plan["relative_norm"]
    fields(norms, WRITES, "Edit norms")
    for x in norms.values():
        require(real(x, "Edit norm") > 0, "Empty edit")
    previous = curvature["policies"]["wide_all"]
    require(abs(norms["earlier"] - previous["weighted"]["relative_norm"]) <= 1e-9
            and norms["mixed"] + 1e-9 >= previous["protected"]["relative_norm"], "Earlier edit norms")
    rule = plan["rule"]
    fields(rule, "positive negative cutoff assistant_validation triggered", "Call rule")
    same([rule[k] for k in ("positive", "negative", "assistant_validation")],
         [3798, 2512, 1600], "Router samples")
    count(rule["triggered"], 16, "Assistant calibration calls")
    # The intercept-only fit bounds the optimum objective, hence the coefficient norm.
    mean = (3798 - 2512) / 6310
    bound = 2 * math.sqrt(6310 * (1 - mean**2) / 0.1)
    real(rule["cutoff"], "Call cutoff", mean - bound, mean + bound)
    check_bank(plan["validation"], 1139, 1132, tuning["controls"]["initial"],
               tuning["chosen"]["wide_all"]["correct"])
    check_language(plan["calibration"], 512)
    rows = plan["calibration"]["methods"]
    for k, prior in (("original", live["initial"]), ("earlier", live["methods"]["weighted"])):
        for field in ("hits", "top_changes", "mean_loss", "mean_kl", "max_kl"):
            if field in prior:
                require(abs(rows[k][field] - prior[field]) <= 1e-5, "Live calibration mismatch")
    require(rows["both"]["max_kl"] < 1e-9 and rows["both"]["top_changes"] == 0,
            "Calibration input suppression")


def check_assistant(report, previous):
    fields(report, "rows methods", "Assistant")
    n, rows = report["rows"], report["methods"]
    same(n, 7004, "Assistant rows")
    fields(rows, EDITS, "Assistant policies")
    k = calls(rows, n)
    names = ("pooled", "routed", "routing", "lookup")
    for record in rows.values():
        fields(record, ("calls", *names), "Assistant changes")
        for name in names:
            count(record[name], n, "Assistant " + name)
        require(record["lookup"] <= record["routed"], "Assistant lookup changes")
    same(rows["earlier"], dict(calls=0, pooled=previous["pooled"]["changed"],
         routed=previous["routed"]["changed"], routing=previous["call_changes"],
         lookup=previous["lookup_changes"]), "Previously protected assistant")
    same(rows["ideal"], dict.fromkeys(("calls", *names), 0), "Known assistant service")
    for child, parent in ROUTES.items():
        for name in names:
            subset((rows[parent][name],), (rows[child][name],), k, n)


def reader_reference(folder):
    lock, summary = folder / "lock.json", folder / "summary.json"
    same(scope.digest(lock), READER_LOCK, "Published reader selection")
    for p in (lock, summary):
        if reader.ARCHIVE[p.name] is not None:
            same(scope.digest(p), reader.ARCHIVE[p.name], "Reader archive")
    plan, reference = scope.read_json(lock), scope.read_json(summary)
    same(reference["lock"], scope.digest(lock), "Reader selection")
    reader.check_lock(plan)
    sizes = reader.check_summary(reference, plan)
    prior = dict(lock=reference["lock"], reference=scope.digest(summary), features=reference["features"],
                 comments=reference["comments"], judgments=reference["rows"],
                 baseline={k: reference["methods"][k]["correct"] for k in ("blind", "enabled")})
    return prior, sorted(sizes.elements()), reference["blind_ceiling"]


def check_reader(report, prior, sizes, ceiling):
    same({k: v for k, v in report.items() if k != "methods"}, prior, "Reader reference")
    methods = report["methods"]
    fields(methods, EDITS, "Reader policies")
    n, m = prior["comments"], prior["judgments"]
    k = calls(methods, n)
    used = count(methods["call"]["called_judgments"], sum(sizes[n - k:]),
                 "Called judgments", sum(sizes[:k]))
    # A blind prediction changes all or none of the judgments on a comment.
    possible = 1
    for size in sizes:
        possible |= possible << size
    require((possible >> used) & 1, "Impossible judgment subset")
    for name, row in methods.items():
        fields(row, "calls called_judgments blind enabled", "Reader arm")
        same(row["called_judgments"], used if name in ROUTES else 0, "Judgment calls")
        for role, initial in prior["baseline"].items():
            outcome = row[role]
            fields(outcome, "correct changed fixed broken", "Reader outcome")
            curve.old.changes(dict(outcome, before=initial, after=outcome["correct"]), m, initial)
            if name == "ideal":
                same(outcome["changed"], 0, "Known reader service")
            if role == "blind":
                require(outcome["correct"] <= ceiling and (possible >> outcome["changed"]) & 1,
                        "Reader-blind outcomes")
    for child, parent in ROUTES.items():
        for role in prior["baseline"]:
            missing = subset(outcomes(methods[parent][role]), outcomes(methods[child][role]), used, m)
            if role == "blind":
                require((possible >> sum(missing)) & 1, "Reader-blind skipped judgments")


def goals(language, bank, assistant):
    """Apply each threshold to unrounded observations, including the joint decision."""
    result = {}
    for key in ("mixed", "both", "call", "combined"):
        methods, pairs = language["methods"], language["intervals"]
        loss = pairs[key + "_loss"]["change"]
        base, edit = (bank["methods"][k]["correct"] for k in ("earlier", key))
        old = assistant["methods"][key]
        criteria = dict(
            drift=(methods[key]["mean_kl"] <= 0.1 * methods["earlier"]["mean_kl"]
                   and pairs[key + "_divergence"]["high"] < 0),
            loss=loss <= 0.01,
            bank=200 * (base - edit) <= bank["rows"],
            registered=old["pooled"] == old["routed"] == 0,
        )
        result[key] = dict(criteria, passed=all(criteria.values()))
    return result


def check_summary(report, lock_hash, recipe, curvature, refinement, reader_data):
    fields(report, "lock sample language banking assistant reader outcomes draws seed", "Summary")
    same([report["lock"], report["draws"], report["seed"]], [lock_hash, 10000, 343921], "Test plan")
    sample = report["sample"]
    runtime(sample)
    eligible = sample["eligible"]
    require(type(eligible) is int and eligible >= 1024, "Eligible test prefixes")
    features = digest(sample["archive"])
    require(features not in (recipe["calibration_raw"], recipe["state"]), "Reused test features")
    same(sample, dict(rows=1024, eligible=eligible, split="test", revision=MODEL,
         device=sample["device"], torch=sample["torch"], validation=prose.TEXT, test=TEST,
         code=recipe["files"]["context_samples.py"], archive=features, plan=lock_hash), "Test capture")
    lang, bank, assistant = (report[k] for k in ("language", "banking", "assistant"))
    check_language(lang, 1024)
    check_bank(bank, refinement["rows"], refinement["group_count"], refinement["correct"]["initial"],
               refinement["correct"]["wide_all"], refinement["comparisons"]["initial"])
    check_assistant(assistant, curvature["policies"]["wide_all"]["weighted"]["old"])
    check_reader(report["reader"], *reader_data)
    same(report["outcomes"], goals(lang, bank, assistant), "Success conditions")


def check_physical(report, summary):
    fields(report, "lock features rows revision device torch changed_weights restored original both "
           "top_changes mean_kl peak_kl_difference", "Physical replay")
    same([report[k] for k in ("lock", "features", "rows", "revision", "restored")],
         [summary["lock"], summary["sample"]["archive"], 128, MODEL, True], "Physical provenance")
    count(report["changed_weights"], 896 * 4864, "Physical weights", 1)
    runtime(report)
    n, total = report["rows"], summary["language"]["rows"]
    full = summary["language"]["methods"]
    for name in ("original", "both"):
        part, all_rows = report[name], full[name]
        fields(part, "disagreements peak_loss_difference hits mean_loss", "Physical scores")
        err = real(part["peak_loss_difference"], "Physical loss drift")
        changed = count(part["disagreements"], n, "Cached/live disagreements")
        loss_limit(part, n)
        require(all_rows["hits"] - (total - n) - changed <= part["hits"] <= all_rows["hits"] + changed,
                "Physical hits outside cached subset")
        live_sum, cached_sum = n * part["mean_loss"], total * all_rows["mean_loss"]
        require(live_sum <= cached_sum + n * err + 1e-10 and err <= max(cached_sum, live_sum),
                "Physical loss outside cached subset")
    base, both = report["original"], report["both"]
    moves = count(report["top_changes"], n, "Physical top changes")
    require(abs(base["hits"] - both["hits"]) <= moves <= 2 * n - base["hits"] - both["hits"],
            "Physical hit changes")
    # A row's change status can differ only if at least one cached/live pair disagrees.
    slack = base["disagreements"] + both["disagreements"]
    require(moves - slack <= full["both"]["top_changes"] <= moves + slack + total - n,
            "Physical top changes outside cached subset")
    drift = real(report["peak_kl_difference"], "Physical KL drift")
    mean = real(report["mean_kl"], "Physical mean KL")
    require(mean <= full["both"]["max_kl"] + drift + 1e-12
            and n * (mean - drift) <= total * full["both"]["mean_kl"] + 1e-10
            and drift <= max(n * mean, full["both"]["max_kl"])
            and (not moves or mean > 0), "Physical KL outside cached subset")


def verify(folder=RESULTS / "guard", *, candidate=False, lock_only=False, references=RESULTS):
    """Candidate mode checks consecutive available stages and enforces every existing pin."""
    speech = references / "speech"
    live = prose.verify(speech, references / "scope")
    curvature = scope.read_json(speech / "curvature.json")
    tuning = scope.read_json(speech / "refinement_lock.json")["tuning"]
    hashes = {}

    def read(name):
        path = folder / name
        hashes[name] = scope.digest(path)
        if not candidate or ARCHIVE[name] is not None:
            same(hashes[name], ARCHIVE[name], name + " digest")
        return scope.read_json(path)

    lock = read("lock.json")
    check_lock(lock, live, curvature, tuning)
    summary = physical = None
    if not lock_only and (not candidate or (folder / "summary.json").exists()):
        summary = read("summary.json")
        check_summary(summary, hashes["lock.json"], lock["recipe"], curvature,
                      scope.read_json(speech / "refinement.json"), reader_reference(references / "reader"))
        if not candidate or (folder / "physical.json").exists():
            physical = read("physical.json")
            check_physical(physical, summary)
    elif not lock_only and (folder / "physical.json").exists():
        raise ValueError("Physical replay requires its test summary")
    return hashes, lock, summary, physical


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--results", type=Path, default=RESULTS / "guard")
    cli.add_argument("--references", type=Path, default=RESULTS, help="Root for earlier public studies")
    cli.add_argument("--lock-only", action="store_true")
    cli.add_argument("--candidate", nargs="?", const=True, type=Path, metavar="DIR",
                     help="Check available stages before all post-run digests are pinned")
    args = cli.parse_args()
    try:
        folder = args.candidate if isinstance(args.candidate, Path) else args.results
        hashes, lock, summary, physical = verify(folder, candidate=bool(args.candidate),
                                                lock_only=args.lock_only, references=args.references)
    except (OSError, ValueError, TypeError, KeyError, IndexError, OverflowError, csv.Error) as error:
        cli.exit(1, f"Audit failed: {error}\n")
    if args.candidate:
        print("Checked the available archive stages against existing pins.")
        for name, value in hashes.items():
            print(name, value)
    print("Checked frozen inputs, constraints, routing and calibration.",
          lock["rule"]["triggered"], "calls on 1,600 assistant validation prompts.")
    previous = scope.read_json(args.references / "speech/prose.json")["methods"]["weighted"]
    cached = lock["calibration"]["methods"]["earlier"]
    print(f"Earlier edit on calibration, cached minus live. Mean KL "
          f"{cached['mean_kl'] - previous['mean_kl']:+.6g} nats, "
          f"mean loss {cached['mean_loss'] - previous['mean_loss']:+.6g} nats, "
          f"top changes {cached['top_changes'] - previous['top_changes']:+d}.")
    if summary:
        print("Checked registered classifiers, reader judgments and paired comparisons.")
        for key, result in summary["outcomes"].items():
            banking, language = summary["banking"]["methods"][key], summary["language"]["methods"][key]
            status = "passed" if result["passed"] else "failed"
            print(f"{key} {status} with {banking['correct']}/2658 banking hits and "
                  f"{language['top_changes']}/1024 changed top-token predictions.")
    if physical:
        print(f"Live and cached predictions disagreed {physical['original']['disagreements']} "
              f"times before and {physical['both']['disagreements']} times after the shared edit. "
              f"The live edit changed {physical['top_changes']}/{physical['rows']} top predictions.")
    print("The audit checks aggregate consistency. Private scores and resampling draws were unavailable.")
