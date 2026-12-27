"""Check public refit arithmetic using the original standard-library reader auditor."""

import argparse
from collections import Counter
from hashlib import sha256
from importlib.util import module_from_spec, spec_from_file_location
import json
import math
from pathlib import Path
import re

# Load only the sibling verifier when Python's isolated mode omits the script directory.
spec = spec_from_file_location("audit_reader", Path(__file__).with_name("audit_reader.py"))
r = module_from_spec(spec)
spec.loader.exec_module(r)

ROOT = Path(__file__).resolve().parents[1]
PINS = {
    "lock.json": "ae1eb8e8109a46f46231d6715a811a1dd3342d0b795b971b33be1f8335b42f1d",
    "summary.json": "e2ff9e455fa74732a73e5c054bcc998e7e60f72ae37b05834d0b5664577e0a65",
}
PAIRS = r.contrasts(
    {
        "enabled": (
            "table hard all common gated_common constant wrong_reader original previous direct"
        ),
        "all": "hard_all table",
        "hard": "table",
        "hard_all": "table",
        "table": "original blind",
        "direct": "original",
        "direct_all": "original",
    }
)
METHODS = {key for pair in PAIRS.values() for key in pair}


def code():
    stage = r.code_hash()
    for names in (
        ("refit.md", "refit_fit.py"),
        ("refit_study.py", "refit_models.py", "refit_metrics.py"),
    ):
        h = sha256(stage.encode())
        for name in names:
            h.update((ROOT / "perspective" / name).read_text(encoding="utf8").encode())
        stage = h.hexdigest()
    return stage


def close(actual, expected, name):
    r.require(type(actual) is float and abs(actual - expected) <= 1e-10, name)


def reference(actual, old, name):
    r.same(actual["correct"], old["correct"], name + " hits")
    close(actual["loss"], old["loss"], name + " loss")


def check_lock(lock, old):
    r.fields(
        lock, "code reader_lock reader_summary history folds reused_test history_rows "
        "validation_rows validation parameters soft hard direct", "Lock"
    )
    r.same(lock["code"], code(), "Recipe")
    r.same(lock["reader_lock"], r.ARCHIVE["lock.json"], "Reader lock")
    r.same(lock["reader_summary"], r.ARCHIVE["summary.json"], "Reader summary")
    for name in ("history", "parameters"):
        r.require(re.fullmatch("[0-9a-f]{64}", lock[name]), "Invalid private digest")
    r.require(lock["history"] != lock["parameters"], "Repeated private digest")
    r.same([lock["folds"], lock["history_rows"], lock["validation_rows"], lock["reused_test"]],
           [3, 112449, r.TUNE, True], "Cohort")
    validation = lock["validation"]
    r.fields(validation, METHODS, "Validation methods")
    for name, report in validation.items():
        r.check_metric(report, r.TUNE, name)
    reference(validation["blind"], old["refit"]["selected"], "Refit")
    reference(validation["original"], old["refit_bias"]["selected"], "Original offsets")
    reference(validation["previous"], old["main"]["validation"], "Previous enabled model")
    soft = lock["soft"]
    r.fields(soft, "bias matrix enabled common validation", "Soft bank")
    r.same(soft["validation"], validation["enabled"], "Soft permissions")
    for choice, name, grid in (("bias", "table", r.BIAS), ("common", "common", r.COMMON)):
        best = r.grid(soft[choice], grid, name)
        r.same(r.metric(best), validation[name], name)
    for arm, baseline, full, gated in (
        ("soft", "table", "all", "enabled"),
        ("hard", "table", "hard_all", "hard"),
        ("direct", "original", "direct_all", "direct"),
    ):
        if arm != "soft":
            r.fields(lock[arm], "matrix enabled", arm)
        best = r.grid(lock[arm]["matrix"], r.MATRIX, arm)
        r.same(r.metric(best), validation[full], full)
        r.enabled_validation(validation[baseline], best, validation[gated], lock[arm]["enabled"])


def check_calibration(report, rows):
    r.fields(report, "correct accuracy loss brier ece bins", "Prediction summary")
    r.check_metric(r.metric(report), rows, "Prediction summary")
    close(report["accuracy"], report["correct"] / rows, "Accuracy")
    r.real(report["brier"], "Brier score", (rows - report["correct"]) / (2 * rows), 2)
    bins = report["bins"]
    r.require(isinstance(bins, list) and len(bins) == 10, "Ten calibration bins")
    total = correct = gap = 0
    for i, (n, hits, confidence) in enumerate(bins):
        total += r.count(n, rows, "Bin size")
        correct += r.count(hits, n, "Bin correct")
        r.real(confidence, "Confidence sum", n * max(i / 10, 1 / r.CLASSES) - 1e-9,
               n * (i + 1) / 10 + 1e-9)
        gap += abs(hits - confidence)
    r.same([total, correct], [rows, report["correct"]], "Calibration totals")
    close(report["ece"], gap / rows, "Calibration error")


def interval(rec, expected, limit=math.inf):
    """Private continuous effects have no public bootstrap histogram."""
    r.fields(rec, "change low high", "Interval")
    close(rec["change"], expected, "Difference")
    low = r.real(rec["low"], "Low endpoint", -limit, limit)
    r.real(rec["high"], "High endpoint", low, limit)


def check_assignment(report, old, sizes):
    r.fields(report, "pairs comments methods comparisons", "Assignment")
    r.same(report["comments"], old["split"]["comments"], "Disagreeing comments")
    # At least n-1 different-label pairs per split n-vote comment. Every
    # unanimous comment removes at least one pair from the maximum.
    upper = sum(math.comb(s, 2) * n for s, n in sizes.items()) - old["unanimous"]["comments"]
    lower = old["split"]["rows"] - old["split"]["comments"]
    total = r.count(report["pairs"], upper, "Disagreements", lower)
    methods = report["methods"]
    r.fields(methods, "blind table hard enabled", "Assignment predictions")
    for value in methods.values():
        r.fields(value, "correct ties accuracy", "Assignment metrics")
        hits = r.count(value["correct"], total, "Assignment hits")
        ties = r.count(value["ties"], total - hits, "Assignment ties")
        close(value["accuracy"], (hits + 0.5 * ties) / total, "Assignment accuracy")
    r.same(methods["blind"]["ties"], total, "Identical blind scores must tie")
    pairs = report["comparisons"]
    r.fields(pairs, "enabled_minus_table enabled_minus_hard", "Assignment contrasts")
    for name in ("table", "hard"):
        expected = methods["enabled"]["accuracy"] - methods[name]["accuracy"]
        interval(pairs["enabled_minus_" + name], expected, 1)


def check_summary(report, old):
    r.fields(report, "reused_test comments rows draws seed methods comparisons assignment goals "
             "lock features", "Reused test")
    for key in ("comments", "rows", "draws", "seed", "features"):
        r.same(report[key], old[key], "Original " + key)
    r.same(report["reused_test"], True, "Reused test disclosure")
    methods, pairs = report["methods"], report["comparisons"]
    r.fields(methods, METHODS, "Test methods")
    for metric in methods.values():
        check_calibration(metric, r.ROWS)
    for name, prior in (("blind", "refit"), ("original", "refit_table"), ("previous", "enabled")):
        reference(methods[name], old["methods"][prior], name)

    sizes = Counter()
    for size, _, n in old["comparisons"]["enabled_minus_table"]["groups"]:
        sizes[size] += n
    r.fields(pairs, PAIRS, "Paired comparisons")
    for name, (a, b) in PAIRS.items():
        pair = pairs[name]
        r.fields(pair, "fixed broken groups accuracy loss", name)
        interval(pair["loss"], methods[a]["loss"] - methods[b]["loss"])
        flat = {k: pair[k] for k in ("fixed", "broken", "groups")}
        bins = r.check_pair(dict(**flat, **pair["accuracy"]), methods[a], methods[b])
        r.require(bins == sizes, "Changed comment frequencies")
    r.check_triangles(pairs, PAIRS)
    check_assignment(report["assignment"], old, sizes)
    primary = pairs["enabled_minus_table"]["accuracy"]
    passed = primary["change"] >= 0.0025 and primary["low"] > 0
    both = passed and pairs["enabled_minus_hard"]["accuracy"]["low"] > 0
    r.same(report["goals"], dict(over_offsets=passed, over_both=both), "Registered thresholds")


def read(folder, pins, check=True):
    raw = [(folder / name).read_bytes() for name in ("lock.json", "summary.json")]
    hashes = [sha256(b).hexdigest() for b in raw]
    if check:
        r.same(hashes, [pins[name] for name in ("lock.json", "summary.json")], "Archive pins")
    lock, summary = [json.loads(b, object_pairs_hook=r.unique) for b in raw]
    r.same(summary["lock"], hashes[0], "Frozen choices")
    return lock, summary


def verify(folder, *, candidate=False):
    old, prior = read(ROOT / "results" / "reader", r.ARCHIVE)
    r.check_lock(old)
    lock, report = read(folder, PINS, check=not candidate)
    check_lock(lock, old)
    check_summary(report, prior)
    return report


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--results", type=Path, default=ROOT / "results" / "refit_reader")
    cli.add_argument("--candidate", action="store_true", help="Skip new result byte pins only")
    args = cli.parse_args()
    try:
        report = verify(args.results, candidate=args.candidate)
    except (OSError, ValueError, KeyError, TypeError, IndexError, OverflowError) as e:
        cli.exit(1, f"Refit audit failed: {e}\n")
    print("Checked", report["rows"], "reused judgments and", len(PAIRS), "accuracy contrasts.")
    print("Goals", report["goals"])
    print("Aggregate checks only. No private fits or exact interval replay.")
