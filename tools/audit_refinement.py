"""Verify the frozen shared-update choices, physical checks and paired speech totals."""

import argparse
from collections import Counter
import math
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
if __package__:
    from . import audit_enumeration as enumeration
else:
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(ROOT / "tools"))
    import audit_enumeration as enumeration

scope, speech = enumeration.scope, enumeration.vote.speech
same, require = scope.same, scope.require
SELECTION = "61bb5bda54e559cfd6debbbd7245daa7404acd9ecbf22c172b6eb035292a3e16"
# Post-run digest for measurements requiring private predictions and feature matrices.
ARCHIVE = "08eb9926aae2c1b3cd7dad28bdbfab3d7ec8b2fa69d1ede271b2372574dcdb8d"
GRID = [0.001, 0.005, 0.01, 0.05, 0.2, 1.0, 5.0]
PRIMARY = "wide_all"
FITS = {"narrow_late", "narrow_all", "wide_late", PRIMARY, "pool_z", "pool_xz"}
CONTROLS = {"initial", "write"}
PATCHES = (FITS - {"pool_z", "pool_xz"}) | {"write"}


def check_patches(patches, denominator, frozen=None):
    require(set(patches) == PATCHES, "Physical patch set")
    require(type(denominator) is float and 0 < denominator < math.inf, "Projection norm")
    seen = set()
    for key, p in patches.items():
        sha, norm, error = p["sha256"], p["norm"], p["max_score_error"]
        require(re.fullmatch("[0-9a-f]{64}", sha) and sha not in seen, "Patch identity")
        seen.add(sha)
        require(speech.count(p["rank"], 13) and p["rank"] > 0, "Patch rank")
        require(type(norm) is float and 0 < norm < math.inf, "Patch norm")
        same(p["relative_norm"], norm / denominator, "Relative norm")
        same(p["different"], 0, "Physical discrepancies")
        require(type(error) is float and 0 <= error <= 1e-9, "Physical score drift")
        if frozen is not None:
            same(p, dict(frozen[key], max_score_error=error), "Frozen patch")


def check_selection(plan):
    basis = plan["basis"]
    same(basis["lock"], speech.LOCK, "Original lock")
    same(basis["code"], scope.source_hash(ROOT / "forwarding", "refinement.py refinement.md"),
         "Procedure")
    require(re.fullmatch("[0-9a-f]{64}", basis["state"]), "Fitted state")
    same([plan["rows"], plan["primary"]], [speech.TUNE, PRIMARY], "Validation plan")
    check_patches(plan["physical"], plan["projection_norm"])
    table = plan["tuning"]
    same(table["penalties"], GRID, "Penalty list")
    controls, grid = table["controls"], table["correct"]
    require(set(controls) == CONTROLS and set(grid) == FITS, "Validation systems")
    require(all(speech.count(c, speech.TUNE) for c in controls.values()), "Validation controls")
    chosen = {}
    for name, counts in grid.items():
        require(len(counts) == len(GRID) and all(speech.count(c, speech.TUNE) for c in counts),
                "Validation counts")
        correct, penalty = max(zip(counts, GRID, strict=True))
        chosen[name] = dict(correct=correct, penalty=penalty)
    same(chosen, table["chosen"], "Validation choices")
    same(grid["narrow_late"][GRID.index(0.05)], controls["write"], "Original all-write fit")


def check_scores(report, plan, prior, ceiling):
    same(report["selection"], SELECTION, "Selection reference")
    for key in ("rows", "group_count", "draws", "seed", "test_features"):
        same(report[key], prior[key], key)
    check_patches(report["physical"], plan["projection_norm"], plan["physical"])
    systems = FITS | CONTROLS
    locales = report["by_locale"]
    require(set(locales) == set(prior["by_locale"]), "Locale coverage")
    for code, row in locales.items():
        ref = prior["by_locale"][code]
        same(row["rows"], ref["rows"], "Locale size")
        require(set(row["correct"]) == systems
                and all(speech.count(c, row["rows"]) for c in row["correct"].values()),
                "Locale hits")
        for name in CONTROLS:
            same(row["correct"][name], ref["correct"][name], "Original control")
    counts = {k: sum(r["correct"][k] for r in locales.values()) for k in systems}
    same(report["correct"], counts, "Correct totals")
    pairs = report["comparisons"]
    require(set(pairs) == systems - {PRIMARY}, "Comparison set")
    sizes = Counter()
    old = prior["comparisons"]["write_minus_initial"]
    for size, _, freq in old["clusters"]:
        sizes[size] += freq
    for k, pair in pairs.items():
        groups = speech.check_pair(pair, PRIMARY, k, list(locales.values()), speech.GROUPS)
        require(groups == sizes, "Recording sizes")
    x, y = pairs["initial"]["disagree"], pairs["write"]["disagree"]
    require(abs(x - y) <= old["disagree"] <= x + y, "Control disagreement triangle")
    margin = counts[PRIMARY] - ceiling
    same(report["minus_ceiling"], margin, "Difference from oracle")
    same(report["above_ceiling"], margin > 0, "Oracle comparison")
    same(report["positive_vs_write"], pairs["write"]["low"] > 0, "Interval criterion")


def verify(folder, lock_only=False, record=None, result=None):
    record = record or folder / "refinement_lock.json"
    plan = scope.read_json(record)
    original = folder / "lock.json"
    require(scope.digest(original) == speech.LOCK, "Original speech lock digest")
    initial = scope.read_json(original)["history"]["self"][0]["correct"][0]
    same(plan["tuning"]["controls"]["initial"], initial, "Initial validation control")
    check_selection(plan)
    require(scope.digest(record) == SELECTION, "Pre-score selection digest")
    if lock_only:
        return plan
    ceiling = enumeration.verify(folder)["unrestricted"]["best_correct"]
    prior = scope.read_json(folder / "summary.json")
    path = result or folder / "refinement.json"
    report = scope.read_json(path)
    check_scores(report, plan, prior, ceiling)
    require(scope.digest(path) == ARCHIVE, "Published measurements digest")
    return report


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--results", type=Path, default=ROOT / "results/speech")
    cli.add_argument("--record", type=Path)
    cli.add_argument("--result", type=Path)
    cli.add_argument("--lock-only", action="store_true")
    args = cli.parse_args()
    try:
        checked = verify(args.results, args.lock_only, args.record, args.result)
    except (OSError, ValueError, TypeError, IndexError, KeyError, OverflowError) as error:
        cli.exit(1, f"Audit failed: {error}\n")
    print("Verified six validation selections and five physical patch records.")
    if not args.lock_only:
        print("Full-width shared correction", checked["correct"][PRIMARY], "of", checked["rows"],
              "and", checked["minus_ceiling"], "relative to the original placement ceiling.")
        print("Checked paired counts and interval plausibility. Private predictions were unavailable.")
