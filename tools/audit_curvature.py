"""Check sensitivity-weighted edits against the public refinement and retention archives."""

import argparse
import csv
import math
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if __package__:
    from . import audit_refinement as ref, audit_retention as old
else:
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(ROOT / "tools"))
    import audit_refinement as ref
    import audit_retention as old

scope, require, same = old.scope, old.require, old.same
SETTINGS = ("write", "wide_all", "wide_late")
METHODS = ("free", "protected", "weighted")
FILES = "curvature.py curvature.md protection.py retention.py ../scope/physical.py ../hive/intent_data.py"
SOURCE = "ff931bcd3bae008de02207e94ec601162153a0c1c23a73324b3b84df1caa6cb3"
# Post-run pin. The vocabulary logits and paired family values do not leave the study.
ARCHIVE = "e5434d4c44c8a3d92ce8cd8830b9ca1458845201a88024230bbb2c38d8933141"


def finite(x):
    return type(x) is float and math.isfinite(x)


def check_language(row, prompts):
    mean, peak = row["mean_kl"], row["max_kl"]
    require(finite(mean) and finite(peak) and 0 <= mean <= peak <= prompts * mean,
            "Impossible KL moments")
    changes = row["top_changes"]
    require(old.speech.count(changes, prompts) and (mean > 0 or changes == 0),
            "Invalid top-token changes")


def check_interval(pair, before, after, families):
    """Check the paired mean exactly up to roundoff and bound the bootstrap endpoints."""
    low, center, high = (pair[k] for k in ("low", "change", "high"))
    expected = after["mean_kl"] - before["mean_kl"]
    require(finite(center) and math.isclose(center, expected, abs_tol=1e-15, rel_tol=1e-12),
            "Paired KL change")
    require(finite(low) and finite(high)
            and -before["max_kl"] <= low <= center <= high <= after["max_kl"],
            "Paired interval support")
    # KL is nonnegative. Squared family-mean differences are bounded on average by
    # E[A²+B²] <= max(A) E[A] + max(B) E[B]. Resampling F families divides variance by F.
    second = sum(x["max_kl"] * x["mean_kl"] for x in (before, after))
    variance = max(0.0, second - expected**2) / families
    # Cantelli's one-sided bound with 0.01 tail-probability slack for 10,000 draws.
    radius = math.sqrt(variance * (1 / 0.015 - 1))
    require(max(center - low, high - center) <= radius + 1e-15, "Implausible KL interval")


def check_reference(row, previous, free_norm):
    """The original all-write free and protected solves were also reported in retention."""
    actual, prior = row["old"], previous["old"]
    for key in ("pooled", "routed", "call_changes", "lookup_changes"):
        same(actual[key], prior[key], "Earlier all-write decisions")
    for key in ("pooled_score_shift", "shared_score_shift"):
        require(math.isclose(actual[key], prior[key], abs_tol=1e-12, rel_tol=1e-12),
                "Earlier all-write drift")
    require(math.isclose(row["relative_norm"], free_norm * previous["norm_ratio"], rel_tol=1e-12),
            "Earlier all-write norm")


def check(report, baseline, refinement, retention, live):
    same(report["inputs"], dict(old.INPUTS, choice=ref.SELECTION, scores=ref.ARCHIVE),
         "Study identities")
    tokens = live["tests"]["free"]["language"]["valid_tokens"]
    same([report[k] for k in ("tokens", "calibration", "prompts", "families", "draws", "seed")],
         [tokens, 512, 256 * len(scope.LANGUAGES), 256, 10000, 42421], "Sampling design")
    policies, intervals = report["policies"], report["intervals"]
    require(set(policies) == set(intervals) == set(SETTINGS), "Proposal coverage")
    for name, methods in policies.items():
        require(set(methods) == set(METHODS), "Protection methods")
        minimum = refinement["physical"][name]["relative_norm"]
        last = 0.0
        for mode in METHODS:
            row = methods[mode]
            norm = row["relative_norm"]
            # The unconstrained and protected Euclidean solves minimize norm over
            # nested feasible sets. The weighted solve obeys the protected constraints.
            require(finite(norm) and norm > 0 and norm >= last, "Edit norm order")
            last = norm
            if mode == "free":
                require(math.isclose(norm, minimum, rel_tol=1e-12), "Original refinement norm")
            if name == "write" and mode != "weighted":
                prior = retention["policies"]["write"]["free" if mode == "free" else "registered"]
                check_reference(row, prior, minimum)
            old.check_old(row["old"], baseline, "free" if mode == "free" else "registered", 1e-9)
            same(row["speech_changed"], 0, "Speech decisions")
            require(finite(row["max_score_shift"]) and 0 <= row["max_score_shift"] <= 1e-9,
                    "Speech score drift")
            check_language(row, report["prompts"])
        check_interval(intervals[name], methods["protected"], methods["weighted"], report["families"])


def verify(folder, old_folder=ROOT / "results/scope"):
    require(scope.source_hash(ROOT / "forwarding", FILES) == SOURCE, "Curvature source or protocol")
    refinement = ref.verify(folder)
    retention, live = old.verify(folder, old_folder)
    baseline, _ = old.baselines(old_folder)
    path = folder / "curvature.json"
    report = scope.read_json(path)
    check(report, baseline, refinement, retention, live)
    require(scope.digest(path) == ARCHIVE, "Curvature measurement digest")
    return report


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--results", type=Path, default=ROOT / "results/speech")
    cli.add_argument("--scope", type=Path, default=ROOT / "results/scope")
    args = cli.parse_args()
    try:
        data = verify(args.results, args.scope)
    except (OSError, ValueError, TypeError, IndexError, KeyError, OverflowError, csv.Error) as error:
        cli.exit(1, f"Audit failed: {error}\n")
    print("Verified nine speech comparisons and six protected old-task comparisons.")
    for proposal in SETTINGS:
        rows = data["policies"][proposal]
        a, b = rows["protected"], rows["weighted"]
        print(proposal, f"mean KL {a['mean_kl']:.8g} to {b['mean_kl']:.8g} nats,",
              f"top changes {a['top_changes']} to {b['top_changes']},",
              f"relative norm {a['relative_norm']:.2%} to {b['relative_norm']:.2%}.")
    print("Checked paired means and interval bounds. Raw logits and family draws remain private.")
