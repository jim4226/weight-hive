"""Check the live WikiText continuation comparison using only public records."""

import argparse
import csv
import math
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
if __package__:
    from . import audit_curvature as curve
else:
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(ROOT / "tools"))
    import audit_curvature as curve

scope, same, require = curve.scope, curve.same, curve.require
finite, count = curve.finite, curve.old.speech.count
ROWS, CONTEXT, DRAWS = 512, 64, 10000
TEXT = "204929b7ff9d6184953f867dedb860e40aa69c078fc1e54b3baaa8fb28511c4c"
# The sampling and bootstrap seeds are in the source and protocol, not the aggregate JSON.
FILES = "prose.py prose.md ../hive/live_check.py ../direct/run.py ../hive/extract.py"
SOURCE = "d8a00662ffc222341cc899d8882157c264edd8943ef8277f1204454a7019d9bf"
# The sampled prefixes, model logits and resampling draws are private.
ARCHIVE = "d6ce0d6d8de7ea8fcd59164c0e4119a53f1632889dd5264bb04011808ca802ab"


def fields(obj, keys, name):
    require(type(obj) is dict and set(obj) == set(keys.split()), f"Unexpected {name} fields")


def loss_limit(row, vocab):
    """Every miss costs at least log(2) nats. A hit costs at most log(vocab)."""
    hits, mean = row["hits"], row["mean_loss"]
    require(count(hits, ROWS) and finite(mean) and mean >= 0, "Invalid token hits or loss")
    misses = ROWS - hits
    total = mean * ROWS
    require(math.isfinite(total) and total + 1e-12 >= misses * math.log(2), "Loss below miss floor")
    if misses:
        return total - (misses - 1) * math.log(2)
    require(mean <= math.log(vocab) + 1e-12, "Loss above all-hit ceiling")
    return min(total, math.log(vocab))


def paired_loss(base, row, base_limit, limit):
    pair = row["loss_change"]
    fields(pair, "change low high", "paired loss")
    value, low, high = (pair[k] for k in ("change", "low", "high"))
    before, after = base["mean_loss"], row["mean_loss"]
    require(finite(value) and math.isclose(value, after - before, abs_tol=1e-12, rel_tol=1e-12),
            "Paired loss difference")
    require(finite(low) and finite(high) and -base_limit <= low <= value <= high <= limit,
            "Paired loss interval")
    # For nonnegative losses A and B, E[(A-B)^2] <= max(A)E[A]+max(B)E[B].
    # Apply the same conservative one-sided tail check as for the KL intervals.
    variance = max(0.0, base_limit * before + limit * after - value**2) / ROWS
    radius = math.sqrt(variance * (1 / 0.015 - 1))
    require(max(high - value, value - low) <= radius + 1e-12, "Implausible loss interval")
    if row["max_kl"] == 0:
        require(max(abs(low), abs(high)) <= 1e-12, "Unchanged probabilities with changed losses")


def check(report, curvature):
    fields(report, "inputs device torch rows eligible context tokens draws methods initial primary "
           "original_restored", "report")
    same(report["inputs"], dict(text=TEXT, evidence=curve.ARCHIVE), "Input identities")
    same([report[k] for k in ("rows", "context", "tokens", "draws")],
         [ROWS, CONTEXT, curvature["tokens"], DRAWS], "Continuation design")
    require(type(report["eligible"]) is int and report["eligible"] >= ROWS, "Eligible prefixes")
    require(report["device"] in ("cpu", "cuda") and type(report["torch"]) is str
            and re.fullmatch(r"[0-9]+\.[0-9]+\.[0-9]+[a-zA-Z0-9+._-]*", report["torch"]),
            "Invalid runtime record")
    require(report["original_restored"] is True, "Final restoration")
    base = report["initial"]
    fields(base, "hits mean_loss", "initial")
    base_limit = loss_limit(base, report["tokens"])
    methods = report["methods"]
    fields(methods, " ".join(curve.METHODS), "methods")
    for name, row in methods.items():
        fields(row, "changed_weights relative_norm restored hits top_changes mean_loss loss_change "
               "mean_kl max_kl", "method")
        require(row["restored"] is True, f"{name} restoration")
        weights = row["changed_weights"]
        require(count(weights, 896 * 4864) and weights > 0, "Changed projection weights")
        expected = curvature["policies"]["wide_all"][name]["relative_norm"]
        # The live check norms the realized float32 change after rounding the sum.
        norm = row["relative_norm"]
        require(finite(norm) and norm > 0 and math.isclose(norm, expected, rel_tol=1e-4),
                f"{name} relative norm")
        limit = loss_limit(row, report["tokens"])
        curve.check_language(row, ROWS)
        # Both correct implies the same winner. Two wrong answers may still disagree.
        a, b = base["hits"], row["hits"]
        require(abs(a - b) <= row["top_changes"] <= 2 * ROWS - a - b, "Infeasible hit changes")
        paired_loss(base, row, base_limit, limit)
    fields(report["primary"], "low change high", "primary")
    curve.check_interval(report["primary"], methods["protected"], methods["weighted"], ROWS)


def verify(folder, old_folder=ROOT / "results/scope", candidate=None):
    require(scope.source_hash(ROOT / "forwarding", FILES) == SOURCE, "Prose source or protocol")
    prior = curve.verify(folder, old_folder)
    path = candidate if candidate is not None else folder / "prose.json"
    report = scope.read_json(path)
    check(report, prior)
    if candidate is None:
        require(scope.digest(path) == ARCHIVE, "Published continuation digest")
    return report


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--results", type=Path, default=ROOT / "results/speech")
    cli.add_argument("--scope", type=Path, default=ROOT / "results/scope")
    cli.add_argument("--candidate", type=Path,
                     help="Check an unpublished output and print its unverified digest")
    args = cli.parse_args()
    try:
        data = verify(args.results, args.scope, args.candidate)
        if args.candidate is not None:
            print("Unpublished candidate. Unverified SHA-256", scope.digest(args.candidate))
        else:
            print("Verified the published continuation digest.")
    except (OSError, ValueError, TypeError, KeyError, IndexError, OverflowError, csv.Error) as error:
        cli.exit(1, f"Audit failed: {error}\n")
    print(f"Checked {ROWS} next-token outcomes per method after {CONTEXT} tokens of context.")
    print("Hits", data["initial"]["hits"], "before edits.")
    for key in curve.METHODS:
        row = data["methods"][key]
        print(key, row["hits"], "hits,", row["top_changes"], "changed winners,",
              f"mean KL {row['mean_kl']:.8g}, mean loss {row['mean_loss']:.8g} nats.")
    primary = data["primary"]
    print(f"Weighted minus protected KL {primary['change']:.8g} nats "
          f"(95% interval {primary['low']:.8g} to {primary['high']:.8g}).")
    print("Checked aggregates and interval bounds. No prefixes, logits or bootstrap draws replayed.")
