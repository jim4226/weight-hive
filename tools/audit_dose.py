"""Check all size controls, target assignments, diagnostic counts and paired intervals."""

from __future__ import annotations

from hashlib import sha256
import math
from pathlib import Path
import runpy
import sys

if __package__:
    from . import audit_shelf as base
else:
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import audit_shelf as base

ROOT = base.ROOT
PATH = ROOT / "results/dose"
require, same, fields, items = base.require, base.same, base.old.fields, base.items
integer, real = base.rows.integer, base.rows.real
LOCK = "735cbfb17e3ab23208294418e8390960cf8680069108045c204059e65749c8da"
PIN = "da65ca318145c3cbaa765964e31c439d9e2ffead1838049df2a06fdad6b09758"
OWNERS = "6122c368df5bf9979b1312d17edc51d5e57efb75cbeabe02ada2d417f75f94cc"
TYPES = ("manuals", "articles")


def protocol():
    base.protocol()
    plan = base.load(PATH / "lock.json", LOCK)
    same(plan["shelf"], base.LOCK, "Earlier shelf protocol")
    same(plan["earlier_result"], base.PIN, "Earlier shelf observations")
    same(
        plan["files"],
        {
            name: sha256((ROOT / "dose" / name).read_bytes()).hexdigest()
            for name in ("study.py", "outcome.py", "design.md", "source.py", "engine.py")
        },
        "Method changed",
    )
    return plan


def validate_request(row, methods):
    fields(row, "owner nearest gated actions transitions weight large_fraction metrics", "Request")
    integer(row["owner"], (0, 1, 2, 4, 8), "Source assignment")
    choice = integer(row["nearest"], (1, 2, 4, 8), "Forced selection")
    integer(row["gated"], (0, choice), "Gated selection")
    counts = items(row["actions"], 3, "Feedback decisions")
    for count in counts:
        integer(count, range(97), "Action count")
    # The first action breaks a three-way tie in favor of the clean checkpoint.
    require(sum(counts) == 96 and counts[0] >= 1, "Feedback denominator")
    switches = integer(row["transitions"], range(96), "Transition count")
    require(
        sum(c > 0 for c in counts) - 1 <= switches <= min(95, 2 * (96 - max(counts))),
        "Unreachable transition count",
    )
    mix = items(row["weight"], 3, "Mean mixture")
    for value in mix:
        real(value, "Mixture component", 0, 1)
        require(value >= 1 / 288 - 1e-10, "Missing uniform first action")
    require(abs(sum(mix) - 1) < 1e-10, "Mixture mass")
    real(row["large_fraction"], "Mean confidence", 0.5 / 96 - 1e-10, 1 - 0.5 / 96 + 1e-10)
    table = row["metrics"]
    fields(table, methods, "Methods")
    original = table["leave"]
    base.rows.cell(original, unchanged=True)
    for value in table.values():
        base.rows.cell(value, original)
    same(table["gated"], table["nearest" if row["gated"] else "leave"], "Invalid gated output")


def validate_group(group, methods):
    fields(group, "target_norm rescale expert_scales relative_error rows", "Group")
    require(real(group["target_norm"], "Target") > 0, "Zero correction")
    scale = real(group["rescale"], "Shared scale")
    require(scale >= 0.25 - 1e-6, "Sum larger than the sum of individual norms")
    real(group["relative_error"], "Norm discrepancy", 0, 1e-5)
    scales = items(group["expert_scales"], 4, "Individual scales")
    require(all(real(s, "Expert multiplier") > 0 for s in scales), "Degenerate expert")
    # Four times the mean norm equals the sum of the originals.
    require(abs(math.fsum(1 / x for x in scales) - 4) < 1e-8, "Not normalized to mean norm")
    sample = items(group["rows"], 12, "Requests")
    for row in sample:
        validate_request(row, methods)
    same(sorted(r["owner"] for r in sample), [0, 0, 0, 0, 1, 1, 2, 2, 4, 4, 8, 8], "Owner multiset")


def independent(record, methods):
    for domain in ("all", *TYPES):
        groups = [g for k in TYPES if domain in ("all", k) for g in record["groups"][k]]
        data = record["summary"][domain]
        for k in methods:
            for subset, flag in (("all", None), ("returning", True), ("new", False)):
                cells = [
                    r["metrics"][k]
                    for g in groups
                    for r in g["rows"]
                    if flag is None or bool(r["owner"]) == flag
                ]
                loss, hit, fixed, bad = map(math.fsum, zip(*cells, strict=True))
                t = data["methods"][k][subset]
                same(
                    [t["correct"], t["repaired"], t["spoiled"]],
                    [int(hit), int(fixed), int(bad)],
                    "Counts",
                )
                require(abs(t["nats"] - loss / (96 * len(cells))) < 1e-10, "Unexpected loss")

        def gains(k):
            return [sum(r["metrics"][k][0] for r in g["rows"]) for g in groups]

        diffs = [a - b for a, b in zip(gains("write"), gains("call"), strict=True)]
        primary = data["contrasts"]["call_over_write"]
        same(primary["wins"], sum(x > 0 for x in diffs), "Number of wins")
        require(
            abs(primary["nats"] - math.fsum(diffs) / (len(groups) * 1152)) < 1e-10, "Primary margin"
        )


def verify():
    plan = protocol()
    d = base.load(PATH / "summary.json", PIN)
    fields(d, "lock torch device restored summary groups", "Dose archive")
    same(
        [d["lock"], d["torch"], d["device"], d["restored"]],
        [LOCK, "2.5.1+cu121", "cuda", True],
        "Run",
    )
    fields(d["groups"], TYPES, "Sources")
    for key in TYPES:
        for g in items(d["groups"][key], plan["per_domain"], key):
            validate_group(g, plan["methods"])
    owners = bytes(r["owner"] for k in TYPES for g in d["groups"][k] for r in g["rows"])
    require(sha256(owners).hexdigest() == OWNERS, "Wrong request order")
    independent(d, plan["methods"])
    reducer = runpy.run_path(str(ROOT / "dose/outcome.py"))
    same(
        [reducer["SEED"], reducer["DRAWS"], reducer["METHODS"]],
        [plan["bootstrap"], plan["draws"], plan["methods"]],
        "Summary settings",
    )
    same(d["summary"], reducer["report"](d["groups"]), "Recalculated results or intervals")
    return d["summary"]


if __name__ == "__main__":
    try:
        summary = verify()
    except (OSError, ValueError, TypeError, KeyError, OverflowError, IndexError) as error:
        sys.exit(f"Size audit failed. {error}")
    for key, record in summary.items():
        pair = record["contrasts"]["call_over_write"]
        print(
            f"{key} {record['targets']:,} targets. Call vs write {pair['nats']:+.6f} "
            f"nats saved, {pair['net']:+} net correct."
        )
    print("Verified the recorded groups and reconstructed all intervals. No model ran.")
