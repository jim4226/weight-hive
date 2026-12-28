"""Recompute conditional placement controls and cross-check live observations."""

from __future__ import annotations
from hashlib import sha256
from math import isfinite
from pathlib import Path
import runpy
import sys

if __package__:
    from . import audit_shelf as base
else:
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import audit_shelf as base

require, same = base.require, base.same
MATCH = "2018dff2bad0fa5ee3d2318cef51118e5fcb5f9de3af3da328ad1ac1c97c6ae2"
SOURCE = "adbd69025b652f7420d9aea7982e630822c929a20305aa60ea25264a02f04998"
PIN = "5cd32c64f502f1b68824bfde00d2632e642cfa6c52984a7a51d74ebee3739963"
FILES = ("shelf/serving_trial.py", "shelf/service.py", "shelf/service.md")


def check(live, prior):
    base.old.fields(live, "files lock archive torch device rows", "Service record")
    same(
        live["files"],
        {k: sha256((base.ROOT / k).read_bytes()).hexdigest() for k in FILES},
        "Service files",
    )
    same(live["lock"], base.LOCK, "Original lock")
    same(live["archive"], base.PIN, "Control archive")
    for k in ("torch", "device"):
        same(live[k], prior[k], k)
    base.items(live["rows"], 33, "Live groups")
    summary = dict(
        requests=0,
        targets=0,
        calls=0,
        writes=0,
        correct=0,
        changed_masks=0,
        route_disagreements=0,
        winner_disagreements=0,
        max_cosine_error=0.0,
        max_loss_error=0.0,
        prior_correct=0,
    )
    for a, b in zip(live["rows"], prior["rows"], strict=True):
        base.old.fields(
            a,
            "mask routes calls correct nll_sum route_disagreements winner_disagreements max_cosine_error max_loss_error restored",
            "Service group",
        )
        same(a["restored"], True, "Restoration")
        mask = base.rows.integer(a["mask"], range(-1, 16), "Installed subset")
        bits = base.rows.bits(a["routes"], 12, "Prefix choices")
        summary["changed_masks"] += int(mask != b["validation"]["plan"]["chosen"])
        writes = max(mask, 0).bit_count()
        calls = sum(mask >= 0 and bool(x & ~mask) for x in bits)
        same(a["calls"], calls, "Number of active specialists")
        same(
            a["route_disagreements"],
            sum(x != y for x, y in zip(bits, b["routed"], strict=True)),
            "Routes versus unedited references",
        )
        base.rows.integer(a["winner_disagreements"], range(1153), "Winner differences")
        base.rows.quality(a["nll_sum"], a["correct"], 1152)
        for k in ("max_cosine_error", "max_loss_error"):
            require(
                type(a[k]) is float and isfinite(a[k]) and 0 <= a[k], "Invalid peak discrepancy"
            )
            summary[k] = max(summary[k], a[k])
        reference = [
            w[0 if mask < 0 else mask | r] for w, r in zip(b["weights"], b["routed"], strict=True)
        ]
        expected = sum(x[0] for x in reference)
        require(
            abs(a["nll_sum"] - expected) <= a["max_loss_error"] * 1152 + 0.002,
            "Per-token discrepancies cannot explain the group loss",
        )
        previous = sum(x[1] for x in reference)
        require(
            abs(previous - a["correct"]) <= a["winner_disagreements"], "Inconsistent winner count"
        )
        summary["targets"] += 1152
        summary["requests"] += 12
        summary["prior_correct"] += previous
        summary["writes"] += writes
        for name in ("calls", "correct", "route_disagreements", "winner_disagreements"):
            summary[name] += a[name]
    return summary


def verify():
    data = base.verify()
    matched = base.load(base.PATH / "matched.json", MATCH)
    path = base.ROOT / "shelf/match.py"
    require(sha256(path.read_bytes()).hexdigest() == SOURCE, "Conditional analysis changed")
    same(matched, runpy.run_path(str(path))["report"](data["rows"]), "Matched analysis")
    return check(base.load(base.PATH / "service.json", PIN), data)


if __name__ == "__main__":
    try:
        result = verify()
    except (OSError, ValueError, IndexError, TypeError, OverflowError, KeyError) as error:
        sys.exit(f"Service audit failed. {error}")
    print(
        f"Live trace across {result['requests']} requests, {result['calls']} calls and "
        f"{result['correct']} correct out of {result['targets']:,}."
    )
    print(
        f"{result['changed_masks']} placements, {result['route_disagreements']} routes and "
        f"{result['winner_disagreements']} top choices differed. Rebuilt matched controls."
    )
