"""Check the full paired batch and one-token prediction record without a checkpoint."""

from __future__ import annotations
from hashlib import sha256
from pathlib import Path
import sys

if __package__:
    from . import audit_veto as audit
else:
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import audit_veto as audit

PIN = "61d032a7be0d8f5cae1ab9b7801c2bfa03069273068ae583496101c4254c0168"
METHODS = "leave write call preview revisit commit all all_write all_call all_routes".split()
BRANCHES = "best frozen extra done".split()
fields, require, same, items = audit.fields, audit.require, audit.same, audit.items


def batch(record):
    fields(record, "scores branches max_gain_error", "Implementation comparison")
    fields(record["scores"], METHODS, "Model alternatives")
    fields(record["branches"], BRANCHES, "Path choices")
    for stats in record["scores"].values():
        flips, discrepancy = items(stats, 2, "Comparison")
        audit.integer(flips, range(385), "Changed winners")
        audit.real(discrepancy, "Largest loss difference")
    for value in record["branches"].values():
        audit.integer(value, range(5), "Changed routes")
    audit.real(record["max_gain_error"], "Visible difference")


def summarize(batches):
    if not batches:
        raise ValueError("Empty report")
    for record in batches:
        batch(record)
    metrics = {
        k: dict(
            flips=sum(r["scores"][k][0] for r in batches),
            max_error=max(r["scores"][k][1] for r in batches),
        )
        for k in METHODS
    }
    return dict(
        requests=4 * len(batches),
        targets=384 * len(batches),
        metrics=metrics,
        decisions={k: sum(r["branches"][k] for r in batches) for k in BRANCHES},
        max_gain_error=max(r["max_gain_error"] for r in batches),
    )


def verify():
    plan = audit.protocol()
    archive = audit.load(audit.PATH / "summary.json", audit.PIN)
    record = audit.load(audit.PATH / "stream.json", PIN)
    fields(record, "checkpoint record device torch code restored rows", "Stream archive")
    same(
        [
            record["checkpoint"],
            record["record"],
            record["device"],
            record["torch"],
            record["restored"],
        ],
        [plan["model"], audit.PIN, archive["device"], archive["torch"], True],
        "Checkpoint or input",
    )
    keys = ("stream.py", "online.py")
    same(
        record["code"],
        {k: sha256((audit.ROOT / "veto" / k).read_bytes()).hexdigest() for k in keys},
        "Replay code changed",
    )
    fields(record["rows"], audit.DOMAINS, "Stream domains")
    batches = []
    for name in audit.DOMAINS:
        groups = items(record["rows"][name], plan["per_domain"], name)
        for g in groups:
            batches.extend(items(g, 3, "Three groups of four lanes"))
    return summarize(batches)


if __name__ == "__main__":
    try:
        s = verify()
    except (ValueError, KeyError, IndexError, OverflowError, TypeError, OSError) as exc:
        sys.exit(f"Streaming audit failed. {exc}")
    print(
        f"Checked {s['requests']} requests and {s['targets']:,} targets per policy. No model ran."
    )
    print("Changes in decision fields", s["decisions"])
    for m, x in s["metrics"].items():
        print(f"{m:14} {x['flips']:4} winner differences   {x['max_error']:.7g} largest loss gap")
