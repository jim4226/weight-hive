"""Check the live paths against the *same* sixteen offline requests."""

from __future__ import annotations
from hashlib import sha256
import argparse
import json
import math
from pathlib import Path
import sys

if __package__:
    from . import audit_blind as source
else:
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import audit_blind as source

PIN = "048b90f623fce8a6db22f4a0c0d9a4121c4c7c18d2e61fb9b59a73b19c0de91a"
require = source.require
ROUTES = dict(
    leave="leave", write="w0.01", factorized="w0.01", blind="w0.01", text="text", blind_text="text"
)
CONDITIONAL = {"blind": "chosen", "blind_text": "text_gate"}


def check(data, summary):
    """Compare first-round outputs. Timing variation cannot be replayed statically."""
    for k in ("device", "lock", "torch"):
        require(data[k] == summary[k], "Different " + k)
    b = data["benchmark"]
    for key, v in dict(
        seed=510416, pairs=4, requests=16, targets=1536, rounds=3, warmups_per_method_per_pair=1
    ).items():
        require(type(b[key]) is int and b[key] == v, "Incorrect " + key)
    require(
        b["torch"] == summary["torch"] and b["device"] == summary["device"], "Different runtime"
    )
    require(len(b["setup"]) == 4, "Wrong number of setups")
    for i, setup in enumerate(b["setup"]):
        require(setup["restored"] is True, "Original weight not restored")
        source.count(setup["changed_weights"], 896 * 4864, "changed weights", 1)
        for k in ("store_text_ns", "enroll_ns", "install_ns", "restore_ns"):
            require(type(setup[k]) is int and setup[k] > 0, "Nonpositive setup latency")
        require(
            setup["bytes"] == dict(**summary["storage"][i], dense=896 * 4864 * 4), "Wrong payload"
        )
    require(set(b["checks"]) == {"write", "blind", "blind_text", "repeats"}, "Missing checks")
    for k, check in b["checks"].items():
        require(check["winner_disagreements"] == 0, "Winner mismatch on " + k)
        if k != "write":
            require(check["decision_disagreements"] == 0, "Route mismatch on " + k)
        require(0 <= check["max_abs_loss"] < 0.001, "Excessive discrepancy on " + k)
    queries = [q for group in summary["records"][:4] for q in group]
    require(len(queries) == 16, "Need exactly sixteen requests")
    require(set(b["methods"]) == set(ROUTES), "Missing timing method")
    for mode, target in ROUTES.items():
        m = b["methods"][mode]
        totals = []
        calls = 0
        for q in queries:
            use = q["votes"][CONDITIONAL[mode]] if mode in CONDITIONAL else True
            if mode not in ("leave", "write"):
                calls += int(use)
            totals.append(q["scores"][target if use else "leave"])
        require(m["calls"] == calls, "Call mismatch on " + mode)
        require(m["probes"] == (16 if mode == "blind_text" else 0), "Incorrect preview cost")
        require(
            m["correct"] == sum(row[1] for row in totals),
            "Batch-one correctness changed on " + mode,
        )
        gap = abs(m["nll_sum"] - math.fsum(row[0] for row in totals)) / 1536
        require(gap < 0.0001, "Loss discrepancy on " + mode)
        t = m["round_ns"]
        require(len(t) == 3 and all(type(x) is int and x > 0 for x in t), "Invalid elapsed time")
        require(0 < m["p50_ns"] <= sum(t) / 24, "Infeasible median response time")
        if b["device"] == "cuda":
            require(
                type(m["peak_extra_bytes"]) is int and m["peak_extra_bytes"] > 0,
                "Missing memory use",
            )
    return b


def verify(*, candidate=False):
    _, _, summary = source.verify()
    raw = (source.RESULTS / "timing.json").read_bytes()
    stamp = sha256(raw).hexdigest()
    require(stamp == PIN or (PIN is None and candidate), "Different timing artifact")
    return stamp, check(json.loads(raw), summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidate", action="store_true")
    try:
        digest, b = verify(**vars(parser.parse_args()))
    except (ValueError, TypeError, IndexError, KeyError, OSError, OverflowError) as err:
        parser.exit(1, f"Live replay check failed. {err}\n")
    print("Timing record", digest)
    for name, measure in b["methods"].items():
        print(name, round(measure["p50_ns"] / 1e6, 2), "ms", measure["correct"], "correct of 1536")
    print("Six paths checked against their first 16 requests. No hardware timing repeated.")
