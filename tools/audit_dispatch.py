"""Check the local dispatch timing archive without model access, NumPy or a compiler."""

from hashlib import sha256
import json
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parents[1]
PIN = "fbc34b041ef0c35fb448aa56daf6707ecae15c2e1d5f92659fb6fbe190427354"
FILES = (
    "dispatch/run.py",
    "dispatch/time.cpp",
    "dispatch/design.md",
    "results/carry/summary.json",
    "results/carry/lock.json",
)
MODES = ("live", "carry", "gate", "margin")


def check(value, msg):
    if not value:
        raise ValueError(msg)


def validate(archive, prior):
    check(archive["modes"] == list(MODES), "Unknown column order")
    check(set(archive["results"]) == {"readers", "bank"}, "Missing timing target")
    for name, n in (("readers", 32710), ("bank", 2658)):
        r = archive["results"][name]
        ref = prior["summary"][name]
        check(r["n"] == n == ref["n"] and r["sessions"] == ref["sessions"], "Cohort drift")
        check(set(r["methods"]) == set(MODES), "Policy names")
        live = r["methods"]["live"]["correct"]
        for method, row in r["methods"].items():
            check(set(row) == {"correct", "different", "calls"}, "Unknown totals")
            check(all(type(x) is int and 0 <= x <= n for x in row.values()), "Invalid count")
            check(
                abs(live - row["correct"]) <= row["different"] <= n - row["calls"],
                "Invalid differences",
            )
            if method != "margin":
                check(
                    all(ref["methods"][method][k] == v for k, v in row.items()), "Reference drift"
                )
        check(len(r["elapsed_ns"]) == 16, "Timed passes")
        for times in r["elapsed_ns"]:
            check(len(times) == 4 and all(type(v) is int and v > 0 for v in times), "Invalid time")


def stats(record, method):
    """Use medians of paired differences. Negative break-even values mean a local win."""
    elapsed = record["elapsed_ns"]
    n = record["n"]
    idx = MODES.index(method)
    ns = median(t[idx] for t in elapsed) / n
    delta = [t[idx] - t[0] for t in elapsed]
    saved = n - record["methods"][method]["calls"]
    return dict(
        ns=ns,
        wins=sum(d < 0 for d in delta),
        speed=median(t[0] / t[idx] for t in elapsed),
        extra_ns=median(delta) / saved if saved else None,
    )


def main():
    raw = (ROOT / "results/dispatch/summary.json").read_bytes()
    check(sha256(raw).hexdigest() == PIN, "Archived timing changed")
    a = json.loads(raw)
    check(
        a["files"] == {f: sha256((ROOT / f).read_bytes()).hexdigest() for f in FILES},
        "Code, protocol or inputs changed",
    )
    validate(a, json.loads((ROOT / "results/carry/summary.json").read_bytes()))
    for name, r in a["results"].items():
        for mode in MODES:
            s = stats(r, mode)
            info = r["methods"][mode]
            toll = s["extra_ns"]
            more = f", break-even added ns/call {max(toll, 0):.1f}" if toll is not None else ""
            print(
                f"{name} {mode}: {info['correct']}/{r['n']}, {info['calls']} calls, "
                f"{s['ns']:.1f} ns/request, {s['wins']}/16 wins vs live, speed ratio {s['speed']:.3f}{more}"
            )
    print("Verified dispatch timing for both local heads across 16 paired blocks.")


if __name__ == "__main__":
    main()
