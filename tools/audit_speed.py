"""Audit the four-mode CPU comparison from its pinned public records and source."""

import argparse
import json
from pathlib import Path
import statistics
import sys

if __package__:
    from . import audit_timing as first
else:
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import audit_timing as first

count, require = first.count, first.require
SPEED_SHA256 = "599a2c7bcb185594cc0e73eb778edf602e7df90bfd6823352fb909228d901d53"
SOURCES = ("runner.py", "runner.md", "next.cpp", "speed.py", *first.SOURCES)
MODES = ("table", "enabled", "cascade", "runner")


def check_run(report, previous):
    """Reconcile aggregates. The upstream audit checks the original study and cascade."""
    fields = (
        "first code compiler flags seed rows calls label_changes disagreements "
        "elapsed_ns median_ns_per_row half_calls"
    )
    require(set(report) == set(fields.split()), "Speed fields")
    rows = count(report["rows"], first.ROWS, first.ROWS)
    count(report["seed"], first.SHUFFLE, first.SHUFFLE)
    require(report["compiler"] == previous["compiler"]["version"]
            and report["flags"] == first.FLAGS, "Compiler version or options")
    calls, elapsed, medians = report["calls"], report["elapsed_ns"], report["median_ns_per_row"]
    for record in (calls, elapsed, medians):
        require(type(record) is dict and set(record) == set(MODES), "Speed modes")
    for name in MODES:
        count(calls[name], rows)
        if name != "runner":
            require(calls[name] == previous["calls"][name], name + " reference calls")
        samples = elapsed[name]
        require(type(samples) is list and len(samples) == first.PASSES, name + " timed passes")
        for value in samples:
            count(value, 2**63 - 1, 1)
        require(type(medians[name]) is float and medians[name] == statistics.median(samples) / rows,
                name + " median ns per judgment")
    count(report["disagreements"], 0)
    changed = count(report["label_changes"], rows)
    require(changed == previous["changed"], "Specialist changed labels")
    # Every changed label needs a call. Runner can only remove cascade calls.
    require(changed <= calls["runner"] <= calls["cascade"] <= calls["enabled"],
            "Infeasible runner calls")
    require(report["half_calls"] is (2 * calls["runner"] <= calls["enabled"]), "Half-call result")


def verify(folder):
    previous, stamp = first.verify(folder)
    raw = (folder / "speed.json").read_bytes()
    report = json.loads(raw, object_pairs_hook=first.unique)
    require(report["first"] == stamp, "Earlier timing digest")
    code = {name: first.sha((first.ROOT / "perspective" / name).read_bytes()) for name in SOURCES}
    require(report["code"] == code, "Speed source digests")
    check_run(report, previous)
    require(first.sha(raw) == SPEED_SHA256, "Speed archive digest")
    return report


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--results", type=Path, default=first.ROOT / "results" / "reader")
    try:
        result = verify(cli.parse_args().results)
    except (OSError, ValueError, KeyError, TypeError, IndexError, OverflowError) as error:
        cli.exit(1, f"Audit failed: {error}\n")
    times, calls = result["median_ns_per_row"], result["calls"]
    print(f"Checked {len(MODES)} methods, {first.PASSES} passes each, {result['rows']:,} judgments.")
    for name in MODES:
        print(f"{name} {calls[name]:,} calls, {times[name]:.2f} ns per judgment")
    print(f"Runner skipped {1 - calls['runner'] / calls['enabled']:.2%} of eligible calls. "
          f"Same-run median ratios {times['enabled'] / times['runner']:.3f}x for enabled "
          f"and {times['cascade'] / times['runner']:.3f}x for cascade versus runner.")
    print("Checked aggregate counts, source links and decision-stage timings. No replay or retiming.")
