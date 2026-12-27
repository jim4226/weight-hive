"""Verify the reader timing archive using only public aggregates and source files."""

import argparse
import hashlib
import json
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
# Raw timing bytes also bind the two upstream reports through their SHA-256 fields.
TIMING_SHA256 = "4b7d71f0e1014852a408b5e06f2b17200156fa290424b41300cfcc6409d03a89"
MODES = ("blind", "table", "enabled", "plain", "tight", "leader", "gap", "cascade")
FLAGS = ["-O3", "-std=c++17", "-march=native", "-fno-fast-math", "-ffp-contract=off"]
SOURCES = ("bench.cpp", "timing.py", "margins.py")
ROWS, COMMENTS, READERS = 32710, 10199, 67
PASSES, WARMUPS, SHUFFLE = 16, 2, 934092


def require(condition, message):
    if not condition:
        raise ValueError(message)


def unique(pairs):
    data = dict(pairs)
    require(len(pairs) == len(data), "Duplicate JSON key")
    return data


def count(value, limit, minimum=0):
    require(type(value) is int and minimum <= value <= limit, "Invalid count")
    return value


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def study_code():
    """Recreate the normalized capture and study hashes without importing model code."""
    capture = hashlib.sha256()
    for name in [
        "perspective/capture.py",
        "perspective/data.py",
        "direct/run.py",
        "hive/extract.py",
        "hive/online_data.py",
        "hive/intent_data.py",
    ]:
        capture.update((ROOT / name).read_text(encoding="utf8").encode())
    code = hashlib.sha256(capture.hexdigest().encode())
    for name in [
        "protocol.md",
        "methods.md",
        "history.md",
        "history.py",
        "certify.py",
        "model.py",
        "outcomes.py",
        "study.py",
        "physical.py",
        "../scope/edits.py",
        "../hive/live_check.py",
    ]:
        code.update((ROOT / "perspective" / name).read_text(encoding="utf8").encode())
    return code.hexdigest()


def check_calls(timing, summary, lock):
    calls = timing["calls"]
    require(set(calls) == set(MODES), "Call modes")
    for key in MODES:
        count(calls[key], ROWS)
    require(calls["blind"] == calls["table"] == 0, "Baseline made specialist calls")
    for mode, source in (("enabled", "eligible"), ("plain", "plain"), ("tight", "tight")):
        require(calls[mode] == count(summary["calls"][source]["total"], ROWS), mode + " calls")
    eligible = calls["enabled"]
    # Every reader occurs at least once, at most once per comment.
    enabled = count(lock["main"]["enabled"], READERS)
    for readers, rows in ((enabled, eligible), (READERS - enabled, ROWS - eligible)):
        require(readers <= rows <= readers * COMMENTS, "Infeasible eligible population")
    pair = summary["comparisons"]["enabled_minus_table"]
    changed = count(timing["changed"], eligible)
    require(changed == count(pair["different"], eligible), "Specialist label changes")
    fixed, broken = (count(pair[k], changed) for k in ("fixed", "broken"))
    a, b = (count(summary["methods"][k]["correct"], ROWS) for k in ("enabled", "table"))
    require(
        fixed <= a and fixed + broken <= changed <= ROWS - a + fixed and a - b == fixed - broken,
        "Specialist repairs or regressions",
    )
    require(changed <= calls["tight"] <= calls["plain"] <= eligible, "Original bounds")
    leader, gap, both = (calls[k] for k in ("leader", "gap", "cascade"))
    # Cascade calls on the intersection. The two checks' union fits the eligible set.
    require(
        changed <= both <= min(leader, gap) and leader + gap - both <= eligible,
        "Infeasible cascade intersection",
    )
    require(leader <= calls["plain"], "Leader bound exceeded unrestricted calls")
    count(timing["disagreements"], 0)
    for name in ("plain", "tight", "local"):
        count(summary["certified_disagreements"][name], 0)


def check_timer(timing):
    for field, expected in (("warmups", WARMUPS), ("passes", PASSES), ("seed", SHUFFLE)):
        require(type(timing[field]) is int and timing[field] == expected, field)
    compiler = timing["compiler"]
    require(
        set(compiler) == {"name", "version", "flags"} and compiler["flags"] == FLAGS,
        "Compiler settings",
    )
    # Python reports an empty string when platform.machine() is unknown.
    # Keep that original value. Numeric and whitespace-only fields are malformed.
    arch = timing["machine"]
    require(type(arch) is str and (not arch or arch.strip()), "Invalid architecture field")
    metadata = [timing[k] for k in ("system", "python", "numpy")]
    require(
        all(
            type(x) is str and x.strip() for x in [*metadata, compiler["name"], compiler["version"]]
        ),
        "Missing platform or compiler details",
    )
    count(timing["compile_gate_ns"], 2**63 - 1, 1)
    times, medians = timing["elapsed_ns"], timing["median_ns_per_row"]
    require(set(times) == set(medians) == set(MODES), "Timed modes")
    for key in MODES:
        samples = times[key]
        require(type(samples) is list and len(samples) == PASSES, key + " pass count")
        for t in samples:
            count(t, 2**63 - 1, 1)
        require(
            type(medians[key]) is float and medians[key] == statistics.median(samples) / ROWS,
            key + " median per judgment",
        )


def verify(folder, *, candidate=False):
    raw = {k: (folder / (k + ".json")).read_bytes() for k in ("lock", "summary", "timing")}
    lock, summary, timing = [json.loads(v, object_pairs_hook=unique) for v in raw.values()]
    require(timing["lock"] == summary["lock"] == sha(raw["lock"]), "Decision lock digest")
    require(timing["scores"] == sha(raw["summary"]), "Summary digest")
    require(lock["code"] == study_code(), "Study source digest")
    expected = {name: sha((ROOT / "perspective" / name).read_bytes()) for name in SOURCES}
    require(timing["code"] == expected, "Benchmark source digests")
    fields = (
        "lock scores code compiler system machine python numpy seed warmups passes rows "
        "compile_gate_ns changed disagreements calls elapsed_ns median_ns_per_row"
    )
    require(set(timing) == set(fields.split()), "Timing fields")
    split = lock["split"]["test"]
    for value in (timing["rows"], summary["rows"], split["rows"]):
        count(value, ROWS, ROWS)
    for value in (summary["comments"], split["texts"]):
        count(value, COMMENTS, COMMENTS)
    count(lock["dimensions"]["classes"], 28, 28)
    for value in (summary["readers"], lock["dimensions"]["readers"]):
        count(value, READERS, READERS)
    check_calls(timing, summary, lock)
    check_timer(timing)
    stamp = sha(raw["timing"])
    if not candidate:
        require(TIMING_SHA256 is not None, "Timing archive unpinned. Use --candidate to check it.")
        require(stamp == TIMING_SHA256, "Timing archive digest")
    return timing, stamp


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--results", type=Path, default=ROOT / "results" / "reader")
    cli.add_argument("--candidate", action="store_true", help="Check before pinning timing.json")
    args = cli.parse_args()
    try:
        report, digest = verify(args.results, candidate=args.candidate)
    except (OSError, ValueError, TypeError, KeyError, IndexError, OverflowError) as error:
        cli.exit(1, f"Audit failed: {error}\n")
    if args.candidate:
        print(f"Unpinned candidate SHA-256 {digest}")
    print(f"Checked {len(MODES)} modes, {PASSES} passes each, {ROWS:,} judgments per pass.")
    for mode in MODES:
        print(
            f"{mode} {report['calls'][mode]:,} calls, {report['median_ns_per_row'][mode]:.2f} ns/row"
        )
    print("Checked source links, aggregate calls and median arithmetic. No replay or retiming.")
