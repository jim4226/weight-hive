"""Offline public-count verification. Run with python -I -S -O tools/audit_fieldtest.py."""

from __future__ import annotations

import json
import re
import runpy
import sys
from hashlib import sha256
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PIN = "e6a7a9a083309f12731945b17334ba199ee6db80bf4061b1676331271d8fe6f8"
VERSION = "WH-fieldtest-1"
MODELS = ("qwen", "large")
PUBLIC = "results/fieldtest/"


def check(ok, reason):
    if not ok:
        raise ValueError(reason)


def read(name):
    # Names come from the local allowlist, never from an unchecked manifest.
    path = ROOT / name
    check(
        path.resolve() == path and path.is_file(), "Missing or redirected file " + name
    )
    return path.read_bytes()


def unique(pairs):
    obj = dict(pairs)
    check(len(obj) == len(pairs), "Repeated JSON key")
    return obj


def object_fields(value, keys):
    check(
        isinstance(value, dict) and set(value) == set(keys), "Unexpected public fields"
    )


def record(raw, keys):
    value = json.loads(raw, object_pairs_hook=unique)
    object_fields(value, keys)
    return value


def digest(value):
    return isinstance(value, str) and re.fullmatch("[0-9a-fA-F]{64}", value) is not None


def canonical(value):
    # Distinguish bools, integers and floating-point values in a stored summary.
    return json.dumps(value, sort_keys=True, allow_nan=False, separators=(",", ":"))


def verified_files():
    raw = read(PUBLIC + "release.json")
    check(sha256(raw).hexdigest() == PIN, "Missing or changed field-test release pin")
    release = record(raw, ("version", "files"))
    check(release["version"] == VERSION, "Unknown release version")
    folder = ROOT / "fieldtest"
    check(folder.resolve() == folder and folder.is_dir(), "Invalid source directory")
    sources = {p.relative_to(ROOT).as_posix() for p in folder.glob("*.py")}
    check("fieldtest/report.py" in sources, "Missing report implementation")
    sources.update(("fieldtest/inputs.json", "fieldtest/plan.md"))
    results = {
        PUBLIC + k + ".json"
        for k in (*MODELS, "protocol", "commitment", "physical", "overlap")
    }
    expected = sources | results
    object_fields(release["files"], expected)
    files = {}
    for name in sorted(expected):
        files[name] = read(name)
        check(
            sha256(files[name]).hexdigest() == release["files"][name],
            "Changed file " + name,
        )

    protocol = files[PUBLIC + "protocol.json"]
    spec = record(protocol, ("version", "upstream", "files"))
    check(spec["version"] == VERSION and digest(spec["upstream"]), "Invalid protocol")
    check(
        spec["files"] == {k: release["files"][k] for k in sources},
        "Protocol source drift",
    )
    seal = record(files[PUBLIC + "commitment.json"], ("version", "protocol", "runs"))
    check(
        seal["version"] == VERSION and seal["protocol"] == sha256(protocol).hexdigest(),
        "Commitment does not match the protocol",
    )
    object_fields(seal["runs"], MODELS)
    physical = record(files[PUBLIC + "physical.json"], MODELS)
    for model in MODELS:
        hashes = seal["runs"][model]
        check(
            isinstance(hashes, list) and len(hashes) == 16 and all(map(digest, hashes)),
            "Invalid forecast digests " + model,
        )
        counts = physical[model]
        object_fields(counts, ("installed", "mismatches", "restorations"))
        check(
            all(type(x) is int for x in counts.values())
            and counts["installed"] == 128
            and counts["restorations"] == 16
            and 0 <= counts["mismatches"] <= 128,
            "Invalid physical check " + model,
        )
    return files, physical


def check_overlap(groups, records):
    """The partition uses only the original description and final held-out checkpoint."""
    object_fields(groups, ("seen", "unseen"))
    sizes = []
    for key in ("seen", "unseen"):
        row = groups[key]
        object_fields(row, ("n", "base", "checked"))
        check(
            all(type(n) is int for n in row.values())
            and row["n"] > 0
            and all(0 <= row[arm] <= row["n"] for arm in ("base", "checked")),
            "Invalid overlap counts",
        )
        sizes.append(row["n"])
    check(sum(sizes) == 2048, "Missing held-out questions in overlap analysis")
    for arm in ("base", "checked"):
        correct = sum(sum(r["policies"][arm]["new"][0][4]) for r in records)
        check(
            sum(group[arm] for group in groups.values()) == correct,
            "Incorrect overlap total for " + arm,
        )
    return sizes


def verify():
    files, physical = verified_files()
    # Load only the pinned stdlib module. The package also has GPU-dependent code.
    summarize = runpy.run_path(str(ROOT / "fieldtest/report.py"))["summarize"]
    overlap = record(files[PUBLIC + "overlap.json"], MODELS)
    sizes = []
    for model in MODELS:
        sample = record(files[PUBLIC + model + ".json"], ("records", "summary"))
        derived = summarize(sample["records"])
        check(
            canonical(derived) == canonical(sample["summary"]), "Summary drift " + model
        )
        sizes.append(check_overlap(overlap[model], sample["records"]))
    check(sizes[0] == sizes[1], "Different overlap partitions across models")
    return physical


if __name__ == "__main__":
    sys.dont_write_bytecode = True
    checks = verify()
    for name in MODELS:
        print(
            name,
            "verified 16 histories. Physical mismatches",
            checks[name]["mismatches"],
            "of 128",
        )
    print(
        "Verified public files, schedules, decisions, control counts and paired intervals."
    )
    print(
        "Private predictions, grading keys and model forward passes were not inspected."
    )
